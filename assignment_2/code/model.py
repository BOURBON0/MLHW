"""Looped ("recurrent-depth") causal language models built on Hugging Face Llama / Qwen3.

A looped transformer runs a block of layers ``loop_k`` times with shared weights. It has the same parameters as the
base model (plus a tiny gate) and more compute per token:

    x -> layers [0, start) -> ( block [start, end) ) x k -> layers [end, L) -> norm

Extra passes (k >= 2) are gated so that the model is *exactly* the base model at initialisation:

    x_{p+1} = x_p + tanh(U V RMSNorm(x_p)) * (F(x_p) - x_p)        with U = 0 at init

Each pass keeps its own K/V history: pass p >= 1 writes the block's K/V to cache slots ``layer_idx + p*L``.
A ``DynamicCache`` grows on demand once ``layer_class_to_replicate`` is set (see ``_fix_cache``), so cached
generation through ``generate()`` works without any change.

Only ``transformers`` is required. Tested with transformers 5.24.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch
import torch.nn as nn
from transformers import AutoConfig, LlamaConfig, Qwen3Config
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaForCausalLM, LlamaModel
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3Model
from transformers.masking_utils import create_causal_mask


# ----------------------------------------------------------------------------------------------------------
# Gate
# ----------------------------------------------------------------------------------------------------------
class LoopGate(nn.Module):
    """Low-rank tanh gate ``tanh(U V RMSNorm(x))`` -> [B, T, D]. A leaf module (parameters only, no sub-modules) so
    that HF's weight initialisation cannot accidentally re-initialise ``U`` to a non-zero value."""

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        self.hidden_size, self.rank, self.variance_epsilon = hidden_size, rank, eps
        self.norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.weight_v = nn.Parameter(torch.zeros(rank, hidden_size))  # V: D -> r
        self.weight_u = nn.Parameter(torch.zeros(hidden_size, rank))  # U: r -> D, zero at init
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.norm_weight.fill_(1.0)
            nn.init.normal_(self.weight_v, mean=0.0, std=0.02)
            self.weight_u.zero_()

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return torch.tanh(((x * self.norm_weight) @ self.weight_v.T) @ self.weight_u.T)


@contextmanager
def capture_gate(model):
    """Record the mean |gate| of every gated pass inside the ``with`` block -> list with one float per pass."""
    gate = model.model.gate
    stats = []
    if gate is None:
        yield stats
        return
    hook = gate.register_forward_hook(lambda m, i, o: stats.append(o.abs().mean().item()))
    try:
        yield stats
    finally:
        hook.remove()


class _GateInit:
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LoopGate):
            module.reset_parameters()


# ----------------------------------------------------------------------------------------------------------
# Shared forward for the looped backbone
# ----------------------------------------------------------------------------------------------------------
class _LoopBackbone:
    gate: LoopGate | None

    def _init_loop(self):
        cfg = self.config
        self.gate = LoopGate(cfg.hidden_size, cfg.loop_gate_rank, cfg.rms_norm_eps) if (cfg.loop_k > 1 and cfg.loop_gate == "tanh") else None

    @staticmethod
    def _fix_cache(cache):
        # A DynamicCache built from a config has a fixed number of layers; let it grow for the extra passes.
        if cache is not None and getattr(cache, "layer_class_to_replicate", 0) is None and len(cache.layers) > 0:
            cache.layer_class_to_replicate = type(cache.layers[-1])
        return cache

    def _loop_forward(self, mask_for, input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache,
                      past_key_values=None, **kwargs):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if cache is None and past_key_values is not None:  # older keyword still used by some callers
            cache = past_key_values
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache:
            cache = DynamicCache() if cache is None else self._fix_cache(cache)
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past).unsqueeze(0)
        mask = mask_for(inputs_embeds, attention_mask, cache, position_ids)

        hidden = inputs_embeds
        position_embeddings = self.rotary_emb(hidden, position_ids=position_ids)
        L = self.config.num_hidden_layers
        start, end, k = self.config.loop_start, self.config.loop_end, self.config.loop_k
        if not (0 <= start < end <= L) or k < 1:
            raise ValueError(f"bad loop configuration: start={start} end={end} k={k} layers={L}")

        def run(i, hs, offset=0):
            layer = self.layers[i]
            if offset:  # extra pass: same weights, own K/V slots
                layer.self_attn.layer_idx = i + offset
            try:
                hs = layer(hs, attention_mask=mask(i), position_embeddings=position_embeddings,
                           position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs)
            finally:
                if offset:
                    layer.self_attn.layer_idx = i
            return hs

        for i in range(start):
            hidden = run(i, hidden)
        for p in range(k):
            out = hidden
            for i in range(start, end):  # pass p >= 1 stores its K/V in the spare index range [p*L, (p+1)*L)
                out = run(i, out, offset=p * L)
            if p > 0 and self.gate is not None:
                out = hidden + self.gate(hidden) * (out - hidden)
            hidden = out
        for i in range(end, L):
            hidden = run(i, hidden)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache if use_cache else None)


# ----------------------------------------------------------------------------------------------------------
# Llama
# ----------------------------------------------------------------------------------------------------------
class LoopLlamaConfig(LlamaConfig):
    model_type = "loop_llama"

    def __init__(self, loop_start=0, loop_end=0, loop_k=1, loop_gate="tanh", loop_gate_rank=16, **kwargs):
        super().__init__(**kwargs)
        self.loop_start, self.loop_end, self.loop_k = loop_start, loop_end, loop_k
        self.loop_gate, self.loop_gate_rank = loop_gate, loop_gate_rank


class LoopLlamaModel(_GateInit, _LoopBackbone, LlamaModel):
    def __init__(self, config):
        super().__init__(config)
        self._init_loop()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, past_key_values=None, **kwargs):
        def mask_for(embeds, attn, c, pos):
            m = create_causal_mask(config=self.config, inputs_embeds=embeds, attention_mask=attn, cache=c, position_ids=pos)
            return lambda i: m  # None means "let SDPA use is_causal"
        return self._loop_forward(mask_for, input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache,
                                  past_key_values=past_key_values, **kwargs)


class LoopLlamaForCausalLM(_GateInit, LlamaForCausalLM):
    config_class = LoopLlamaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LoopLlamaModel(config)
        self.post_init()


# ----------------------------------------------------------------------------------------------------------
# Qwen3 (identical code path; Qwen3 only looks its per-layer attention mask up in a dict)
# ----------------------------------------------------------------------------------------------------------
class LoopQwen3Config(Qwen3Config):
    model_type = "loop_qwen3"

    def __init__(self, loop_start=0, loop_end=0, loop_k=1, loop_gate="tanh", loop_gate_rank=16, **kwargs):
        super().__init__(**kwargs)
        self.loop_start, self.loop_end, self.loop_k = loop_start, loop_end, loop_k
        self.loop_gate, self.loop_gate_rank = loop_gate, loop_gate_rank


class LoopQwen3Model(_GateInit, _LoopBackbone, Qwen3Model):
    def __init__(self, config):
        super().__init__(config)
        self._init_loop()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, past_key_values=None, **kwargs):
        def mask_for(embeds, attn, c, pos):
            m = attn if isinstance(attn, dict) else create_causal_mask(config=self.config, inputs_embeds=embeds,
                                                                      attention_mask=attn, cache=c, position_ids=pos)
            return lambda i: m[self.config.layer_types[i]] if isinstance(m, dict) else m
        return self._loop_forward(mask_for, input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache,
                                  past_key_values=past_key_values, **kwargs)


class LoopQwen3ForCausalLM(_GateInit, Qwen3ForCausalLM):
    config_class = LoopQwen3Config

    def __init__(self, config):
        super().__init__(config)
        self.model = LoopQwen3Model(config)
        self.post_init()


ARCHS = {"llama": (LoopLlamaConfig, LoopLlamaForCausalLM), "loop_llama": (LoopLlamaConfig, LoopLlamaForCausalLM),
         "qwen3": (LoopQwen3Config, LoopQwen3ForCausalLM), "loop_qwen3": (LoopQwen3Config, LoopQwen3ForCausalLM)}


# ----------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------
def load_loop_model(base_dir, loop_start, loop_end, loop_k=2, gate="tanh", gate_rank=16, dtype=torch.float32, device="cpu"):
    """Load a plain HF checkpoint into the looped model of the same architecture. The gate is zero-initialised, so
    for k >= 2 the model reproduces the base model bit-exactly until it is trained."""
    base_cfg = AutoConfig.from_pretrained(base_dir)
    if base_cfg.model_type not in ARCHS:
        raise ValueError(f"unsupported architecture '{base_cfg.model_type}' (supported: llama, qwen3)")
    config_cls, model_cls = ARCHS[base_cfg.model_type]
    skip = {"model_type", "architectures", "transformers_version", "dtype", "torch_dtype"}
    kw = {k: v for k, v in base_cfg.to_dict().items() if k not in skip and not k.startswith("loop_")}
    cfg = config_cls(loop_start=loop_start, loop_end=loop_end, loop_k=loop_k, loop_gate=gate,
                     loop_gate_rank=gate_rank, **kw)
    model, info = model_cls.from_pretrained(base_dir, config=cfg, dtype=dtype, output_loading_info=True)
    assert not info["unexpected_keys"], info["unexpected_keys"]
    assert all(k.startswith("model.gate") for k in info["missing_keys"]), info["missing_keys"]
    if model.model.gate is not None:
        model.model.gate.reset_parameters()
    return model.to(device)


_REGISTERED = False


def register_loop_models():
    """Let AutoConfig / AutoModelForCausalLM (and therefore lm-eval) load saved loop checkpoints (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AutoModelForCausalLM
    for cfg_cls, model_cls in ARCHS.values():
        AutoConfig.register(cfg_cls.model_type, cfg_cls)
        AutoModelForCausalLM.register(cfg_cls, model_cls)
    _REGISTERED = True


def load_any(model_dir, dtype=torch.float32, device="cpu"):
    """Load a plain HF checkpoint or a saved loop checkpoint."""
    register_loop_models()
    cfg = AutoConfig.from_pretrained(model_dir)
    if cfg.model_type in ("loop_llama", "loop_qwen3"):
        return ARCHS[cfg.model_type][1].from_pretrained(model_dir, dtype=dtype).to(device)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device)


def pick_device(cpu=False, threads=16):
    """'cuda' when a GPU is visible and --cpu was not given, otherwise 'cpu'. The 1M model gains little beyond ~16 CPU
    threads, so the count is capped there unless OMP_NUM_THREADS says otherwise (shared machines)."""
    if not cpu and torch.cuda.is_available():
        return "cuda"
    if not cpu:
        print("no GPU visible -> running on CPU (pass --cpu to make this explicit)", flush=True)
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(threads, os.cpu_count() or 1))
    return "cpu"


def device_name(device):
    return torch.cuda.get_device_name(0) if device == "cuda" else f"CPU ({torch.get_num_threads()} threads)"


def set_k(model, k):
    """Number of block passes at inference (k=1: the base architecture; k above the training value: extrapolation)."""
    model.config.loop_k = k


def is_loop_model(model):
    return getattr(model.config, "model_type", "") in ("loop_llama", "loop_qwen3")


def model_info(model):
    cfg = model.config
    L = cfg.num_hidden_layers
    block = getattr(cfg, "loop_end", 0) - getattr(cfg, "loop_start", 0)
    k = getattr(cfg, "loop_k", 1)
    gate = getattr(model.model, "gate", None)
    return dict(params_total=sum(p.numel() for p in model.parameters()),
                params_gate=sum(p.numel() for p in gate.parameters()) if gate is not None else 0,
                layers=L, block_layers=block, loop_k=k, effective_depth=L + (k - 1) * block)
