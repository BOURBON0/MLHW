"""Single-GPU (or CPU with --cpu) from-scratch pretraining of a small Llama model.

Reference recipe: Supra-Mini-v6-1M (SupraLabs, Apache-2.0; adapted from their train_model.py): 6 layers x 128,
vocab 4096, 5B tokens, AdamW(betas 0.9/0.95, wd 0.1, embeddings at 0.3x lr and no decay), z-loss 1e-4, WSD schedule
(500 warm-up steps, 1-sqrt decay over the last 20%; both scale with --tokens, so a short run is a scaled copy of the
5B schedule), global batch 32 x 8 x 1024 = 262k tokens, bf16 autocast with fp32 weights.

    python pretrain.py --tokenizer weights/Supra-Mini-v6-1M --train data/train.bin --val data/train_val.bin \
        --vals-dir kit/data/vals --out runs/from_scratch --tokens 5e9

Every --log-every steps: train loss. Every --eval-every steps: loss on the held-out packed stream. Every
--bpb-every steps and at the end: CE / PPL / BPB on the fixed raw-text validation sets. Everything is appended to
<out>/train_log.jsonl. Checkpoints are HF-format (transformers can load them).

--cpu keeps the same bf16 autocast and runs on the CPU: 16–27k tokens/s with 16 threads on the course server,
depending on its load, i.e. 30–60x slower than one A800 — fine for runs up to a few hundred million tokens, not for
the 5B reference run (two days or more).
"""
import argparse
import json
import math
import os
import sys
import time
import random
import hashlib
import platform

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import packed_val_loss, vals_metrics  # noqa: E402
from model import device_name, model_info, pick_device  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


def build_model(a, vocab_size):
    cfg = LlamaConfig(
        vocab_size=vocab_size, hidden_size=a.hidden, intermediate_size=a.intermediate,
        num_hidden_layers=a.layers, num_attention_heads=a.heads, num_key_value_heads=a.kv_heads,
        max_position_embeddings=a.seq_len, rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=True,
        initializer_range=0.02, attention_bias=False, mlp_bias=False, pad_token_id=a.pad_id, bos_token_id=a.bos_id,
        eos_token_id=a.eos_id, attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():  # as in the reference: scale down the residual-output projections
        for name, p in model.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                p.normal_(mean=0.0, std=0.02 / math.sqrt(2 * a.layers))
    return model


def make_optimizer(model, lr, embed_lr_mult=0.3, weight_decay=0.1, special=None, fused=True):
    """AdamW with three groups: 2-D weights (decayed), 1-D parameters (no decay), embeddings (0.3x lr, no decay).
    `special` maps a parameter-name prefix to (lr multiplier, weight decay), e.g. the loop gate."""
    special = special or {}
    groups = {"decay": [], "nodecay": [], "embed": [], **{k: [] for k in special}}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = next((k for k in special if n.startswith(k)), None)
        if key is not None:
            groups[key].append(p)
        elif "embed_tokens" in n or n == "lm_head.weight":
            groups["embed"].append(p)
        elif p.ndim >= 2:
            groups["decay"].append(p)
        else:
            groups["nodecay"].append(p)
    settings = {"decay": {"weight_decay": weight_decay}, "nodecay": {"weight_decay": 0.0},
                "embed": {"weight_decay": 0.0, "lr": lr * embed_lr_mult},
                **{k: {"lr": lr * m, "weight_decay": wd} for k, (m, wd) in special.items()}}
    return torch.optim.AdamW([{"params": groups[g], **settings[g]} for g in groups if groups[g]],
                             lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)   # fused needs CUDA


def wsd_lambda(total_steps, warmup_steps, decay_frac, floor=0.0):
    """linear warm-up -> constant -> 1-sqrt decay to `floor` over the last `decay_frac` of training."""
    dec_start = int(total_steps * (1.0 - decay_frac))

    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        if step < dec_start:
            return 1.0
        prog = (step - dec_start) / max(1, total_steps - dec_start)
        return max(floor, 1.0 - math.sqrt(prog))
    return fn


class PackedData:
    """Deterministic random order over fixed-length chunks of a packed uint16 stream. Epoch e uses the permutation
    drawn from rng([seed, e]); a resumed run starts at the same stream position, so it sees exactly the same chunks
    in the same order as an uninterrupted run."""

    def __init__(self, path, seq_len, seed, start_pos=0):
        self.ids = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_chunks = len(self.ids) // seq_len
        if not self.n_chunks: raise ValueError("training stream shorter than seq_len")
        self.seq_len, self.seed = seq_len, seed
        self.pos = start_pos  # chunks consumed so far (across epochs)
        self._epoch, self._perm = None, None

    def batch(self, bs):
        out = np.empty((bs, self.seq_len), dtype=np.int64)
        for j in range(bs):
            epoch, off = divmod(self.pos, self.n_chunks)
            if epoch != self._epoch:
                self._epoch, self._perm = epoch, np.random.default_rng([self.seed, epoch]).permutation(self.n_chunks)
            c = self._perm[off]
            self.pos += 1
            out[j] = self.ids[c * self.seq_len:(c + 1) * self.seq_len]
        return torch.from_numpy(out)


def loss_fn(model, x, z_loss=1e-4):
    logits = model(input_ids=x).logits[:, :-1]
    labels = x[:, 1:]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    lse = torch.logsumexp(logits.float(), dim=-1)
    return ce + z_loss * lse.pow(2).mean(), ce.detach()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train", required=True, help="packed uint16 training stream (prepare_data.py)")
    ap.add_argument("--val", required=True, help="held-out packed stream")
    ap.add_argument("--vals-dir", default="kit/data/vals", help="fixed raw-text validation sets (*.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=5e9, help="training tokens")
    # architecture (defaults = Supra-Mini-v6-1M)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--intermediate", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--loop-start", type=int, default=None, help="optional: train a looped model from scratch, block [start, end)")
    ap.add_argument("--loop-end", type=int, default=None)
    ap.add_argument("--loop-k", type=int, default=2)
    ap.add_argument("--gate", choices=["tanh", "none"], default="none")
    # optimisation
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-steps", type=int, default=500, help="at the 5B reference budget; scaled down proportionally for shorter runs")
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    # logging / saving
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--bpb-every", type=int, default=5000, help="steps between BPB evaluations (0: only at the end)")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--max-val-chunks", type=int, default=2048)
    ap.add_argument("--resume", default=None, help="checkpoint directory to resume from")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU with the same bf16 autocast (~30–60x slower than one A800 for the 1M model)")
    ap.add_argument("--stop-after", type=int, default=0, help="stop safely after this step without changing the planned LR schedule")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk_dir = a.tokenizer
    tk = Tokenizer.from_file(os.path.join(tk_dir, "tokenizer.json"))
    vocab = len(tk.get_vocab())
    a.pad_id, a.bos_id, a.eos_id = 1, 0, 2
    tc = json.load(open(os.path.join(tk_dir, "tokenizer_config.json")))
    for attr, key in (("pad_id", "pad_token"), ("bos_id", "bos_token"), ("eos_id", "eos_token")):
        s = tc.get(key)
        s = s.get("content") if isinstance(s, dict) else s
        if s is not None and tk.token_to_id(s) is not None:
            setattr(a, attr, tk.token_to_id(s))

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "train_log.jsonl")) and not a.resume:
        raise ValueError("output already has a training log; use --resume or a new directory")
    torch.use_deterministic_algorithms(True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = pick_device(a.cpu)
    model = build_model(a, vocab).to(dev)
    if a.loop_start is not None:
        # optional tier: a looped model trained from scratch (same code path as the conversion experiments)
        from model import LoopLlamaConfig, LoopLlamaForCausalLM
        cfg = LoopLlamaConfig(vocab_size=vocab, hidden_size=a.hidden, intermediate_size=a.intermediate,
                              num_hidden_layers=a.layers, num_attention_heads=a.heads, num_key_value_heads=a.kv_heads,
                              max_position_embeddings=a.seq_len, rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=True,
                              initializer_range=0.02, attention_bias=False, mlp_bias=False, pad_token_id=a.pad_id,
                              bos_token_id=a.bos_id, eos_token_id=a.eos_id, attn_implementation="sdpa",
                              loop_start=a.loop_start, loop_end=a.loop_end, loop_k=a.loop_k, loop_gate=a.gate, loop_gate_rank=16)
        model = LoopLlamaForCausalLM(cfg).to(dev)
        with torch.no_grad():
            for name, p_ in model.named_parameters():
                if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                    p_.normal_(mean=0.0, std=0.02 / math.sqrt(2 * (a.layers + (a.loop_k - 1) * (a.loop_end - a.loop_start))))
        print(f"looped model: block [{a.loop_start},{a.loop_end}) x {a.loop_k}, gate={a.gate}", flush=True)
    def input_signature():
        result = {}
        for path in (a.train,a.val):
            st=os.stat(path)
            result[os.path.abspath(path)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns)
        return result
    data_signature=input_signature()
    opt = make_optimizer(model, a.lr, fused=dev == "cuda")
    step, t_start, tokens_done = 0, time.time(), 0
    if a.resume:
        state = torch.load(os.path.join(a.resume, "trainer_state.pt"), map_location=dev, weights_only=False)
        if state.get("data_signature") != data_signature: raise ValueError("training or validation input changed since checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, tokens_done = state["step"], state["tokens"]
        t_start = time.time() - state["time"]
        skip = {"out", "resume", "stop_after", "log_every", "eval_every", "bpb_every", "save_every"}
        for k, v in state.get("args", {}).items():
            if k not in skip and getattr(a,k,None) != v: raise ValueError(f"resume mismatch {k}")
        print(f"resumed from {a.resume} at step {step}", flush=True)

    batch_tokens = a.micro_bs * a.seq_len * a.accum
    total_steps = max(1, int(a.tokens) // batch_tokens)
    # Warm-up in full for the 5B reference recipe, proportionally shorter for smaller budgets (25 steps at 0.25B), so a
    # short run is a scaled copy of the reference schedule; the decay fraction is relative to the run length anyway.
    ref_steps = int(5e9) // batch_tokens
    warmup_steps = max(1, round(a.warmup_steps * min(1.0, total_steps / ref_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, wsd_lambda(total_steps, warmup_steps, a.decay_frac))
    if a.resume:
        sched.load_state_dict(state["sched"])
        for group, lr in zip(opt.param_groups, sched.get_last_lr()): group["lr"] = lr
        torch.set_rng_state(state["torch_rng"].cpu())
        if dev == "cuda": torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
    with open(os.path.join(a.out,"config.json"),"w") as f: json.dump(vars(a),f,indent=2)
    with open(os.path.join(a.out,"metadata.json"),"w") as f:
        json.dump(dict(python=platform.python_version(), torch=torch.__version__,device=device_name(dev), code_sha256=hashlib.sha256(open(__file__,"rb").read()).hexdigest(),train_size=os.path.getsize(a.train),val_size=os.path.getsize(a.val)),f,indent=2)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    data = PackedData(a.train, a.seq_len, a.seed, start_pos=step * a.micro_bs * a.accum)
    log_path = os.path.join(a.out, "train_log.jsonl")
    print(f"params={model_info(model)['params_total']:,} vocab={vocab} steps={total_steps:,} warmup={warmup_steps:,} "
          f"tokens/step={batch_tokens:,} device={device_name(dev)}", flush=True)

    def save(tag):
        d = os.path.join(a.out, tag)
        model.save_pretrained(d)
        for f in ("tokenizer.json", "tokenizer_config.json"):
            if os.path.exists(os.path.join(tk_dir, f)):
                open(os.path.join(d, f), "wb").write(open(os.path.join(tk_dir, f), "rb").read())
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, tokens=tokens_done, time=time.time() - t_start, data_signature=data_signature, sched=sched.state_dict(), args=vars(a),
                        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev=="cuda" else [],
                        python_rng=random.getstate(),numpy_rng=np.random.get_state()),
                   os.path.join(d, "trainer_state.pt"))
        print(f"saved {d}", flush=True)

    def log(rec):
        rec.update(peak_memory_bytes=torch.cuda.max_memory_allocated() if dev=="cuda" else 0, lrs=sched.get_last_lr(),step=step, tokens=tokens_done, lr=sched.get_last_lr()[0], minutes=round((time.time() - t_start) / 60, 1))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    run_loss, run_ce, n_loss = 0.0, 0.0, 0
    window_t0, train_seconds, tokens_this_run = time.time(), 0.0, 0  # throughput uses training time only
    model.train()
    while step < total_steps:
        if dev == "cuda": torch.cuda.synchronize()
        step_t0=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            x = data.batch(a.micro_bs).to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16):
                loss, ce = loss_fn(model, x, a.z_loss)
            (loss / a.accum).backward()
            run_loss += loss.item()  # micro-batch mean; averaged over accum below
            run_ce += ce.item()
            n_loss += 1
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item()
        opt.step()
        sched.step()
        if dev == "cuda": torch.cuda.synchronize()
        train_seconds += time.perf_counter()-step_t0
        step += 1
        tokens_done += batch_tokens
        tokens_this_run += batch_tokens
        if step % a.log_every == 0:
            log(dict(train_loss=run_loss / n_loss, train_ce=run_ce / n_loss, grad_norm=gnorm,
                     tok_per_s=batch_tokens * a.log_every / max(1e-9, time.time() - window_t0)))
            run_loss, run_ce, n_loss = 0.0, 0.0, 0
            window_t0 = time.time()
        if step % a.eval_every == 0 or step == total_steps:
            model.eval()
            rec = dict(val_loss=packed_val_loss(model, a.val, a.seq_len, a.max_val_chunks))
            if (a.bpb_every and step % a.bpb_every == 0) or step == total_steps:
                rec["vals"] = vals_metrics(model, tk_dir, a.vals_dir, a.seq_len)
            model.train()
            rec["tok_per_s_train"] = tokens_this_run / max(1e-9, train_seconds)
            log(rec)
            window_t0 = time.time()
        if step % a.save_every == 0 and step != total_steps:
            save(f"checkpoint_{step}")
        if step == total_steps:
            save("final")
        elif a.stop_after and step >= a.stop_after:
            save(f"checkpoint_{step}")
            log(dict(interrupted=True))
            return
    log(dict(done=True, total_minutes=round((time.time() - t_start) / 60, 1)))


if __name__ == "__main__":
    main()
