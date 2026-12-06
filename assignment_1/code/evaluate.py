"""Evaluation shared by all scripts: CE / PPL / BPB on fixed raw-text validation sets, and (optionally) lm-eval.

    python evaluate.py --models runs/a/final runs/b/final weights/Supra-Mini-v6-1M \
        --vals-dir kit/data/vals --seq-len 1024 --ks 1 2 3 --lmeval --out results.json

* Each ``<vals-dir>/<name>.jsonl`` holds one document per line. Metrics are computed per document (no context is
  shared across documents, each document is cut into ``seq_len`` pieces):
    CE = mean nats per predicted token,  PPL = exp(CE),
    BPC = CE * n_tokens / n_chars / ln 2   (bits per character),  BPB = CE * n_tokens / n_bytes / ln 2  (bits per byte)
  BPC / BPB do not depend on the tokenizer, so models with different vocabularies are comparable. Reports use BPC.
* ``--ks``: for looped checkpoints, also evaluate with the block run k times (k = the trained value is the default).
* ``--lmeval``: 0-shot acc_norm on hellaswag / arc_easy / arc_challenge / piqa with lm-eval (needs the datasets in
  the HF cache or reachable through HF_ENDPOINT, default https://hf-mirror.com).
* Precision: the model runs in bf16 by default, which is what every reference number of the handouts uses. A 1M model
  is small enough that this matters: in fp32 (``--dtype fp32``) BLiMP comes out about 2 points lower, BPC is the same
  to three decimals. Compare like with like.
* ``--cpu``: the evaluation is overhead-bound, so it takes the same ~4 minutes on a CPU as on a GPU and gives the same
  numbers (16 threads, measured on the course server).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _cand in (os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "hf_cache")), "/workspace/shared/datasets/advml-2026f/hf_cache", "/workspace/loop-lab/hf_cache"):   # caches holding the lm-eval datasets (BLiMP)
    if "HF_HOME" not in os.environ and os.path.isdir(_cand):
        os.environ["HF_HOME"] = _cand  # on the course server the BLiMP data is pre-cached; elsewhere it is downloaded once
        break

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import is_loop_model, load_any, model_info, pick_device, set_k  # noqa: E402

BLIMP = ["blimp"]                                                        # grammar; has signal at ~1M params
CLASSIC = ["hellaswag", "arc_easy", "arc_challenge", "piqa"]             # near chance below ~100M params; optional
LMEVAL_TASKS = BLIMP + CLASSIC
LMEVAL_KEYS = {"blimp": "acc,none", "hellaswag": "acc_norm,none", "arc_easy": "acc_norm,none",
               "arc_challenge": "acc_norm,none", "piqa": "acc_norm,none"}


# ----------------------------------------------------------------------------------------------------------
# Text metrics
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def text_metrics(model, tokenizer_dir, texts, seq_len, batch_size=32, max_tokens=None):
    """CE (nats/token), PPL and BPB over a list of raw documents."""
    tk = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    chunks, nbytes, nchars = [], [], []  # token chunks; bytes / characters covered by each chunk's *predicted* tokens
    for text in texts:
        if not text.strip():
            continue
        enc = tk.encode(text, add_special_tokens=False)
        ids, offs = enc.ids, enc.offsets
        for s in range(0, len(ids), seq_len):
            e = min(s + seq_len, len(ids))
            if e - s < 2:
                continue
            chunks.append(ids[s:e])
            nbytes.append(sum(len(text[a:b].encode("utf-8")) for a, b in offs[s + 1:e]))
            nchars.append(sum(b - a for a, b in offs[s + 1:e]))
        if max_tokens and sum(len(c) for c in chunks) >= max_tokens:
            break
    total_nats, total_tokens, total_bytes, total_chars, n_chunks = 0.0, 0, 0, 0, 0
    model.eval()
    for i in range(0, len(chunks), batch_size):
        batch = [c for c in chunks[i:i + batch_size] if len(c) >= 2]
        if not batch:
            continue
        width = max(len(c) for c in batch)
        ids = torch.full((len(batch), width), 0, dtype=torch.long)
        for j, c in enumerate(batch):
            ids[j, :len(c)] = torch.tensor(c)
        ids = ids.to(next(model.parameters()).device)
        logits = model(input_ids=ids).logits.float()
        for j, c in enumerate(batch):
            n = len(c)
            lg = logits[j, :n - 1]
            nats = F.cross_entropy(lg, ids[j, 1:n], reduction="sum").item()
            total_nats += nats
            total_tokens += n - 1
            total_bytes += nbytes[i + j]
            total_chars += nchars[i + j]
            n_chunks += 1
    ce = total_nats / max(1, total_tokens)
    return dict(ce=ce, ppl=math.exp(ce),
                bpc=ce * total_tokens / max(1, total_chars) / math.log(2),
                bpb=ce * total_tokens / max(1, total_bytes) / math.log(2),
                tokens=total_tokens, chars=total_chars, bytes=total_bytes, chunks=n_chunks)


@torch.no_grad()
def packed_val_loss(model, val_bin, seq_len, max_chunks=4096, batch_size=64):
    """Mean next-token loss on a packed uint16 token stream (the held-out tail of the training data)."""
    import numpy as np
    ids = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n = min(len(ids) // seq_len, max_chunks)
    total, count = 0.0, 0
    model.eval()
    for i in range(0, n, batch_size):
        b = np.asarray(ids[i * seq_len:(i + batch_size) * seq_len], dtype=np.int64)
        m = len(b) // seq_len
        x = torch.from_numpy(b[:m * seq_len].reshape(m, seq_len)).to(next(model.parameters()).device)
        logits = model(input_ids=x).logits.float()
        total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        count += m * (seq_len - 1)
    return total / max(1, count)


def vals_metrics(model, tokenizer_dir, vals_dir, seq_len, max_tokens=None):
    out = {}
    for name in sorted(os.listdir(vals_dir)):
        if name.endswith(".jsonl"):
            with open(os.path.join(vals_dir, name), encoding="utf-8") as f:
                texts = [json.loads(line)["text"] for line in f]
            out[name[:-6]] = text_metrics(model, tokenizer_dir, texts, seq_len, max_tokens=max_tokens)
    return out


# ----------------------------------------------------------------------------------------------------------
# lm-eval
# ----------------------------------------------------------------------------------------------------------
def lmeval_tasks(model, tokenizer_dir, batch_size=128, classic=False):
    """BLiMP always; the four classic benchmarks only with classic=True (near chance at this scale)."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    tasks = LMEVAL_TASKS if classic else BLIMP
    lm = HFLM(pretrained=model, tokenizer=AutoTokenizer.from_pretrained(tokenizer_dir), batch_size=batch_size)
    res = simple_evaluate(model=lm, tasks=tasks, num_fewshot=0, batch_size=batch_size)["results"]
    return {task: 100.0 * res[task][LMEVAL_KEYS[task]] for task in tasks if task in res}


# ----------------------------------------------------------------------------------------------------------
# Arithmetic (generative, exact match): greedy decoding of "a + b = " etc.
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def arithmetic_eval(model, tokenizer_dir, n_per_tier=100, seed=0):
    import re
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    rng = np.random.default_rng(seed)
    tiers = {"add2": lambda: (rng.integers(10, 100), rng.integers(10, 100), "+"), "add3": lambda: (rng.integers(100, 1000), rng.integers(100, 1000), "+"),
             "sub2": lambda: (rng.integers(10, 100), rng.integers(10, 100), "-"), "mul1": lambda: (rng.integers(2, 10), rng.integers(2, 10), "*"),
             "mul2": lambda: (rng.integers(10, 100), rng.integers(2, 10), "*")}
    model.eval()
    out = {}
    device = next(model.parameters()).device
    for name, sample in tiers.items():
        correct = 0
        for _ in range(n_per_tier):
            x, y, op = sample()
            a, b = int(x), int(y)
            a, b = (max(a, b), min(a, b)) if op == "-" else (a, b)
            ans = a + b if op == "+" else a - b if op == "-" else a * b
            prompt = f"{a} {op} {b} ="
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            gen = model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            m = re.search(r"-?\d+", text)
            correct += int(m is not None and int(m.group()) == ans)
        out[name] = 100.0 * correct / n_per_tier
    out["mean"] = float(np.mean([out[k] for k in tiers]))
    return out


# ----------------------------------------------------------------------------------------------------------
def evaluate_dir(model_dir, vals_dir, seq_len, ks=None, lmeval=False, device="cuda", dtype=torch.bfloat16, max_tokens=None,
                 arithmetic=False, classic=False):
    model = load_any(model_dir, dtype=dtype, device=device)
    looped = is_loop_model(model)
    rows = []
    for k in (ks or ([model.config.loop_k] if looped else [1])):
        if looped:
            set_k(model, k)
        row = dict(model=model_dir, k=k, **model_info(model))
        row["vals"] = vals_metrics(model, model_dir, vals_dir, seq_len, max_tokens=max_tokens)
        if lmeval:
            row["lmeval"] = lmeval_tasks(model, model_dir, classic=classic)
        if arithmetic:
            row["arithmetic"] = arithmetic_eval(model, model_dir)
        rows.append(row)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--vals-dir", default="kit/data/vals")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--ks", type=int, nargs="+", default=None, help="passes for looped checkpoints (default: trained k)")
    ap.add_argument("--lmeval", action="store_true", help="lm-eval: BLiMP (0-shot); add --classic for HS/AE/AC/PQ")
    ap.add_argument("--classic", action="store_true", help="also run hellaswag / arc_easy / arc_challenge / piqa (near chance here)")
    ap.add_argument("--arithmetic", action="store_true", help="greedy-decoding arithmetic test (exact match)")
    ap.add_argument("--max-tokens", type=int, default=None, help="cap on evaluated tokens per validation set (quick look)")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="bf16 = the precision of the handout's reference numbers")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (same numbers, same ~4 minutes)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device, dtype = pick_device(a.cpu), {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    all_rows = []
    for m in a.models:
        t0 = time.time()
        rows = evaluate_dir(m, a.vals_dir, a.seq_len, a.ks, a.lmeval, device=device, dtype=dtype, max_tokens=a.max_tokens,
                            arithmetic=a.arithmetic, classic=a.classic)
        for r in rows:
            r["seconds"], r["dtype"], r["device"] = round(time.time() - t0, 1), a.dtype, device
        all_rows += rows
        if a.out:  # save rows as soon as they are ready, so a crash in a later model keeps earlier results
            with open(a.out + "l", "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    print(f"dtype={a.dtype} device={device}")
    names = list(all_rows[0]["vals"].keys())
    tasks = LMEVAL_TASKS if a.classic else BLIMP
    head = f"{'model':36s} {'k':>2s} " + " ".join(f"{n:>8s}" for n in names) + ("  " + " ".join(f"{t[:6]:>7s}" for t in tasks) if a.lmeval else "") + ("  arith" if a.arithmetic else "")
    print(head)
    for r in all_rows:
        line = f"{r['model'][-36:]:36s} {r['k']:2d} " + " ".join(f"{v['bpc']:8.4f}" for v in r["vals"].values())
        if "lmeval" in r:
            line += "  " + " ".join(f"{r['lmeval'][t]:7.2f}" for t in tasks)
        if "arithmetic" in r:
            line += f"  {r['arithmetic']['mean']:5.1f}"
        print(line)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(all_rows, f, indent=1)


if __name__ == "__main__":
    main()
