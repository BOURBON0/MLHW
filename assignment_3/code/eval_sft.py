"""Evaluate instruction following: generate for every test prompt and check the constraints (kit/tasks.py).

    python eval_sft.py --model runs/my_sft/final --test data/sft_test.jsonl.xz --out runs/my_sft_eval.jsonl

Greedy decoding by default; --temperature / --top-p sample instead and --n draws several samples per prompt
(pass@1 is averaged over samples). Per task it reports the pass rate (every constraint satisfied and well-formed),
the per-constraint satisfaction, the well-formed rate, the stop rate (generation ended with </s> within
--max-new-tokens) and the mean length. Every generation is written to --out, the summary to --summary (JSON).
--cpu: same bf16 model on the CPU, about 2100 prompts in 1–2 minutes (16 threads, 1.4M model).
"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import decode_new, prompt_ids, read_jsonl  # noqa: E402
from model import load_any, pick_device  # noqa: E402
from tasks import TASKS, check, format_flags, has_word, passed, sentences, words  # noqa: E402
from experiment_utils import code_records, dump, environment, file_record, model_records, seed_everything
from rewards import REWARDS
from gpu_guard import wait_for_memory


@torch.no_grad()
def generate(model, tok, prompts, args):
    dev = next(model.parameters()).device
    wait_for_memory(dev.type, extra_gib=4.0)
    ids = [prompt_ids(tok, p, args.template) for p in prompts]
    n = max(len(x) for x in ids)
    if n + args.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt + generation exceeds model context")
    inp = torch.full((len(ids), n), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(ids), n), dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, n - len(x):], att[i, n - len(x):] = torch.tensor(x), 1          # left padding
    tok.padding_side = "left"
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
        out = model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev), max_new_tokens=args.max_new_tokens,
                             do_sample=args.temperature > 0, temperature=args.temperature if args.temperature > 0 else None,
                             top_p=args.top_p if args.temperature > 0 else None, num_return_sequences=args.n,
                             top_k=getattr(args, 'top_k', 50) if args.temperature > 0 else None,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True)
    return out.view(len(ids), args.n, -1).cpu(), [n] * len(ids)


def details(ex, response):
    """Role-specific diagnostics; the course check/pass definition stays unchanged."""
    c = ex["constraints"]
    result = dict(format_flags=format_flags(response), checker_words=len(words(response)),
                  sentences=len(sentences(response)))
    if "keywords" in c:
        flags = {w: has_word(response, w) for w in c["keywords"]}
        result.update(keyword_flags=flags, all_keywords=all(flags.values()))
    if "character" in c:
        result["character_ok"] = has_word(response, c["character"])
    return result


def summarise(rows):
    s = dict(n=len(rows), pass_rate=sum(r["passed"] for r in rows) / max(1, len(rows)),
             format_ok=sum(r["checks"]["format_ok"] for r in rows) / max(1, len(rows)),
             stopped=sum(r["stopped"] for r in rows) / max(1, len(rows)),
             words=sum(r["words"] for r in rows) / max(1, len(rows)))
    cons = collections.defaultdict(list)
    diagnostics = collections.defaultdict(list)
    for r in rows:
        for k, v in r["checks"].items():
            if k != "format_ok":
                cons[k.split(":")[0]].append(v)
        for k in ("character_ok", "all_keywords", "checker_words", "sentences"):
            if k in r.get("diagnostics", {}):
                diagnostics[k].append(r["diagnostics"][k])
        for k in ("generated_tokens", "clipped"):
            if k in r:
                diagnostics[k].append(r[k])
    s["constraints"] = {k: sum(v) / len(v) for k, v in cons.items()}
    s["diagnostics"] = {k: sum(v) / len(v) for k, v in diagnostics.items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, help="jsonl with every generation")
    ap.add_argument("--summary", default=None, help="JSON summary (default: <out>.summary.json)")
    ap.add_argument("--template", choices=["course", "chat"], default="course")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50, help="50 matches the implicit Assignment 2 sampling default")
    ap.add_argument("--n", type=int, default=1, help="samples per prompt (with --temperature)")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N prompts (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="generate on the CPU (same bf16 model, 1–2 minutes for 2100 prompts)")
    a = ap.parse_args()
    if min(a.batch_size, a.max_new_tokens, a.n) <= 0 or a.limit < 0 or a.temperature < 0 or not 0 < a.top_p <= 1:
        ap.error("Invalid decoding/batch arguments")
    if a.temperature == 0 and a.n != 1:
        ap.error("Greedy decoding requires --n 1")
    path = Path(a.summary or a.out.rsplit(".", 1)[0] + ".summary.json")
    metadata_path = Path(a.out).with_suffix(".metadata.json")
    for p in (Path(a.out), path, metadata_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite {p}")
    seed_everything(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.pad_token = tok.pad_token if tok.pad_token is not None else tok.eos_token
    dev = pick_device(a.cpu)
    wait_for_memory(dev, extra_gib=4.0)
    model = load_any(a.model, dtype=torch.bfloat16, device=dev); model.eval()
    metadata = dict(config=vars(a), environment=environment(dev), precision="bf16_weights_and_autocast",
                    model=model_records(a.model), data=file_record(a.test), code=code_records())
    dump(metadata_path, metadata)
    print(f"model {a.model}: device={dev}", flush=True)
    examples = list(read_jsonl(a.test))
    if a.limit:
        examples = examples[:a.limit]
    if not examples:
        raise ValueError("Empty evaluation input")
    t0 = time.time()
    results = []
    for i in range(0, len(examples), a.batch_size):
        batch = examples[i:i + a.batch_size]
        seqs, plens = generate(model, tok, [e["prompt"] for e in batch], a)
        texts = decode_new(tok, seqs.reshape(-1, seqs.shape[-1]), [p for p in plens for _ in range(a.n)])
        for j, ex in enumerate(batch):
            for k, text in enumerate(texts[j * a.n:(j + 1) * a.n]):
                finished = seqs[j, k, plens[j]:].tolist()
                eos_position = finished.index(tok.eos_token_id) if tok.eos_token_id in finished else None
                tokens = finished if eos_position is None else finished[:eos_position + 1]
                raw = tok.decode(tokens, skip_special_tokens=True).strip()
                results.append(dict(id=ex["id"], task=ex["task"], sample=k, prompt=ex["prompt"], response=text,
                                    constraints=ex["constraints"], checks=check(ex, text), passed=passed(ex, text),
                                    stopped=eos_position is not None, words=len(text.split()),
                                    raw_response=raw, raw_with_special_tokens=tok.decode(tokens, skip_special_tokens=False),
                                    generated_token_ids=tokens, generated_tokens=len(tokens),
                                    eos_position=eos_position, clipped=raw != text,
                                    raw_checks=check(ex, raw), raw_passed=passed(ex, raw),
                                    reward_scores={name: fn(ex, raw, stopped=eos_position is not None)
                                                   for name, fn in REWARDS.items()},
                                    diagnostics=details(ex, text)))
        print(f"  {min(i + a.batch_size, len(examples))}/{len(examples)} prompts  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = dict(model=a.model, test=a.test, temperature=a.temperature, top_p=a.top_p, n=a.n, overall=summarise(results),
                   per_task={t: summarise([r for r in results if r["task"] == t]) for t in TASKS if any(r["task"] == t for r in results)},
                   minutes=round((time.time() - t0) / 60, 1))
    summary.update(template=a.template, seed=a.seed, max_new_tokens=a.max_new_tokens,
                   top_k=a.top_k,
                   batch_size=a.batch_size, device=dev, metadata=str(metadata_path), limit=a.limit,
                   interpretation="mean sample pass@1; not pass@n")
    raw_rows = [dict(r, response=r['raw_response'], checks=r['raw_checks'], passed=r['raw_passed'],
                     words=len(r['raw_response'].split()), diagnostics=details(r, r['raw_response'])) for r in results]
    def reward_means(rows):
        return {name: sum(r['reward_scores'][name] for r in rows)/len(rows) for name in REWARDS}
    summary.update(raw_overall=summarise(raw_rows),
                   raw_per_task={t:summarise([r for r in raw_rows if r['task']==t]) for t in TASKS if any(r['task']==t for r in raw_rows)},
                   fixed_rewards=reward_means(results),
                   per_task_fixed_rewards={t:reward_means([r for r in results if r['task']==t]) for t in TASKS if any(r['task']==t for r in results)})
    dump(path, summary)
    print(f"\n{'task':10s} {'n':>5s} {'pass':>6s} {'format':>7s} {'stop':>6s} {'words':>6s}  constraints")
    for t, s in list(summary["per_task"].items()) + [("overall", summary["overall"])]:
        c = "  ".join(f"{k}={v:.2f}" for k, v in s["constraints"].items())
        print(f"{t:10s} {s['n']:5d} {s['pass_rate']:6.3f} {s['format_ok']:7.3f} {s['stopped']:6.3f} {s['words']:6.1f}  {c}")
    print("wrote", a.out, "and", path, f"({summary['minutes']} min)")


if __name__ == "__main__":
    main()
