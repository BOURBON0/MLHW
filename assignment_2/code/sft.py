"""Course SFT with token-weighted loss, auditable runs and epoch checkpoints.

Existing output directories are rejected. No resume is implemented. --max-steps
is an explicitly labelled smoke cap and preserves the full learning-rate horizon.
"""
import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from chat import build_example, read_jsonl
from experiment_utils import (code_records, dump, environment, file_record, fresh_directory,
                              model_records, seed_everything, sync)
from model import load_any, pick_device


def collate(items, pad_id):
    n = max(len(it["input_ids"]) for it in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    lab, att = torch.full_like(ids, -100), torch.zeros_like(ids)
    for i, it in enumerate(items):
        k = len(it["input_ids"])
        ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(it["input_ids"]), torch.tensor(it["labels"]), 1
    return ids, lab, att


def lr_lambda(total, warmup):
    return lambda s: ((s + 1) / warmup if s < warmup else
                     0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))


def response_tokens(item):
    return sum(x != -100 for x in item["labels"][1:])


def ce_sum(model, ids, lab, att, device):
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        out = model(input_ids=ids.to(device), attention_mask=att.to(device), use_cache=False)
    return F.cross_entropy(out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1]),
                           lab[:, 1:].to(device).reshape(-1), ignore_index=-100, reduction="sum")


@torch.no_grad()
def evaluate(model, batches, device):
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for ids, lab, att in batches:
        total += ce_sum(model, ids, lab, att, device).item()
        count += int((lab[:, 1:] != -100).sum())
    model.train(was_training)
    if count == 0:
        raise ValueError("No validation response tokens")
    return total / count


def save_checkpoint(model, tok, path):
    old_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        model.save_pretrained(path)
        tok.save_pretrained(path)
    finally:
        model.config.use_cache = old_cache


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "val", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--template", choices=["course", "chat"], default="course")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke-only cap; 0 disables")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if min(a.epochs, a.lr, a.batch_size, a.micro_bs, a.max_len, a.log_every) <= 0:
        ap.error("epochs/lr/batch sizes/max-len/log-every must be positive")
    if a.micro_bs > a.batch_size or a.batch_size % a.micro_bs:
        ap.error("batch-size must be a positive multiple of micro-bs")
    if not 0 <= a.warmup_frac <= 1 or min(a.max_steps, a.eval_every, a.weight_decay) < 0:
        ap.error("invalid warmup/cap/evaluation interval/weight decay")
    return a


def main():
    a = parse_args()
    run_start = time.perf_counter()
    out = fresh_directory(a.out)
    seed_everything(a.seed)
    dev = pick_device(a.cpu)
    dump(out / "config.json", vars(a))
    dump(out / "environment.json", environment(dev))
    dump(out / "provenance.json", dict(model=model_records(a.model), train=file_record(a.train),
                                       val=file_record(a.val), code=code_records()))
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token if tok.pad_token is not None else tok.eos_token
    if tok.eos_token_id is None or tok.pad_token_id is None:
        raise ValueError("SFT requires EOS and PAD")
    model = load_any(a.model, dtype=torch.float32, device=dev)
    model.train()
    model.config.use_cache = False
    model.generation_config.use_cache = True
    model.generation_config.bos_token_id = tok.bos_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id

    def prepare(path):
        items, ids, dropped = [], [], []
        for ex in read_jsonl(path):
            it = build_example(tok, ex, a.template, a.max_len)
            if it is None:
                dropped.append(ex["id"])
            else:
                if response_tokens(it) == 0:
                    raise ValueError(f"No response labels: {ex['id']}")
                items.append(it)
                ids.append(ex["id"])
        return items, ids, dropped

    items, train_ids, dropped = prepare(a.train)
    val_items, val_ids, val_dropped = prepare(a.val)
    if not items or not val_items:
        raise ValueError("Empty training or validation input")
    if val_dropped:
        raise ValueError("Validation filtering is forbidden; revise the documented length policy")
    dump(out / "data_manifest.json", dict(train_ids=train_ids, val_ids=val_ids,
                                         dropped_train_ids=dropped, dropped_val_ids=val_dropped,
                                         response_tokens_per_epoch=sum(map(response_tokens, items))))
    val = [collate(val_items[i:i + a.micro_bs], tok.pad_token_id)
           for i in range(0, len(val_items), a.micro_bs)]
    steps_per_epoch = math.ceil(len(items) / a.batch_size)
    scheduled_total = int(steps_per_epoch * a.epochs)
    total = min(scheduled_total, a.max_steps) if a.max_steps else scheduled_total
    if total <= 0:
        raise ValueError("Zero scheduled optimizer updates")
    warmup = max(1, int(scheduled_total * a.warmup_frac))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(scheduled_total, warmup))
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step, epoch = 0, 0
    train_seconds = val_seconds = save_seconds = 0.0
    seen_examples = seen_tokens = 0
    window_ce = window_tokens = window_seconds = 0.0
    window_grads = []

    def log(**record):
        record.update(step=step, minutes=(time.perf_counter() - run_start) / 60,
                      seen_examples=seen_examples, seen_response_tokens=seen_tokens)
        with (out / "train_log.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(record, flush=True)

    def validate():
        nonlocal val_seconds
        sync(dev)
        start = time.perf_counter()
        loss = evaluate(model, val, dev)
        sync(dev)
        seconds = time.perf_counter() - start
        val_seconds += seconds
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        log(event="validation", val_loss=loss, epoch=epoch, validation_seconds=seconds)
        return loss

    log(event="start", train_examples=len(items), val_examples=len(val_items), dropped=len(dropped),
        steps_per_epoch=steps_per_epoch, scheduled_steps=scheduled_total, executed_steps=total,
        warmup_steps=warmup, smoke=bool(a.max_steps), params=sum(p.numel() for p in model.parameters()))
    validate()
    checkpoints = []
    while step < total:
        order = list(range(len(items)))
        random.shuffle(order)
        for offset in range(0, len(order), a.batch_size):
            indices = order[offset:offset + a.batch_size]
            group = [items[i] for i in indices]
            denominator = sum(map(response_tokens, group))
            sync(dev)
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            group_ce = 0.0
            for i in range(0, len(group), a.micro_bs):
                ids, lab, att = collate(group[i:i + a.micro_bs], tok.pad_token_id)
                value = ce_sum(model, ids, lab, att, dev)
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite training loss")
                (value / denominator).backward()
                group_ce += value.detach().item()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
            used_lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            sync(dev)
            elapsed = time.perf_counter() - start
            train_seconds += elapsed
            seen_examples += len(group)
            seen_tokens += denominator
            window_ce += group_ce
            window_tokens += denominator
            window_seconds += elapsed
            window_grads.append(grad)
            step += 1
            epoch_end = offset + len(indices) == len(items)
            final = step == total
            if step % a.log_every == 0 or epoch_end or final:
                log(event="train", train_loss=window_ce / window_tokens,
                    loss_sum=window_ce, response_tokens=window_tokens,
                    lr=used_lr, next_lr=sched.get_last_lr()[0], grad_norm=grad,
                    grad_norm_mean=sum(window_grads) / len(window_grads), grad_norm_max=max(window_grads),
                    training_seconds=window_seconds, tok_per_s=window_tokens / max(window_seconds, 1e-9))
                window_ce = window_tokens = window_seconds = 0.0
                window_grads = []
            if epoch_end:
                epoch += 1
            if epoch_end or final or (a.eval_every and step % a.eval_every == 0):
                val_loss = validate()
            if epoch_end or final:
                tag = "final" if final else f"epoch{epoch}"
                start = time.perf_counter()
                save_checkpoint(model, tok, out / tag)
                seconds = time.perf_counter() - start
                save_seconds += seconds
                checkpoints.append(dict(tag=tag, step=step, completed_epochs=epoch,
                                        epoch_fraction=step / steps_per_epoch, val_loss=val_loss))
                log(event="checkpoint", tag=tag, epoch=epoch, save_seconds=seconds)
            if final:
                break
    metrics = dict(done=True, steps=step, completed_epochs=epoch, scheduled_steps=scheduled_total,
                   train_examples=len(items), val_examples=len(val_items), seen_examples=seen_examples,
                   seen_response_tokens=seen_tokens, train_seconds=train_seconds,
                   val_seconds=val_seconds, save_seconds=save_seconds,
                   total_seconds=time.perf_counter() - run_start,
                   response_tok_per_s=seen_tokens / max(train_seconds, 1e-9),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if dev == "cuda" else None,
                   checkpoints=checkpoints, smoke=bool(a.max_steps))
    dump(out / "metrics.json", metrics)
    log(event="done", **{k: v for k, v in metrics.items() if k not in ("checkpoints", "seen_examples", "seen_response_tokens")})


if __name__ == "__main__":
    main()
