"""Local provenance helpers reused from Assignment 2 for Assignment 3."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path):
    p = Path(path).resolve()
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}


def model_records(path):
    p = Path(path)
    if not p.is_dir():
        raise ValueError(f"Expected local checkpoint directory: {p}")
    return {f.name: file_record(f) for f in sorted(p.iterdir())
            if f.is_file() and f.suffix in (".json", ".safetensors", ".bin", ".model", ".txt")}


def code_records():
    return {str(p.relative_to(ROOT)): file_record(p)
            for folder, pattern in [("code", "*.py"), ("code", "*.cpp"), ("scripts", "*.py")]
            for p in sorted((ROOT / folder).glob(pattern))}


def dump(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(p)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def environment(device):
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "matplotlib", "pytest"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(time_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                executable=sys.executable, packages=packages, platform=platform.platform(), device=device,
                device_name=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                cuda_runtime=torch.version.cuda, threads=torch.get_num_threads(),
                bf16=torch.cuda.is_bf16_supported() if device == "cuda" else "verified_by_smoke",
                deterministic=torch.are_deterministic_algorithms_enabled())


def fresh_directory(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
