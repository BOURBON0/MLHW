"""Replay the validation search and test the winning model in a new directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(script, **options):
    command = [sys.executable, str(ROOT / "code" / script)]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend((flag, str(value)))
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--b1", type=Path, help="Optional Assignment 1 B1 control checkpoint")
    args = parser.parse_args()
    out = args.out.resolve()
    protocol = json.loads((ROOT / "configs/protocol.json").read_text())
    base = (ROOT / protocol["bases"]["B3"]).resolve()
    common = protocol["common_training"]
    rule = protocol["selection"]
    test = "data/sft_test.jsonl.xz"
    for path in [base / "config.json", ROOT / common["train"], ROOT / common["val"], ROOT / test]:
        if not path.is_file():
            parser.error(f"Missing input {path}")
    if args.b1 and not (args.b1 / "config.json").is_file():
        parser.error("Supply a B1 Hugging Face checkpoint directory")
    out.mkdir(parents=True, exist_ok=False)

    def evaluate(name, model, validation=False, sample=False):
        folder = out / ("val" if validation else "test")
        settings = dict(protocol["evaluation"], cpu=args.cpu)
        if sample:
            settings.update(protocol["sampling"])
        run("eval_sft.py", model=model, test=rule["dataset"] if validation else test,
            out=folder / f"{name}.jsonl", **settings)
        return json.loads((folder / f"{name}.summary.json").read_text())

    candidates = []
    for index, (name, schedule) in enumerate(protocol["search"].items()):
        folder = out / name
        run("sft.py", model=base, out=folder, **common, **schedule, cpu=args.cpu)
        for ck in json.loads((folder / "metrics.json").read_text())["checkpoints"]:
            path = folder / ck["tag"]
            metrics = evaluate(name + "_" + ck["tag"], path, validation=True)
            overall = metrics["overall"]
            n = rule["expected_rows"]
            if overall["n"] != n or len(metrics["per_task"]) != 7 or any(
                v["n"] != rule["expected_per_task"] for v in metrics["per_task"].values()
            ):
                raise ValueError("Expected the full seven-task validation set")
            key = (-round(n * overall["pass_rate"]), -round(n * overall["stopped"]),
                   ck["val_loss"], ck["completed_epochs"], index)
            candidates.append((key, name, path))
    _, winner, chosen = min(candidates)
    print(f"Selected {chosen}", flush=True)
    models = {"Z_B3": base, "SFT_B3": chosen, "S0": out / "S0/final"}
    controls = [("R_B3", base, protocol["confirmation"]["repeat_seed"])]
    if args.b1:
        models["Z_B1"] = args.b1.resolve()
        controls.append(("C_B1", models["Z_B1"], common["seed"]))
    for name, model, seed in controls:
        run("sft.py", model=model, out=out / name, **dict(common, seed=seed),
            **protocol["search"][winner], cpu=args.cpu)
        models[name] = out / name / chosen.name
    for name, model in models.items():
        evaluate(name, model)
    evaluate("SFT_B3_sample", chosen, sample=True)


if __name__ == "__main__":
    main()
