# Assignment 2 · Supervised fine-tuning

[Report (8 pages)](reports/assignment2_paper.pdf) · [Final model and tokenizer](checkpoints/SFT_B3/) · [Test generations](results/test/)

The selected model is B3 after three epochs of SFT (S3, seed 42). On 2,100 test prompts, greedy success rose from 38 to 1,287 answers (1.81% to 61.29%). Paths in Appendix B are relative to this directory.

## Run the submitted model

Use the [Assignment 1 environment](../assignment_1/environment/environment.yml) with Python 3.11, PyTorch 2.14.0, Transformers 5.24.0 and tokenizers 0.23.3. From the repository root, run the following commands to generate answers for 14 saved prompts on CPU.

```bash
conda activate MLhw
cd assignment_2
python code/eval_sft.py --model checkpoints/SFT_B3 --test results/test/SFT_B3.jsonl --limit 14 --cpu --out work/check.jsonl
```

The evaluator uses the prompts and constraints from the input. It writes new generations and metrics to a fresh output path. Remove `--limit 14` for all 2,100 prompts and `--cpu` to use an available GPU. The report uses an H800. Decoding can differ across devices.

## Reproduce the experiment

The [protocol](configs/protocol.json) records the search, selection rule and decoding settings. The [training log](runs/S3_B3_lr5e-04_e3_s42/train_log.jsonl) covers the selected run. Place the course files `sft_train.jsonl.xz`, `sft_val.jsonl.xz` and `sft_test.jsonl.xz` in `data/`. Run from this directory with a new output directory.

```bash
python code/run_experiment.py --out work/replay
```

The script uses the [Assignment 1 B3 model](../assignment_1/runs/B3_long_s42/final/), ranks ten checkpoints on validation prompts, repeats the selected schedule with seed 43 and evaluates on the test set. Add `--b1 PATH` with a separately trained B1 checkpoint to include the control. To repeat the optional leakage audit, restore the six processed Assignment 1 training corpora under `../assignment_1/processed/train/` and run `python code/prepare_sft.py` with a C++17 compiler.

## Saved generations

| File | Decoding | Answers |
|---|---|---:|
| [Z_B3.jsonl](results/test/Z_B3.jsonl) | Base, greedy | 2,100 |
| [SFT_B3.jsonl](results/test/SFT_B3.jsonl) | Fine-tuned, greedy | 2,100 |
| [SFT_B3_sample.jsonl](results/test/SFT_B3_sample.jsonl) | Fine-tuned, four samples per prompt | 8,400 |

Match records by `id` and `sample`. Each record retains the prompt, constraints, response, checks, pass and stop flags, and word and token counts.

Training and evaluation use the course reference code with changes to loss aggregation, checkpointing and generation diagnostics. The course stories derive from TinyStories (CDLA-Sharing-1.0).
