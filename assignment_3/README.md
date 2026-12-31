# Assignment 3 — Reinforcement Learning with Verifiable Rewards

[ICML report](reports/assignment3_paper.pdf) · [Protocol](configs/protocol.json) · [Training code](code/rl.py)

Both runs start from [SFT_B3](../assignment_2/checkpoints/SFT_B3/). The second run stopped after two consecutive validations with fewer than 50% well-formed answers.

| Seed | HF checkpoint | Training log | Greedy | Sampled pass@1 |
| --- | --- | --- | ---: | ---: |
| 42 | [Step 500](checkpoints/RL_B3_500_s42/) | [500 updates](runs/R2_500_s42/train_log.jsonl) | 76.33% | 76.17% |
| 43 | [Step 440](checkpoints/R2_budget500_s43_early_stop440/) | [440 updates](runs/R2_500_s43/train_log.jsonl) | 13.62% | 72.95% |

## Check the results

Use the [MLhw environment](../assignment_1/environment/environment.yml). Run these commands from the repository root. The first script rescores the saved answers and computes paired bootstrap intervals. The second generates 14 fresh answers on CPU.

~~~bash
cd assignment_3
python code/analyze_results.py
python code/eval_sft.py --model checkpoints/RL_B3_500_s42 --cpu --limit 14 --test results/budget500/test/RL_B3_500_s42_greedy.jsonl --out work/check.jsonl
~~~

Appendix A uses the experiment directory names `a3_rl` and `a2_sft`, which correspond to `assignment_3` and `assignment_2` here. The [RL test files](results/budget500/test/) contain one greedy answer and four sampled answers per prompt for each checkpoint. The matching SFT baseline is stored once in Assignment 2 as [greedy](../assignment_2/results/test/SFT_B3.jsonl) and [sampled](../assignment_2/results/test/SFT_B3_sample.jsonl) answers. See also the [reviewed examples](results/analysis/representative_examples.json) and [reward probe](results/preparation/reward_probe/generations.jsonl).

## Reproduce the experiment

Place the course file `rl_train.jsonl.xz` in `assignment_3/data/` and `sft_train.jsonl.xz`, `sft_val.jsonl.xz` and `sft_test.jsonl.xz` in `assignment_2/data/`. From `assignment_3/`, run the optional data audit (requires g++ with C++17) and reward probe, then train and evaluate both seeds.

~~~bash
python code/prepare_rl.py
python code/reward_probe.py
python code/run_experiment.py
~~~

New runs write to `work/`, including the full training rollouts and fresh test generations. The repository keeps the per-update metrics and validation records without the training rollouts. The training and evaluation scripts adapt the course starter code for the TinyStories tasks.
