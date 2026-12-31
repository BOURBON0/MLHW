# Assignment 1 Submission

**Shuai Fan — 2026490051**

**Data Mixture Trade-offs in a 1.4M-Parameter Language Model**

The PDF report is `reports/assignment1_paper.pdf` (6 pages). This assignment directory contains the selected B3 model in Hugging Face format, its tokenizer, the experiment code, all eight runs' configurations and structured training logs, and the measured results supporting the report.

## Load the submitted model

Use the configured MLhw environment, or recreate it from `environment/environment.yml`. Exact recorded Python dependencies are in `environment/requirements.lock.txt`.

From the repository root, enter the assignment directory first:

```bash
conda activate MLhw
cd assignment_1
python scripts/load_model.py --cpu --max-new-tokens 30
```

The loader defaults to `runs/B3_long_s42/final`, relative to `assignment_1/`, and requires no model download. It also accepts `--model /absolute/path/to/checkpoint`.

## Required artifacts

| Artifact | Path relative to `assignment_1/` | Original server path |
|---|---|---|
| Final HF checkpoint and tokenizer | `runs/B3_long_s42/final/` | `/25AW25/ML/a1_pretrain/runs/B3_long_s42/final/` |
| Training configuration | `runs/B3_long_s42/config.json` | `/25AW25/ML/a1_pretrain/runs/B3_long_s42/config.json` |
| Training log | `runs/B3_long_s42/train_log.jsonl` | `/25AW25/ML/a1_pretrain/runs/B3_long_s42/train_log.jsonl` |

`ARTIFACT_PATHS.json` records these mappings in machine-readable form. Repository paths in that file are relative to the top-level repository root. The commands and other paths in this document are relative to `assignment_1/` after the directory change above. Original absolute paths in historical configurations and metrics describe the completed experiment and have not been rewritten.

## Contents

- `code/`, `configs/`, `scripts/run_full_training.py`: the preparation, cleaning, mixture packing, training, selection, evaluation, and plotting implementation, with its direct dependencies and preparation tests.
- `runs/`: configurations, hardware metadata, and structured logs for six short runs and two long runs. Only the selected B3 final model is packaged.
- `results/final_eval/`, `results/selection/`, `results/generations/`: measured metrics, selection records, and complete generated continuations.
- `results/preparation/`, `processed/manifests/`, `processed/packed/*.json`: compact data-audit, split, cleaning, packing, and frozen-provenance records.
- `reports/`: PDF, editable LaTeX/BibTeX, the five vector figures referenced by LaTeX, and supporting CSV tables and sample annotations. The PDF uses the ICML 2025 template. To rebuild it, extract the [official style files](https://media.icml.cc/Conferences/ICML2025/Styles/icml2025.zip) into a separate directory and add that directory to both TEXINPUTS and BSTINPUTS. From `reports/`, run `latexmk -pdf assignment1_paper.tex` with a full TeX Live installation. Appendix A describes the training workspace. In this repository, use `assignment_1/` as the root for the listed paths. Only the B3 checkpoint is included.
- `MANIFEST.json`: file sizes and SHA-256 checksums for all other files delivered in `assignment_1/`, with paths relative to that directory.

The B1 baseline checkpoint remains at `/25AW25/ML/a1_pretrain/runs/B1_long_s42/final/`. Its measured results, configuration, and training log are included; its weights are not duplicated in this minimal submission.

## Data and retraining

Training corpora, held-out text, packed token arrays, temporary scans, optimizer states, intermediate checkpoints, dependency caches, and the supplied M1 reference weights are not included. The original course data and M1 are available at `/workspace/shared/datasets/advml-2026f/a1_pretrain/`; the completed local experiment is at `/25AW25/ML/a1_pretrain/`. `data/manifest.json` identifies the provided corpora.

Complete retraining requires those external inputs, a C++ compiler for `code/ngram_scan.cpp`, and the recorded environment. Preparation scripts expect course corpora under `data/` and the course M1 under `checkpoints/M1/`. Recreate processed inputs and preparation checks in a fresh working directory; the frozen `results/preparation/provenance.json` is historical evidence, not a ready flag for a new run. The original snapshot also hashes unused course utilities that are omitted here. Do not rerun the experiment entry point over existing completed run directories.

Compile the scanner before running the four preparation tests:

```bash
mkdir -p results/preparation
g++ -O3 -std=c++17 code/ngram_scan.cpp -o results/preparation/ngram_scan
python -m pytest -q code/tests/test_preparation.py
```

## Sources and attribution

The training/evaluation/model implementation derives from the supplied Advanced Machine Learning Assignment 1 reference code, with modifications for data splitting, checkpoint restoration, and experiment execution. The reference recipe is SupraLabs' Supra-Mini-v6-1M (Apache-2.0). Its model card and the architecture, optimizer, and evaluation references are cited in the report. The course code's original attribution is retained in source headers; this repository does not assign a new license to third-party material.

The course-provided datasets are FineWeb-Edu sample-10BT (ODC-By 1.0), Cosmopedia-v2 (CDLA-Sharing-1.0; scripts Apache-2.0), FineMath-3+ (ODC-By 1.0), stack-edu (CC BY-SA family; see the data card), FineWiki (CC BY-SA 4.0), and TinyStories (CDLA-Sharing-1.0). This submission does not redistribute the corpora. AI assistance is disclosed in the report.
