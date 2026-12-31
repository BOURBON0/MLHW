# Machine Learning Homework

**Shuai Fan — 2026490051**

Coursework for Advanced Machine Learning. Each assignment has its own directory.

## Assignment 1 Submission

**Data Mixture Trade-offs in a 1.4M-Parameter Language Model**

- [Assignment documentation](assignment_1/README.md)
- [PDF report](assignment_1/reports/assignment1_paper.pdf)
- [Code](assignment_1/code/)
- [Final model and tokenizer](assignment_1/runs/B3_long_s42/final/)
- [Artifact paths](assignment_1/ARTIFACT_PATHS.json)

Load the submitted model from the repository root:

```bash
conda activate MLhw
python assignment_1/scripts/load_model.py --cpu --max-new-tokens 30
```

## Assignment 2 Submission

**Instruction Following and Its Limits in a 1.4M-Parameter Language Model**

- [Run instructions](assignment_2/README.md)
- [PDF report](assignment_2/reports/assignment2_paper.pdf)
- [Code](assignment_2/code/)
- [Final model and tokenizer](assignment_2/checkpoints/SFT_B3/)
- [Test generations](assignment_2/results/test/)

## Assignment 3 Submission

**Verifiable Rewards and Repetition in a 1.4M-Parameter Story Model**

- [Run instructions](assignment_3/README.md)
- [PDF report](assignment_3/reports/assignment3_paper.pdf)
- [Code](assignment_3/code/)
- [Models and tokenizers](assignment_3/checkpoints/)
- [Training logs](assignment_3/runs/)
- [Test generations](assignment_3/results/budget500/test/)
