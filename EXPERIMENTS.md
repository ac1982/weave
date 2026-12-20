# Experiment guide

Work from the repository root in a clean Python 3.12 environment on a Linux cloud host. Use a BF16-capable NVIDIA GPU for training. Install a PyTorch and Triton pair compatible with the host CUDA stack before installing the remaining requirements. These dependency names are unpinned. The optional language harness also requires lm-eval and access to the chosen benchmarks.

## Generate paired questions

The following gate uses NumPy to check the symbolic state-update task. It needs no checkpoint.

```sh
python -m pip install -r requirements.txt
python -m experiments.r197.gate --tasks 4
```

Each example has a counterfactual partner. Scoring requires both answers to be correct. The gate checks the generator only.

## Train one synthetic model

```sh
python -m experiments.r197.train --root runs/r197 --jobs s04 --seeds 2026 --revision public-v1
```

The job trains a fresh four-tick model on 1,152 batches of 64 questions. Read `runs/r197/s04/seed2026/result.json` and `exam.npz` for metrics and predictions. Choose a new output directory for a fresh run. Existing completed jobs are skipped.

Use `s01` through `s18` for symbolic tasks. Visual variants exist for 03, 05, 06, 09, 11, 12, 13 and 14. For example, use `v03` for visual attribute binding. The visual training path includes sensory warm-up. The published runs used seeds 2026, 2027 and 2028. See [the generator](experiments/r197/common.py) and [scores](results/R197/scores.csv).

## Inspect other experiments

```sh
python -m experiments.agi_relation_scaling.r185 --help
python -m experiments.train_weave_ddp --help
```

The relation study uses its own generator and budget. Compare arms at the same scale, seed and question count. The language trainer expects prepacked inputs in [the project schema](weave/data/schema.py), including stage-zero sensory material. No cloud storage location is configured by default. A dataset registry entry describes a pool, not a grant to redistribute its contents.

The paper reports additional historical experiments. This snapshot does not include all historical training environments, raw answers or checkpoints. The example commands have not been runtime-validated in this release.
