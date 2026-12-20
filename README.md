# Weave · 织

**Can different computational structures learn similar abilities from shared experience?**

Weave Cortex v3.3 is a recurrent language architecture from PulseWeave Lab. Its first tick updates a fixed-size matrix memory for each token. Later ticks query the same memory with changing local states. Sparse groups of cortical units supply vocabulary scores. The model can vary both the readout time and the number of active regions.

[Paper (PDF)](paper/paper.pdf) · [Full text](paper/paper.md) · [中文论文](paper/paper_zh.pdf) · [Architecture](paper/figures/cortex.svg) · [Experiment guide](EXPERIMENTS.md)

![One token in Cortex v3.3](paper/figures/cortex.svg)

## Run a pretrained model

[Download the 83M and 351M weights and tokenizer](https://huggingface.co/alexever/Weave-Cortex-v3.3) and follow the [inference guide](INFERENCE.md).

## What you can reproduce

The source includes the model, kernels, training components, selected evaluation probes and synthetic experiments. You can generate the synthetic tasks without a pretrained model, a tokenizer download or a private dataset. See [the guide](EXPERIMENTS.md) for a small first run.

| Start here | What it contains |
|---|---|
| [Cortex](weave/cortex.py) and [kernels](weave/kernels/) | Recurrent updates, memory, routing and local readout |
| [Recipe](weave/recipe.py) and [training](experiments/train_weave_ddp.py) | Scale settings, curriculum and distributed training |
| [R197](experiments/r197/) | 18 symbolic tasks, eight visual variants and paired evaluation |
| [R185](experiments/agi_relation_scaling/r185.py) | Relation tracing with Cortex, ModernGPT and stacked DeltaProduct |
| [Scaling observations](results/c33_scaling/summary.json) | Measured language scores under `observed`. Extrapolations are separate |
| [Per-seed results](results/R197/scores.csv) | Separate training runs for each task, modality and initialization |

## Reading the results

Across the 39M, 83M and 351M language runs, the six-task normalized average rose from 40.29% to 43.83% to 46.43%. Training tokens also increased. At about 39M parameters and 400M tokens the validation cross-entropy was 3.4198 for Cortex, 3.1867 for stacked DeltaProduct and 3.1416 for ModernGPT. The synthetic results describe individually trained models. They do not measure simultaneous mastery.

## Scope

This is a research source release. Full language pretraining requires separate, appropriately sourced data, stage-zero sensory inputs and a compatible tokenizer. Weights are hosted separately on Hugging Face. There is no hosted inference endpoint. Some optional diagnostics refer to infrastructure outside this snapshot. No distribution license has been selected.

Contact: **PulseWeave Lab** · ac@fabtek.cn
