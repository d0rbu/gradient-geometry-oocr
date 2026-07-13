# Getting started

## Prerequisites

- Python 3.13
- `uv`
- Linux with a CUDA-capable PyTorch installation
- one RTX 4090-class GPU with enough free memory for bf16 weights plus full gradients
- roughly 70 GB of free disk for model cache and ignored raw gradient artifacts

## Install

```bash
uv sync
uv run pre-commit install
```

## Validate before model work

```bash
uv run pre-commit run --all-files
uv run python scripts/run_experiment.py validate-data
```

The test suite uses no downloaded weights. It instantiates a tiny random OLMo-2 model
to validate architecture grouping, masked loss, finite differences, artifact reduction,
and LoRA wiring.

## Check shared hardware

```bash
nvidia-smi
```

Do not launch the full-weight measurement while unrelated jobs leave only a narrow
margin above weights plus gradients. The pipeline intentionally has separate stages so
validation and reporting work do not compete for GPU memory.

## First expensive stage

```bash
uv run python scripts/run_experiment.py measure
```

This evaluates base floors and writes per-function full-weight gradient/activation
means. Continue with the stages in the root README only after the measurement artifacts
are complete.
