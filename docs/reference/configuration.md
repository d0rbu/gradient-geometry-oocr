# Configuration

`gradient_geometry_oocr/config.py` owns one complete `ExperimentConfig`. Settings that
must coexist are required nested dataclasses, not independent optional arguments.

## Fixed scientific settings

| Setting | Value |
|---|---|
| Model | `allenai/OLMo-2-0425-1B`, revision `main` |
| Model dtype/device | bf16 / CUDA |
| Attention implementation | SDPA |
| Functions | 7 |
| Definitions / probes / evaluations | 6 / 8 / 16 per function |
| Adam-metric epsilon | `1e-8` |
| Gradient storage | CPU bf16 running means |
| Dimension-matched count | 65,536 coordinates per group |
| LoRA rank / alpha / dropout | 8 / 16 / 0 |
| LoRA targets | all seven requested attention/MLP projections |
| Optimizer | AdamW, learning rate `2e-4`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01` |
| Batch / optimizer steps | 2 / 80 |
| Seed | `20260712` reset before every adapter |
| Evaluation | greedy, maximum 12 new tokens, strict integer-only first-line parse |

Changing one of these after inspecting outcomes creates a new experiment and requires a
new dated report.

## Tooling

`pyproject.toml` pins Python 3.13 and constrains PyTorch, Transformers, PEFT,
safetensors, matplotlib, phantom-types, beartype, and jaxtyping. `uv.lock` is the exact
environment resolution.

```bash
uv lock --check
uv run ruff check .
uv run ty check
uv run pytest
```

The pre-commit config runs these locally. There is no GitHub Actions configuration by
design.
