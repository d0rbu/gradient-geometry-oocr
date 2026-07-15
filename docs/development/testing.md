# Testing

## Required gate

```bash
uv run pre-commit run --all-files
```

Local hooks run lockfile validation, Ruff, ty, and pytest. Pytest enforces 90% combined
statement/branch coverage over the project package.

## Scientific validation ladder

1. Hand-computed function outputs, plain cosines, and Adam-metric cosines.
2. Hypothesis properties for every evaluator, cosine scaling, phantom bounds, and
   deterministic dimension-matched indexing.
3. Split, record-ID, role, and prompt/target token-boundary assertions.
4. Real randomly initialized tiny `Olmo2ForCausalLM` and `Olmo3ForCausalLM` tests that
   require every layer, activation-gradient interface, and requested projection group.
5. Central finite-difference agreement with the masked-loss autograd gradient.
6. Two-sequence running gradient means and second moments checked against explicit
   autograd tensors.
7. Synthetic raw safetensors reduced through global/cross/group metrics and rendered
   into the final report/figures.
8. A tiny CPU definition-only LoRA integration test with the probe/eval isolation
   contract intact.

The 1B numbers are not trusted unless this ladder is green first.

## Focused commands

```bash
uv run pytest tests/test_similarity.py
uv run pytest tests/test_grouping_and_gradient_reference.py
uv run pytest tests/test_pipeline_integration.py
uv run pytest -m property
```

## Hardware scope

The default tests do not load downloaded weights or require a free GPU. The real model
run is an explicit pipeline stage and is validated from its artifacts afterward.
