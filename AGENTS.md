# AGENTS.md - gradient-geometry-oocr

This repository is a correctness-first proof-of-life experiment. Preserve the
measurement contract before optimizing runtime or broadening scope.

## Read first

- [`README.md`](README.md) - hypothesis, quickstart, and fixed experiment contract
- [`docs/method.md`](docs/method.md) - exact metrics, masks, splits, and interpretation
- [`docs/pipelines/experiment-lifecycle.md`](docs/pipelines/experiment-lifecycle.md) - stage order and required evidence
- [`docs/development/correctness.md`](docs/development/correctness.md) - runtime and tensor contracts
- [`docs/development/testing.md`](docs/development/testing.md) - reference checks and gates
- [`docs/reference/architecture.md`](docs/reference/architecture.md) - package/data flow
- [`docs/reference/file-reference.md`](docs/reference/file-reference.md) - file ownership

## Non-negotiable invariants

- Import PyTorch as `torch as t`; do not import NumPy in project code or tests.
- Put `jaxtyping` plus `beartype` contracts on every tensor-handling function.
- Refine bounded primitive config values with phantom types at the boundary.
- Never train on I/O-probe or evaluation records. Definitions contain no worked
  input/output prompts.
- Keep definition, I/O-probe, and evaluation record IDs disjoint and probe/evaluation
  input values disjoint.
- Measure gradients with respect to actual frozen-base weights, never zero-initialized
  LoRA-B gradients. LoRA is only the intervention.
- Crash on NaN/Inf or shape/grouping violations. A genuine near-zero group records its
  norms and a NaN cosine.
- Accumulate per-sequence gradients into CPU bf16 running means; never retain a bank of
  per-sequence gradients.
- Interpret localization as a stable pattern across layers/modules, not an absolute
  comparison of differently sized groups.
- Do not add, modify, or rely on GitHub Actions or files under `.github/workflows/`.
- Keep local plans and design notes untracked. Commit only implementation, durable
  method docs, tests, and results.

## Required gate

```bash
uv run pre-commit run --all-files
```

Before trusting full-model numbers, the finite-difference/autograd, grouping, evaluator,
split, token-mask, and hand-computed cosine tests must pass.
