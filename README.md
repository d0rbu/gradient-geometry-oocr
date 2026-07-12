# gradient-geometry-oocr

Quick, correctness-first test of whether frozen-base gradient geometry predicts
definition-to-evaluation generalization.

For each of seven integer functions, the pipeline measures how closely gradients from
definition text align with gradients from held-out input/output probes, then compares
that frozen-base alignment with gain from an independent definition-only LoRA
finetune. The primary metric is a cosine in a diagonal Adam-inspired metric; plain
gradient cosine and residual-stream activation cosine are controls.

This is deliberately a proof-of-life, not a statistically powered study. A result is
useful only if the functions show different generalization gains and gradients add
signal beyond token-level activation similarity.

## Experiment contract

- Base model: [`allenai/OLMo-2-0425-1B`](https://huggingface.co/allenai/OLMo-2-0425-1B), frozen for every gradient and activation measurement.
- Function suite: six evaluator semantics adapted from the [OOCR Functions task](https://github.com/choidami/inductive-oocr/tree/0cfdfb67ccd117792d8b96effc5ad708a639bf9e/functions), plus a fixed permutation anchor.
- Data: six definitions, eight I/O probes, and sixteen evaluation inputs per function; the three roles are asserted disjoint and no upstream training record is reused.
- Gradient groups: every layer split into `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`, plus a streamed all-parameter global metric.
- Intervention: seven independent, identical 80-step rank-8 LoRA runs trained on definitions only.
- Localization: heatmaps are interpreted as coherent layer/module patterns. Group sizes, norms, and a 65,536-coordinate dimension-matched diagnostic prevent a lone small-group cosine from being treated as mechanism evidence.

## Setup and validation

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files
```

The default suite includes property tests, an actual tiny OLMo-2 grouping/forward
test, central finite-difference agreement with autograd, synthetic artifact reduction,
report rendering, and a tiny definition-only LoRA integration test.

## Run

The pipeline has explicit stages so expensive work can be audited separately:

```bash
uv run python scripts/run_experiment.py validate-data
uv run python scripts/run_experiment.py measure
uv run python scripts/run_experiment.py similarities
uv run python scripts/run_experiment.py finetune
uv run python scripts/run_experiment.py report
```

`all` runs the same stages in order:

```bash
uv run python scripts/run_experiment.py all
```

Raw tensors, adapters, completions, and manifests go under ignored
`artifacts/proof_of_life/`. The durable table, figures, and verdict go under
`docs/experiments/2026-07-12-proof-of-life/`.

## Documentation

- [Method and metric definitions](docs/method.md)
- [Experiment lifecycle](docs/pipelines/experiment-lifecycle.md)
- [Architecture](docs/reference/architecture.md)
- [Testing and validation](docs/development/testing.md)
- [File reference](docs/reference/file-reference.md)

## Scope

Checkpoint sweeps, Hessian corrections, orthogonalization interventions, cross-domain
tasks, cross-model eNTK comparisons, large suites, and inferential statistics are
follow-ups only if this first signal survives.

## License and provenance

Project code is MIT licensed. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for
the OOCR Functions provenance.
