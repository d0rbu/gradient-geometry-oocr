# File reference

## Top level

| Path | Purpose |
|---|---|
| `README.md` | Hypothesis, experiment contract, setup, and run commands. |
| `AGENTS.md` | Repository invariants for coding agents. |
| `CLAUDE.md` | Pointer to the shared agent contract. |
| `THIRD_PARTY_NOTICES.md` | OOCR Functions provenance and license notice. |
| `pyproject.toml` | Package, tool, test, and coverage configuration. |
| `uv.lock` | Exact dependency resolution. |
| `.pre-commit-config.yaml` | Local lock/lint/type/test gate. |
| `.gitignore` | Generated environments and raw experiment artifacts. |

## Package

| Path | Purpose |
|---|---|
| `gradient_geometry_oocr/contracts.py` | Phantom types and parsers. |
| `gradient_geometry_oocr/config.py` | Complete immutable experiment settings. |
| `gradient_geometry_oocr/functions.py` | Function suite, records, prompts, and split checks. |
| `gradient_geometry_oocr/data.py` | Token labels/masks and batch collation. |
| `gradient_geometry_oocr/modeling.py` | Model boundary, loss, activations, and evaluation. |
| `gradient_geometry_oocr/grouping.py` | Parameter grouping and running statistics. |
| `gradient_geometry_oocr/measurement.py` | Frozen-base measurement stage. |
| `gradient_geometry_oocr/similarity.py` | Pure metric and rank helpers. |
| `gradient_geometry_oocr/metrics.py` | Group/global/matching/activation reduction. |
| `gradient_geometry_oocr/finetune.py` | Definition-only LoRA stage. |
| `gradient_geometry_oocr/analysis.py` | Figures, correlations, and report. |
| `gradient_geometry_oocr/artifacts.py` | Strict JSON/safetensor I/O. |
| `gradient_geometry_oocr/pipeline.py` | Stage router. |

## Entry point

| Path | Purpose |
|---|---|
| `scripts/run_experiment.py` | Runs one stage or the full pipeline. |

## Tests

| Path | Purpose |
|---|---|
| `tests/test_contracts_and_config.py` | Phantom/config boundaries. |
| `tests/test_functions.py` | Evaluator properties and split isolation. |
| `tests/test_data_and_modeling.py` | Token masks, collation, parsing, residual positions. |
| `tests/test_similarity.py` | Hand metrics and numerical properties. |
| `tests/test_grouping_and_gradient_reference.py` | Real tiny OLMo grouping and finite differences. |
| `tests/test_modeling_boundaries.py` | Model loading, generation, and failure contracts. |
| `tests/test_artifacts.py` | JSON/safetensor round trips and failures. |
| `tests/test_pipeline_integration.py` | Tiny measurement/LoRA and synthetic report integration. |

## Documentation and artifacts

| Path | Purpose |
|---|---|
| `docs/method.md` | Durable scientific method. |
| `docs/pipelines/experiment-lifecycle.md` | Required experiment sequence/evidence. |
| `docs/development/` | Correctness and testing contracts. |
| `docs/onboarding/` | Setup, workflows, and glossary. |
| `docs/reference/` | Architecture, configuration, and file map. |
| `docs/experiments/2026-07-12-proof-of-life/` | Final table, figures, and verdict after the run. |
| `artifacts/proof_of_life/` | Ignored raw tensors, adapters, completions, and manifests. |

There is intentionally no `.github/workflows/` directory.
