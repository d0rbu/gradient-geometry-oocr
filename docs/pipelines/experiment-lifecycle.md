# Experiment lifecycle

The stages are intentionally separate. Never use a later green artifact to infer that
an earlier scientific contract was satisfied.

## 1. Fix the question and design locally

Before code, record the first-order quantity, Adam preconditioning, confounds, function
suite, and capacity failure mode in an untracked local note. Do not select functions or
hyperparameters after seeing the correlation.

## 2. Validate data and references

```bash
uv run pre-commit run --all-files
uv run python scripts/run_experiment.py validate-data
```

Required evidence:

- evaluator property tests;
- disjoint definitions/probes/evaluations;
- no worked evaluation prompts in definitions;
- exact prompt/output token masks;
- hand-computed cosine cases;
- finite-difference/autograd agreement;
- complete OLMo grouping.

## 3. Measure the frozen base

```bash
uv run python scripts/run_experiment.py measure
```

This stage writes the model/config/data manifests, base completions, CPU-bf16 gradient
means and second moments, and per-layer activation means. Every function is measured
from the same unchanged base weights.

Do not start if shared GPU occupancy leaves insufficient headroom for bf16 weights,
full gradients, activations, and allocator temporaries.

## 4. Reduce similarities

```bash
uv run python scripts/run_experiment.py similarities
```

This CPU/disk stage produces:

- per-layer/module Adam and plain cosines;
- parameter counts and norms;
- dimension-matched group diagnostics;
- exact global same/cross-function cosines;
- per-layer and concatenated activation cosines.

Only one parameter group across functions is resident at a time during cross-function
reduction.

## 5. Run definition-only interventions

```bash
uv run python scripts/run_experiment.py finetune
```

Reload the exact base revision and reset the same seed before every adapter. Train only
on the six definition records. Save adapter, loss trace, exact completions, accuracy,
and gain over the already-recorded base floor.

## 6. Render and interpret

```bash
uv run python scripts/run_experiment.py report
```

The dated report must contain the per-function table, gradient/activation scatters,
tiny-n Spearman values, all function heatmaps plus their mean, dimension controls,
matching-gap distribution, localization comparison, and an alive/dead/inconclusive
verdict.

Degenerate gains at 1B imply model-capacity-limited inconclusive. Gradients must beat
the activation baseline for an alive verdict.

## 7. Completion audit

Verify the raw manifests and completions, not only the generated summary. Re-run the
local gate, ensure figures render, ensure no raw artifacts or local notes are tracked,
and check every requested deliverable against the dated report.
