# Workflows

## Change a pure numerical helper

1. Preserve the tensor shape/dtype contract.
2. Add a hand-computed example.
3. Add a property test for the invariant.
4. Run the focused test and then the full pre-commit gate.

## Change a function or split

1. Update the fixed suite in `functions.py` and the whole `DataSettings` object.
2. Prove evaluator behavior with property tests.
3. Prove definition/probe/evaluation disjointness.
4. Re-run all expensive artifacts; prior correlations are not comparable after suite
   selection changes.

Do not tune the function suite after observing correlations and report the result as if
the suite were fixed in advance.

## Change a model-facing tensor path

1. Add or update a tiny OLMo-2 integration test.
2. Verify central finite differences against autograd if the loss/gradient seam changes.
3. Assert all gradients and stored states are finite.
4. Run a single-function tiny integration before the 1B measurement.

## Run experiment stages

```bash
uv run python scripts/run_experiment.py measure
uv run python scripts/run_experiment.py similarities
uv run python scripts/run_experiment.py finetune
uv run python scripts/run_experiment.py report
```

Raw artifacts are replaceable and ignored. The dated report is durable and committed.

## Before handoff

```bash
uv run pre-commit run --all-files
git diff --check
```
