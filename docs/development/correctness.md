# Correctness

## Invalid states are rejected at boundaries

Positive counts, seeds, function IDs, and learning rates are refined with phantom
types before they enter the experiment config. Related settings are required
dataclasses; there is no collection of independent optional flags that can describe a
half-configured run.

## Tensor contracts

Every tensor-handling function uses a named `jaxtyping` shape/dtype alias and runtime
`beartype` checking. Semantic checks cover finiteness, non-negative second moments,
non-empty masks, exact parameter partitions, and aligned safetensor names/shapes.

Project code imports PyTorch only as:

```python
import torch as t
```

Do not import NumPy. Plot inputs and rank statistics stay in PyTorch or ordinary Python.

## Gradient storage

Per-sequence gradients exist only in `.grad` long enough to update a CPU bf16 running
mean. Definition passes additionally update a CPU bf16 mean squared gradient. Raw
per-sequence gradients are never retained.

The global metric is reduced from exact parameter-wise dot and norm terms. Group
cosines are never averaged to impersonate a full-model cosine.

## Numerical failures

- NaN or Inf gradients, activations, losses, and artifacts crash the run.
- Negative second moments crash the run.
- Missing gradients crash the run.
- A genuine near-zero cosine denominator records both norms and returns NaN.
- Prompt/target token merging crashes data construction.

There are no broad exception handlers or silent zero fills in the scientific path.

## Data isolation

Definitions, probes, and evaluations use distinct record types/IDs. Probe and
evaluation integer inputs are disjoint. The finetune module accepts definition records
only and records that probes/evaluations were not seen during training.

## Localization

Parameter count and both gradient norms accompany every group cosine. Interpret the
heatmap as a layer/module field, supported by dimension matching and contiguous-region
summaries. Do not interpret a high small-group maximum in isolation.
