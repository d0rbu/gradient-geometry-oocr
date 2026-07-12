# Architecture

```text
fixed ExperimentConfig
        |
        v
function suite ----> definition / probe / eval records
        |                         |
        |                         v
        |                 frozen base evaluation
        |                         |
        v                         v
masked definitions ----> full-weight gradients <---- masked probe outputs
        |                         |
        |                         v
        |                CPU bf16 group artifacts
        |                         |
        v                         v
definition-only LoRA       similarity reduction
        |                         |
        v                         v
post-FT evaluation ----> gain + tables + figures + verdict
```

## Modules

| Module | Responsibility |
|---|---|
| `contracts.py` | Phantom primitive refinements. |
| `config.py` | Required whole-experiment dataclasses and fixed proof-of-life settings. |
| `functions.py` | Evaluators, definitions, OOCR-style prompts, and split assertions. |
| `data.py` | Tokenization, prompt/target boundaries, labels, masks, and collation. |
| `modeling.py` | Model loading, masked causal loss, residual means, generation, exact parsing. |
| `grouping.py` | OLMo parameter partition and CPU-bf16 running means/second moments. |
| `measurement.py` | Base floors and per-function frozen gradient/activation passes. |
| `similarity.py` | Pure numerical metric, rank, and contiguous-window helpers. |
| `metrics.py` | Safetensor reduction into group/global/cross/activation rows. |
| `finetune.py` | Identical definition-only LoRA interventions. |
| `analysis.py` | Descriptive correlations, heatmaps/scatters, and dated results report. |
| `pipeline.py` | Explicit stage ordering. |

## Parameter storage

The 16-layer OLMo-2 model yields 112 analysis groups and one `other` storage group. The
`other` group carries embeddings, norms, and LM head so the global metric covers every
trainable base parameter. It is not shown as a localization cell.

For one function/source pass, `.grad` tensors are folded into CPU bf16 running means.
Definition passes also fold squared fp32 gradients into bf16 second-moment means. Group
files are then written independently with parameter names as safetensor keys.

## Artifact boundary

Ignored `artifacts/proof_of_life/` owns raw data manifests, completions, gradient states,
activation states, adapters, and reduced JSON. Dated `docs/experiments/` owns the
durable human-readable evidence and selected figures.
