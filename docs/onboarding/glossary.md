# Glossary

| Term | Meaning |
|---|---|
| `D_def(f)` | Definition-only texts for function `f`; the only finetuning data. |
| `IO_probe(f)` | Held-out function calls and outputs used only for gradient/activation direction. |
| `Eval(f)` | Inputs used only for base and post-finetune exact evaluation. |
| Base floor | Frozen-base exact evaluation accuracy for a function. |
| Generalization gain | Post-finetune accuracy minus the corresponding base floor. |
| Adam-metric cosine | Cosine under diagonal weight `1/(sqrt(v_def)+epsilon)`. |
| Matching gap | Mean same-function global gradient cosine minus cross-function cosine. |
| Analysis group | One layer and one projection module, such as layer 7 `down_proj`. |
| Dimension-matched cosine | Group cosine recomputed on the same deterministic coordinate count. |
| Phantom type | Runtime-refined primitive whose predicate rules out invalid config state. |
| Tensor contract | Shape/dtype annotation enforced through `jaxtyping` and `beartype`. |
