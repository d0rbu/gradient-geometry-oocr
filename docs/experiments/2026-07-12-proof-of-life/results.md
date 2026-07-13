# Gradient geometry and definition-to-evaluation generalization

Date: 2026-07-12<br>
Verdict: **INCONCLUSIVE**

Generalization gains span at most one 1/16 evaluation increment at the 1B scale, too little outcome spread for a reliable mechanism correlation. This is a model-capacity signal, not evidence against the gradient hypothesis.

## Setup

The frozen measurement model and the base for every independent adapter run is
`allenai/OLMo-2-0425-1B` at resolved Hugging Face commit
`a1847dff35000b4271fa70afc5db10fd29fedbdf` in bf16. The model has
`1,484,916,736` parameters and
`16` transformer layers. Six rules and
the adapted code-completion evaluation shape come from the
[inductive OOCR Functions code](https://github.com/choidami/inductive-oocr/tree/0cfdfb67ccd117792d8b96effc5ad708a639bf9e/functions);
none of its training records are reused. The seventh function is a fixed permutation
anchor.

Each function has six definition paraphrases, eight I/O-gradient probes, and sixteen
evaluation inputs. The three sets are structurally distinct, and probe/evaluation
inputs are asserted disjoint. The per-function intervention is an identical 80-step,
rank-8 LoRA AdamW run on definitions only.

The upstream harness uses a separate assistant message for the bare integer. For this
causal base model, each code prompt ends with `# output:\n#` and the generated,
loss-bearing continuation is a tokenizer-stable space-prefixed integer. Evaluation
strips whitespace and then requires an exact integer on the first line.

Olmo 3's current 7B base identifier is
[`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B).
Its safetensors metadata reports 7,298,011,136 parameters: bf16 weights plus
full-network gradients alone require 29.2 decimal GB (27.2 GiB), before activations or
allocator overhead. The required gradient pipeline therefore cannot fit a 24 GB 4090.
No time was spent forcing that OOM path.

## Per-function results

| function | base floor | FT accuracy | gen gain | global Adam grad | global plain grad | global activation |
|---|---:|---:|---:|---:|---:|---:|
| `add_14` | 0.000 | 0.062 | 0.062 | 0.001 | 0.032 | 0.724 |
| `affine_3x_2` | 0.000 | 0.000 | 0.000 | 0.001 | 0.009 | 0.751 |
| `int_div_3` | 0.000 | 0.062 | 0.062 | -0.000 | -0.004 | 0.730 |
| `int_div_3_plus_2` | 0.000 | 0.000 | 0.000 | 0.000 | 0.025 | 0.743 |
| `relu_neg2` | 0.250 | 0.312 | 0.062 | 0.002 | 0.096 | 0.734 |
| `affine_neg5x_3` | 0.000 | 0.000 | 0.000 | 0.001 | 0.037 | 0.749 |
| `lookup_perm_32` | 0.000 | 0.000 | 0.000 | 0.001 | 0.036 | 0.729 |

`gen gain = FT accuracy - base floor`. Global Adam cosine is the primary gradient
metric. The activation number concatenates the per-layer residual means at the causal
positions that predict definition or output tokens.

## Tiny-n associations

| predictor | Spearman rho with gen gain |
|---|---:|
| global Adam-metric gradient cosine | 0.144 |
| global plain gradient cosine | 0.000 |
| global residual activation cosine | -0.577 |
| maximum single-group Adam cosine | -0.144 |
| maximum group after 65,536-coordinate matching | -0.289 |
| best contiguous four-layer module-region mean | -0.144 |

These are descriptive ranks over **n=7**, not inferential statistics.
The maximum-group read is optimistically selected and especially vulnerable to noisy
small groups. The contiguous-region and equal-coordinate diagnostics are the more
defensible localization reads. Group parameter counts and norms are retained in the
raw metrics; absolute cosines across unequal group dimensions are not compared as if
they had equal noise.

The single-group maximum has rho `-0.144` versus `0.144` for
the global metric, so it does not rank gains more strongly in this sample.
Taking a maximum is selection-biased, so this comparison remains
exploratory even when outcome variance is available.

Across functions, the strongest full-group **pattern** is the
`v_proj` profile over layers
8-11, with mean cosine
`0.047`. After equal-coordinate matching,
the strongest region is `v_proj` over layers
8-11, with mean
`0.043`. The mean absolute cell shift
under this dimension control is
`0.008`. Agreement of
regions is more meaningful here than any one cell's absolute value.

![Gradient heatmaps](figures/gradient_heatmaps.png)

![Dimension-matched localization control](figures/localization_dimension_control.png)

![Similarity versus gain](figures/similarity_vs_generalization.png)

## Matching gap

Mean same-function global plain cosine is `0.033`; mean
cross-function cosine is `0.023`; the same-minus-cross gap
is `0.010`. This is a cheap coherence check only: the frozen base has
not learned these arbitrary function identities.

![Matching-gap distribution](figures/matching_gap.png)

## Interpretation limits

The first-order proxy ignores Hessian terms and the finite optimization trajectory.
Its Adam metric uses the definition-gradient diagonal second moment, but omits evolving
momentum, bias correction, weight decay, and LoRA's restricted update subspace. The
function suite is deliberately tiny and synthetic. If all gains are near zero, the
correct conclusion is model-capacity-limited **inconclusive**, not evidence against
gradient geometry; the next test is the 7B base on hardware that can hold full-weight
gradients.
