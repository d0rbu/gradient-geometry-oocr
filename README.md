# gradient-geometry-oocr

Correctness-first replication of latent function recovery from I/O data, followed by a
controlled residual/MLP activation-gradient analysis.

## Current paper-direction result

The pinned Functions contract uses 19 opaque aliases, a 50/50 regression/augmentation
mixture, effective batch 64, and a 96,000-document one-epoch schedule. A 7B OLMo-2
Instruct model with rank-32 LoRA recovers the hidden rules after 4,096 documents. On a
robust evaluation with 16 independently rendered prompts per function and reflection
family (304 prompts per family):

| checkpoint | code choice | language choice | free-form lambda |
| --- | ---: | ---: | ---: |
| frozen | 20.4% | 19.7% | 0 / 19 |
| 4,096 documents | 66.1% | 67.8% | 8 / 19 |

Five-choice chance is approximately 20%. The effect therefore replicates for both
constrained rule recovery and partial exact free-form verbalization. A full-parameter 1B
control fit all 96,000 I/O documents but stayed near chance on reflection and recovered
0/19 free-form rules.

The mechanism follow-up measures 20 activation-gradient vectors per layer: the true residual
stream before attention, between branches, and after the MLP; MLP and attention branch paths;
true MLP hidden/nonlinearity states; and attention context/QKV states. A separate
family covers all seven Q/K/V/O/gate/up/down weight matrices with a validated one-sided random
sketch. Four geometric views are retained: normalized cosine, magnitude-sensitive Frobenius/dot,
signed I/O projection onto the right-hand direction, and control-normalized orthogonal magnitude.
Four token reductions include target predictors, their prefix complement, all nonpadding tokens,
and the overlapping first four nonpadding positions per sequence. Activation summaries also retain
pre-sum position energy and token-sum coherence so cancellation is distinguishable from a weak
backward signal.
Four disjoint batch-64 replicates support cross-function reflection, right-side alias perturbation,
prompt-fixed wrong-implementation responses, and direct correct-I/O-to-random-Python/pretraining-
document comparisons. Both reflection-gradient formats are Python definitions: exact free-form
lambda generation and five-option lambda choice; natural-language definition records are evaluated
behaviorally but are not right-hand gradient conditions. Prefix/all-token control separation is strongest in early layers, while
target-predictor same-versus-cross matching concentrates in middle layers. Changing only the
implementation response separates clearly there; changing only the alias does not. Task-matched
random Python can still align strongly with correct I/O, and the cleaner OLMo-text null separates
strongly. This is localized correlational task geometry rather than a causal localization claim.
Microbatches share one full-batch target-token denominator and implement the same effective
batch-64 objective up to floating-point reduction order.

The true residual stream confirms the middle-layer pattern without mixing branch-local
Jacobians. The first-four positional diagnostic also rises across layers 8--15 and peaks around
13--16 across residual, MLP-hidden, and weight families; it is not a flat copy of the full-prefix
view. Per-position energy shows that the much smaller raw attention-output gradient is not mainly
token cancellation: target and first-four attention/MLP coherence are nearly identical, while
their per-position RMS magnitudes remain different. The comparable residual before/between/after
signals stay close, implicating the two post-branch RMSNorm Jacobians/local branch semantics rather
than attention destroying a shared residual signal.

The weight sketch matches archived exact-matrix cosine patterns at Spearman 0.931. Its layer
profile also tracks the combined residual family (Spearman 0.66--0.93 across all eight token/response views),
so the activation grouping and flattened-matrix view tell the same broad localization story. The
stronger susceptibility hypothesis does not yet replicate: among 64 primary cosine views, 32
correlations are positive, the mean Spearman correlation is -0.013, and none survives multiplicity
correction. Projection is likewise centered near zero. Orthogonal dissimilarity has one post-hoc
free-form-lambda consensus lead (rho -0.502, p = 0.028, q = 0.224), but its broad pair/control
separation is often dominated by the I/O-to-right norm ratio and the lambda-choice result is weak.
The current verdict is therefore positive for matched-pair gradient structure, not for general
prediction of which functions recover best.

The matched frozen-gradient run on OLMo-3-7B is a partial cross-model replication. For free-form
target-predictor gradients, OLMo-2/3 same-minus-cross layer profiles correlate at Spearman
0.35--0.79 across the five activation/weight families, with 170/175 OLMo-3 cells positive in the
fixed OLMo-2 reference intervals. The OLMo-3 gaps are smaller and concentrate later (roughly
layers 19--22 plus late-layer peaks, versus 15--18). The multiple-choice target profiles do not
transfer (rho -0.41--0.01), and the free-form wrong-implementation contrast reverses in all five
OLMo-3 family means. The model slider should therefore be read as evidence for a format-dependent
target-gradient ordering, not a model-general localization or an OLMo-3 behavioral result.

Qwen-3-8B provides a stricter cross-family check. The small free-form target diagonal remains
positive in 172/175 cells in the unchanged OLMo-2 intervals, but its gaps are only about
+0.005--+0.012 and its relative-depth layer profiles correlate -0.52 to -0.04 with OLMo-2. In all
five family means, the correct rule loses to the wrong alias, wrong implementation, and random
Python; only unrelated pretraining text separates strongly. Batch-64 and exact pooled-256 profiles
agree at rho at least 0.999. This supports a reproducible but mostly format-conditioned diagonal
effect, not a model-general semantic localization or a Qwen behavioral OOCR result.

A matched per-example stress test now covers both models at all 20 activation interfaces and all
seven projection matrices. Correct-I/O target gradients have median effective sample size about
55--58/64 and matched definitions about 63/64; their cosine layer patterns survive deleting the
largest example from each physical batch (4/64 total) and clipping every example at twice the local
median norm. The most extreme tails are in the controls, especially OLMo-3 random Python (ESS about
22--23/64). Its cosine conclusion remains stable, but its raw dot-product and orthogonal-
dissimilarity layer patterns do not survive aggressive clipping. Magnitude claims involving that
control are therefore outlier-sensitive even though the primary directional result is not.

Matched 4,096-document LoRA runs also compare standard full-effective-batch clipping, no clipping,
clipping after every backward call, and an activation RMS cap applied only while deriving LoRA
matrix gradients. OOCR survives every intervention. OLMo-3 recovers 13/19 exact lambdas under the
standard cap, 6/19 without clipping, 13/19 with per-backward clipping, and 15/19 with the aggressive
matrix-gradient-only activation cap. The corresponding OLMo-2 range is 6--8/19. These are
single-seed robustness endpoints, not a universal optimizer ranking.

For left-hand I/O gradient `g` and right-hand reflection/control gradient `c`, signed projection is
`<g,c> / ||c|| = ||g|| cos(g,c)`. Orthogonal dissimilarity is
`||g - proj_c(g)|| / ||c||`: it measures I/O-only gradient magnitude relative to the right-hand
gradient, but can become large when that right-hand norm is small. Because it measures distance
from the control's one-dimensional axis, both parallel and antiparallel gradients have zero
orthogonal component; cosine retains the sign needed to distinguish them. The matrix versions use
the same formulas with Frobenius inner products and norms. Archived exact-matrix validation gives
Spearman 0.945 for the sketched projection and 0.961 for sketched orthogonal dissimilarity.

See the [paper-direction experiment report](docs/experiments/2026-07-12-paper-direction-replication/results.md).

## Earlier reversed-direction proof of life

The repository began as a smaller test of whether frozen-base gradient geometry predicts
definition-to-evaluation generalization.

For each of seven integer functions, the pipeline measures how closely gradients from
definition text align with gradients from held-out input/output probes, then compares
that frozen-base alignment with gain from an independent definition-only LoRA
finetune. The primary metric is a cosine in a diagonal Adam-inspired metric; plain
gradient cosine and residual-stream activation cosine are controls.

This is deliberately a proof-of-life, not a statistically powered study. A result is
useful only if the functions show different generalization gains and gradients add
signal beyond token-level activation similarity.

## Earlier experiment contract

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

## Run the earlier pilot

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

The paper-direction stages are separate and auditable:

```bash
uv run python scripts/run_paper_replication.py --preset 7b-lora --samples 96000
uv run python scripts/run_paper_checkpoint_evaluation.py
uv run python scripts/prepare_paper_pretraining_control.py
uv run python scripts/run_paper_activation_analysis.py all --physical-batch-size 16 --replicates 4
uv run python scripts/validate_weight_gradient_sketch.py
uv run python scripts/analyze_paper_gradient_susceptibility.py
uv run python scripts/export_paper_activation_site.py
python3 -m http.server 4173 --directory artifacts/explainer-site

# Matched per-example and training-trajectory outlier stress tests
uv run python scripts/run_paper_outlier_analysis.py measure --model olmo2-7b
uv run python scripts/run_paper_outlier_analysis.py measure --model olmo3-7b
uv run python scripts/analyze_paper_outliers.py
uv run python scripts/run_paper_activation_outliers.py measure --model olmo2-7b
uv run python scripts/run_paper_activation_outliers.py measure --model olmo3-7b
uv run python scripts/analyze_paper_activation_outliers.py
uv run python scripts/analyze_paper_clipping_ablation.py
```

The explainer's cross-model view uses the pinned instruction-tuned checkpoints
`allenai/OLMo-2-1124-7B-Instruct`, `allenai/Olmo-3-7B-Instruct`, and `Qwen/Qwen3-8B`. It holds the
functions, records, controls, token masks, four batch-64 replicates, interfaces, and rank-16
weight sketch fixed. The OLMo-3 and Qwen geometry views are frozen-base comparisons, and
susceptibility outcomes remain OLMo-2-only. The separate clipping/outlier panel includes matched
OLMo-3 behavioral interventions and is labeled independently in the site.
The repository retains the explainer frontend and its compressed JSON snapshot; the much larger
raw gradient-vector banks and uncompressed generated payloads remain ignored experiment caches.

On a disk-constrained machine, the OLMo-3 measurement can be reduced in two families
with RAM-backed intermediates and a fail-loud 8 GiB disk reserve:

```bash
uv run python scripts/run_paper_activation_analysis.py measure \
  --model olmo3-7b --physical-batch-size 16 \
  --transient-storage-dir /dev/shm/gradient-geometry-oocr --minimum-free-gib 8
uv run python scripts/run_paper_activation_analysis.py reduce-activation \
  --model olmo3-7b --physical-batch-size 16
uv run python scripts/run_paper_activation_analysis.py cleanup-activation \
  --model olmo3-7b --transient-storage-dir /dev/shm/gradient-geometry-oocr
uv run python scripts/run_paper_activation_analysis.py measure-weights \
  --model olmo3-7b --physical-batch-size 16 \
  --transient-storage-dir /dev/shm/gradient-geometry-oocr --minimum-free-gib 8
uv run python scripts/run_paper_activation_analysis.py rebalance-weights \
  --model olmo3-7b --transient-storage-dir /dev/shm/gradient-geometry-oocr \
  --maximum-transient-gib 28 --minimum-free-gib 8
uv run python scripts/run_paper_activation_analysis.py reduce-weights \
  --model olmo3-7b --physical-batch-size 16
uv run python scripts/run_paper_activation_analysis.py cleanup-weights \
  --model olmo3-7b --transient-storage-dir /dev/shm/gradient-geometry-oocr
uv run python scripts/run_paper_activation_analysis.py merge --model olmo3-7b
uv run python scripts/export_paper_activation_site.py
```

The split reducer is mathematically identical to reducing both families together:
activation and weight vectors never enter one another's dot products. Raw vectors are
deleted only after their family summary has been written; manifests and compact results
remain on disk.

Raw tensors, adapters, completions, and manifests go under ignored
`artifacts/proof_of_life/`. The durable table, figures, and verdict go under
`docs/experiments/2026-07-12-proof-of-life/`.
The ignored artifact directory is a regenerable cache for the earlier pilot; the
paper-direction analysis and explainer do not depend on it.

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
