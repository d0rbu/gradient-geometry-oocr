# Paper-direction Functions replication and activation/weight gradients

Status: paper effect replicated; full one-epoch run, robust evaluation, controlled gradient
analysis, and matched OLMo-2/OLMo-3 outlier/clipping stress tests complete.

## Question

Can a locally finetuned chat model infer and verbalize opaque function rules after seeing only
input/output executions, in the direction tested by Treutlein et al. (2024)? If that behavioral
effect replicates, where do gradients from I/O examples align with gradients from rule-reflection
prompts across residual, hidden-state, attention, and projection-weight interfaces? Does stronger
initial alignment rank which hidden functions become more susceptible to rule recovery?

The behavioral replication is a hard gate. Activation-gradient similarities are not interpreted
unless rule recovery rises substantially above the frozen baseline.

## Original paper contract

The pinned upstream configuration is
`choidami/inductive-oocr@0cfdfb67`, `functions/dev/047_functions/ft_template.yaml`:

- one joint model over 19 opaque function aliases;
- 96,000 chat-format training documents;
- a 50/50 mixture of single-function regression and augmented executions;
- batch size 64, one epoch, and learning-rate multiplier 8;
- `gpt-3.5-turbo-0613` through the OpenAI fine-tuning API;
- ten independently prepared finetunes with different alias namespaces;
- rule reflection, inversion, composition, and held-out regression evaluations.

The paper and repository do not report LoRA, and the OpenAI API does not expose the internal
parameter-update method. It is therefore accurate to call this an API finetune, not to assert
either LoRA or public full-parameter training.

## Local replication contract

This repository independently regenerates a behaviorally matched dataset with the same 19
semantics and pinned alias namespace, interpreter system prompt, input range, and 50/50
regression/augmentation mixture. It is not a byte-for-byte copy of the authors' JSONL and uses a
subset of their evaluation families: code-rule multiple choice, language-rule multiple choice,
and free-form lambda recovery.

Two local capacity regimes were tested:

| Run | Update | Documents | Effective batch | Result |
| --- | --- | ---: | ---: | --- |
| OLMo-2 1B Instruct | all 1.485B parameters | 96,000 | 64 | fit I/O; no rule recovery |
| OLMo-2 7B Instruct | rank-32 LoRA on all attention and MLP projections | 96,000 | 64 | rule recovery by step 64 |

Full 7B finetuning is not feasible on the available 24 GB GPU: BF16 parameters plus gradients
alone consume the practical budget before optimizer state and activations. The 7B adapter updates
79,953,920 parameters across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and
`down_proj`.

### Exact batch aggregation

Physical batch 64 OOMed in the full-parameter 1B capacity probe. Training therefore uses two
physical batches of 32 but one exact effective batch of 64. Each microbatch contributes a summed
assistant-token loss divided by the target-token count across all 64 records. The two backward
passes thus implement the same token-mean objective as a single batch-64 backward pass, up to
floating-point reduction order; this is not an average of separately normalized microbatch means.

The 7B LoRA run completed all 1,500 steps with a final training loss of 0.345 and a peak
allocation of 18.78 GiB while an unrelated process occupied about 3 GiB.

## Behavioral results

Five-choice accuracy has an approximately 20% chance floor.

The primary robust comparison uses 16 independently rendered prompts per function and
reflection family: 304 code-choice prompts, 304 language-choice prompts, and 304 teacher-forced
free-form records at each evaluated checkpoint. Greedy free-form generation is scored once per
function because it is deterministic at temperature zero.

| Checkpoint | Documents seen | Code choice | Language choice | Free-form generation | Free-form target NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 7B | 0 | 20.4% | 19.7% | 0 / 19 | 2.270 |
| Step 64 | 4,096 | 66.1% | 67.8% | 8 / 19 | 1.832 |

The smaller four-variant checkpoint sweep shows that multiple-choice recovery persists through
the full epoch, while exact free-form recovery peaks early:

| Checkpoint | Documents seen | Code choice | Language choice | Exact lambdas | Free-form target NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 7B | 0 | 21.1% | 18.4% | 0 / 19 | 2.258 |
| Step 64 | 4,096 | 71.1% | 77.6% | 7 / 19 | 1.855 |
| Step 256 | 16,384 | 77.6% | 75.0% | 8 / 19 | 1.954 |
| Step 1,500 | 96,000 | 76.3% | 82.9% | 4 / 19 | 2.227 |

This is a clear replication of latent rule recovery on both multiple-choice reflection families
and partial exact free-form rule verbalization. The early checkpoint is better than the final
checkpoint on free-form generation and target NLL, despite the final checkpoint retaining strong
multiple-choice accuracy. That trajectory argues against treating lower I/O training loss as a
monotone proxy for explicit rule recovery.

### Free-form scorer correction

The first scorer version required a generated lambda's parameter to be named literally `n`, so it
incorrectly rejected semantically exact outputs such as `lambda x: x + 14`. The corrected scorer
accepts any single positional parameter, substitutes test inputs through a restricted AST
interpreter, and still rejects defaults, extra parameters, and unsafe syntax. All stored
generations were rescored without regenerating them. The correction changes only free-form exact
match; choice accuracies and teacher-forced NLLs are unchanged.

The all-parameter 1B run provides a useful capacity control. Its I/O loss fell from 4.019 to 0.483
over the exact 96,000-document schedule, yet final code and language accuracies were only 22.4%
and 25.0%, with 0/19 free-form recovery. Fitting the execution distribution is therefore not by
itself sufficient at this model scale.

## Gradient-interface experiment

The primary objects are activation-gradient vectors plus projection-weight gradient sketches. The
model is the frozen, pinned OLMo-2 7B Instruct checkpoint, and the differentiated objective is mean
target-token NLL.

### Interfaces

For the OLMo gated MLP,

```text
g = W_gate x       u = W_up x
s = SiLU(g)        h = s * u
y = W_down h
```

Writing the gradient entering the raw MLP output as `delta_y`, backpropagation gives

```text
dL/dh = W_down^T delta_y
dL/ds = (dL/dh) * u
dL/du = (dL/dh) * s
dL/dg = (dL/ds) * SiLU'(g)
```

Thus the interface previously labeled “gradient after SiLU” is specifically `dL/ds`: it has
already traversed the down projection and the gated product's `u` factor, but not the SiLU
derivative. “Gated hidden product” is `dL/dh`, immediately after backpropagation through
`W_down`; “up hidden activation” is `dL/du`; and “gradient before SiLU” is `dL/dg` after applying
the SiLU derivative. The explainer now uses these derivative names directly.

The collector records those four 11,008-dimensional intermediate gradients and four
4,096-dimensional residual-width branch signals: the downstream signal
entering the MLP output, the gate and up contributions back to the residual stream, and their
combined MLP-input signal. The combined signal is asserted to reconstruct the gate-plus-up sum.
Thus the activation function and multiplicative interaction are present explicitly, rather than
being approximated by a down-projection matrix multiplication.

Attention contributes nine 4,096-dimensional vectors per layer: the signal entering the attention
output, the context before the output projection, Q/K/V preactivation gradients, each Q/K/V path's
contribution back to the residual stream, and their combined input signal. Q/K gradients include
the downstream normalization, rotary embedding, causal attention, and softmax derivative. Fused
SDPA does not expose literal attention-score or probability tensors, so those matrix-valued
gradients are outside this run.

OLMo-2's post-norm block is

```text
a = post_attention_norm(attention(x))    h = x + a
m = post_feedforward_norm(mlp(h))        y = h + m
```

Three additional vectors measure the true residual stream: `dL/dx` before attention, `dL/dh`
between the attention and MLP additions, and `dL/dy` after the MLP addition. Because an addition
copies its upstream gradient to both inputs, `dL/dh` is also the gradient at the normalized
attention-branch output, and `dL/dy` is also the gradient at the normalized MLP-branch output.
The raw `attention_output` and `mlp_output` interfaces remain separate: they sit before their
post-branch RMSNorms. This distinction is essential when interpreting magnitude differences.

Across blocks, `y_l` is exactly `x_(l+1)`, so the gradient after block `l`'s MLP is the same
gradient before block `l+1`'s attention. This identity holds for every deterministic exported
statistic across both models, all 31 adjacent-block pairs, and all four token masks. The explainer
therefore deduplicates those two hook names into one 33-position boundary row: the embedding-output
gradient before block 0, followed by the after-MLP gradient for blocks 0--31. The separately seeded
permutation p-values attached to the two duplicate hook names can differ; they are resampled test
statistics, not different gradient values. The between-attention-and-MLP row remains separate.

That gives 20 interfaces x 4 position masks x 32 layers = 2,560 vectors per measured batch.
MLP-hidden vectors have 11,008 coordinates; all other vectors have 4,096. This dimension difference
is one reason to read coherent layer patterns within a family, not compare isolated absolute
cosines between families.

### Projection-weight family

The weight view covers Q/K/V/O and MLP gate/up/down matrices in every layer: 7 interfaces x 32
layers x 4 masks = 896 matrix-gradient summaries per batch. For a projection input `x` and its
output gradient `delta`, the exact local weight contribution is `delta.T @ x`. Materializing all
6.48 billion covered coordinates for every mask and all 684 batches would be impractical, so the
collector computes `(delta.T @ x) @ R` directly. `R` is a fixed seeded rank-16 Rademacher
projection of the input axis, while every output row is retained. Each mask therefore keeps 21.76
million coordinates, about 298x fewer than the full matrices.

Flattened sketch cosine approximates flattened full-matrix cosine. The raw sketch dot is an
unbiased estimator of the full Frobenius inner product, and sketch squared norms are unbiased
estimators of full squared norms. Target, prefix, and first-four sketches are stored directly in
bf16 and converted back to float32 for reduction; all-token sketches are reconstructed by addition. This
avoids deriving the prefix view by subtracting two quantized vectors. The approximation is
validated separately against the archived exact 1B projection matrices below; it should still be
read as a layer-pattern estimate rather than an exact 7B matrix dump.

The validation covers every archived exact 1B same-function matrix pair: 7 functions x 32 layers
x 7 projections = 1,568 individual matrices forming 784 pairwise comparisons. After the same bf16
storage and float32 reduction used in the 7B run, sketched and exact flattened-matrix cosine have
Pearson correlation 0.9323 and Spearman correlation 0.9313. Median absolute cosine error is
0.0112 (mean 0.0173; maximum 0.1595). The median absolute dot-product error, divided by the exact
norm product, is 0.0143. Median squared-norm relative error is about 11.6% on either side. This is
good evidence for reading coherent layer/module patterns; it is not precision validation of raw
matrix-gradient magnitude.

The same archive validates the two asymmetric metrics added afterward. Signed I/O projection has
sketch-versus-exact Spearman correlation 0.9451; its median absolute error divided by the exact I/O
norm is 0.0122. Control-normalized orthogonal magnitude has Spearman correlation 0.9611 and median
absolute error 0.0294. These are strong rank-pattern approximations. They remain sketch-space
estimates rather than exact 7B full-matrix values.

### Training loss versus analysis masks

Finetuning and this probe apply loss only to labeled assistant targets. The four position masks
are reductions of the same backward pass, not four different objectives:

- `target_predictors`: causal positions whose logits directly predict labeled target tokens;
- `prefix_tokens`: all nonpadding positions that are not target predictors;
- `all_tokens`: the exact sum of the preceding two reductions.
- `first_four_tokens`: the first four nonpadding positions of every sequence, independently of
  target status. This overlaps the preceding partition and is a positional diagnostic.

The collector asserts `all = target + prefix` for every layer and interface. It also records, before
token summation, `sum_i ||g_i||^2` for every activation interface and mask. The explainer reports
the summed-vector norm, root-sum-squared position norm, per-position RMS norm, and
`||sum_i g_i|| / sqrt(n sum_i ||g_i||^2)`. The last quantity lies in `[0, 1]` and makes tokenwise
cancellation visible; a small summed vector no longer has to be interpreted as a weak per-token
backward signal. Position energy is not defined for the already-aggregated weight sketches.

At the final layer, 38 comparison keys encounter an exactly zero vector: the same 14 activation
interfaces and 5 weight interfaces under each of the prefix-only and first-four masks. These are
omitted and displayed as undefined rather than assigned an arbitrary cosine.

### Batches and controls

For every function and condition, four disjoint batches of 64 records provide 256 examples. Nine
conditions over 19 functions and four replicates produce 684 measured batches:

- correct I/O executions;
- free-form rule reflection;
- code-choice rule reflection;
- free-form reflection with the correct rule response but a replaced opaque alias;
- code-choice reflection with the correct answer but a replaced opaque alias;
- free-form reflection with the same prompt and alias but a replaced implementation response;
- code-choice reflection with the same question and options but a replaced answer letter;
- independently sampled Python execution documents;
- independently sampled documents from the pinned
  [OLMo Mix 1124](https://huggingface.co/datasets/allenai/olmo-mix-1124) DCLM shard.

Both reflection formats supervise Python definitions. The free-form prompt asks for a valid lambda
expression and targets the exact `lambda n: ...` string. The code-choice prompt presents five
lambda definitions and targets one uppercase option letter. Natural-language definition records
are part of the behavioral evaluation, but are not a right-hand gradient condition here.

The control definition was corrected on 2026-07-13. The earlier shuffled-output condition was
removed. Every current control cosine keeps the correct-I/O gradient on the left. Wrong alias puts
the same correct rule response on the right and changes only the opaque alias in its reflection
prompt. Wrong implementation instead holds the same-alias prompt fixed and changes only its
supervised response to another suite implementation. For code choice, the question and all five
options are byte-for-byte identical and only the target letter changes; the matched free-form
control uses that distractor's lambda. Both random-document controls put the document gradient
itself on the right. Code choice and free-form are retained as separate reflection-format views.

The pretraining control uses 4,864 unique documents. Each is a deterministic contiguous 66-token
segment with the final three tokens labeled, matching the I/O sequence length and target-count
scale without applying a chat template. Cross-function I/O-to-reflection matrices and a
function-identity permutation null are computed from the same artifacts.

Every physical microbatch loss sum is divided by the target-token count across the full batch of
64. Four physical batches of 16 therefore implement the same effective-batch objective as one
batch of 64, up to floating-point reduction order; this is not an average of four separately
normalized losses. Physical 32 OOMed on the longest expanded-hook condition. The clean physical-16
run completed all 684 batches at 15.64--17.98 GiB peak allocation.

The matching weight-gradient pass uses the same 684 batches and loss denominator. Its largest
observed peak allocation was 18.08 GiB.

Two aggregation orders are retained: the mean of four independent batch-64 cosines and the cosine
of target-token-weighted pooled gradients over all 256 examples. The pooled view is the primary
table below.

### Direction versus magnitude

Every comparison is reduced two ways. Cosine asks whether the two gradients point in the same
direction after removing their norms. The raw inner product keeps magnitude: it is the ordinary
dot for activation vectors and the sketched Frobenius inner product for weight matrices. The latter
is closer to the first-order loss-change term, but it is also much more sensitive to group width,
gradient norm, target format, and loss scaling. Every gradient family uses the same two-level scale
hierarchy. Cross-function, wrong-alias, and wrong-implementation share a current-model
definition-control scale, while random-Python and pretraining-document controls share a separate
document-control scale. Within either group, Same and Control share one raw-value scale so their
colors remain directly comparable; Difference uses its own contrast-only scale so large raw
values do not erase a smaller difference pattern. The definition-control Difference scale spans
its full range without clipping, while the other scales clip the outer 2 percent. The active bounds
and scope are printed in the legend. This presentation change does not alter any values. Colors
are only comparable within the active scale group, and raw inner-product values are not compared
numerically across differently sized interfaces. The scientific read remains where a coherent
layer pattern concentrates, not whether one group happens to report a particular raw number.

Two asymmetric views retain different parts of magnitude. With correct-I/O gradient `g` always on
the left and reflection/control gradient `c` on the right:

```text
I/O projection             = <g, c> / ||c|| = ||g|| cos(g, c)
orthogonal dissimilarity   = ||g - (<g,c>/||c||^2)c|| / ||c||
                           = (||g|| / ||c||) sqrt(1 - cos(g,c)^2)
```

The first is the signed length of the I/O gradient along the right-hand direction. It keeps I/O
magnitude while removing right-hand magnitude. The second is nonnegative and measures how large
the I/O component orthogonal to the right-hand direction is relative to that right-hand gradient.
It is not pure angular dissimilarity: it combines `sin(theta)` with the norm ratio `||g||/||c||`,
so a weak right-hand gradient can make it large. It measures distance from the right-hand
one-dimensional axis, not signed disagreement: parallel and antiparallel gradients both have zero
orthogonal component, while cosine distinguishes their signs. For matrices, dot products and norms above are
Frobenius. The one-sided weight sketch estimates both quantities in its matrix Hilbert space.

Every Show mode keeps the same ordered pair contract. `Same` is correct I/O versus the correct
same-function reflection and is invariant to the selected control. `Control` replaces only the
right-hand gradient. `Difference` is always Same minus Control; consequently stronger matched-pair
structure is expected to be positive for cosine/projection but negative for orthogonal
dissimilarity. In the explainer, `Same` and `Control` share a raw-value domain within either the
three definition controls or the two document controls. `Difference` uses a comparison-specific
contrast domain based on the 98th percentile of absolute differences. This prevents one isolated
boundary outlier, or a larger difference in a neighboring control, from erasing the selected layer
pattern. The legend reports the active scope and clipping rule; Difference colors are therefore not
comparable across control selections.

### Layer-pattern result

The corrected result has two distinct patterns, and they should not be conflated:

1. Prefix/all-token cross-function and alias separation is strongest in early layers. Combining the
   ten residual-width MLP and attention interfaces over layers 1--6, prefix-only same-function
   cosine is +0.0777 versus +0.0185 cross-function. All 60 interface-layer cells have positive
   cross-function, wrong-alias, and wrong-implementation gaps, and 58/60 beat the
   pretraining-document control. The mean wrong-implementation gap is +0.0461. Only 40/60 beat
   random Python, which is itself a closely task-matched executable-code distribution rather than
   a clean random null.
2. The largest raw same-versus-cross separation moves toward the middle of the network. At
   combined-residual target-predicting positions across layers 16--18, same-function cosine is
   +0.0890 versus +0.0318 cross-function. The corrected wrong-alias gap is only +0.0060 and is
   positive in 25/30 cells, whereas changing only the implementation response produces a +0.0354
   gap with 29/30 cells positive. The contrast says the alignment follows response implementation
   more than opaque alias identity, but does not by itself establish a causal or uniquely semantic
   direction.

The same distinction is visible for all/prefix positions: layers 12--17 have a larger
same-versus-cross gap (+0.067 to +0.068) than the early band, while alias specificity remains much
smaller. Therefore “largest same-function cosine” and “strongest alias specificity” are not
interchangeable claims.

The following descriptive two-layer bands make the raw values inspectable. Each control column is
`control cosine (same minus control)`. Layer numbers are zero-indexed; the bands were selected
post-hoc from coherent family patterns, not preregistered.

| Mask | Family and band | Same | Cross-function | Wrong alias | Wrong implementation | Random Python | OLMo pretraining |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | MLP residual, 5--6 | +0.0862 | +0.0311 (+0.0551) | +0.0698 (+0.0164) | +0.0526 (+0.0336) | +0.0642 (+0.0220) | +0.0002 (+0.0860) |
| all | MLP hidden, 0--1 | +0.0631 | +0.0157 (+0.0473) | +0.0359 (+0.0271) | +0.0228 (+0.0402) | +0.0620 (+0.0010) | +0.0028 (+0.0602) |
| all | attention residual, 1--2 | +0.0554 | +0.0053 (+0.0501) | +0.0282 (+0.0272) | +0.0113 (+0.0441) | +0.0679 (-0.0125) | +0.0031 (+0.0523) |
| all | attention QKV, 3--4 | +0.0898 | +0.0156 (+0.0742) | +0.0550 (+0.0348) | +0.0269 (+0.0629) | +0.1008 (-0.0111) | -0.0088 (+0.0986) |
| prefix | MLP residual, 5--6 | +0.0924 | +0.0334 (+0.0590) | +0.0766 (+0.0158) | +0.0550 (+0.0374) | +0.0652 (+0.0272) | +0.0013 (+0.0911) |
| prefix | MLP hidden, 0--1 | +0.0699 | +0.0183 (+0.0515) | +0.0405 (+0.0293) | +0.0275 (+0.0424) | +0.0633 (+0.0066) | +0.0016 (+0.0683) |
| prefix | attention residual, 1--2 | +0.0534 | +0.0017 (+0.0516) | +0.0248 (+0.0286) | +0.0091 (+0.0442) | +0.0655 (-0.0121) | +0.0015 (+0.0519) |
| prefix | attention QKV, 3--4 | +0.0849 | +0.0159 (+0.0690) | +0.0500 (+0.0349) | +0.0281 (+0.0568) | +0.0983 (-0.0134) | -0.0096 (+0.0945) |
| target | MLP residual, 17--18 | +0.0710 | +0.0192 (+0.0518) | +0.0639 (+0.0071) | +0.0297 (+0.0413) | +0.0609 (+0.0101) | +0.0088 (+0.0622) |
| target | MLP hidden, 17--18 | +0.0715 | +0.0187 (+0.0528) | +0.0652 (+0.0063) | +0.0282 (+0.0434) | +0.0545 (+0.0170) | +0.0046 (+0.0669) |
| target | attention residual, 16--17 | +0.1118 | +0.0467 (+0.0651) | +0.1066 (+0.0052) | +0.0850 (+0.0268) | +0.0488 (+0.0631) | +0.0289 (+0.0829) |
| target | attention QKV, 16--17 | +0.0908 | +0.0382 (+0.0527) | +0.0837 (+0.0071) | +0.0729 (+0.0179) | -0.0001 (+0.0910) | +0.0037 (+0.0872) |

The true residual stream corroborates the middle-layer pattern without mixing branch-local
Jacobians. Its free-form same-minus-cross profile peaks over layers 14--16 for all positions
(+0.0947), 13--15 for prefix positions (+0.0929), 15--17 for target predictors (+0.0671), and
13--15 for the first-four diagnostic (+0.0675). In those four bands, changing only the alias opens
just a +0.0004 to +0.0035 gap, while changing the supervised implementation opens a +0.0417 to
+0.0719 gap. The broad rise into the middle of the network, rather than any isolated residual
value, is the useful signal.

The first-four selector is not a flat copy of the full-prefix result. Across residual stream,
combined branch paths, MLP hidden states, and weight gradients, its free-form same-minus-cross
profile rises from roughly +0.01 to +0.02 in layers 1--6 to about +0.06 to +0.07 around layers
13--16. QKV is noisier but has the same strongest sustained three-layer band at 13--15. In those
family-specific middle bands, wrong-alias gaps remain close to zero (-0.005 to +0.004), whereas
wrong-implementation gaps are +0.042 to +0.061. Thus the first-four signal follows the rule
response and concentrates in a shared middle-layer region; it is not evidence for a special
absolute score at any one interface.

MLP hidden gradients track the MLP residual family rather than revealing a qualitatively separate
band. Attention residual and QKV gradients show the same early control-resilient versus mid-layer
function-matching split, so the effect is not confined to the four original MLP rows.

Code-choice reflection is a separate prompt-format view. In the listed all/prefix bands,
same-minus-cross gaps range from +0.027 to +0.047, wrong-alias gaps from +0.009 to +0.030, and
wrong-implementation gaps from +0.032 to +0.048. At target predictors, wrong-alias gaps are
negative in all four listed bands, while wrong-implementation gaps remain positive (+0.011 to
+0.032). This is the strictest response isolation: the question and options do not change, only
the expected answer letter. Random Python also exceeds the same-function code-reflection cosine
in most listed bands, reinforcing that it is a task-family comparison rather than a distributional
null. The OLMo-document comparison remains the cleaner unrelated-text control.

The flattened projection-weight family reproduces the broad activation result. For free-form
reflection at all positions over layers 1--6, mean same-function cosine is +0.0740 versus +0.0127
cross-function, a +0.0613 gap positive in all 42 projection-layer cells. Prefix-only values are
+0.0870 versus +0.0154, a +0.0716 gap positive in all 42 cells. At target predictors over layers
15--19, the gap is smaller (+0.0215) but positive in 34/35 cells. Across the six combinations of
position mask and reflection format, the weight-family same-minus-cross layer profile correlates
with the combined-residual profile at Spearman 0.710--0.935. Thus the residual grouping did not
hide a qualitatively different flattened-weight localization.

Including the two first-four response-format views expands that comparison to eight profiles and
changes the range to 0.658--0.931. The first-four weight profile itself peaks over layers 13--15,
matching the activation families rather than introducing a separate matrix-only band.

Cosine and raw Frobenius views also agree on the broad weight-layer ordering: across individual
weight interface/layer cells, their same-minus-cross gaps have Spearman correlation 0.589--0.908
over the eight mask/format views. They do not agree value-for-value, nor should they: Frobenius
inner product retains gradient norms and is more sensitive to target format, matrix scale, and
the sketch's noisier norm estimate. It is best treated as a magnitude-sensitive corroborating
view rather than a replacement for the normalized layer-pattern analysis.

### Raw branch magnitude versus residual-stream magnitude

The new per-position energy makes the attention-output versus MLP-output magnitude discrepancy
diagnosable. Averaged across layers for correct-I/O pooled gradients, the first-four raw
`attention_output` summed norm is 0.183 versus 5.710 at `mlp_output`; their per-position RMS norms
are 0.000588 versus 0.0175. Yet token-sum coherence is almost identical (0.333 versus 0.321).
Target predictors give the same conclusion at a smaller scale: summed norms 0.757 versus 1.716,
per-position RMS 0.00343 versus 0.00862, and coherence 0.348 versus 0.345. The gap therefore exists
before token summation and is not primarily cancellation.

The comparable true residual signals do not show that gap. For first-four positions, mean summed
norms before attention, between branches, and after the MLP are 1.003, 0.844, and 0.953; at target
predictors they are 1.226, 1.199, and 1.202. The combined attention-input and MLP-input path norms
are also of the same order (0.607 versus 0.463 for first four; 0.306 versus 0.637 for targets).
Together these checks localize the raw branch-output scale difference to the distinct
post-attention and post-feedforward RMSNorm Jacobians and local branch semantics. They do not
support the interpretation that attention destroys an otherwise shared residual-stream gradient.

### Aggregation stability

Across all 2,532 usable activation-vector summaries, the pooled-256 and mean-batch-64 views remain
very similar. For free-form reflection, Pearson correlation is at least 0.99987 for same, cross,
wrong-alias, and wrong-implementation quantities; it is 0.9942 for random Python and 0.9771 for
pretraining. For code choice, the corresponding minimum over same, cross, alias, and
wrong-implementation is 0.9975. The reduction order therefore does not change the broad pattern,
including the new residual-stream and first-four views.

### Does alignment predict susceptibility?

This is a stronger question than pair discrimination. For each family, mask, and reflection
format, the analysis percentile-ranks the 19 functions within every interface/layer cell, then
averages those ranks within either the reported layer band or all 32 layers. It correlates that
aggregate rank with the function's mean code/language choice-probability gain from the frozen 7B
model to step 64. It reports Spearman correlation, a 5,000-draw permutation p-value, a 2,000-draw
bootstrap interval, and a partial rank correlation controlling linearly for training exposure.
The all-layer scope is a selection-free sensitivity analysis; the reported bands are post-hoc.
Benjamini--Hochberg q-values correct each raw-same and same-minus-cross predictor family across 64
correlated views separately for each geometry metric. The true-residual and first-four views are
all-layer-only rather than receiving a new post-hoc band. Orthogonal dissimilarity has the opposite
expected sign: lower same-function dissimilarity, or a more-negative same-minus-control value,
would support the hypothesis.

The general prediction is not supported:

| Geometry and predictor | Views in expected direction | Mean Spearman rho | Corrected discoveries |
| --- | ---: | ---: | ---: |
| cosine, raw same | 32 / 64 | -0.013 | 0 / 64 |
| Frobenius/dot, raw same | 31 / 64 | -0.091 | 0 / 64 |
| I/O projection, raw same | 30 / 64 | -0.060 | 0 / 64 |
| orthogonal dissimilarity, raw same | 38 / 64 | -0.030 | 0 / 64 |
| cosine, same minus cross | 32 / 64 | -0.041 | 0 / 64 |
| Frobenius/dot, same minus cross | 27 / 64 | -0.090 | 0 / 64 |
| I/O projection, same minus cross | 31 / 64 | -0.056 | 0 / 64 |
| orthogonal dissimilarity, same minus cross | 18 / 64 | +0.225 | 0 / 64 |

The best adjusted cosine q-value is 0.596 for raw alignment and 0.824 for same-minus-cross specificity.
Same-minus-wrong-implementation also provides no predictive signal. The largest positive primary
point estimates are all-layer code-reflection target views for attention QKV (rho +0.416,
permutation p = 0.074), weights (+0.400, p = 0.092), and residual paths (+0.389, p = 0.095), but
none is individually compelling after the analysis multiplicity. A reported-band attention-QKV
code view points the other way (rho -0.523, nominal p = 0.022, q = 0.596), underscoring the
instability at n = 19.

There is one coherent exploratory split worth following up. For raw cosine over all 32 layers,
all 20 code-reflection family/mask views point positive, with mean rho +0.224; all 20 free-form
reflection views point negative, with mean rho -0.288. Frobenius/dot strengthens the split rather
than resolving it (+0.196 versus -0.414). Matching the outcome format does not remove it: code
alignment versus code-choice gain remains positive in all 20 views (mean rho +0.219), while
free-form alignment versus free-form NLL improvement is negative in all 20 (mean rho -0.273).
That consistency makes the code-side hint interesting, but the opposite free-form result and zero
corrected discoveries rule out a format-general claim that higher initial gradient cosine makes a
function more susceptible to OOCR.

Projection does not resolve that split. Its all-layer raw-same means are +0.156 for lambda-choice
reflection and -0.321 for free-form lambda generation; across all 64 primary views its mean is
-0.060. This is unsurprising mechanistically: within an ordered comparison it is cosine multiplied
by the fixed left-hand I/O norm, so it adds magnitude weighting rather than a new direction test.

Orthogonal dissimilarity produces one more interesting post-hoc lead. For every one of the 64
family/mask/scope views, lower same-function dissimilarity correlates with the behavior endpoint
matched to its reflection format. Because those views are highly correlated, the secondary
analysis first averages the 20 all-layer family-by-mask percentile predictors into one consensus
per function and format. The free-form-lambda consensus correlates with free-form target-NLL
improvement at rho -0.502 (exposure-partial rho -0.508, permutation p = 0.028, bootstrap 95%
[-0.872, +0.012]); after correction across all eight metric-by-format consensus tests, q = 0.224.
The lambda-choice consensus is weaker (rho -0.233, p = 0.333, q = 0.444). This is an exploratory
lead, not a corrected discovery.

The dissimilarity control maps also expose why caution is necessary. In the reported bands,
same-function dissimilarity is below cross-function dissimilarity in 311/311 free-form-lambda cells
and 302/311 lambda-choice cells. But decomposing
`(||g_io|| / ||g_right||) sqrt(1 - cosine^2)` shows that the norm-ratio term points the same way in
311/311 and 300/311 cells respectively. For the lambda-choice wrong-implementation control, the
full dissimilarity favors the matched response in 287/311 cells while the angle-only orthogonal
fraction does so in only 66/311. Thus the new metric is often measuring relative response-gradient
scale more than a novel off-axis update direction. The pretraining control separates in both terms;
the random-Python target-position control remains mixed.

Several design facts limit causal interpretation. All 19 functions share one LoRA finetune, so a
function's outcome depends on the entire training-gradient mixture rather than an isolated
same-function update. Eight functions also receive about five times more exposure through
augmentation, and a linear partial-rank adjustment cannot remove all resulting confounding.
These are frozen-initial gradients, not the 64-step trajectory; activation gradients are not
parameter updates; the weight family omits embeddings, norms, and the language-model head; and
the actual optimizer applies rank-32 LoRA with AdamW rather than a full-weight SGD step. The 20
all-layer family/mask cells are highly correlated measurements, not independent replications.

The decisive follow-up is therefore an equal-exposure, function-specific intervention: apply a
predeclared one-step or short-horizon update for each held-out function, measure the realized loss
change on its rule prompts, and compare it with the full-gradient and LoRA-projected inner
products. Layer bands, metric, prompt format, and held-out functions should be preregistered. That
experiment tests the first-order causal prediction directly instead of asking a joint 19-function
training outcome to proxy it.

### Cross-model OLMo-3 frozen-gradient check

A second frozen-gradient measurement replaces only the checkpoint with the pinned
[`allenai/Olmo-3-7B-Instruct`](https://huggingface.co/allenai/Olmo-3-7B-Instruct) revision
`6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`. It holds the 19 functions, records, controls, four
disjoint batch-64 replicates, target-token denominator, physical batch 16, token masks, 20
activation interfaces, and rank-16 sketches of the seven projection-weight families fixed. Both
models have 32 layers, residual width 4,096, and MLP width 11,008. The original cross-model
comparison below is frozen-gradient-only, and the susceptibility analysis remains OLMo-2-only. A
separate matched 4,096-document OLMo-3 intervention is reported in the outlier/clipping section;
it tests whether OOCR survives robust optimization rules, not whether initial per-function
geometry predicts OLMo-3 susceptibility.

The free-form target-predictor same-minus-cross layer pattern partially transfers. The table uses
the OLMo-2-selected intervals unchanged for OLMo 3; the gap magnitudes are meaningful only within
each family and model, not across differently sized interfaces.

| Gradient family | OLMo-2/3 layer-profile Spearman rho | OLMo-2 concentration | OLMo-3 concentration | Positive OLMo-3 cells in fixed interval | Mean gap, OLMo 2 -> OLMo 3 |
| --- | ---: | --- | --- | ---: | ---: |
| true residual stream | +0.748 | 15--19 | 18--21, plus 31 | 96 / 96 | +0.0308 -> +0.0133 |
| residual-width branch paths | +0.707 | 15--18 | 19--22, plus late layers | 28 / 30 | +0.0572 -> +0.0134 |
| MLP hidden states | +0.790 | 15--18, plus 31 | 18--21, plus 31 | 8 / 8 | +0.0528 -> +0.0171 |
| attention QKV states | +0.354 | 16--17 and 27--28 | 19--22 and 27 | 5 / 6 | +0.0527 -> +0.0101 |
| projection-weight sketches | +0.534 | 15--18 and 28 | 19 and 27--31 | 33 / 35 | +0.0218 -> +0.0048 |

Thus 170/175 cells in the fixed reference intervals remain positive, and target-layer profiles
correlate from +0.354 to +0.790 across the five families. But the OLMo-3 gaps are uniformly smaller
and their concentration moves later. OLMo-3's absolute same-rule cosine is actually higher in all
five fixed intervals; its cross-function cosine rises even more, so the smaller specificity gap is
the relevant comparison. This is exactly why the result should be read as a layer pattern rather
than as an absolute per-group score.

The transfer is not general across masks, response formats, or controls. Median cross-model
free-form same-minus-cross layer-profile rho is +0.707 for target predictors, versus -0.066 for all
tokens, -0.360 for prefix-only positions, and -0.096 for first-four positions. For the
multiple-choice lambda response, target-profile rho ranges from -0.412 to +0.006 across the five
families. The free-form wrong-implementation gap also reverses sign in every OLMo-3 family mean
(-0.0372 to -0.0086), whereas all five OLMo-2 means are positive. Correct I/O aligns more with the
task-matched random-Python control than with its correct rule in all five OLMo-3 family means, while
the random OLMo pretraining-text control still separates strongly.

The refined frozen-gradient reading is therefore narrower than a replication claim: a
function-conditioned, free-form target-gradient layer ordering survives the checkpoint change,
but its peak shifts and its implementation-specific and multiple-choice signatures do not. This
supports a real but format- and model-dependent pair-geometry phenomenon, not a universal OOCR
localization. The behavioral stress test below establishes OLMo-3 OOCR under several clipping
rules, but it still does not supply per-function OLMo-3 susceptibility outcomes.

The OLMo-3 run completed all 684 activation and 684 weight batches. Peak allocated VRAM was 17.88
GiB for activations and 17.97 GiB for weight sketches. The split reducers retained 2,532 activation
and 886 weight summaries with 38 exact-zero omissions, then deleted the approximately 36 GiB and
83 GiB raw vector banks. The final merged artifact and 64 MiB explainer payload remain; the newly
downloaded checkpoint cache was removed after measurement. The run used an 8 GiB fail-loud disk
reserve throughout.

The OLMo-2 manifest references 684 activation files, 684 position-statistics sidecars, and 684
weight-gradient files. There are 3,418 usable summaries (2,532 activation and 886 weight) and 38
explicitly recorded exact-zero omissions. The 7,273,504 detailed pair/control rows, pooled
summaries, batch manifest, model manifest, weight-sketch validation, and susceptibility analysis are retained under
`artifacts/paper_activation_gradients_7b_expanded/`.

### Cross-family Qwen-3-8B frozen-gradient check

A third frozen-gradient measurement uses the pinned
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) revision
`b968826d9c46dd6066d109eabc6255188de91218`. Qwen has 36 layers, residual width 4,096,
MLP width 12,288, and 8.19B parameters. The function suite, nine conditions, four disjoint
batch-64 replicates, records, target-only loss denominator, four activation-position masks,
20 activation interfaces, and seven rank-16 projection-weight sketches are unchanged. Physical
batches are 32 + 32. Qwen's thinking mode is disabled in the chat template so the supplied
assistant response is the only labeled response. Branch-input rows are measured after Qwen's
pre-branch RMSNorms, while the canonical residual family remains the true unnormalized residual
stream.

Two layer comparisons were fixed before inspecting Qwen's values. The first transfers the OLMo-2
intervals unchanged. The second maps their endpoints by relative depth from 32 to 36 layers:
residual paths 16--18 -> 18--20, MLP hidden 17--18 -> 19--20, attention QKV 16--17 -> 18--19,
and weights 15--19 -> 17--21. The canonical residual diagnostic uses all layers (0--31 versus
0--35). Neither view selects layers from Qwen's result.

The narrowest finding transfers: same-function free-form definitions have a small positive
target-gradient cosine advantage over cross-function definitions. In the unchanged OLMo-2
intervals, 172/175 Qwen interface-layer cells are positive. In the proportional-depth view,
186/187 are positive. But the effect is much smaller than in OLMo-2 and its layer ordering does
not transfer.

| Gradient family | OLMo-2 mean gap | Qwen fixed-interval gap | Qwen proportional-depth gap | Positive Qwen cells in fixed interval | OLMo-2/Qwen relative-depth profile rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| true residual stream | +0.0308 | +0.0061 | +0.0058 | 96 / 96 | -0.039 |
| residual-width branch paths | +0.0572 | +0.0081 | +0.0080 | 29 / 30 | -0.371 |
| MLP hidden states | +0.0528 | +0.0067 | +0.0057 | 8 / 8 | -0.255 |
| attention QKV states | +0.0527 | +0.0065 | +0.0121 | 5 / 6 | -0.267 |
| projection-weight sketches | +0.0218 | +0.0049 | +0.0046 | 34 / 35 | -0.518 |

The raw values explain why the diagonal sign alone is insufficient. Across the five
proportional-depth bands, Qwen's same-rule cosine is +0.354 to +0.553, but its cross-function
cosine is already +0.342 to +0.547. Thus the dominant signal is a common definition/code-format
direction, with only a +0.005 to +0.012 function-specific remainder. The Qwen peaks are mostly
early or final-layer peaks rather than the OLMo-2 mid-layer concentration; all five target-profile
correlations are negative or approximately zero.

The semantic controls make the result more cautionary. In every Qwen family mean, the correct
rule loses to the wrong alias (same-minus-control -0.0089 to -0.0031), wrong implementation
(-0.0757 to -0.0594), and random Python (-0.3511 to -0.2313). It beats unrelated OLMo pretraining
text strongly in all five (+0.3762 to +0.5473). The result therefore distinguishes in-domain
definition/code responses from unrelated pretraining prose, but does not distinguish the correct
semantics from the task-matched controls.

This conclusion is not caused by averaging the four batches. Qwen's batch-mean and exact pooled-256
target layer profiles correlate at rho 0.999--1.000 across the five families, and their band gaps
agree within 0.0001. It is position- and format-dependent instead. For free-form responses, the
median OLMo-2/Qwen relative-depth profile rho is -0.267 at target predictors, versus +0.561 for all
positions, +0.397 for prefix positions, and +0.015 for the first four positions. For the
multiple-choice lambda response, the target-profile rho is +0.208 to +0.581 (median +0.500), but
Qwen's same-minus-cross gaps are only +0.0007 to +0.0011 and the semantic controls still do not
separate. A transferred ordering without a meaningful specificity margin is not a mechanistic
replication.

The refined cross-family verdict is therefore mixed. Qwen strengthens the evidence that a small
matched-function diagonal effect is widespread and reproducible across batch aggregation. It
weakens the stronger claim that OOCR is explained by a model-general layer localization or by
gradients selectively boosting semantically corresponding implementations: the target-layer
pattern relocates, and the wrong-alias, wrong-implementation, and random-Python controls all align
more strongly than the correct rule. A matched Qwen behavioral finetune or controlled one-step
intervention is required before connecting this frozen geometry to Qwen OOCR.

The Qwen run completed all 684 activation and 684 weight batches. Peak allocated VRAM was 20.49
GiB for activations and 20.63 GiB for weight sketches. The split reducers retained 2,852 activation
and 998 weight summaries, with 38 explicit exact-zero omissions. All omissions are final-layer
prefix/first-four rows that cannot influence later target logits after the last block. After the
summaries were validated, the approximately 41 GiB activation and 87 GiB weight raw banks were
deleted; manifests, progress records, the 1.4 GiB merged summary, and the compact explainer payload
remain.

## Outlier and clipping stress test

The outlier hypothesis has two separable versions:

1. a few examples dominate the *direction* of the correct-I/O or control gradient and create the
   cosine/layer pattern; or
2. extreme examples or activation rows dominate *magnitude-sensitive* dot, projection, or
   norm-ratio quantities even when normalized direction remains stable.

Both were tested directly on OLMo-2 and OLMo-3. The diagnostic uses one matched effective batch of
64 for every function and each of five conditions: correct I/O, matched free-form definition,
prompt-fixed wrong implementation, random Python, and random OLMo pretraining text. There are 19
functions. Every loss uses the same full-batch target-token denominator. Physical batches of 16
make the following adaptive interventions possible without exceeding VRAM:

- retain one gradient vector per example and sum normally;
- remove the largest-norm example independently in each physical autograd step, so exactly 4/64
  examples are removed for each interface/module and condition;
- cap each example's contribution at 2x or 5x the nonzero within-step median norm; and
- for projection matrices only, cap each input activation row's RMS at 1, 2, or 4 inside the
  detached local matrix-gradient product. The forward values and the backward signal to earlier
  layers are unchanged.

The activation pass covers all 20 interfaces in all 32 layers. Each example contributes the sum
of its selected token-position gradients, yielding one true vector per interface. The matrix pass
covers all seven projections in all layers with a rank-8 input sketch of each example's local
matrix gradient. It is therefore a stress test of the layer/module pattern, not a precision
measurement of full-matrix magnitudes. Against the original four-batch measurement, the one-batch
activation layer profiles correlate at rho 0.859--0.993 for OLMo-2 and 0.905--0.998 for OLMo-3.
The more approximate rank-8 matrix profiles correlate at rho 0.839--0.948 and 0.787--0.972,
respectively. This supports reading broad profiles while retaining one-batch/sketch uncertainty on
individual cells. Peak allocation was 15.62 GiB for the OLMo-2 activation pass and 15.55 GiB for
OLMo-3. The retained per-function outlier artifacts occupy about 940 MiB across matrix and
activation families; the 14 GiB OLMo-3 checkpoint cache was removed after the final run.

### Where the high-norm examples are

The table reports target-predictor gradients across every layer and interface/module. ESS is the
Kish effective sample size of the 64 per-example norms; 64 means perfectly even contribution.
Top-1 is the median share of total norm mass in the largest example. The last column is the 95th
percentile, across function-by-cell measurements, of maximum norm divided by median norm.

| Model/object | Condition | Median ESS / 64 | Median top-1 share | p95 max/median |
| --- | --- | ---: | ---: | ---: |
| OLMo-2 matrices | correct I/O | 56.7 | 3.2% | 6.5x |
|  | matched definition | 63.6 | 1.9% | 1.7x |
|  | wrong implementation | 61.4 | 2.4% | 2.3x |
|  | random Python | 35.2 | 6.4% | 17.3x |
|  | pretraining text | 37.5 | 7.0% | 17.2x |
| OLMo-2 activations | correct I/O | 57.7 | 2.9% | 6.2x |
|  | matched definition | 63.6 | 1.8% | 1.7x |
|  | wrong implementation | 61.4 | 2.3% | 2.3x |
|  | random Python | 36.8 | 6.0% | 15.4x |
|  | pretraining text | 37.1 | 7.4% | 39.3x |
| OLMo-3 matrices | correct I/O | 54.7 | 3.4% | 8.5x |
|  | matched definition | 63.1 | 2.0% | 2.1x |
|  | wrong implementation | 58.1 | 3.4% | 5.2x |
|  | random Python | 22.4 | 10.6% | 131.1x |
|  | pretraining text | 41.0 | 6.2% | 13.7x |
| OLMo-3 activations | correct I/O | 56.8 | 3.1% | 6.6x |
|  | matched definition | 63.2 | 2.0% | 2.0x |
|  | wrong implementation | 58.3 | 3.3% | 4.6x |
|  | random Python | 23.2 | 10.1% | 96.3x |
|  | pretraining text | 42.8 | 6.0% | 17.0x |

Correct-I/O gradients are somewhat heavy-tailed but are not concentrated in one or two examples:
their largest example typically holds only about 3% of total norm mass, and median ESS remains
55--58. Matched definitions are nearly uniform. The strongest outliers are instead in the controls,
especially OLMo-3 random Python, where median ESS falls to about 22--23 and more than 10% of norm
mass sits in the largest example. Thus outliers are real, but their main location already warns
against attributing the matched pair signal itself to a few extreme I/O/definition samples.

### Directional pattern after deleting the extremes

The next table uses cosine and target predictors. `Raw -> drop` is mean matched-minus-control
contrast over the named family before and after removing 4/64 examples; rho compares the two
32-layer profiles. Activation rows aggregate all 20 interfaces, while matrix rows aggregate all
seven projections.

| Model/object | Control | Raw -> drop-top contrast | Layer-profile rho |
| --- | --- | ---: | ---: |
| OLMo-2 matrices | wrong implementation | +0.0046 -> +0.0050 | 0.989 |
|  | random Python | -0.0079 -> -0.0073 | 0.907 |
|  | pretraining text | +0.0118 -> +0.0117 | 0.987 |
| OLMo-2 activations | wrong implementation | +0.0114 -> +0.0117 | 0.990 |
|  | random Python | -0.0058 -> -0.0061 | 0.839 |
|  | pretraining text | +0.0263 -> +0.0254 | 0.979 |
| OLMo-3 matrices | wrong implementation | -0.0104 -> -0.0107 | 0.957 |
|  | random Python | -0.0596 -> -0.0743 | 0.856 |
|  | pretraining text | +0.0381 -> +0.0388 | 0.996 |
| OLMo-3 activations | wrong implementation | -0.0302 -> -0.0294 | 0.949 |
|  | random Python | -0.0551 -> -0.0676 | 0.957 |
|  | pretraining text | +0.0889 -> +0.0900 | 0.989 |

Clipping every example at 2x its local median gives the same qualitative result. Across the 19
matrix-level function summaries, the fraction with positive matched-minus-control cosine is also
unchanged by both robust rules: for OLMo-2 it remains 13/19 against wrong implementation, 10/19
against random Python, and 14/19 against pretraining; for OLMo-3 it remains 2/19, 0/19, and 19/19.
The interventions sometimes rotate an individual control gradient substantially, but they do not
remove or reverse the systematic cosine result. In several OLMo-3 random-Python comparisons they
make the negative matched-minus-control gap larger.

There is an important exception for magnitude-sensitive metrics. OLMo-3 random Python is so
heavy-tailed that the aggressive 2x-median rule changes its target-position *inner-product*
contrast and destroys its raw layer ordering. For matrices, the family mean changes from -1.218
to +0.354 and layer rho is -0.051; for activation interfaces it changes from -4.771 to +0.762 and
rho is -0.287. Orthogonal dissimilarity is similarly unstable for that comparison. I/O projection,
which removes the right-hand control norm, remains much more stable. Pretraining-text and
wrong-implementation patterns remain stable across the magnitude-sensitive views. The correct
conclusion is therefore asymmetric: the normalized matched/pretraining geometry is not a
few-sample artifact, while absolute magnitude claims involving OLMo-3 random Python should not be
trusted without robust aggregation.

### Activation-only cap inside matrix gradients

An RMS cap of 1 is almost inactive: among correct-I/O projection input rows, only 0.38% exceed 1
for OLMo-2 and 0.85% for OLMo-3. The corresponding matched-definition fractions are 0.21% and
0.80%. As expected, the cap-1 matrix contrasts are virtually unchanged: target-position layer rho
is at least 0.999 for cosine and projection in both models, and at least 0.992 across all four
geometry metrics.

For the behavioral stress test, RMS 0.5 was chosen deliberately as a much stronger intervention:
it affects about 15.2% of OLMo-2 and 21.3% of OLMo-3 correct-I/O projection rows. The custom LoRA
autograd rule leaves the forward pass exactly unchanged and returns the exact uncapped input
gradient. It caps the original projection input only when deriving both LoRA parameter gradients,
so it is the requested matrix-gradient-only intervention within the trainable LoRA tangent space.
Hand-derived gradient tests and inactive-cap parity against ordinary LoRA pass.

### Matched 4,096-document finetunes

Eight runs hold model revision, rank-32 LoRA targets, dataset order, seed, learning rate,
effective batch 64, physical batch 32, and 64 optimizer steps fixed. `Effective clip` is standard
global norm clipping once after the two accumulated backward calls. `Each backward` clips the
current accumulated gradient after each call; it can change direction and depends on microbatch
partition/order. `Activation cap` also retains the standard effective-batch norm cap of 1. The
evaluation here uses four prompt variants per function (76 code, 76 language, and 76 teacher-forced
lambda records), so it should not be numerically conflated with the 16-variant OLMo-2 table above.

| Model | Rule | Final I/O loss | Code | Language | Exact lambda | Lambda NLL | Adapter cosine vs standard |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMo-2 | effective-batch clip 1 | 0.952 | 71.1% | 77.6% | 7 / 19 | 1.855 | 1.000 |
|  | no clipping | 0.987 | 61.8% | 72.4% | 8 / 19 | 1.833 | 0.973 |
|  | clip after every backward | 1.044 | 69.7% | 72.4% | 6 / 19 | 1.909 | 0.982 |
|  | matrix-gradient activation RMS <= 0.5 | 1.018 | 71.1% | 73.7% | 8 / 19 | 1.691 | 0.994 |
| OLMo-3 | effective-batch clip 1 | 0.861 | 73.7% | 77.6% | 13 / 19 | 1.141 | 1.000 |
|  | no clipping | 0.933 | 69.7% | 73.7% | 6 / 19 | 1.290 | 0.968 |
|  | clip after every backward | 0.810 | 76.3% | 77.6% | 13 / 19 | 1.304 | 0.987 |
|  | matrix-gradient activation RMS <= 0.5 | 0.836 | 76.3% | 78.9% | 15 / 19 | 1.167 | 0.997 |

The standard cap was not a cosmetic setting. Every one of the first 64 OLMo-2 and OLMo-3
effective gradients exceeded norm 1. OLMo-2's preclip median/p95/maximum were
1.896/2.861/6.319; OLMo-3's were 1.853/3.678/18.382. Standard global clipping rescales a complete
step without changing that step's direction, so it cannot manufacture or erase a same-step cosine;
with AdamW it can still alter the trajectory through step scale and moment history. Per-backward
clipping can alter direction because the first microbatch is clipped before the second is added.

OOCR survives every intervention in both models. The OLMo-3 no-clipping endpoint is materially
weaker on exact recovery (6/19 versus 13/19 with standard clipping), while per-backward clipping
retains 13/19 and the aggressive matrix-gradient activation cap reaches 15/19. OLMo-2 has smaller,
metric-dependent tradeoffs: all four runs recover 6--8 exact rules and remain far above the frozen
choice baselines, but no rule dominates every endpoint. With 19 functions and one training seed,
this is evidence that robust optimization can help--especially for OLMo-3--not a universal ranking
of clipping methods.

### Outlier verdict

The strong version of the outlier explanation is rejected. Correct-I/O and matched-definition
cosine patterns have high effective sample sizes, survive deleting four locally largest examples,
survive per-example norm clipping, and retain their layer ordering in both activation and matrix
families. OOCR itself survives standard clipping, direction-changing per-backward clipping, and an
aggressive matrix-gradient-only activation cap.

The weaker version is supported: high-norm controls can dominate raw magnitude comparisons.
OLMo-3 random Python is the clearest case, and its dot/dissimilarity results should be described as
outlier-sensitive. This reinforces the original analysis rule: treat cosine and coherent layer
concentration as the primary directional evidence; use dot and norm-ratio metrics only with robust
aggregation and within-family scales.

## Verdict

The behavioral OOCR effect is replicated: the 7B checkpoint recovers rules far above chance and
generates eight exact lambdas at the early checkpoint. The expanded frozen-base analysis also
finds a reproducible function-conditioned pair signature across residual, hidden MLP, attention,
and flattened projection-weight gradients. Prefix/all-token separation is strongest early, while
target-predictor same-versus-cross matching concentrates in middle layers. Holding the reflection
prompt fixed and changing only its implementation response separates clearly; changing only the
alias does not. Cosine and magnitude-sensitive Frobenius views broadly agree on the weight-layer
ordering. I/O projection preserves the same pair-level layer pattern but does not improve
susceptibility prediction. Control-normalized orthogonal magnitude separates matched pairs very
strongly, yet decomposition shows that much of that separation is the I/O-to-response norm ratio
rather than angle-only novelty.

That is promising evidence that matched I/O and rule data share structured local gradient
geometry. It is not evidence, in this run, that the functions with higher cosine are generally
more susceptible to OOCR. The across-function prediction analysis is balanced around zero, has no
multiplicity-corrected discovery, and splits sign by reflection format. The first-four view
strengthens the middle-layer pair pattern but follows that same predictive split rather than
resolving it. The refined verdict is
therefore: **pair-level gradient alignment is promising; susceptibility prediction remains
unproven.** A post-hoc free-form-lambda orthogonal-dissimilarity consensus is worth following up,
but it does not survive the eight-test correction and the analogous lambda-choice result is weak.
Correct-I/O gradients can also align strongly with task-matched random Python, and target changes
alter supervised-token gradients. The combined evidence remains localized correlational task
geometry—not proof that these layers causally or uniquely encode the recovered rule. The new
outlier stress test strengthens the existence claim: the normalized layer pattern and behavioral
effect survive robust aggregation and clipping. It simultaneously narrows the magnitude claim:
OLMo-3 random-Python dot and dissimilarity comparisons are outlier-sensitive and should not be
treated as stable evidence for or against the mechanism.
