# Method

## Question

Does frozen-base definition/I-O gradient alignment predict how much an independent
definition-only finetune improves evaluation of the corresponding function?

For evaluation sequence `z` and definition sequence `z'`, one SGD step gives

```text
theta_1 = theta_0 - eta grad L(z'; theta_0)
L(z; theta_1) - L(z; theta_0) ~= -eta grad L(z; theta_0)^T grad L(z'; theta_0)
```

Positive alignment therefore predicts a first-order loss decrease. The real
intervention uses AdamW, so the primary metric uses definition-gradient second moments
rather than raw Euclidean geometry.

## Primary metric

For function `f` and parameter group `G`:

```text
g_def = mean over definition sequences of grad_G masked_definition_loss
g_io  = mean over probe sequences of grad_G masked_output_loss
v_def = mean over definition sequences of grad_G(masked_definition_loss)^2
W     = diag(1 / (sqrt(v_def) + epsilon))

sim_adam = (g_def^T W g_io)
           / sqrt((g_def^T W g_def) (g_io^T W g_io))
```

The plain cosine is secondary. All full-model global terms are accumulated exactly
over parameter tensors; they are not averages of group cosines.

This is a linearized proxy. It omits Hessian terms, evolving Adam momentum, bias
correction, parameter decay, finite-step effects, and LoRA's restricted update
subspace.

## Loss and activation masks

Definition loss labels every causally predictable definition token. I/O loss masks the
entire OOCR-style prompt and labels only numeric output tokens. Tokenization is asserted
not to merge across the prompt/output boundary. The upstream chat harness puts the bare
integer in a separate assistant message; this causal-LM adaptation ends its prompt with
`# output:\n#` and uses the tokenizer-stable continuation ` <integer>`. The leading space
is part of the integer tokenization and is stripped by the exact-integer evaluator.

Activation similarity uses residuals at causal positions that predict those same
labeled tokens. It never averages the already-observed output-token residual as if it
were a pre-output representation.

## Function suite and splits

The suite is `add_14`, `affine_3x_2`, `int_div_3`, `int_div_3_plus_2`, `relu_neg2`,
`affine_neg5x_3`, and `lookup_perm_32`. Each independent run uses the same neutral
opaque alias so surface naming is controlled.

Each function has:

- six independently constructed rule paraphrases or Python definitions;
- eight I/O-probe inputs used only for gradients and activations;
- sixteen disjoint evaluation inputs used only for accuracy.

The lookup rule is represented as an indexed permutation vector, not a list of worked
`input -> output` prompts.

## Outcome and controls

```text
gen_gain(f) = finetuned_eval_accuracy(f) - base_eval_accuracy(f)
```

Controls are the base floor, residual activation cosine, global same-versus-cross
function matching gap, identical LoRA budgets, and explicit small-model capacity
handling.

## Localization

There are seven groups per transformer layer: four attention projections and three MLP
projections. Every row records parameter count and gradient norms. The report includes
full-group cosines, a deterministic 65,536-coordinate comparison per group, and a
best contiguous four-layer module-region summary.

A single group's maximum is reported because it is a requested exploratory check, but
it is selection-biased. Mechanism evidence requires a coherent heatmap pattern that is
stable to dimension matching.

## Scale decision

The resolved aspirational identifier is `allenai/Olmo-3-1025-7B`. Hugging Face
safetensors metadata at commit `a81bae42db3975be1671e27b9c9a56da1a9f980f` reports
7,298,011,136 parameters. Bfloat16 weights plus full-network gradients have a 27.2 GiB
lower bound, already above a 24 GB 4090 before activations and allocator temporaries.
The proof-of-life therefore uses the 1B-family model without attempting the guaranteed
7B OOM path.

That bound applies to materializing full-parameter gradients in the earlier pilot. The
paper-direction mechanism probe freezes the model, differentiates only through activation
inputs, and forms projection-weight sketches from local inputs and output gradients without
allocating `.grad` for 7B parameters. It can therefore compare the 7B OLMo-2 and OLMo-3
Instruct checkpoints on the same batch-64 data contract within 24 GiB of VRAM.

## Interpretation rule

Spearman correlations are descriptive over seven functions. If gains are degenerate,
the verdict is capacity-limited inconclusive, not evidence against the hypothesis. A
mechanism-positive read additionally requires the primary gradient association to beat
the activation baseline.
