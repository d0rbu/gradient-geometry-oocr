"""Outlier-robust sketches of per-example projection-weight gradients.

The primary weight collector forms one aggregate ``delta.T @ activation`` sketch.
This module keeps the forward and backward computations unchanged, but decomposes
that matrix gradient by example before reducing it.  It therefore supports two
diagnostics that cannot be recovered from an already-summed weight gradient:

* cap or remove large per-example matrix-gradient contributions; and
* cap input-activation row norms only inside the diagnostic ``A^T G`` product.

Neither transformation changes the model forward pass or the gradient propagated
to earlier layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch as t
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

from gradient_geometry_oocr.activation_gradients import build_position_masks
from gradient_geometry_oocr.data import TokenizedExample, collate_examples
from gradient_geometry_oocr.weight_gradients import (
    WEIGHT_MODULES,
    WeightGradientGroup,
    _projection_modules,
    _rademacher_projection,
)

PositionMask = Bool[t.Tensor, "batch sequence"]
ProjectedInput = Float[t.Tensor, "batch sequence projection"]
OutputGradient = Float[t.Tensor, "batch sequence output"]
SampleSketches = Float[t.Tensor, "batch flattened"]
GradientVector = Float[t.Tensor, "flattened"]
ActivationRMS = Float[t.Tensor, "batch sequence"]

OUTLIER_MASKS = ("all_tokens", "target_predictors")
SAMPLE_CLIP_FACTORS = (2.0, 5.0)
ACTIVATION_RMS_CAPS = (1.0, 2.0, 4.0)
OUTLIER_VARIANTS = (
    "raw",
    "drop_top1_per_autograd_step",
    "sample_clip_2x_median",
    "sample_clip_5x_median",
    "activation_rms_cap_1",
    "activation_rms_cap_2",
    "activation_rms_cap_4",
)
ACTIVATION_RMS_HISTOGRAM_EDGES = (
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    3.0,
    4.0,
    8.0,
    16.0,
)


@beartype
@dataclass(frozen=True)
class OutlierWeightBatch:
    vectors: dict[str, GradientVector]
    sample_norms: dict[str, GradientVector]
    activation_rms_histograms: dict[str, t.Tensor]
    activation_rms_maxima: dict[str, float]
    target_predictor_count: int
    all_token_count: int


@jaxtyped(typechecker=beartype)
def _sample_matrix_sketches(
    projected_input: ProjectedInput,
    output_gradient: OutputGradient,
    mask: PositionMask,
) -> SampleSketches:
    """Return one flattened ``delta.T @ (activation @ R)`` sketch per example."""

    if projected_input.shape[:2] != output_gradient.shape[:2]:
        raise ValueError("projected inputs and output gradients must align by position")
    if mask.shape != projected_input.shape[:2]:
        raise ValueError("matrix-gradient sample mask must align by position")
    selected = mask.unsqueeze(-1)
    inputs = projected_input * selected
    outputs = output_gradient * selected
    sketches = t.einsum("bso,bsr->bor", outputs, inputs).flatten(start_dim=1)
    if not bool(t.isfinite(sketches).all().item()):
        raise FloatingPointError("per-example matrix-gradient sketch contains NaN or Inf")
    return sketches


@jaxtyped(typechecker=beartype)
def _robust_sample_sums(sample_sketches: SampleSketches) -> dict[str, GradientVector]:
    """Reduce per-example sketches with explicit, direction-changing robust rules."""

    if sample_sketches.shape[0] < 2 or sample_sketches.shape[1] <= 0:
        raise ValueError("robust sample reduction requires at least two non-empty sketches")
    norms = t.linalg.vector_norm(sample_sketches, dim=1)
    if not bool(t.isfinite(norms).all().item()):
        raise FloatingPointError("sample matrix-gradient norms contain NaN or Inf")
    nonzero = norms[norms > 0.0]
    if nonzero.numel() == 0:
        raise ValueError("robust sample reduction requires a nonzero sketch")
    median = t.median(nonzero)
    top_index = int(t.argmax(norms).item())
    keep = t.ones(sample_sketches.shape[0], dtype=t.bool, device=sample_sketches.device)
    keep[top_index] = False
    reduced: dict[str, t.Tensor] = {
        "raw": sample_sketches.sum(dim=0),
        "drop_top1_per_autograd_step": sample_sketches[keep].sum(dim=0),
    }
    for factor in SAMPLE_CLIP_FACTORS:
        cap = median * factor
        scale = t.clamp(cap / norms.clamp_min(t.finfo(norms.dtype).tiny), max=1.0)
        name = f"sample_clip_{factor:g}x_median"
        reduced[name] = (sample_sketches * scale.unsqueeze(1)).sum(dim=0)
    return dict(reduced)


@jaxtyped(typechecker=beartype)
def _activation_rms_scale(
    activation_rms: ActivationRMS,
    cap: float,
) -> ActivationRMS:
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError("activation RMS cap must be finite and positive")
    if not bool(t.isfinite(activation_rms).all().item()) or bool((activation_rms < 0).any().item()):
        raise FloatingPointError("activation RMS values must be finite and nonnegative")
    denominator = activation_rms.clamp_min(t.finfo(activation_rms.dtype).tiny)
    return t.clamp(cap / denominator, max=1.0)


@jaxtyped(typechecker=beartype)
def _activation_rms_histogram(
    activation_rms: ActivationRMS,
    mask: PositionMask,
) -> t.Tensor:
    if activation_rms.shape != mask.shape:
        raise ValueError("activation RMS histogram mask must align by position")
    selected = activation_rms[mask]
    if selected.numel() == 0:
        raise ValueError("activation RMS histogram requires selected positions")
    edges = t.tensor(
        ACTIVATION_RMS_HISTOGRAM_EDGES,
        dtype=selected.dtype,
        device=selected.device,
    )
    # bucketize returns len(edges) for the open-ended final bin.
    return t.bincount(t.bucketize(selected, edges), minlength=len(edges) + 1).to("cpu")


@beartype
class OutlierWeightGradientCollector:
    """Capture raw and robust per-example projection-weight gradient sketches."""

    def __init__(
        self,
        model: t.nn.Module,
        expected_layers: int,
        *,
        projection_width: int,
        seed: int,
    ) -> None:
        if projection_width <= 0 or seed < 0:
            raise ValueError("outlier sketching requires a positive width and seed")
        raw_entries = _projection_modules(model, expected_layers)
        module_order = {module: index for index, module in enumerate(WEIGHT_MODULES)}
        self._entries: list[tuple[WeightGradientGroup, t.nn.Module, t.Tensor]] = []
        for raw_group, module in raw_entries:
            salt = raw_group.layer * len(WEIGHT_MODULES) + module_order[raw_group.module]
            projection = _rademacher_projection(
                raw_group.input_dimension,
                projection_width,
                seed + salt,
            )
            weight = cast(t.nn.Parameter, module.weight)
            group = WeightGradientGroup(
                layer=raw_group.layer,
                module=raw_group.module,
                interface=raw_group.interface,
                input_dimension=raw_group.input_dimension,
                output_dimension=raw_group.output_dimension,
                projection_width=int(projection.shape[1]),
            )
            self._entries.append((group, module, projection.to(weight.device)))
        self._handles: list[Any] = []
        self._position_masks: dict[str, t.Tensor] = {}
        self._projected_inputs: dict[str, t.Tensor] = {}
        self._activation_rms: dict[str, t.Tensor] = {}
        self._vectors: dict[str, t.Tensor] = {}
        self._sample_norms: dict[str, t.Tensor] = {}
        self._activation_histograms: dict[str, t.Tensor] = {}
        self._activation_maxima: dict[str, float] = {}

    @property
    def groups(self) -> tuple[WeightGradientGroup, ...]:
        return tuple(group for group, _module, _projection in self._entries)

    @beartype
    def install(self) -> None:
        if self._handles:
            raise RuntimeError("outlier weight-gradient hooks are already installed")
        for group, module, projection in self._entries:
            self._handles.append(
                module.register_forward_hook(self._forward_hook(group, projection))
            )
            self._handles.append(module.register_full_backward_hook(self._backward_hook(group)))

    @beartype
    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._projected_inputs.clear()
        self._activation_rms.clear()

    @jaxtyped(typechecker=beartype)
    def set_masks(self, attention_mask: PositionMask, labels: t.Tensor) -> None:
        masks = build_position_masks(attention_mask, labels)
        self._position_masks = {name: masks[name] for name in OUTLIER_MASKS}
        self._projected_inputs.clear()
        self._activation_rms.clear()
        self._vectors.clear()
        self._sample_norms.clear()
        self._activation_histograms.clear()
        self._activation_maxima.clear()

    @beartype
    def _forward_hook(self, group: WeightGradientGroup, projection: t.Tensor) -> Any:
        def hook(
            _module: t.nn.Module,
            inputs: tuple[t.Tensor, ...],
            _output: t.Tensor,
        ) -> None:
            if not inputs or inputs[0].ndim != 3:
                raise RuntimeError(f"{group.vector_stem} input must be batch x sequence x hidden")
            values = inputs[0].to(dtype=t.float32).detach()
            self._projected_inputs[group.vector_stem] = values.matmul(projection)
            self._activation_rms[group.vector_stem] = (
                t.linalg.vector_norm(values, dim=-1) / group.input_dimension**0.5
            )

        return hook

    @beartype
    def _backward_hook(self, group: WeightGradientGroup) -> Any:
        def hook(
            _module: t.nn.Module,
            _grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            projected = self._projected_inputs.pop(group.vector_stem, None)
            activation_rms = self._activation_rms.pop(group.vector_stem, None)
            if projected is None or activation_rms is None:
                raise RuntimeError(f"{group.vector_stem} has no captured forward input")
            if not grad_output or grad_output[0] is None or grad_output[0].ndim != 3:
                raise RuntimeError(f"{group.vector_stem} has no matrix-valued output gradient")
            output_gradient = grad_output[0].detach().to(dtype=t.float32)
            for mask_name in OUTLIER_MASKS:
                mask = self._position_masks.get(mask_name)
                if mask is None:
                    raise RuntimeError("outlier position masks must be set before backward")
                base_key = f"{group.vector_stem}__{mask_name}"
                sample_sketches = _sample_matrix_sketches(projected, output_gradient, mask)
                robust = _robust_sample_sums(sample_sketches)
                for variant, vector in robust.items():
                    self._vectors[f"{base_key}::{variant}"] = vector.detach().to("cpu")
                self._sample_norms[base_key] = (
                    t.linalg.vector_norm(sample_sketches, dim=1).detach().to("cpu")
                )
                self._activation_histograms[base_key] = _activation_rms_histogram(
                    activation_rms, mask
                )
                self._activation_maxima[base_key] = float(activation_rms[mask].max().item())
                for cap in ACTIVATION_RMS_CAPS:
                    scale = _activation_rms_scale(activation_rms, cap)
                    capped_samples = _sample_matrix_sketches(
                        projected * scale.unsqueeze(-1),
                        output_gradient,
                        mask,
                    )
                    variant = f"activation_rms_cap_{cap:g}"
                    self._vectors[f"{base_key}::{variant}"] = (
                        capped_samples.sum(dim=0).detach().to("cpu")
                    )

        return hook

    @beartype
    def result(self) -> OutlierWeightBatch:
        if self._projected_inputs or self._activation_rms:
            raise RuntimeError("outlier weight-gradient backward left captured inputs pending")
        base_keys = {
            f"{group.vector_stem}__{mask}" for group in self.groups for mask in OUTLIER_MASKS
        }
        expected_vectors = {
            f"{base_key}::{variant}" for base_key in base_keys for variant in OUTLIER_VARIANTS
        }
        if set(self._vectors) != expected_vectors:
            raise RuntimeError("outlier weight-gradient vector capture is incomplete")
        if set(self._sample_norms) != base_keys:
            raise RuntimeError("outlier sample-norm capture is incomplete")
        if (
            set(self._activation_histograms) != base_keys
            or set(self._activation_maxima) != base_keys
        ):
            raise RuntimeError("outlier activation-norm capture is incomplete")
        return OutlierWeightBatch(
            vectors=dict(self._vectors),
            sample_norms=dict(self._sample_norms),
            activation_rms_histograms=dict(self._activation_histograms),
            activation_rms_maxima=dict(self._activation_maxima),
            target_predictor_count=int(self._position_masks["target_predictors"].sum().item()),
            all_token_count=int(self._position_masks["all_tokens"].sum().item()),
        )


@beartype
def collect_effective_batch_outlier_weight_gradients(
    model: t.nn.Module,
    examples: tuple[TokenizedExample, ...],
    *,
    pad_token_id: int,
    expected_layers: int,
    physical_batch_size: int,
    projection_width: int,
    sample_seed: int,
    device: str,
) -> OutlierWeightBatch:
    """Collect raw and outlier-robust sketches for one effective batch."""

    if not examples:
        raise ValueError("outlier effective batch must be non-empty")
    if physical_batch_size <= 1 or len(examples) % physical_batch_size != 0:
        raise ValueError("outlier physical batch must be a divisor larger than one")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError("outlier weight-gradient model parameters must be frozen")
    input_ids, attention_mask, labels = collate_examples(examples, pad_token_id)
    total_targets = int(labels[:, 1:].ne(-100).sum().item())
    if total_targets <= 0:
        raise ValueError("outlier effective batch requires target tokens")

    combined_vectors: dict[str, t.Tensor] = {}
    combined_norms: dict[str, list[t.Tensor]] = {}
    combined_histograms: dict[str, t.Tensor] = {}
    combined_maxima: dict[str, float] = {}
    target_predictor_count = 0
    all_token_count = 0
    model.train()
    cast(Any, model).config.use_cache = False
    collector = OutlierWeightGradientCollector(
        model,
        expected_layers,
        projection_width=projection_width,
        seed=sample_seed,
    )
    collector.install()
    try:
        for start in range(0, len(examples), physical_batch_size):
            stop = start + physical_batch_size
            micro_input_ids = input_ids[start:stop].to(device)
            micro_attention = attention_mask[start:stop].to(device)
            micro_labels = labels[start:stop].to(device)
            collector.set_masks(micro_attention.bool(), micro_labels)
            outputs = model(
                input_ids=micro_input_ids,
                attention_mask=micro_attention,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits
            shifted_logits = logits[:, :-1, :].contiguous().to(dtype=t.float32)
            shifted_labels = micro_labels[:, 1:].contiguous()
            loss = (
                t.nn.functional.cross_entropy(
                    shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                    shifted_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                / total_targets
            )
            if not loss.requires_grad:
                raise RuntimeError("outlier weight-gradient loss has no graph")
            loss.backward()
            result = collector.result()
            for key, vector in result.vectors.items():
                if key not in combined_vectors:
                    combined_vectors[key] = vector.clone()
                else:
                    combined_vectors[key].add_(vector)
            for key, norms in result.sample_norms.items():
                combined_norms.setdefault(key, []).append(norms)
            for key, histogram in result.activation_rms_histograms.items():
                if key not in combined_histograms:
                    combined_histograms[key] = histogram.clone()
                else:
                    combined_histograms[key].add_(histogram)
            for key, maximum in result.activation_rms_maxima.items():
                combined_maxima[key] = max(combined_maxima.get(key, 0.0), maximum)
            target_predictor_count += result.target_predictor_count
            all_token_count += result.all_token_count
            del outputs, logits, shifted_logits, shifted_labels, loss, result
            del micro_input_ids, micro_attention, micro_labels
    finally:
        collector.remove()
    sample_norms = {key: t.cat(parts) for key, parts in combined_norms.items()}
    return OutlierWeightBatch(
        vectors=combined_vectors,
        sample_norms=sample_norms,
        activation_rms_histograms=combined_histograms,
        activation_rms_maxima=combined_maxima,
        target_predictor_count=target_predictor_count,
        all_token_count=all_token_count,
    )


__all__ = [
    "ACTIVATION_RMS_CAPS",
    "ACTIVATION_RMS_HISTOGRAM_EDGES",
    "OUTLIER_MASKS",
    "OUTLIER_VARIANTS",
    "OutlierWeightBatch",
    "OutlierWeightGradientCollector",
    "collect_effective_batch_outlier_weight_gradients",
]
