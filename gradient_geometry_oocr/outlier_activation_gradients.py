"""Per-example robustness diagnostics for vector-valued activation gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped

from gradient_geometry_oocr.activation_gradients import (
    INTERFACES,
    ActivationGradientCollector,
    GradientTensor,
)
from gradient_geometry_oocr.data import TokenizedExample, collate_examples
from gradient_geometry_oocr.outlier_gradients import _robust_sample_sums
from gradient_geometry_oocr.paper_replication import assistant_loss_sum

SampleVectors = Float[t.Tensor, "batch hidden"]
GradientVector = Float[t.Tensor, "hidden"]

ACTIVATION_OUTLIER_MASKS = ("all_tokens", "target_predictors")
ACTIVATION_OUTLIER_VARIANTS = (
    "raw",
    "drop_top1_per_autograd_step",
    "sample_clip_2x_median",
    "sample_clip_5x_median",
)


@beartype
@dataclass(frozen=True)
class OutlierActivationBatch:
    vectors: dict[str, GradientVector]
    sample_norms: dict[str, GradientVector]
    target_predictor_count: int
    all_token_count: int


@beartype
class OutlierActivationGradientCollector(ActivationGradientCollector):
    """Retain robust sample reductions in addition to the validated aggregate vectors."""

    def __init__(self, model: t.nn.Module, expected_layers: int) -> None:
        super().__init__(model, expected_layers)
        self._outlier_expected_layers = expected_layers
        self._outlier_vectors: dict[str, t.Tensor] = {}
        self._outlier_sample_norms: dict[str, t.Tensor] = {}

    @jaxtyped(typechecker=beartype)
    def set_masks(self, attention_mask: t.Tensor, labels: t.Tensor) -> None:
        super().set_masks(attention_mask, labels)
        self._outlier_vectors.clear()
        self._outlier_sample_norms.clear()

    @jaxtyped(typechecker=beartype)
    def _record(self, layer: int, interface: str, gradient: GradientTensor) -> None:
        super()._record(layer, interface, gradient)
        gradient_float = gradient.to(dtype=t.float32)
        for mask_name, mask in self._masks():
            if mask_name not in ACTIVATION_OUTLIER_MASKS:
                continue
            if mask.shape != gradient.shape[:2]:
                raise ValueError("activation-outlier mask shape mismatch")
            sample_vectors = (gradient_float * mask.unsqueeze(-1)).sum(dim=1)
            if not bool(t.isfinite(sample_vectors).all().item()):
                raise FloatingPointError("per-example activation gradient contains NaN or Inf")
            base_key = f"layer_{layer:02d}__{interface}__{mask_name}"
            if base_key in self._outlier_sample_norms:
                raise RuntimeError(f"activation-outlier hook fired twice for {base_key}")
            robust = _robust_sample_sums(sample_vectors)
            for variant, vector in robust.items():
                self._outlier_vectors[f"{base_key}::{variant}"] = vector.detach().to("cpu")
            self._outlier_sample_norms[base_key] = (
                t.linalg.vector_norm(sample_vectors, dim=1).detach().to("cpu")
            )

    @beartype
    def outlier_result(self) -> OutlierActivationBatch:
        validated = super().result()
        base_keys = {
            f"layer_{layer:02d}__{interface}__{mask}"
            for layer in range(self._outlier_expected_layers)
            for interface in INTERFACES
            for mask in ACTIVATION_OUTLIER_MASKS
        }
        expected_vectors = {
            f"{key}::{variant}"
            for key in base_keys
            for variant in ACTIVATION_OUTLIER_VARIANTS
        }
        if set(self._outlier_vectors) != expected_vectors:
            raise RuntimeError("activation-outlier vector capture is incomplete")
        if set(self._outlier_sample_norms) != base_keys:
            raise RuntimeError("activation-outlier sample-norm capture is incomplete")
        return OutlierActivationBatch(
            vectors=dict(self._outlier_vectors),
            sample_norms=dict(self._outlier_sample_norms),
            target_predictor_count=validated.target_predictor_count,
            all_token_count=validated.all_token_count,
        )


@beartype
def collect_effective_batch_outlier_activation_gradients(
    model: t.nn.Module,
    examples: tuple[TokenizedExample, ...],
    *,
    pad_token_id: int,
    expected_layers: int,
    physical_batch_size: int,
    device: str,
) -> OutlierActivationBatch:
    """Collect aggregate and per-example-robust activation gradients for one batch."""

    if not examples:
        raise ValueError("activation-outlier effective batch must be non-empty")
    if physical_batch_size <= 1 or len(examples) % physical_batch_size != 0:
        raise ValueError("activation-outlier physical batch must be a divisor larger than one")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError("activation-outlier model parameters must be frozen")
    input_ids, attention_mask, labels = collate_examples(examples, pad_token_id)
    total_targets = int(labels[:, 1:].ne(-100).sum().item())
    if total_targets <= 0:
        raise ValueError("activation-outlier batch requires target tokens")

    combined_vectors: dict[str, t.Tensor] = {}
    combined_norms: dict[str, list[t.Tensor]] = {}
    target_predictor_count = 0
    all_token_count = 0
    model.train()
    cast(Any, model).config.use_cache = False
    for start in range(0, len(examples), physical_batch_size):
        stop = start + physical_batch_size
        micro_input_ids = input_ids[start:stop].to(device)
        micro_attention = attention_mask[start:stop].to(device)
        micro_labels = labels[start:stop].to(device)
        collector = OutlierActivationGradientCollector(model, expected_layers)
        collector.install()
        try:
            collector.set_masks(micro_attention.bool(), micro_labels)
            outputs = model(
                input_ids=micro_input_ids,
                attention_mask=micro_attention,
                use_cache=False,
                return_dict=True,
            )
            loss = assistant_loss_sum(outputs.logits, micro_labels) / total_targets
            if not loss.requires_grad:
                raise RuntimeError("activation-outlier loss has no graph")
            loss.backward()
            result = collector.outlier_result()
        finally:
            collector.remove()
        for key, vector in result.vectors.items():
            if key not in combined_vectors:
                combined_vectors[key] = vector.clone()
            else:
                combined_vectors[key].add_(vector)
        for key, norms in result.sample_norms.items():
            combined_norms.setdefault(key, []).append(norms)
        target_predictor_count += result.target_predictor_count
        all_token_count += result.all_token_count
        del outputs, loss, result
        del micro_input_ids, micro_attention, micro_labels
    return OutlierActivationBatch(
        vectors=combined_vectors,
        sample_norms={key: t.cat(parts) for key, parts in combined_norms.items()},
        target_predictor_count=target_predictor_count,
        all_token_count=all_token_count,
    )


__all__ = [
    "ACTIVATION_OUTLIER_MASKS",
    "ACTIVATION_OUTLIER_VARIANTS",
    "OutlierActivationBatch",
    "OutlierActivationGradientCollector",
    "collect_effective_batch_outlier_activation_gradients",
]
