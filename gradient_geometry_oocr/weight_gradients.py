"""One-sided sketches of OLMo projection-weight gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch as t
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

from gradient_geometry_oocr.activation_gradients import (
    MASKS,
    build_position_masks,
    masked_causal_cross_entropy,
)
from gradient_geometry_oocr.data import TokenizedExample, collate_examples

PositionMask = Bool[t.Tensor, "batch sequence"]
GradientTensor = Float[t.Tensor, "batch sequence hidden"]
GradientVector = Float[t.Tensor, "sample"]
ProjectionMatrix = Float[t.Tensor, "input projection"]

WEIGHT_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
WEIGHT_INTERFACES = tuple(f"weight_{module}" for module in WEIGHT_MODULES)
WEIGHT_STORED_MASKS = (
    "target_predictors",
    "prefix_tokens",
    "first_four_tokens",
)


@beartype
@dataclass(frozen=True)
class WeightGradientGroup:
    layer: int
    module: str
    interface: str
    input_dimension: int
    output_dimension: int
    projection_width: int

    @property
    def vector_stem(self) -> str:
        return f"layer_{self.layer:02d}__{self.interface}"

    @property
    def parameter_count(self) -> int:
        return self.input_dimension * self.output_dimension

    @property
    def sketch_count(self) -> int:
        return self.output_dimension * self.projection_width

    @property
    def compression_ratio(self) -> float:
        return self.parameter_count / self.sketch_count


@beartype
@dataclass(frozen=True)
class WeightGradientBatch:
    vectors: dict[str, GradientVector]
    all_token_count: int
    target_predictor_count: int
    first_four_token_count: int


@jaxtyped(typechecker=beartype)
def _rademacher_projection(size: int, width: int, seed: int) -> ProjectionMatrix:
    if size <= 0 or width <= 0 or seed < 0:
        raise ValueError("weight-gradient sketches require positive sizes and a non-negative seed")
    selected = min(size, width)
    if selected == size:
        return t.eye(size, dtype=t.float32)
    generator = t.Generator(device="cpu")
    generator.manual_seed(seed)
    signs = t.randint(0, 2, (size, selected), generator=generator, dtype=t.int8)
    return signs.to(dtype=t.float32).mul_(2).sub_(1).div_(selected**0.5)


@beartype
def _projection_modules(
    model: t.nn.Module,
    expected_layers: int,
) -> tuple[tuple[WeightGradientGroup, t.nn.Module], ...]:
    if expected_layers <= 0:
        raise ValueError("weight-gradient layer count must be positive")
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, t.nn.ModuleList) or len(layers) != expected_layers:
        raise ValueError("model must expose the expected model.layers ModuleList")
    entries: list[tuple[WeightGradientGroup, t.nn.Module]] = []
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if not isinstance(attention, t.nn.Module) or not isinstance(mlp, t.nn.Module):
            raise ValueError(f"layer {layer_index} lacks self_attn or mlp")
        for module_name in WEIGHT_MODULES:
            parent = attention if module_name in WEIGHT_MODULES[:4] else mlp
            module = getattr(parent, module_name, None)
            weight = getattr(module, "weight", None)
            if not isinstance(module, t.nn.Module) or not isinstance(weight, t.nn.Parameter):
                raise ValueError(f"layer {layer_index} lacks projection {module_name}")
            if weight.ndim != 2:
                raise ValueError(f"layer {layer_index}/{module_name} weight must be a matrix")
            entries.append(
                (
                    WeightGradientGroup(
                        layer=layer_index,
                        module=module_name,
                        interface=f"weight_{module_name}",
                        input_dimension=int(weight.shape[1]),
                        output_dimension=int(weight.shape[0]),
                        projection_width=0,
                    ),
                    module,
                )
            )
    return tuple(entries)


@beartype
class WeightGradientCollector:
    """Capture a one-sided random projection of every projection-weight gradient.

    For a linear projection with input ``x`` and output-gradient ``delta``, the
    weight gradient is ``delta.T @ x``. Multiplying the input by a fixed
    Rademacher projection gives ``(delta.T @ x) @ R`` without materializing the
    full matrix. Every output row is retained. Frobenius dots and squared norms
    of the sketch are unbiased estimators of their full-matrix counterparts.
    """

    def __init__(
        self,
        model: t.nn.Module,
        expected_layers: int,
        *,
        projection_width: int,
        seed: int,
    ) -> None:
        if projection_width <= 0 or seed < 0:
            raise ValueError("weight-gradient sketching requires a positive width and seed")
        raw_entries = _projection_modules(model, expected_layers)
        self._entries: list[tuple[WeightGradientGroup, t.nn.Module, t.Tensor]] = []
        module_order = {module: index for index, module in enumerate(WEIGHT_MODULES)}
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
            self._entries.append(
                (
                    group,
                    module,
                    projection.to(weight.device),
                )
            )
        self._expected_layers = expected_layers
        self._model = model
        self._projection_width = projection_width
        self._seed = seed
        self._handles: list[Any] = []
        self._position_masks: dict[str, t.Tensor] = {}
        self._projected_inputs: dict[str, t.Tensor] = {}
        self._vectors: dict[str, t.Tensor] = {}

    @property
    def groups(self) -> tuple[WeightGradientGroup, ...]:
        return tuple(group for group, _module, _projection in self._entries)

    @beartype
    def validate_reuse(
        self,
        model: t.nn.Module,
        expected_layers: int,
        projection_width: int,
        seed: int,
    ) -> None:
        """Fail loudly if a fixed sketch collector is reused for another contract."""

        if model is not self._model:
            raise ValueError("weight-gradient collector belongs to a different model")
        if expected_layers != self._expected_layers:
            raise ValueError("weight-gradient collector layer count differs")
        if projection_width != self._projection_width:
            raise ValueError("weight-gradient collector projection width differs")
        if seed != self._seed:
            raise ValueError("weight-gradient collector seed differs")
        if self._handles:
            raise RuntimeError("weight-gradient collector is already in use")

    @beartype
    def install(self) -> None:
        if self._handles:
            raise RuntimeError("weight-gradient hooks are already installed")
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
        self._vectors.clear()
        self._position_masks.clear()

    @jaxtyped(typechecker=beartype)
    def set_masks(self, attention_mask: PositionMask, labels: t.Tensor) -> None:
        self._position_masks = build_position_masks(attention_mask, labels)
        self._projected_inputs.clear()
        self._vectors.clear()

    @beartype
    def _masks(self) -> tuple[tuple[str, t.Tensor], ...]:
        if set(self._position_masks) != set(MASKS):
            raise RuntimeError("weight-gradient masks must be set before backward")
        return (
            ("target_predictors", self._position_masks["target_predictors"]),
            ("prefix_tokens", self._position_masks["prefix_tokens"]),
            ("first_four_tokens", self._position_masks["first_four_tokens"]),
        )

    @beartype
    def _forward_hook(self, group: WeightGradientGroup, projection: t.Tensor) -> Any:
        def hook(
            _module: t.nn.Module,
            inputs: tuple[t.Tensor, ...],
            _output: t.Tensor,
        ) -> None:
            if not inputs or inputs[0].ndim != 3:
                raise RuntimeError(f"{group.vector_stem} input must be batch × sequence × hidden")
            self._projected_inputs[group.vector_stem] = (
                inputs[0].to(dtype=t.float32).matmul(projection).detach()
            )

        return hook

    @beartype
    def _backward_hook(self, group: WeightGradientGroup) -> Any:
        def hook(
            _module: t.nn.Module,
            _grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            projected_input = self._projected_inputs.pop(group.vector_stem, None)
            if projected_input is None:
                raise RuntimeError(f"{group.vector_stem} has no projected forward input")
            if not grad_output or grad_output[0] is None or grad_output[0].ndim != 3:
                raise RuntimeError(f"{group.vector_stem} has no matrix-valued output gradient")
            output_gradient = grad_output[0].detach()
            if projected_input.shape[:2] != output_gradient.shape[:2]:
                raise RuntimeError(f"{group.vector_stem} projected input/output positions differ")
            partials: dict[str, t.Tensor] = {}
            for mask_name, mask in self._masks():
                if mask.shape != projected_input.shape[:2]:
                    raise RuntimeError(f"{group.vector_stem} position mask shape mismatch")
                input_rows = projected_input[mask].to(dtype=t.float32)
                output_rows = output_gradient[mask].to(dtype=t.float32)
                matrix = output_rows.transpose(0, 1) @ input_rows
                partials[mask_name] = matrix.detach().reshape(-1)
            for mask_name in WEIGHT_STORED_MASKS:
                key = f"{group.vector_stem}__{mask_name}"
                if key in self._vectors:
                    raise RuntimeError(f"weight-gradient hook fired twice for {key}")
                self._vectors[key] = partials[mask_name]

        return hook

    @beartype
    def result(self) -> WeightGradientBatch:
        if self._projected_inputs:
            raise RuntimeError(
                f"weight-gradient backward did not consume {sorted(self._projected_inputs)}"
            )
        expected_keys = {
            f"{group.vector_stem}__{mask}"
            for group in self.groups
            for mask in WEIGHT_STORED_MASKS
        }
        if set(self._vectors) != expected_keys:
            raise RuntimeError(
                "weight-gradient capture incomplete; "
                f"missing={sorted(expected_keys - set(self._vectors))} "
                f"unexpected={sorted(set(self._vectors) - expected_keys)}"
            )
        ordered_keys = tuple(
            f"{group.vector_stem}__{mask}"
            for group in self.groups
            for mask in WEIGHT_STORED_MASKS
        )
        vector_lengths = tuple(int(self._vectors[key].numel()) for key in ordered_keys)
        flat_vector = t.cat(tuple(self._vectors[key] for key in ordered_keys))
        if not bool(t.isfinite(flat_vector).all().item()):
            for key in ordered_keys:
                if not bool(t.isfinite(self._vectors[key]).all().item()):
                    raise FloatingPointError(
                        f"weight-gradient sketch contains NaN or Inf: {key}"
                    )
            raise FloatingPointError("weight-gradient sketch contains unidentified NaN or Inf")
        cpu_vector = flat_vector.to("cpu")
        vectors: dict[str, t.Tensor] = {}
        offset = 0
        for key, length in zip(ordered_keys, vector_lengths, strict=True):
            vectors[key] = cpu_vector[offset : offset + length]
            offset += length
        if offset != int(cpu_vector.numel()):
            raise RuntimeError("weight-gradient batched offload did not consume every coordinate")
        if set(self._position_masks) != set(MASKS):
            raise RuntimeError("weight-gradient masks are unavailable")
        return WeightGradientBatch(
            vectors=vectors,
            all_token_count=int(self._position_masks["all_tokens"].sum().item()),
            target_predictor_count=int(self._position_masks["target_predictors"].sum().item()),
            first_four_token_count=int(self._position_masks["first_four_tokens"].sum().item()),
        )


@beartype
def collect_effective_batch_weight_gradients(
    model: t.nn.Module,
    examples: tuple[TokenizedExample, ...],
    *,
    pad_token_id: int,
    expected_layers: int,
    physical_batch_size: int,
    projection_width: int,
    sample_seed: int,
    device: str,
    collector: WeightGradientCollector | None = None,
) -> WeightGradientBatch:
    """Collect one-sided matrix-gradient sketches for one effective-batch objective."""

    if not examples:
        raise ValueError("weight-gradient effective batch must be non-empty")
    if physical_batch_size <= 0 or len(examples) % physical_batch_size != 0:
        raise ValueError("physical batch size must be a positive divisor of the effective batch")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError("weight-gradient model parameters must be frozen")

    input_ids, attention_mask, labels = collate_examples(examples, pad_token_id)
    total_targets = int(labels[:, 1:].ne(-100).sum().item())
    if total_targets <= 0:
        raise ValueError("weight-gradient effective batch requires causal target tokens")

    combined: dict[str, t.Tensor] = {}
    all_token_count = 0
    target_predictor_count = 0
    first_four_token_count = 0
    model.train()
    cast(Any, model).config.use_cache = False
    if collector is None:
        active_collector = WeightGradientCollector(
            model,
            expected_layers,
            projection_width=projection_width,
            seed=sample_seed,
        )
    else:
        collector.validate_reuse(model, expected_layers, projection_width, sample_seed)
        active_collector = collector
    active_collector.install()
    try:
        for start in range(0, len(examples), physical_batch_size):
            stop = start + physical_batch_size
            micro_input_ids = input_ids[start:stop].to(device)
            micro_attention = attention_mask[start:stop].to(device)
            micro_labels = labels[start:stop].to(device)
            active_collector.set_masks(micro_attention.bool(), micro_labels)
            outputs = model(
                input_ids=micro_input_ids,
                attention_mask=micro_attention,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits
            loss = masked_causal_cross_entropy(logits, micro_labels, total_targets)
            if not loss.requires_grad:
                raise RuntimeError("weight-gradient loss has no graph")
            loss.backward()
            result = active_collector.result()
            for key, vector in result.vectors.items():
                if key not in combined:
                    combined[key] = vector.clone()
                else:
                    combined[key].add_(vector)
            all_token_count += result.all_token_count
            target_predictor_count += result.target_predictor_count
            first_four_token_count += result.first_four_token_count
            del outputs, logits, loss, result
            del micro_input_ids, micro_attention, micro_labels
    finally:
        active_collector.remove()

    for group in active_collector.groups:
        all_key = f"{group.vector_stem}__all_tokens"
        target_key = f"{group.vector_stem}__target_predictors"
        prefix_key = f"{group.vector_stem}__prefix_tokens"
        all_vector = combined[target_key] + combined[prefix_key]
        if not bool(t.isfinite(all_vector).all().item()):
            raise FloatingPointError(f"derived weight-gradient sketch contains NaN or Inf: {all_key}")
        combined[all_key] = all_vector

    return WeightGradientBatch(
        vectors=combined,
        all_token_count=all_token_count,
        target_predictor_count=target_predictor_count,
        first_four_token_count=first_four_token_count,
    )


__all__ = [
    "WEIGHT_INTERFACES",
    "WEIGHT_MODULES",
    "WeightGradientBatch",
    "WeightGradientCollector",
    "WeightGradientGroup",
    "collect_effective_batch_weight_gradients",
]
