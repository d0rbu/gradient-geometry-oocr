"""Vector-valued backward signals at OLMo MLP/residual interfaces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch as t
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

from gradient_geometry_oocr.data import TokenizedExample, collate_examples

PositionMask = Bool[t.Tensor, "batch sequence"]
GradientTensor = Float[t.Tensor, "batch sequence hidden"]
GradientVector = Float[t.Tensor, "hidden"]
CausalLogits = Float[t.Tensor, "batch sequence vocabulary"]
ScalarFloat = Float[t.Tensor, ""]
DecoderLayout = Literal["post_branch_norm", "pre_branch_norm"]

MLP_RESIDUAL_INTERFACES = (
    "mlp_input_total",
    "mlp_output",
    "gate_back_to_residual",
    "up_back_to_residual",
)
MLP_INTERMEDIATE_INTERFACES = (
    "mlp_hidden_product",
    "gate_activation",
    "gate_preactivation",
    "up_preactivation",
)
RESIDUAL_STREAM_INTERFACES = (
    "residual_before_attention",
    "residual_between_attention_mlp",
    "residual_after_mlp",
)
ATTENTION_INTERFACES = (
    "attention_input_total",
    "attention_output",
    "attention_context",
    "query_back_to_residual",
    "key_back_to_residual",
    "value_back_to_residual",
    "query_preactivation",
    "key_preactivation",
    "value_preactivation",
)
INTERFACES = (
    RESIDUAL_STREAM_INTERFACES
    + MLP_RESIDUAL_INTERFACES
    + MLP_INTERMEDIATE_INTERFACES
    + ATTENTION_INTERFACES
)
MASKS = ("all_tokens", "target_predictors", "prefix_tokens", "first_four_tokens")


@beartype
@dataclass(frozen=True)
class ActivationGradientBatch:
    vectors: dict[str, GradientVector]
    squared_energies: dict[str, float]
    all_token_count: int
    target_predictor_count: int
    first_four_token_count: int


@jaxtyped(typechecker=beartype)
def build_position_masks(
    attention_mask: PositionMask,
    labels: t.Tensor,
) -> dict[str, PositionMask]:
    """Build the shared, explicitly overlapping token-position selections."""

    if labels.shape != attention_mask.shape:
        raise ValueError("gradient labels and attention mask must align")
    if attention_mask.dtype != t.bool:
        raise TypeError("gradient attention mask must be boolean")
    predictor = t.zeros_like(attention_mask)
    predictor[:, :-1] = labels[:, 1:].ne(-100)
    if bool((predictor & ~attention_mask).any().item()):
        raise ValueError("gradient target predictors must be non-padding positions")
    if int(predictor.sum().item()) <= 0:
        raise ValueError("gradient batch requires target predictors")
    nonpadding_ordinal = attention_mask.to(dtype=t.int64).cumsum(dim=1)
    first_four = attention_mask & nonpadding_ordinal.le(4)
    return {
        "all_tokens": attention_mask,
        "target_predictors": predictor,
        "prefix_tokens": attention_mask & ~predictor,
        "first_four_tokens": first_four,
    }


@jaxtyped(typechecker=beartype)
def masked_causal_cross_entropy(
    logits: CausalLogits,
    labels: t.Tensor,
    total_targets: int,
) -> ScalarFloat:
    """Evaluate only labeled causal rows, with a shared effective-batch denominator."""

    if labels.shape != logits.shape[:2]:
        raise ValueError("causal loss labels and logits must align")
    if total_targets <= 0:
        raise ValueError("causal loss target denominator must be positive")
    shifted_labels = labels[:, 1:]
    selected = shifted_labels.ne(-100)
    selected_count = int(selected.sum().item())
    if selected_count <= 0 or selected_count > total_targets:
        raise ValueError("causal microbatch must contain targets within the shared denominator")
    selected_logits = logits[:, :-1, :][selected].to(dtype=t.float32)
    selected_labels = shifted_labels[selected]
    loss = t.nn.functional.cross_entropy(
        selected_logits,
        selected_labels,
        reduction="sum",
    ) / total_targets
    if not bool(t.isfinite(loss).item()):
        raise FloatingPointError("masked causal loss contains NaN or Inf")
    return loss


@beartype
class ActivationGradientCollector:
    """Capture and immediately reduce backward tensors to one-dimensional vectors.

    For a projection module, ``grad_input`` is that path's contribution flowing
    back into the shared residual-width input. For the enclosing MLP,
    ``grad_input`` is the combined gate-plus-up contribution and ``grad_output``
    is the signal entering the MLP from the post-feedforward residual path. The
    intermediate MLP rows remain at intermediate width. Attention Q/K/V rows
    include all downstream normalization, RoPE, causal-attention, and softmax
    derivatives available through the configured attention implementation.
    """

    def __init__(self, model: t.nn.Module, expected_layers: int) -> None:
        if expected_layers <= 0:
            raise ValueError("activation-gradient layer count must be positive")
        layers = getattr(getattr(model, "model", None), "layers", None)
        if not isinstance(layers, t.nn.ModuleList) or len(layers) != expected_layers:
            raise ValueError("model must expose the expected model.layers ModuleList")
        self._layers = layers
        self._expected_layers = expected_layers
        post_branch_norm = all(
            isinstance(getattr(layer, "post_feedforward_layernorm", None), t.nn.Module)
            for layer in layers
        )
        pre_branch_norm = all(
            isinstance(getattr(layer, "input_layernorm", None), t.nn.Module)
            and isinstance(getattr(layer, "post_attention_layernorm", None), t.nn.Module)
            and not isinstance(getattr(layer, "post_feedforward_layernorm", None), t.nn.Module)
            for layer in layers
        )
        if post_branch_norm == pre_branch_norm:
            raise ValueError(
                "decoder layers must consistently expose either post-branch or pre-branch norms"
            )
        self._decoder_layout: DecoderLayout = (
            "post_branch_norm" if post_branch_norm else "pre_branch_norm"
        )
        self._handles: list[Any] = []
        self._position_masks: dict[str, t.Tensor] = {}
        self._vectors: dict[str, t.Tensor] = {}
        self._squared_energies: dict[str, float] = {}
        self._checks: dict[str, t.Tensor] = {}
        self._pending_between_layers: set[int] = set()
        self._pending_attention_paths: dict[int, tuple[t.Tensor, int]] = {}
        self._pending_pre_norm_mlp_paths: dict[int, t.Tensor] = {}

    @property
    def decoder_layout(self) -> DecoderLayout:
        return self._decoder_layout

    @beartype
    def install(self) -> None:
        if self._handles:
            raise RuntimeError("activation-gradient hooks are already installed")
        for layer_index, layer in enumerate(self._layers):
            mlp = getattr(layer, "mlp", None)
            if not isinstance(mlp, t.nn.Module):
                raise ValueError(f"layer {layer_index} does not expose an MLP")
            gate = getattr(mlp, "gate_proj", None)
            up = getattr(mlp, "up_proj", None)
            down = getattr(mlp, "down_proj", None)
            activation = getattr(mlp, "act_fn", None)
            if not all(isinstance(module, t.nn.Module) for module in (gate, up, down, activation)):
                raise ValueError(
                    f"layer {layer_index} MLP lacks gate/up/down projections or activation"
                )
            attention = getattr(layer, "self_attn", None)
            if not isinstance(attention, t.nn.Module):
                raise ValueError(f"layer {layer_index} does not expose self_attn")
            post_attention_norm = getattr(layer, "post_attention_layernorm", None)
            if not isinstance(post_attention_norm, t.nn.Module):
                raise ValueError(f"layer {layer_index} lacks post_attention_layernorm")
            query = getattr(attention, "q_proj", None)
            key = getattr(attention, "k_proj", None)
            value = getattr(attention, "v_proj", None)
            output = getattr(attention, "o_proj", None)
            if not all(isinstance(module, t.nn.Module) for module in (query, key, value, output)):
                raise ValueError(f"layer {layer_index} attention lacks Q/K/V/output projections")
            self._handles.append(layer.register_full_backward_hook(self._layer_hook(layer_index)))
            if self._decoder_layout == "post_branch_norm":
                post_feedforward_norm = getattr(layer, "post_feedforward_layernorm", None)
                if not isinstance(post_feedforward_norm, t.nn.Module):
                    raise ValueError(f"layer {layer_index} lacks post_feedforward_layernorm")
                self._handles.append(
                    post_attention_norm.register_full_backward_hook(
                        self._post_norm_hook(
                            layer_index,
                            "residual_between_attention_mlp",
                            "attention_output",
                        )
                    )
                )
                self._handles.append(
                    post_feedforward_norm.register_full_backward_hook(
                        self._post_norm_hook(
                            layer_index,
                            "residual_after_mlp",
                            "mlp_output",
                        )
                    )
                )
            else:
                input_norm = getattr(layer, "input_layernorm", None)
                if not isinstance(input_norm, t.nn.Module):
                    raise ValueError(f"layer {layer_index} lacks input_layernorm")
                self._handles.append(
                    input_norm.register_full_backward_hook(
                        self._pre_norm_attention_hook(layer_index)
                    )
                )
                self._handles.append(
                    post_attention_norm.register_full_backward_hook(
                        self._pre_norm_mlp_hook(layer_index)
                    )
                )
            self._handles.append(mlp.register_full_backward_hook(self._mlp_hook(layer_index)))
            self._handles.append(
                cast(t.nn.Module, gate).register_full_backward_hook(
                    self._projection_hook(layer_index, "gate_back_to_residual", None)
                )
            )
            self._handles.append(
                cast(t.nn.Module, up).register_full_backward_hook(
                    self._projection_hook(layer_index, "up_back_to_residual", "up_preactivation")
                )
            )
            self._handles.append(
                cast(t.nn.Module, down).register_full_backward_hook(
                    self._projection_hook(layer_index, "mlp_hidden_product", None)
                )
            )
            self._handles.append(
                cast(t.nn.Module, activation).register_full_backward_hook(
                    self._projection_hook(layer_index, "gate_preactivation", "gate_activation")
                )
            )
            self._handles.append(
                cast(t.nn.Module, output).register_full_backward_hook(
                    self._projection_hook(layer_index, "attention_context", "attention_output")
                )
            )
            for projection, path_name, preactivation_name in (
                (query, "query_back_to_residual", "query_preactivation"),
                (key, "key_back_to_residual", "key_preactivation"),
                (value, "value_back_to_residual", "value_preactivation"),
            ):
                self._handles.append(
                    cast(t.nn.Module, projection).register_full_backward_hook(
                        self._projection_hook(layer_index, path_name, preactivation_name)
                    )
                )

    @beartype
    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._pending_between_layers.clear()
        self._pending_attention_paths.clear()
        self._pending_pre_norm_mlp_paths.clear()

    @jaxtyped(typechecker=beartype)
    def set_masks(self, attention_mask: PositionMask, labels: t.Tensor) -> None:
        self._position_masks = build_position_masks(attention_mask, labels)
        self._vectors.clear()
        self._squared_energies.clear()
        self._checks.clear()
        self._pending_between_layers.clear()
        self._pending_attention_paths.clear()
        self._pending_pre_norm_mlp_paths.clear()

    @beartype
    def _masks(self) -> tuple[tuple[str, t.Tensor], ...]:
        if set(self._position_masks) != set(MASKS):
            raise RuntimeError("activation-gradient masks must be set before backward")
        return tuple((name, self._position_masks[name]) for name in MASKS)

    @jaxtyped(typechecker=beartype)
    def _record(self, layer: int, interface: str, gradient: GradientTensor) -> None:
        if interface not in INTERFACES:
            raise ValueError(f"unknown activation-gradient interface: {interface}")
        if gradient.ndim != 3:
            raise ValueError("activation gradient must have batch, sequence, hidden dimensions")
        gradient_float = gradient.to(dtype=t.float32)
        for mask_name, mask in self._masks():
            if mask.shape != gradient.shape[:2]:
                raise ValueError("activation-gradient position mask shape mismatch")
            selected = gradient_float[mask]
            vector = selected.sum(dim=0).detach().to("cpu")
            squared_energy = float(selected.square().sum().item())
            if not bool(t.isfinite(vector).all().item()):
                raise FloatingPointError("activation-gradient vector contains NaN or Inf")
            if not math.isfinite(squared_energy):
                raise FloatingPointError("activation-gradient energy contains NaN or Inf")
            key = f"layer_{layer:02d}__{interface}__{mask_name}"
            if key in self._vectors:
                raise RuntimeError(f"activation-gradient hook fired twice for {key}")
            self._vectors[key] = vector
            self._squared_energies[key] = squared_energy

    @jaxtyped(typechecker=beartype)
    def _record_check(self, layer: int, name: str, gradient: GradientTensor) -> None:
        if gradient.ndim != 3:
            raise ValueError("activation-gradient check must be batch, sequence, hidden")
        gradient_float = gradient.to(dtype=t.float32)
        for mask_name, mask in self._masks():
            key = f"layer_{layer:02d}__{name}__{mask_name}"
            if key in self._checks:
                raise RuntimeError(f"activation-gradient check fired twice for {key}")
            self._checks[key] = gradient_float[mask].sum(dim=0).detach().to("cpu")

    @beartype
    def _layer_hook(self, layer: int) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError("decoder-layer input has no backward signal")
            if not grad_output or grad_output[0] is None:
                raise RuntimeError("decoder-layer output has no backward signal")
            if self._decoder_layout == "post_branch_norm":
                if layer not in self._pending_between_layers:
                    raise RuntimeError("decoder layer lacks its between-branch residual signal")
                self._pending_between_layers.remove(layer)
                self._record(layer, "residual_before_attention", grad_input[0])
                self._record_check(layer, "layer_output", grad_output[0])
            else:
                mlp_path = self._pending_pre_norm_mlp_paths.pop(layer, None)
                if mlp_path is None:
                    raise RuntimeError("pre-norm decoder layer lacks its MLP residual path")
                if mlp_path.shape != grad_output[0].shape:
                    raise RuntimeError("pre-norm MLP path and layer-output gradient differ")
                self._record(layer, "residual_before_attention", grad_input[0])
                self._record(
                    layer,
                    "residual_between_attention_mlp",
                    grad_output[0] + mlp_path,
                )
                self._record(layer, "residual_after_mlp", grad_output[0])
                self._record_check(layer, "layer_output", grad_output[0])

        return hook

    @beartype
    def _pre_norm_attention_hook(self, layer: int) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError("pre-attention norm input has no backward signal")
            if not grad_output or grad_output[0] is None:
                raise RuntimeError("pre-attention norm output has no backward signal")
            self._record_check(layer, "pre_norm_attention_residual_path", grad_input[0])
            self._record_check(layer, "pre_norm_attention_input_total", grad_output[0])

        return hook

    @beartype
    def _pre_norm_mlp_hook(self, layer: int) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError("pre-MLP norm input has no backward signal")
            if not grad_output or grad_output[0] is None:
                raise RuntimeError("pre-MLP norm output has no backward signal")
            if layer in self._pending_pre_norm_mlp_paths:
                raise RuntimeError("pre-norm MLP residual path was captured twice")
            self._pending_pre_norm_mlp_paths[layer] = grad_input[0].detach()
            self._record_check(layer, "pre_norm_mlp_input_total", grad_output[0])

        return hook

    @beartype
    def _post_norm_hook(self, layer: int, residual_interface: str, raw_interface: str) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError(f"{raw_interface} has no post-norm input signal")
            if not grad_output or grad_output[0] is None:
                raise RuntimeError(f"{residual_interface} has no post-norm output signal")
            self._record(layer, residual_interface, grad_output[0])
            if residual_interface == "residual_between_attention_mlp":
                if layer in self._pending_between_layers:
                    raise RuntimeError("between-branch residual signal was captured twice")
                self._pending_between_layers.add(layer)
            self._record_check(layer, f"post_norm_input_{raw_interface}", grad_input[0])

        return hook

    @beartype
    def _mlp_hook(self, layer: int) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError("MLP input activation has no backward signal")
            if not grad_output or grad_output[0] is None:
                raise RuntimeError("MLP output activation has no backward signal")
            self._record(layer, "mlp_input_total", grad_input[0])
            self._record(layer, "mlp_output", grad_output[0])

        return hook

    @beartype
    def _projection_hook(
        self,
        layer: int,
        input_interface: str,
        output_interface: str | None,
    ) -> Any:
        def hook(
            _module: t.nn.Module,
            grad_input: tuple[t.Tensor | None, ...],
            grad_output: tuple[t.Tensor | None, ...],
        ) -> None:
            if not grad_input or grad_input[0] is None:
                raise RuntimeError(f"{input_interface} has no backward signal")
            self._record(layer, input_interface, grad_input[0])
            if input_interface in {
                "query_back_to_residual",
                "key_back_to_residual",
                "value_back_to_residual",
            }:
                self._accumulate_attention_path(layer, grad_input[0])
            if output_interface is not None:
                if not grad_output or grad_output[0] is None:
                    raise RuntimeError(f"{output_interface} has no backward signal")
                self._record(layer, output_interface, grad_output[0])

        return hook

    @jaxtyped(typechecker=beartype)
    def _accumulate_attention_path(self, layer: int, gradient: GradientTensor) -> None:
        gradient_float = gradient.to(dtype=t.float32).detach()
        existing = self._pending_attention_paths.get(layer)
        if existing is None:
            total = gradient_float.clone()
            count = 1
        else:
            total, prior_count = existing
            if total.shape != gradient_float.shape or prior_count >= 3:
                raise RuntimeError("attention path accumulator has an invalid state")
            total.add_(gradient_float)
            count = prior_count + 1
        if count == 3:
            self._record(layer, "attention_input_total", total)
            self._pending_attention_paths.pop(layer, None)
        else:
            self._pending_attention_paths[layer] = (total, count)

    @beartype
    def result(self) -> ActivationGradientBatch:
        if self._pending_between_layers:
            raise RuntimeError("decoder residual hooks left pending between-branch signals")
        if self._pending_attention_paths:
            raise RuntimeError("attention hooks left incomplete Q/K/V path accumulators")
        if self._pending_pre_norm_mlp_paths:
            raise RuntimeError("pre-norm decoder hooks left pending MLP residual paths")
        expected_keys = {
            f"layer_{layer:02d}__{interface}__{mask}"
            for layer in range(self._expected_layers)
            for interface in INTERFACES
            for mask in MASKS
        }
        actual_keys = set(self._vectors)
        if actual_keys != expected_keys:
            raise RuntimeError(
                "activation-gradient capture incomplete; "
                f"missing={sorted(expected_keys - actual_keys)} "
                f"unexpected={sorted(actual_keys - expected_keys)}"
            )
        if set(self._squared_energies) != expected_keys:
            raise RuntimeError("activation-gradient energy capture is incomplete")
        for layer in range(self._expected_layers):
            for mask in MASKS:
                stem = f"layer_{layer:02d}"
                mlp_total = self._vectors[f"{stem}__mlp_input_total__{mask}"]
                mlp_paths = (
                    self._vectors[f"{stem}__gate_back_to_residual__{mask}"]
                    + self._vectors[f"{stem}__up_back_to_residual__{mask}"]
                )
                mlp_scale = float(t.linalg.vector_norm(mlp_total) + t.linalg.vector_norm(mlp_paths))
                mlp_residual = float(t.linalg.vector_norm(mlp_total - mlp_paths))
                relative_residual = mlp_residual / mlp_scale if mlp_scale > 0.0 else 0.0
                if relative_residual > 5.0e-3:
                    raise RuntimeError(
                        f"MLP gate/up path sum failed at {stem}/{mask}: "
                        f"relative L2 residual={relative_residual:.6g}"
                    )
                attention_total = self._vectors[f"{stem}__attention_input_total__{mask}"]
                attention_paths = sum(
                    (
                        self._vectors[f"{stem}__{path}_back_to_residual__{mask}"]
                        for path in ("query", "key", "value")
                    ),
                    start=t.zeros_like(attention_total),
                )
                attention_scale = float(
                    t.linalg.vector_norm(attention_total) + t.linalg.vector_norm(attention_paths)
                )
                attention_residual = float(t.linalg.vector_norm(attention_total - attention_paths))
                relative_attention_residual = (
                    attention_residual / attention_scale if attention_scale > 0.0 else 0.0
                )
                if relative_attention_residual > 5.0e-3:
                    raise RuntimeError(
                        f"attention Q/K/V path sum failed at {stem}/{mask}: "
                        f"relative L2 residual={relative_attention_residual:.6g}"
                    )
                residual_before = self._vectors[f"{stem}__residual_before_attention__{mask}"]
                residual_between = self._vectors[f"{stem}__residual_between_attention_mlp__{mask}"]
                if self._decoder_layout == "post_branch_norm":
                    attention_residual_path = attention_total
                else:
                    attention_residual_path = self._checks.get(
                        f"{stem}__pre_norm_attention_residual_path__{mask}"
                    )
                    normalized_attention_total = self._checks.get(
                        f"{stem}__pre_norm_attention_input_total__{mask}"
                    )
                    if attention_residual_path is None or normalized_attention_total is None:
                        raise RuntimeError(
                            f"pre-norm attention checks are missing at {stem}/{mask}"
                        )
                    normalized_attention_scale = float(
                        t.linalg.vector_norm(attention_total)
                        + t.linalg.vector_norm(normalized_attention_total)
                    )
                    normalized_attention_error = float(
                        t.linalg.vector_norm(attention_total - normalized_attention_total)
                    )
                    relative_normalized_attention_error = (
                        normalized_attention_error / normalized_attention_scale
                        if normalized_attention_scale > 0.0
                        else 0.0
                    )
                    if relative_normalized_attention_error > 5.0e-3:
                        raise RuntimeError(
                            f"pre-norm attention input check failed at {stem}/{mask}: "
                            f"relative L2 residual={relative_normalized_attention_error:.6g}"
                        )
                residual_reconstructed = residual_between + attention_residual_path
                residual_scale = float(
                    t.linalg.vector_norm(residual_before)
                    + t.linalg.vector_norm(residual_reconstructed)
                )
                residual_error = float(
                    t.linalg.vector_norm(residual_before - residual_reconstructed)
                )
                relative_residual_error = (
                    residual_error / residual_scale if residual_scale > 0.0 else 0.0
                )
                if relative_residual_error > 2.0e-2:
                    raise RuntimeError(
                        f"attention residual identity failed at {stem}/{mask}: "
                        f"relative L2 residual={relative_residual_error:.6g}"
                    )
                if self._decoder_layout == "post_branch_norm":
                    checks = {
                        "attention_output": "post_norm_input_attention_output",
                        "mlp_output": "post_norm_input_mlp_output",
                        "residual_after_mlp": "layer_output",
                    }
                else:
                    checks = {
                        "attention_output": "residual_between_attention_mlp",
                        "mlp_output": "layer_output",
                        "residual_after_mlp": "layer_output",
                        "mlp_input_total": "pre_norm_mlp_input_total",
                    }
                for interface, check_name in checks.items():
                    vector = self._vectors[f"{stem}__{interface}__{mask}"]
                    if check_name in INTERFACES:
                        check = self._vectors.get(f"{stem}__{check_name}__{mask}")
                    else:
                        check = self._checks.get(f"{stem}__{check_name}__{mask}")
                    if check is None or not t.allclose(vector, check, atol=1.0e-5, rtol=5.0e-3):
                        raise RuntimeError(
                            f"post-norm residual check failed at {stem}/{interface}/{mask}"
                        )
            for interface in INTERFACES:
                all_vector = self._vectors[f"{stem}__{interface}__all_tokens"]
                partitioned = (
                    self._vectors[f"{stem}__{interface}__target_predictors"]
                    + self._vectors[f"{stem}__{interface}__prefix_tokens"]
                )
                if not t.allclose(all_vector, partitioned, atol=1.0e-5, rtol=1.0e-5):
                    raise RuntimeError(f"token-mask partition failed at {stem}/{interface}")
        for layer in range(self._expected_layers - 1):
            for mask in MASKS:
                after_key = f"layer_{layer:02d}__residual_after_mlp__{mask}"
                before_key = f"layer_{layer + 1:02d}__residual_before_attention__{mask}"
                if not t.equal(self._vectors[after_key], self._vectors[before_key]):
                    raise RuntimeError(
                        "cross-block residual identity failed between "
                        f"layer {layer} output and layer {layer + 1} input for {mask}"
                    )
                if self._squared_energies[after_key] != self._squared_energies[before_key]:
                    raise RuntimeError(
                        "cross-block residual energy identity failed between "
                        f"layer {layer} output and layer {layer + 1} input for {mask}"
                    )
        if set(self._position_masks) != set(MASKS):
            raise RuntimeError("activation-gradient masks are unavailable")
        return ActivationGradientBatch(
            vectors=dict(self._vectors),
            squared_energies=dict(self._squared_energies),
            all_token_count=int(self._position_masks["all_tokens"].sum().item()),
            target_predictor_count=int(self._position_masks["target_predictors"].sum().item()),
            first_four_token_count=int(self._position_masks["first_four_tokens"].sum().item()),
        )


@beartype
def collect_effective_batch_activation_gradients(
    model: t.nn.Module,
    examples: tuple[TokenizedExample, ...],
    *,
    pad_token_id: int,
    expected_layers: int,
    physical_batch_size: int,
    device: str,
) -> ActivationGradientBatch:
    """Collect the exact token-mean gradient of one effective batch.

    Every physical microbatch loss is divided by the target-token count across
    the *whole* effective batch. Summing the immediately reduced vectors is
    therefore mathematically identical to one backward pass over the full batch;
    it is not an average of independently normalized microbatch means.
    """

    if not examples:
        raise ValueError("activation-gradient effective batch must be non-empty")
    if physical_batch_size <= 0 or len(examples) % physical_batch_size != 0:
        raise ValueError("physical batch size must be a positive divisor of the effective batch")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError("activation-gradient model parameters must be frozen")

    input_ids, attention_mask, labels = collate_examples(examples, pad_token_id)
    total_targets = int(labels[:, 1:].ne(-100).sum().item())
    if total_targets <= 0:
        raise ValueError("activation-gradient effective batch requires causal target tokens")

    combined: dict[str, t.Tensor] = {}
    combined_squared_energies: dict[str, float] = {}
    all_token_count = 0
    target_predictor_count = 0
    first_four_token_count = 0
    # Transformers activates gradient checkpointing only in training mode. The
    # analysis loader rejects stochastic dropout, so this changes memory use but
    # not the frozen-model function being differentiated.
    model.train()
    cast(Any, model).config.use_cache = False
    for start in range(0, len(examples), physical_batch_size):
        stop = start + physical_batch_size
        micro_input_ids = input_ids[start:stop].to(device)
        micro_attention = attention_mask[start:stop].to(device)
        micro_labels = labels[start:stop].to(device)
        collector = ActivationGradientCollector(model, expected_layers)
        collector.install()
        try:
            collector.set_masks(micro_attention.bool(), micro_labels)
            outputs = model(
                input_ids=micro_input_ids,
                attention_mask=micro_attention,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits
            loss = masked_causal_cross_entropy(logits, micro_labels, total_targets)
            if not loss.requires_grad:
                raise RuntimeError(
                    "activation loss has no graph; freeze parameters only after enabling "
                    "input activation gradients"
                )
            loss.backward()
            result = collector.result()
        finally:
            collector.remove()
        for key, vector in result.vectors.items():
            if key not in combined:
                combined[key] = vector.clone()
            else:
                combined[key].add_(vector)
        for key, squared_energy in result.squared_energies.items():
            combined_squared_energies[key] = (
                combined_squared_energies.get(key, 0.0) + squared_energy
            )
        all_token_count += result.all_token_count
        target_predictor_count += result.target_predictor_count
        first_four_token_count += result.first_four_token_count
        del outputs, logits, loss
        del micro_input_ids, micro_attention, micro_labels

    return ActivationGradientBatch(
        vectors=combined,
        squared_energies=combined_squared_energies,
        all_token_count=all_token_count,
        target_predictor_count=target_predictor_count,
        first_four_token_count=first_four_token_count,
    )


__all__ = [
    "ATTENTION_INTERFACES",
    "ActivationGradientBatch",
    "ActivationGradientCollector",
    "INTERFACES",
    "MASKS",
    "MLP_INTERMEDIATE_INTERFACES",
    "MLP_RESIDUAL_INTERFACES",
    "RESIDUAL_STREAM_INTERFACES",
    "build_position_masks",
    "collect_effective_batch_activation_gradients",
    "masked_causal_cross_entropy",
]
