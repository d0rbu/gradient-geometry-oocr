from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch as t
from jaxtyping import TypeCheckError
from transformers import Olmo3Config, Olmo3ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from gradient_geometry_oocr.activation_gradients import (
    ATTENTION_INTERFACES,
    INTERFACES,
    MASKS,
    MLP_INTERMEDIATE_INTERFACES,
    RESIDUAL_STREAM_INTERFACES,
    ActivationGradientCollector,
    build_position_masks,
    collect_effective_batch_activation_gradients,
    masked_causal_cross_entropy,
)
from gradient_geometry_oocr.data import TokenizedExample
from gradient_geometry_oocr.grouping import ANALYSIS_MODULES
from gradient_geometry_oocr.outlier_activation_gradients import (
    ACTIVATION_OUTLIER_MASKS,
    ACTIVATION_OUTLIER_VARIANTS,
    collect_effective_batch_outlier_activation_gradients,
)
from gradient_geometry_oocr.outlier_gradients import (
    ACTIVATION_RMS_HISTOGRAM_EDGES,
    OUTLIER_MASKS,
    OUTLIER_VARIANTS,
    OutlierWeightGradientCollector,
    _activation_rms_histogram,
    _activation_rms_scale,
    _robust_sample_sums,
    _sample_matrix_sketches,
    collect_effective_batch_outlier_weight_gradients,
)
from gradient_geometry_oocr.weight_gradients import (
    WEIGHT_STORED_MASKS,
    WeightGradientCollector,
    _rademacher_projection,
    collect_effective_batch_weight_gradients,
)


class TinyMLP(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = t.nn.Linear(3, 5, bias=False)
        self.up_proj = t.nn.Linear(3, 5, bias=False)
        self.down_proj = t.nn.Linear(5, 3, bias=False)
        self.act_fn = t.nn.SiLU()
        self.last_gate_preactivation: t.Tensor | None = None
        self.last_gate_activation: t.Tensor | None = None
        self.last_up_preactivation: t.Tensor | None = None
        self.last_hidden_product: t.Tensor | None = None

    def forward(self, values: t.Tensor) -> t.Tensor:
        gate_preactivation = self.gate_proj(values)
        gate_activation = self.act_fn(gate_preactivation)
        up_preactivation = self.up_proj(values)
        hidden_product = gate_activation * up_preactivation
        for intermediate in (
            gate_preactivation,
            gate_activation,
            up_preactivation,
            hidden_product,
        ):
            intermediate.retain_grad()
        self.last_gate_preactivation = gate_preactivation
        self.last_gate_activation = gate_activation
        self.last_up_preactivation = up_preactivation
        self.last_hidden_product = hidden_product
        return self.down_proj(hidden_product)


class TinyAttention(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = t.nn.Linear(3, 3, bias=False)
        self.k_proj = t.nn.Linear(3, 3, bias=False)
        self.v_proj = t.nn.Linear(3, 3, bias=False)
        self.o_proj = t.nn.Linear(3, 3, bias=False)
        self.last_query: t.Tensor | None = None
        self.last_key: t.Tensor | None = None
        self.last_value: t.Tensor | None = None
        self.last_context: t.Tensor | None = None

    def forward(self, hidden_states: t.Tensor, **_kwargs: object) -> tuple[t.Tensor, t.Tensor]:
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5)
        causal = t.ones(scores.shape[-2:], dtype=t.bool, device=scores.device).tril()
        weights = t.softmax(scores.masked_fill(~causal, -t.inf), dim=-1)
        context = weights @ value
        for intermediate in (query, key, value, context):
            intermediate.retain_grad()
        self.last_query = query
        self.last_key = key
        self.last_value = value
        self.last_context = context
        return self.o_proj(context), weights


class TinyLayer(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = TinyAttention()
        self.mlp = TinyMLP()
        self.post_attention_layernorm = t.nn.RMSNorm(3)
        self.post_feedforward_layernorm = t.nn.RMSNorm(3)
        self.last_residual_before_attention: t.Tensor | None = None
        self.last_attention_output: t.Tensor | None = None
        self.last_attention_branch: t.Tensor | None = None
        self.last_residual_between_attention_mlp: t.Tensor | None = None
        self.last_mlp_output: t.Tensor | None = None
        self.last_mlp_branch: t.Tensor | None = None
        self.last_residual_after_mlp: t.Tensor | None = None

    def forward(self, values: t.Tensor) -> t.Tensor:
        attention, _weights = self.self_attn(hidden_states=values)
        attention_branch = self.post_attention_layernorm(attention)
        between = values + attention_branch
        mlp_output = self.mlp(between)
        mlp_branch = self.post_feedforward_layernorm(mlp_output)
        output = between + mlp_branch
        for intermediate in (
            values,
            attention,
            attention_branch,
            between,
            mlp_output,
            mlp_branch,
            output,
        ):
            intermediate.retain_grad()
        self.last_residual_before_attention = values
        self.last_attention_output = attention
        self.last_attention_branch = attention_branch
        self.last_residual_between_attention_mlp = between
        self.last_mlp_output = mlp_output
        self.last_mlp_branch = mlp_branch
        self.last_residual_after_mlp = output
        return output


class TinyBackbone(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = t.nn.ModuleList([TinyLayer(), TinyLayer()])

    def forward(self, values: t.Tensor) -> t.Tensor:
        for layer in self.layers:
            values = layer(values)
        return values


class TinyModel(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = TinyBackbone()

    def forward(self, values: t.Tensor) -> t.Tensor:
        return self.model(values)


class TinyCausalModel(t.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_cache=False)
        self.embedding = t.nn.Embedding(11, 3)
        self.model = TinyBackbone()
        self.lm_head = t.nn.Linear(3, 11, bias=False)

    def forward(
        self,
        input_ids: t.Tensor,
        attention_mask: t.Tensor,
        use_cache: bool,
        return_dict: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache, return_dict
        hidden = self.embedding(input_ids)
        hidden.requires_grad_(True)
        return SimpleNamespace(logits=self.lm_head(self.model(hidden)))


def test_activation_gradient_capture_returns_hidden_vectors_and_path_sum() -> None:
    t.manual_seed(3)
    model = TinyModel()
    collector = ActivationGradientCollector(model, expected_layers=2)
    collector.install()
    attention_mask = t.tensor([[True, True, True], [True, True, False]])
    labels = t.tensor([[-100, 7, 8], [-100, 9, -100]])
    collector.set_masks(attention_mask, labels)
    inputs = t.randn((2, 3, 3), requires_grad=True)

    outputs = model(inputs)
    outputs.square().mean().backward()
    result = collector.result()
    collector.remove()

    assert len(result.vectors) == 2 * len(INTERFACES) * len(MASKS)
    assert result.vectors.keys() == result.squared_energies.keys()
    for key, vector in result.vectors.items():
        interface = key.split("__")[1]
        expected_width = 5 if interface in MLP_INTERMEDIATE_INTERFACES else 3
        assert vector.shape == (expected_width,)
    assert result.all_token_count == 5
    assert result.target_predictor_count == 3
    assert result.first_four_token_count == 5
    for layer in range(2):
        for mask in MASKS:
            prefix = f"layer_{layer:02d}"
            combined = result.vectors[f"{prefix}__mlp_input_total__{mask}"]
            path_sum = (
                result.vectors[f"{prefix}__gate_back_to_residual__{mask}"]
                + result.vectors[f"{prefix}__up_back_to_residual__{mask}"]
            )
            assert t.allclose(combined, path_sum, atol=1.0e-6, rtol=1.0e-5)
            all_positions = result.vectors[f"{prefix}__mlp_input_total__all_tokens"]
            target_positions = result.vectors[f"{prefix}__mlp_input_total__target_predictors"]
            prefix_positions = result.vectors[f"{prefix}__mlp_input_total__prefix_tokens"]
            assert t.allclose(
                all_positions, target_positions + prefix_positions, atol=1.0e-6, rtol=1.0e-5
            )
            attention_total = result.vectors[f"{prefix}__attention_input_total__{mask}"]
            attention_paths = sum(
                (
                    result.vectors[f"{prefix}__{path}_back_to_residual__{mask}"]
                    for path in ("query", "key", "value")
                ),
                start=t.zeros_like(attention_total),
            )
            assert t.allclose(attention_total, attention_paths, atol=1.0e-6, rtol=1.0e-5)

    for mask in MASKS:
        after_first_block = result.vectors[f"layer_00__residual_after_mlp__{mask}"]
        before_second_block = result.vectors[f"layer_01__residual_before_attention__{mask}"]
        assert t.equal(after_first_block, before_second_block)
        assert (
            result.squared_energies[f"layer_00__residual_after_mlp__{mask}"]
            == result.squared_energies[f"layer_01__residual_before_attention__{mask}"]
        )

    target_predictors = t.zeros_like(attention_mask)
    target_predictors[:, :-1] = labels[:, 1:].ne(-100)
    masks = {
        "all_tokens": attention_mask,
        "target_predictors": target_predictors,
        "prefix_tokens": attention_mask & ~target_predictors,
        "first_four_tokens": attention_mask,
    }
    for layer_index, layer in enumerate(model.model.layers):
        assert isinstance(layer, TinyLayer)
        mlp_tensors: dict[str, t.Tensor | None] = {
            "mlp_hidden_product": layer.mlp.last_hidden_product,
            "gate_activation": layer.mlp.last_gate_activation,
            "gate_preactivation": layer.mlp.last_gate_preactivation,
            "up_preactivation": layer.mlp.last_up_preactivation,
        }
        attention_tensors: dict[str, t.Tensor | None] = {
            "attention_context": layer.self_attn.last_context,
            "query_preactivation": layer.self_attn.last_query,
            "key_preactivation": layer.self_attn.last_key,
            "value_preactivation": layer.self_attn.last_value,
        }
        assert set(attention_tensors) < set(ATTENTION_INTERFACES)
        residual_tensors: dict[str, t.Tensor | None] = {
            "residual_before_attention": layer.last_residual_before_attention,
            "residual_between_attention_mlp": layer.last_residual_between_attention_mlp,
            "residual_after_mlp": layer.last_residual_after_mlp,
        }
        assert set(residual_tensors) == set(RESIDUAL_STREAM_INTERFACES)
        for interface, tensor in {
            **mlp_tensors,
            **attention_tensors,
            **residual_tensors,
        }.items():
            assert tensor is not None
            gradient = tensor.grad
            assert gradient is not None
            for mask_name, mask in masks.items():
                expected = gradient.to(dtype=t.float32)[mask].sum(dim=0)
                actual = result.vectors[f"layer_{layer_index:02d}__{interface}__{mask_name}"]
                assert t.allclose(actual, expected, atol=1.0e-6, rtol=1.0e-5)
                expected_energy = float(gradient.to(dtype=t.float32)[mask].square().sum())
                actual_energy = result.squared_energies[
                    f"layer_{layer_index:02d}__{interface}__{mask_name}"
                ]
                assert abs(actual_energy - expected_energy) <= 1.0e-6


def test_first_four_mask_selects_first_nonpadding_positions_per_sequence() -> None:
    attention_mask = t.tensor(
        [
            [False, False, True, True, True, True, True, True],
            [True, True, True, False, False, False, False, False],
        ]
    )
    labels = t.tensor(
        [
            [-100, -100, -100, -100, -100, -100, 1, 2],
            [-100, 3, 4, -100, -100, -100, -100, -100],
        ]
    )

    masks = build_position_masks(attention_mask, labels)

    assert t.equal(
        masks["first_four_tokens"],
        t.tensor(
            [
                [False, False, True, True, True, True, False, False],
                [True, True, True, False, False, False, False, False],
            ]
        ),
    )
    assert int(masks["first_four_tokens"].sum()) == 7
    assert t.equal(masks["all_tokens"], masks["target_predictors"] | masks["prefix_tokens"])
    with pytest.raises(ValueError, match="align"):
        build_position_masks(t.ones((1, 3), dtype=t.bool), t.ones((1, 2), dtype=t.int64))
    with pytest.raises(ValueError, match="non-padding"):
        build_position_masks(
            t.tensor([[False, True]]),
            t.tensor([[-100, 1]]),
        )
    with pytest.raises(ValueError, match="target predictors"):
        build_position_masks(
            t.ones((1, 2), dtype=t.bool),
            t.full((1, 2), -100),
        )


@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_target_selected_causal_loss_matches_full_ignore_index_gradient(dtype: t.dtype) -> None:
    t.manual_seed(41)
    optimized_logits = t.randn((2, 4, 7), dtype=dtype, requires_grad=True)
    reference_logits = optimized_logits.detach().clone().requires_grad_(True)
    labels = t.tensor([[-100, -100, 3, 4], [-100, 2, -100, -100]])
    total_targets = 5

    optimized = masked_causal_cross_entropy(optimized_logits, labels, total_targets)
    shifted_reference = reference_logits[:, :-1, :].to(dtype=t.float32)
    shifted_labels = labels[:, 1:]
    reference = t.nn.functional.cross_entropy(
        shifted_reference.reshape(-1, shifted_reference.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    ) / total_targets
    optimized.backward()
    reference.backward()

    assert t.allclose(optimized, reference, atol=1.0e-7, rtol=1.0e-7)
    assert optimized_logits.grad is not None
    assert reference_logits.grad is not None
    assert t.allclose(
        optimized_logits.grad,
        reference_logits.grad,
        atol=1.0e-7,
        rtol=1.0e-7,
    )


def test_activation_gradient_collector_rejects_wrong_layer_contract() -> None:
    model = TinyModel()
    try:
        ActivationGradientCollector(model, expected_layers=3)
    except ValueError as error:
        assert "expected model.layers" in str(error)
    else:
        raise AssertionError("wrong layer contract must fail")


def test_activation_gradient_collector_fail_loud_contracts() -> None:
    with pytest.raises(ValueError, match="positive"):
        ActivationGradientCollector(TinyModel(), expected_layers=0)

    ambiguous = TinyModel()
    malformed_attribute = "post_feedforward_layernorm"
    setattr(ambiguous.model.layers[0], malformed_attribute, None)
    with pytest.raises(ValueError, match="post-branch or pre-branch"):
        ActivationGradientCollector(ambiguous, expected_layers=2)

    collector = ActivationGradientCollector(TinyModel(), expected_layers=2)
    collector.install()
    with pytest.raises(RuntimeError, match="already installed"):
        collector.install()
    collector.remove()
    with pytest.raises(RuntimeError, match="masks must be set"):
        collector._masks()

    attention_mask = t.ones((1, 2), dtype=t.bool)
    labels = t.tensor([[-100, 1]])
    gradient = t.ones((1, 2, 3))
    collector.set_masks(attention_mask, labels)
    with pytest.raises(ValueError, match="unknown activation-gradient interface"):
        collector._record(0, "unknown", gradient)
    collector._position_masks = {name: t.ones((1, 3), dtype=t.bool) for name in MASKS}
    with pytest.raises(ValueError, match="mask shape mismatch"):
        collector._record(0, "mlp_output", gradient)

    collector.set_masks(attention_mask, labels)
    with pytest.raises(FloatingPointError, match="vector contains"):
        collector._record(0, "mlp_output", t.full((1, 2, 3), t.inf))
    with pytest.raises(FloatingPointError, match="energy contains"):
        collector._record(
            0,
            "mlp_output",
            t.tensor([[[1.0e20], [-1.0e20]]]),
        )
    collector.set_masks(attention_mask, labels)
    collector._record(0, "mlp_output", gradient)
    with pytest.raises(RuntimeError, match="fired twice"):
        collector._record(0, "mlp_output", gradient)
    collector._record_check(0, "check", gradient)
    with pytest.raises(RuntimeError, match="check fired twice"):
        collector._record_check(0, "check", gradient)

    collector.set_masks(attention_mask, labels)
    post_layer_hook = collector._layer_hook(0)
    with pytest.raises(RuntimeError, match="input has no"):
        post_layer_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="output has no"):
        post_layer_hook(t.nn.Identity(), (gradient,), ())
    with pytest.raises(RuntimeError, match="between-branch"):
        post_layer_hook(t.nn.Identity(), (gradient,), (gradient,))

    collector._decoder_layout = "pre_branch_norm"
    pre_layer_hook = collector._layer_hook(0)
    with pytest.raises(RuntimeError, match="lacks its MLP residual path"):
        pre_layer_hook(t.nn.Identity(), (gradient,), (gradient,))
    collector._pending_pre_norm_mlp_paths[0] = t.ones((1, 3, 3))
    with pytest.raises(RuntimeError, match="gradient differ"):
        pre_layer_hook(t.nn.Identity(), (gradient,), (gradient,))

    pre_attention_hook = collector._pre_norm_attention_hook(0)
    with pytest.raises(RuntimeError, match="input has no"):
        pre_attention_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="output has no"):
        pre_attention_hook(t.nn.Identity(), (gradient,), ())
    pre_mlp_hook = collector._pre_norm_mlp_hook(0)
    with pytest.raises(RuntimeError, match="input has no"):
        pre_mlp_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="output has no"):
        pre_mlp_hook(t.nn.Identity(), (gradient,), ())
    collector._pending_pre_norm_mlp_paths[0] = gradient
    with pytest.raises(RuntimeError, match="captured twice"):
        pre_mlp_hook(t.nn.Identity(), (gradient,), (gradient,))

    collector.set_masks(attention_mask, labels)
    post_norm_hook = collector._post_norm_hook(
        0,
        "residual_between_attention_mlp",
        "attention_output",
    )
    with pytest.raises(RuntimeError, match="post-norm input"):
        post_norm_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="post-norm output"):
        post_norm_hook(t.nn.Identity(), (gradient,), ())
    collector._pending_between_layers.add(0)
    with pytest.raises(RuntimeError, match="captured twice"):
        post_norm_hook(t.nn.Identity(), (gradient,), (gradient,))

    collector.set_masks(attention_mask, labels)
    mlp_hook = collector._mlp_hook(0)
    with pytest.raises(RuntimeError, match="input activation"):
        mlp_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="output activation"):
        mlp_hook(t.nn.Identity(), (gradient,), ())
    projection_hook = collector._projection_hook(0, "gate_back_to_residual", "gate_preactivation")
    with pytest.raises(RuntimeError, match="has no backward signal"):
        projection_hook(t.nn.Identity(), (), (gradient,))
    with pytest.raises(RuntimeError, match="gate_preactivation has no"):
        projection_hook(t.nn.Identity(), (gradient,), ())

    collector.set_masks(attention_mask, labels)
    collector._pending_attention_paths[0] = (t.ones((1, 3, 3)), 1)
    with pytest.raises(RuntimeError, match="invalid state"):
        collector._accumulate_attention_path(0, gradient)
    collector._pending_attention_paths.clear()
    collector._pending_between_layers.add(0)
    with pytest.raises(RuntimeError, match="pending between-branch"):
        collector.result()
    collector._pending_between_layers.clear()
    collector._pending_attention_paths[0] = (gradient, 1)
    with pytest.raises(RuntimeError, match="incomplete Q/K/V"):
        collector.result()
    collector._pending_attention_paths.clear()
    collector._pending_pre_norm_mlp_paths[0] = gradient
    with pytest.raises(RuntimeError, match="pending MLP"):
        collector.result()
    collector._pending_pre_norm_mlp_paths.clear()
    with pytest.raises(RuntimeError, match="capture incomplete"):
        collector.result()

    collector._vectors = {
        f"layer_{layer:02d}__{interface}__{mask}": t.zeros(1)
        for layer in range(2)
        for interface in INTERFACES
        for mask in MASKS
    }
    with pytest.raises(RuntimeError, match="energy capture"):
        collector.result()


def test_target_selected_causal_loss_rejects_invalid_objectives() -> None:
    logits = t.zeros((1, 2, 3))
    labels = t.tensor([[-100, 1]])
    with pytest.raises(ValueError, match="align"):
        masked_causal_cross_entropy(logits, t.full((1, 3), -100), 1)
    with pytest.raises(ValueError, match="denominator"):
        masked_causal_cross_entropy(logits, labels, 0)
    with pytest.raises(ValueError, match="microbatch"):
        masked_causal_cross_entropy(logits, t.full((1, 2), -100), 1)
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        masked_causal_cross_entropy(t.full((1, 2, 3), t.inf), labels, 1)


def test_outlier_sample_reductions_match_explicit_matrix_sketches() -> None:
    projected = t.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
            [[20.0, 0.0], [0.0, 20.0]],
        ]
    )
    output = t.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
        ]
    )
    mask = t.tensor([[True, True], [True, False], [True, True]])

    sketches = _sample_matrix_sketches(projected, output, mask)
    explicit = t.stack(
        [
            output[index][mask[index]].transpose(0, 1) @ projected[index][mask[index]]
            for index in range(3)
        ]
    ).flatten(start_dim=1)
    reduced = _robust_sample_sums(sketches)

    assert t.equal(sketches, explicit)
    assert t.equal(reduced["raw"], explicit.sum(dim=0))
    assert t.equal(reduced["drop_top1_per_autograd_step"], explicit[:2].sum(dim=0))
    raw_distance = t.linalg.vector_norm(reduced["raw"] - reduced["sample_clip_2x_median"])
    looser_distance = t.linalg.vector_norm(reduced["raw"] - reduced["sample_clip_5x_median"])
    assert raw_distance > looser_distance > 0.0


def test_activation_only_cap_and_histogram_are_explicit() -> None:
    rms = t.tensor([[0.5, 1.0, 2.0, 8.0]])
    mask = t.tensor([[True, True, True, False]])

    scale = _activation_rms_scale(rms, 1.0)
    histogram = _activation_rms_histogram(rms, mask)

    assert t.allclose(scale, t.tensor([[1.0, 1.0, 0.5, 0.125]]))
    assert int(histogram.sum()) == 3
    assert histogram.shape == (len(ACTIVATION_RMS_HISTOGRAM_EDGES) + 1,)
    with pytest.raises(ValueError, match="positive"):
        _activation_rms_scale(rms, 0.0)
    with pytest.raises(TypeCheckError, match="Type-check error"):
        _activation_rms_histogram(rms, t.ones((1, 3), dtype=t.bool))


def test_outlier_reductions_reject_nonfinite_and_empty_inputs() -> None:
    with pytest.raises(ValueError, match="at least two"):
        _robust_sample_sums(t.ones((1, 2)))
    with pytest.raises(FloatingPointError, match="norms"):
        _robust_sample_sums(t.tensor([[1.0, 0.0], [t.nan, 0.0]]))
    with pytest.raises(ValueError, match="nonzero"):
        _robust_sample_sums(t.zeros((2, 2)))
    with pytest.raises(FloatingPointError, match="finite and nonnegative"):
        _activation_rms_scale(t.tensor([[t.nan]]), 1.0)
    with pytest.raises(FloatingPointError, match="finite and nonnegative"):
        _activation_rms_scale(t.tensor([[-1.0]]), 1.0)
    with pytest.raises(ValueError, match="selected positions"):
        _activation_rms_histogram(t.ones((1, 2)), t.zeros((1, 2), dtype=t.bool))
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        _sample_matrix_sketches(
            t.ones((2, 1, 1)),
            t.tensor([[[1.0]], [[t.nan]]]),
            t.ones((2, 1), dtype=t.bool),
        )


def test_outlier_collector_rejects_invalid_and_incomplete_states() -> None:
    model = TinyCausalModel()
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="positive width"):
        OutlierWeightGradientCollector(model, 2, projection_width=0, seed=1)
    collector = OutlierWeightGradientCollector(model, 2, projection_width=2, seed=1)
    collector.install()
    with pytest.raises(RuntimeError, match="already installed"):
        collector.install()
    collector.remove()
    with pytest.raises(RuntimeError, match="incomplete"):
        collector.result()

    examples = (_tokenized("a", [1, 2, 3]), _tokenized("b", [4, 5, 6]))
    with pytest.raises(ValueError, match="non-empty"):
        collect_effective_batch_outlier_weight_gradients(
            model,
            (),
            pad_token_id=0,
            expected_layers=2,
            physical_batch_size=2,
            projection_width=2,
            sample_seed=1,
            device="cpu",
        )
    with pytest.raises(ValueError, match="divisor"):
        collect_effective_batch_outlier_weight_gradients(
            model,
            examples,
            pad_token_id=0,
            expected_layers=2,
            physical_batch_size=1,
            projection_width=2,
            sample_seed=1,
            device="cpu",
        )
    model.embedding.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="must be frozen"):
        collect_effective_batch_outlier_weight_gradients(
            model,
            examples,
            pad_token_id=0,
            expected_layers=2,
            physical_batch_size=2,
            projection_width=2,
            sample_seed=1,
            device="cpu",
        )


def _tokenized(record_id: str, values: list[int]) -> TokenizedExample:
    input_ids = t.tensor([values], dtype=t.int64)
    labels = input_ids.clone()
    labels[:, 0] = -100
    return TokenizedExample(
        record_id=record_id,
        input_ids=input_ids,
        attention_mask=t.ones_like(input_ids),
        labels=labels,
        target_mask=labels.ne(-100),
    )


def test_real_tiny_olmo3_supports_all_activation_and_weight_hooks() -> None:
    config = Olmo3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=8,
        pad_token_id=0,
        eos_token_id=1,
    )
    activation_model = Olmo3ForCausalLM(config)
    weight_model = Olmo3ForCausalLM(config)
    outlier_model = Olmo3ForCausalLM(config)
    activation_outlier_model = Olmo3ForCausalLM(config)
    weight_model.load_state_dict(activation_model.state_dict())
    outlier_model.load_state_dict(activation_model.state_dict())
    activation_outlier_model.load_state_dict(activation_model.state_dict())
    activation_model.requires_grad_(False)
    weight_model.requires_grad_(False)
    outlier_model.requires_grad_(False)
    activation_outlier_model.requires_grad_(False)
    activation_model.enable_input_require_grads()
    weight_model.enable_input_require_grads()
    outlier_model.enable_input_require_grads()
    activation_outlier_model.enable_input_require_grads()
    examples = (
        _tokenized("olmo3-a", [1, 2, 3, 4]),
        _tokenized("olmo3-b", [5, 6, 7, 8]),
    )

    activations = collect_effective_batch_activation_gradients(
        activation_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        device="cpu",
    )
    weights = collect_effective_batch_weight_gradients(
        weight_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        projection_width=4,
        sample_seed=23,
        device="cpu",
    )
    outliers = collect_effective_batch_outlier_weight_gradients(
        outlier_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        projection_width=4,
        sample_seed=23,
        device="cpu",
    )
    activation_outliers = collect_effective_batch_outlier_activation_gradients(
        activation_outlier_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        device="cpu",
    )

    assert len(activations.vectors) == 2 * len(INTERFACES) * len(MASKS)
    assert len(weights.vectors) == 2 * len(ANALYSIS_MODULES) * len(MASKS)
    assert all(bool(t.isfinite(vector).all()) for vector in activations.vectors.values())
    assert all(bool(t.isfinite(vector).all()) for vector in weights.vectors.values())
    assert len(outliers.vectors) == 2 * len(ANALYSIS_MODULES) * len(OUTLIER_MASKS) * len(
        OUTLIER_VARIANTS
    )
    assert len(outliers.sample_norms) == 2 * len(ANALYSIS_MODULES) * len(OUTLIER_MASKS)
    for base_key, norms in outliers.sample_norms.items():
        assert norms.shape == (2,)
        assert t.allclose(
            outliers.vectors[f"{base_key}::raw"],
            weights.vectors[base_key],
            atol=1.0e-7,
            rtol=1.0e-5,
        )
        expected_count = (
            outliers.all_token_count
            if base_key.endswith("__all_tokens")
            else outliers.target_predictor_count
        )
        assert int(outliers.activation_rms_histograms[base_key].sum()) == expected_count
    assert len(activation_outliers.vectors) == (
        2 * len(INTERFACES) * len(ACTIVATION_OUTLIER_MASKS) * len(ACTIVATION_OUTLIER_VARIANTS)
    )
    assert len(activation_outliers.sample_norms) == (
        2 * len(INTERFACES) * len(ACTIVATION_OUTLIER_MASKS)
    )
    for base_key, norms in activation_outliers.sample_norms.items():
        assert norms.shape == (2,)
        assert t.allclose(
            activation_outliers.vectors[f"{base_key}::raw"],
            activations.vectors[base_key],
            atol=2.0e-6,
            rtol=2.0e-5,
        )


def test_real_tiny_qwen3_preserves_residual_and_projection_contracts() -> None:
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
    )
    activation_model = Qwen3ForCausalLM(config)
    weight_model = Qwen3ForCausalLM(config)
    weight_model.load_state_dict(activation_model.state_dict())
    activation_model.requires_grad_(False)
    weight_model.requires_grad_(False)
    activation_model.enable_input_require_grads()
    weight_model.enable_input_require_grads()
    examples = (
        _tokenized("qwen3-a", [1, 2, 3, 4]),
        _tokenized("qwen3-b", [5, 6, 7, 8]),
    )

    activations = collect_effective_batch_activation_gradients(
        activation_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        device="cpu",
    )
    weights = collect_effective_batch_weight_gradients(
        weight_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        projection_width=4,
        sample_seed=29,
        device="cpu",
    )

    assert len(activations.vectors) == 2 * len(INTERFACES) * len(MASKS)
    assert len(weights.vectors) == 2 * len(ANALYSIS_MODULES) * len(MASKS)
    assert all(bool(t.isfinite(vector).all()) for vector in activations.vectors.values())
    assert all(bool(t.isfinite(vector).all()) for vector in weights.vectors.values())
    for layer in range(2):
        for mask in MASKS:
            stem = f"layer_{layer:02d}"
            mlp_total = activations.vectors[f"{stem}__mlp_input_total__{mask}"]
            assert t.allclose(
                mlp_total,
                activations.vectors[f"{stem}__gate_back_to_residual__{mask}"]
                + activations.vectors[f"{stem}__up_back_to_residual__{mask}"],
                atol=1.0e-6,
                rtol=1.0e-5,
            )
            attention_total = activations.vectors[f"{stem}__attention_input_total__{mask}"]
            assert t.allclose(
                attention_total,
                sum(
                    (
                        activations.vectors[f"{stem}__{path}_back_to_residual__{mask}"]
                        for path in ("query", "key", "value")
                    ),
                    start=t.zeros_like(attention_total),
                ),
                atol=1.0e-6,
                rtol=1.0e-5,
            )
            assert t.allclose(
                activations.vectors[f"{stem}__attention_output__{mask}"],
                activations.vectors[f"{stem}__residual_between_attention_mlp__{mask}"],
                atol=1.0e-6,
                rtol=1.0e-5,
            )
            assert t.allclose(
                activations.vectors[f"{stem}__mlp_output__{mask}"],
                activations.vectors[f"{stem}__residual_after_mlp__{mask}"],
                atol=1.0e-6,
                rtol=1.0e-5,
            )


def test_microbatch_accumulation_matches_one_physical_batch_exactly() -> None:
    t.manual_seed(11)
    full_model = TinyCausalModel()
    micro_model = TinyCausalModel()
    micro_model.load_state_dict(full_model.state_dict())
    for model in (full_model, micro_model):
        model.requires_grad_(False)
    examples = (_tokenized("a", [1, 2, 3]), _tokenized("b", [4, 5, 6]))

    full = collect_effective_batch_activation_gradients(
        full_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        device="cpu",
    )
    accumulated = collect_effective_batch_activation_gradients(
        micro_model,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=1,
        device="cpu",
    )

    assert full.all_token_count == accumulated.all_token_count == 6
    assert full.target_predictor_count == accumulated.target_predictor_count == 4
    assert full.first_four_token_count == accumulated.first_four_token_count == 6
    assert full_model.training
    assert micro_model.training
    assert full.vectors.keys() == accumulated.vectors.keys()
    for key in full.vectors:
        assert t.allclose(full.vectors[key], accumulated.vectors[key], atol=1.0e-6, rtol=1.0e-5)
        scale = max(1.0, full.squared_energies[key])
        assert abs(full.squared_energies[key] - accumulated.squared_energies[key]) <= 1.0e-6 * scale


def test_sampled_weight_gradients_match_full_parameter_gradients() -> None:
    t.manual_seed(19)
    reference = TinyCausalModel()
    sampled = TinyCausalModel()
    micro_sampled = TinyCausalModel()
    sampled.load_state_dict(reference.state_dict())
    micro_sampled.load_state_dict(reference.state_dict())
    sampled.requires_grad_(False)
    micro_sampled.requires_grad_(False)
    examples = (_tokenized("a", [1, 2, 3]), _tokenized("b", [4, 5, 6]))
    reused_collector = WeightGradientCollector(
        micro_sampled,
        2,
        projection_width=128,
        seed=31,
    )

    measured = collect_effective_batch_weight_gradients(
        sampled,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=2,
        projection_width=128,
        sample_seed=31,
        device="cpu",
    )
    micro_measured = collect_effective_batch_weight_gradients(
        micro_sampled,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=1,
        projection_width=128,
        sample_seed=31,
        device="cpu",
        collector=reused_collector,
    )
    repeated = collect_effective_batch_weight_gradients(
        micro_sampled,
        examples,
        pad_token_id=0,
        expected_layers=2,
        physical_batch_size=1,
        projection_width=128,
        sample_seed=31,
        device="cpu",
        collector=reused_collector,
    )
    assert measured.all_token_count == micro_measured.all_token_count == repeated.all_token_count == 6
    assert (
        measured.target_predictor_count
        == micro_measured.target_predictor_count
        == repeated.target_predictor_count
        == 4
    )
    assert (
        measured.first_four_token_count
        == micro_measured.first_four_token_count
        == repeated.first_four_token_count
        == 6
    )
    assert measured.vectors.keys() == micro_measured.vectors.keys()
    for key in measured.vectors:
        assert t.allclose(
            measured.vectors[key], micro_measured.vectors[key], atol=1.0e-6, rtol=1.0e-5
        )
        assert t.equal(micro_measured.vectors[key], repeated.vectors[key])

    input_ids = t.cat(tuple(example.input_ids for example in examples), dim=0)
    labels = t.cat(tuple(example.labels for example in examples), dim=0)
    outputs = reference(
        input_ids=input_ids,
        attention_mask=t.ones_like(input_ids),
        use_cache=False,
        return_dict=True,
    )
    shifted_logits = outputs.logits[:, :-1, :].contiguous().to(dtype=t.float32)
    shifted_labels = labels[:, 1:].contiguous()
    loss = t.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss.backward()

    expected = {
        name: parameter.grad
        for name, parameter in reference.named_parameters()
        if any(f".{module}.weight" in name for module in ANALYSIS_MODULES)
    }
    assert len(expected) == 2 * len(ANALYSIS_MODULES)
    assert len(measured.vectors) == 2 * len(ANALYSIS_MODULES) * len(MASKS)
    for name, gradient in expected.items():
        assert gradient is not None
        parts = name.split(".")
        layer = int(parts[2])
        module = parts[4]
        key = f"layer_{layer:02d}__weight_{module}__all_tokens"
        assert t.allclose(
            measured.vectors[key],
            gradient.to(dtype=t.float32).reshape(-1),
            atol=1.0e-6,
            rtol=1.0e-5,
        )
        target = measured.vectors[f"layer_{layer:02d}__weight_{module}__target_predictors"]
        prefix = measured.vectors[f"layer_{layer:02d}__weight_{module}__prefix_tokens"]
        assert t.allclose(measured.vectors[key], target + prefix, atol=1.0e-6, rtol=1.0e-5)
        first_four = measured.vectors[f"layer_{layer:02d}__weight_{module}__first_four_tokens"]
        assert t.allclose(measured.vectors[key], first_four, atol=1.0e-6, rtol=1.0e-5)


def test_weight_gradient_sampling_rejects_invalid_boundaries() -> None:
    model = TinyCausalModel()
    model.requires_grad_(False)
    projection = _rademacher_projection(5, 3, 7)
    assert projection.shape == (5, 3)
    assert t.equal(projection, _rademacher_projection(5, 3, 7))
    assert t.equal(_rademacher_projection(2, 5, 7), t.eye(2))
    for arguments in ((0, 1, 1), (1, 0, 1), (1, 1, -1)):
        try:
            _rademacher_projection(*arguments)
        except ValueError as error:
            assert "positive sizes" in str(error)
        else:
            raise AssertionError("invalid sample indices must fail")

    try:
        WeightGradientCollector(model, 2, projection_width=0, seed=1)
    except ValueError as error:
        assert "positive width" in str(error)
    else:
        raise AssertionError("invalid sample axis must fail")
    try:
        WeightGradientCollector(model, 3, projection_width=2, seed=1)
    except ValueError as error:
        assert "expected model.layers" in str(error)
    else:
        raise AssertionError("invalid layer count must fail")
    try:
        WeightGradientCollector(model, 0, projection_width=2, seed=1)
    except ValueError as error:
        assert "layer count" in str(error)
    else:
        raise AssertionError("non-positive layer counts must fail")

    collector = WeightGradientCollector(model, 2, projection_width=2, seed=1)
    group = collector.groups[0]
    assert group.parameter_count == group.input_dimension * group.output_dimension
    assert group.sketch_count == group.output_dimension * 2
    assert group.compression_ratio == group.parameter_count / group.sketch_count
    try:
        collector._masks()
    except RuntimeError as error:
        assert "set before backward" in str(error)
    else:
        raise AssertionError("unset masks must fail")
    collector.install()
    try:
        collector.install()
    except RuntimeError as error:
        assert "already installed" in str(error)
    else:
        raise AssertionError("duplicate hooks must fail")
    collector.remove()

    with t.no_grad():
        labels = t.full((1, 2), -100)
        try:
            collector.set_masks(t.ones((1, 2), dtype=t.bool), labels)
        except ValueError as error:
            assert "target predictors" in str(error)
        else:
            raise AssertionError("targetless masks must fail")
    try:
        collector.set_masks(t.ones((1, 2), dtype=t.int64), t.tensor([[-100, 1]]))
    except TypeError as error:
        assert "Bool[Tensor" in str(error)
    else:
        raise AssertionError("non-boolean mask must fail")
    try:
        collector.set_masks(t.ones((1, 3), dtype=t.bool), t.tensor([[-100, 1]]))
    except ValueError as error:
        assert "align" in str(error)
    else:
        raise AssertionError("misaligned masks must fail")


def test_weight_gradient_hook_failures_are_loud() -> None:
    model = TinyCausalModel()
    model.requires_grad_(False)
    collector = WeightGradientCollector(model, 2, projection_width=2, seed=1)
    group = collector.groups[0]
    projection = t.eye(3, 2)
    forward_hook = collector._forward_hook(group, projection)
    backward_hook = collector._backward_hook(group)

    try:
        forward_hook(t.nn.Identity(), (), t.empty((1, 2, 3)))
    except RuntimeError as error:
        assert "input must be" in str(error)
    else:
        raise AssertionError("missing projection input must fail")
    try:
        backward_hook(t.nn.Identity(), (), ())
    except RuntimeError as error:
        assert "no projected forward input" in str(error)
    else:
        raise AssertionError("backward without forward must fail")

    collector._projected_inputs[group.vector_stem] = t.ones((1, 2, 2))
    try:
        backward_hook(t.nn.Identity(), (), ())
    except RuntimeError as error:
        assert "no matrix-valued" in str(error)
    else:
        raise AssertionError("missing output gradient must fail")
    collector._projected_inputs[group.vector_stem] = t.ones((1, 3, 2))
    try:
        backward_hook(t.nn.Identity(), (), (t.ones((1, 2, 3)),))
    except RuntimeError as error:
        assert "positions differ" in str(error)
    else:
        raise AssertionError("position mismatch must fail")

    collector.set_masks(t.ones((1, 2), dtype=t.bool), t.tensor([[-100, 1]]))
    collector._projected_inputs[group.vector_stem] = t.ones((1, 3, 2))
    try:
        backward_hook(t.nn.Identity(), (), (t.ones((1, 3, 3)),))
    except RuntimeError as error:
        assert "mask shape mismatch" in str(error)
    else:
        raise AssertionError("mask mismatch must fail")

    collector.set_masks(t.ones((1, 2), dtype=t.bool), t.tensor([[-100, 1]]))
    collector._projected_inputs[group.vector_stem] = t.ones((1, 2, 2))
    duplicate_key = f"{group.vector_stem}__target_predictors"
    collector._vectors[duplicate_key] = t.zeros(4)
    try:
        backward_hook(t.nn.Identity(), (), (t.ones((1, 2, 3)),))
    except RuntimeError as error:
        assert "fired twice" in str(error)
    else:
        raise AssertionError("duplicate hook output must fail")

    collector.set_masks(t.ones((1, 2), dtype=t.bool), t.tensor([[-100, 1]]))
    collector._projected_inputs[group.vector_stem] = t.full((1, 2, 2), t.inf)
    backward_hook(t.nn.Identity(), (), (t.ones((1, 2, 3)),))
    for candidate in collector.groups:
        for mask in WEIGHT_STORED_MASKS:
            key = f"{candidate.vector_stem}__{mask}"
            collector._vectors.setdefault(key, t.zeros(candidate.sketch_count))
    try:
        collector.result()
    except FloatingPointError as error:
        assert "NaN or Inf" in str(error)
    else:
        raise AssertionError("non-finite samples must fail")

    collector._vectors.clear()
    collector._projected_inputs[group.vector_stem] = t.ones((1, 2, 2))
    try:
        collector.result()
    except RuntimeError as error:
        assert "did not consume" in str(error)
    else:
        raise AssertionError("unconsumed inputs must fail")
    collector._projected_inputs.clear()
    try:
        collector.result()
    except RuntimeError as error:
        assert "capture incomplete" in str(error)
    else:
        raise AssertionError("incomplete captures must fail")


def test_weight_gradient_effective_batch_rejects_invalid_inputs() -> None:
    model = TinyCausalModel()
    model.requires_grad_(False)
    example = _tokenized("a", [1, 2, 3])
    common: dict[str, Any] = {
        "pad_token_id": 0,
        "expected_layers": 2,
        "projection_width": 2,
        "sample_seed": 1,
        "device": "cpu",
    }
    try:
        collect_effective_batch_weight_gradients(model, (), physical_batch_size=1, **common)
    except ValueError as error:
        assert "must be non-empty" in str(error)
    else:
        raise AssertionError("empty batches must fail")
    try:
        collect_effective_batch_weight_gradients(model, (example,), physical_batch_size=2, **common)
    except ValueError as error:
        assert "positive divisor" in str(error)
    else:
        raise AssertionError("invalid microbatch size must fail")
    model.embedding.weight.requires_grad_(True)
    try:
        collect_effective_batch_weight_gradients(model, (example,), physical_batch_size=1, **common)
    except ValueError as error:
        assert "must be frozen" in str(error)
    else:
        raise AssertionError("trainable models must fail")
