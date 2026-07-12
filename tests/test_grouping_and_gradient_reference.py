from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

import pytest
import torch as t
from hypothesis import given
from hypothesis import strategies as st
from transformers import Olmo2Config, Olmo2ForCausalLM

from gradient_geometry_oocr.data import TokenizedExample
from gradient_geometry_oocr.grouping import (
    ANALYSIS_MODULES,
    RunningGradientMeans,
    build_parameter_groups,
    classify_parameter_name,
)
from gradient_geometry_oocr.modeling import forward_measurement, masked_causal_loss


def _tiny_olmo() -> Olmo2ForCausalLM:
    t.manual_seed(12_345)
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        eos_token_id=1,
        attention_bias=False,
    )
    model = Olmo2ForCausalLM(config)
    cast(Any, model).to(dtype=t.float64)
    return model


def _example() -> TokenizedExample:
    input_ids = t.tensor([[2, 3, 4, 5]], dtype=t.int64)
    labels = t.tensor([[-100, -100, 4, 5]], dtype=t.int64)
    return TokenizedExample(
        record_id="tiny:io_probe:00",
        input_ids=input_ids,
        attention_mask=t.ones_like(input_ids),
        labels=labels,
        target_mask=labels.ne(-100),
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("model.layers.3.self_attn.q_proj.weight", (3, "q_proj")),
        ("model.layers.0.mlp.down_proj.weight", (0, "down_proj")),
        ("model.layers.2.self_attn.q_norm.weight", None),
        ("lm_head.weight", None),
    ],
)
def test_classify_parameter_name(name: str, expected: tuple[int, str] | None) -> None:
    result = classify_parameter_name(name)
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert (result.layer, result.module) == expected


@pytest.mark.property
@given(
    layer=st.integers(min_value=0, max_value=255),
    module=st.sampled_from(ANALYSIS_MODULES),
    parameter_name=st.sampled_from(("weight", "bias")),
)
def test_projection_grouping_property(
    layer: int,
    module: str,
    parameter_name: str,
) -> None:
    owner = "self_attn" if module in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
    result = classify_parameter_name(
        f"model.layers.{layer}.{owner}.{module}.{parameter_name}"
    )
    assert result is not None
    assert result.layer == layer
    assert result.module == module


def test_actual_tiny_olmo_groups_every_projection_and_global_parameter() -> None:
    model = _tiny_olmo()
    groups = build_parameter_groups(model, expected_layers=2)

    analysis_groups = [group for group in groups if group.group_id is not None]
    other_groups = [group for group in groups if group.group_id is None]
    assert len(analysis_groups) == 2 * len(ANALYSIS_MODULES)
    assert len(other_groups) == 1
    assert {group.group_id.module for group in analysis_groups if group.group_id} == set(
        ANALYSIS_MODULES
    )
    grouped_names = {name for group in groups for name in group.parameter_names}
    assert grouped_names == {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert sum(group.parameter_count for group in groups) == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_actual_tiny_olmo_forward_returns_one_residual_mean_per_layer() -> None:
    model = _tiny_olmo()
    measurement = forward_measurement(model, _example(), "cpu", expected_layers=2)

    assert measurement.loss.ndim == 0
    assert len(measurement.layer_residual_means) == 2
    assert all(mean.shape == (8,) for mean in measurement.layer_residual_means)
    assert all(bool(t.isfinite(mean).all()) for mean in measurement.layer_residual_means)


def test_autograd_gradient_matches_central_finite_difference() -> None:
    model = _tiny_olmo()
    example = _example()
    parameter = dict(model.named_parameters())["model.layers.0.self_attn.q_proj.weight"]
    row, column = 0, 0

    model.zero_grad(set_to_none=True)
    measurement = forward_measurement(model, example, "cpu", expected_layers=2)
    measurement.loss.backward()
    assert parameter.grad is not None
    autograd_value = float(parameter.grad[row, column])

    # masked_causal_loss intentionally evaluates cross-entropy in fp32, so the
    # perturbation must be comfortably above fp32 rounding at this loss scale.
    step = 1.0e-2
    original = float(parameter.data[row, column])
    with t.no_grad():
        parameter.data[row, column] = original + step
    plus = float(forward_measurement(model, example, "cpu", 2).loss.detach())
    with t.no_grad():
        parameter.data[row, column] = original - step
    minus = float(forward_measurement(model, example, "cpu", 2).loss.detach())
    with t.no_grad():
        parameter.data[row, column] = original
    finite_difference = (plus - minus) / (2.0 * step)

    assert autograd_value == pytest.approx(finite_difference, rel=5.0e-3, abs=2.0e-5)


def test_running_gradient_mean_matches_two_explicit_autograd_gradients() -> None:
    model = _tiny_olmo()
    parameter_name = "model.layers.0.self_attn.q_proj.weight"
    accumulator = RunningGradientMeans((parameter_name,), track_second_moment=True)
    explicit: list[t.Tensor] = []
    examples = (_example(), deepcopy(_example()))
    examples[1].labels[0, -1] = 6

    for example in examples:
        model.zero_grad(set_to_none=True)
        forward_measurement(model, example, "cpu", 2).loss.backward()
        parameter = dict(model.named_parameters())[parameter_name]
        assert parameter.grad is not None
        explicit.append(parameter.grad.detach().clone())
        accumulator.update(dict(model.named_parameters()))

    expected_mean = t.stack(explicit).mean(dim=0)
    expected_second = t.stack([gradient.square() for gradient in explicit]).mean(dim=0)
    assert t.allclose(accumulator.means()[parameter_name].float(), expected_mean.float(), atol=5.0e-4, rtol=5.0e-3)
    assert t.allclose(accumulator.second_moments()[parameter_name].float(), expected_second.float(), atol=5.0e-4, rtol=5.0e-3)


def test_running_gradient_mean_fails_loudly_on_missing_or_nonfinite_gradient() -> None:
    parameter = t.nn.Parameter(t.ones(2))
    accumulator = RunningGradientMeans(("weight",), track_second_moment=False)
    with pytest.raises(RuntimeError, match="no gradient"):
        accumulator.update({"weight": parameter})

    parameter.grad = t.tensor([float("nan"), 1.0])
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        accumulator.update({"weight": parameter})


def test_masked_causal_loss_matches_manual_cross_entropy() -> None:
    logits = t.tensor(
        [[[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]]],
        dtype=t.float64,
    )
    labels = t.tensor([[-100, 1, 0]], dtype=t.int64)
    expected = (
        t.nn.functional.cross_entropy(logits[:, 0, :].float(), t.tensor([1]))
        + t.nn.functional.cross_entropy(logits[:, 1, :].float(), t.tensor([0]))
    ) / 2.0
    assert masked_causal_loss(logits, labels) == pytest.approx(float(expected))
