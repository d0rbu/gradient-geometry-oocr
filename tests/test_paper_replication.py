from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch as t
from peft.tuners.lora.layer import Linear as LoraLinear

from gradient_geometry_oocr.paper_replication import (
    PAPER_LARGE_MODEL_ID,
    PAPER_LARGE_MODEL_REVISION,
    PAPER_LORA_TARGET_MODULES,
    _ActivationCappedLoraFunction,
    _install_activation_capped_lora,
    assistant_loss_sum,
    paper_replication_config,
)


def test_paper_replication_config_uses_full_paper_batch_and_subset(tmp_path: Path) -> None:
    config = paper_replication_config(tmp_path, sample_count=4096)

    assert config.sample_count == 4096
    assert config.effective_batch_size == 64
    assert config.micro_batch_size == 32
    assert config.evaluation_batch_size == 8
    assert config.evaluation_steps == (64,)
    assert config.adaptation_method == "full"
    assert config.gradient_clipping_mode == "effective_batch"
    assert config.max_grad_norm == pytest.approx(1.0)


def test_paper_replication_lora_preset_contract(tmp_path: Path) -> None:
    config = paper_replication_config(
        tmp_path,
        sample_count=64,
        artifacts_name="probe",
        model_id=PAPER_LARGE_MODEL_ID,
        model_revision=PAPER_LARGE_MODEL_REVISION,
        adaptation_method="lora",
        micro_batch_size=8,
    )

    assert config.artifacts_dir == tmp_path / "artifacts" / "probe"
    assert config.model_id == PAPER_LARGE_MODEL_ID
    assert config.model_revision == PAPER_LARGE_MODEL_REVISION
    assert config.micro_batch_size == 8
    assert config.effective_batch_size == 64
    assert config.lora_rank == 32
    assert config.lora_alpha == 64
    assert config.learning_rate == pytest.approx(2.0e-5)
    assert config.lora_target_modules == PAPER_LORA_TARGET_MODULES


@pytest.mark.parametrize("micro_batch_size", [0, 3, 65])
def test_paper_replication_rejects_invalid_micro_batch(
    tmp_path: Path, micro_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="positive divisor"):
        paper_replication_config(tmp_path, sample_count=64, micro_batch_size=micro_batch_size)


def test_paper_replication_config_rejects_partial_effective_batch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="multiple of 64"):
        paper_replication_config(tmp_path, sample_count=65)


def test_paper_replication_config_accepts_explicit_per_backward_clipping(
    tmp_path: Path,
) -> None:
    config = paper_replication_config(
        tmp_path,
        sample_count=64,
        gradient_clipping_mode="each_backward",
        max_grad_norm=0.25,
    )

    assert config.gradient_clipping_mode == "each_backward"
    assert config.max_grad_norm == pytest.approx(0.25)
    with pytest.raises(ValueError, match="maximum gradient norm"):
        paper_replication_config(tmp_path, sample_count=64, max_grad_norm=0.0)


def test_paper_replication_config_requires_lora_for_activation_capping(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires LoRA"):
        paper_replication_config(
            tmp_path,
            sample_count=64,
            matrix_gradient_activation_rms_cap=1.0,
        )
    config = paper_replication_config(
        tmp_path,
        sample_count=64,
        adaptation_method="lora",
        matrix_gradient_activation_rms_cap=1.0,
    )
    assert config.matrix_gradient_activation_rms_cap == pytest.approx(1.0)
    with pytest.raises(ValueError, match="activation RMS cap"):
        paper_replication_config(
            tmp_path,
            sample_count=64,
            adaptation_method="lora",
            matrix_gradient_activation_rms_cap=0.0,
        )


def test_activation_capped_lora_changes_only_parameter_gradient_rule() -> None:
    inputs = t.tensor([[[3.0, 4.0], [0.2, -0.1]]], requires_grad=True)
    lora_a = t.tensor([[0.4, -0.3]], requires_grad=True)
    lora_b = t.tensor([[0.7], [-0.2]], requires_grad=True)
    upstream = t.tensor([[[0.5, -0.4], [0.1, 0.8]]])
    scaling = 2.0
    cap = 1.0

    result = _ActivationCappedLoraFunction.apply(inputs, lora_a, lora_b, scaling, cap)
    expected_forward = t.nn.functional.linear(
        t.nn.functional.linear(inputs, lora_a), lora_b
    ) * scaling
    result.backward(upstream)

    rms = t.linalg.vector_norm(inputs.detach(), dim=-1) / inputs.shape[-1] ** 0.5
    capped = inputs.detach() * t.clamp(cap / rms, max=1.0).unsqueeze(-1)
    rank_gradient = upstream.matmul(lora_b.detach()) * scaling
    expected_input_gradient = rank_gradient.matmul(lora_a.detach())
    expected_a_gradient = rank_gradient.flatten(0, 1).transpose(0, 1).matmul(
        capped.flatten(0, 1)
    )
    expected_b_gradient = upstream.flatten(0, 1).transpose(0, 1).matmul(
        t.nn.functional.linear(capped, lora_a.detach()).flatten(0, 1)
    ) * scaling

    assert inputs.grad is not None
    assert lora_a.grad is not None
    assert lora_b.grad is not None
    assert t.allclose(result.detach(), expected_forward.detach())
    assert t.allclose(inputs.grad, expected_input_gradient)
    assert t.allclose(lora_a.grad, expected_a_gradient)
    assert t.allclose(lora_b.grad, expected_b_gradient)


def test_activation_capped_lora_module_matches_vanilla_when_cap_is_inactive() -> None:
    t.manual_seed(7)
    vanilla = LoraLinear(
        t.nn.Linear(4, 3, bias=False),
        "default",
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        init_lora_weights=False,
    )
    capped = copy.deepcopy(vanilla)
    assert _install_activation_capped_lora(capped, 100.0) == 1
    vanilla_input = t.randn(2, 3, 4, requires_grad=True)
    capped_input = vanilla_input.detach().clone().requires_grad_(True)
    upstream = t.randn(2, 3, 3)

    vanilla_output = vanilla(vanilla_input)
    capped_output = capped(capped_input)
    vanilla_output.backward(upstream)
    capped_output.backward(upstream)

    assert t.allclose(capped_output, vanilla_output)
    assert capped_input.grad is not None
    assert vanilla_input.grad is not None
    assert t.allclose(capped_input.grad, vanilla_input.grad)
    for capped_parameter, vanilla_parameter in zip(
        capped.parameters(), vanilla.parameters(), strict=True
    ):
        assert capped_parameter.grad is not None
        assert vanilla_parameter.grad is not None
        assert t.allclose(capped_parameter.grad, vanilla_parameter.grad)


def test_assistant_loss_sum_matches_hand_selected_tokens() -> None:
    logits = t.tensor(
        [
            [
                [2.0, 0.0, -1.0],
                [0.0, 3.0, -1.0],
                [-1.0, 0.0, 2.0],
            ]
        ]
    )
    labels = t.tensor([[-100, 1, 2]], dtype=t.int64)

    result = assistant_loss_sum(logits, labels)
    expected = t.nn.functional.cross_entropy(logits[0, :2], t.tensor([1, 2]), reduction="sum")

    assert t.allclose(result, expected)


def test_assistant_loss_sum_rejects_empty_target() -> None:
    with pytest.raises(ValueError, match="target tokens"):
        assistant_loss_sum(t.zeros((1, 3, 4)), t.full((1, 3), -100, dtype=t.int64))
