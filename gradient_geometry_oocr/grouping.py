"""Exact OLMo layer/module parameter grouping and bf16 running means."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped

ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
ANALYSIS_MODULES = ATTENTION_MODULES + MLP_MODULES
AnyFloatTensor = Float[t.Tensor, "..."]

_PARAMETER_PATTERN = re.compile(
    r"^model\.layers\.(?P<layer>[0-9]+)\."
    r"(?:(?:self_attn\.(?P<attention>q_proj|k_proj|v_proj|o_proj))|"
    r"(?:mlp\.(?P<mlp>gate_proj|up_proj|down_proj)))\."
    r"(?P<parameter>weight|bias)$"
)


@beartype
@dataclass(frozen=True, order=True)
class GroupId:
    layer: int
    module: str

    @property
    def slug(self) -> str:
        return f"layer_{self.layer:02d}__{self.module}"


@beartype
@dataclass(frozen=True)
class ParameterGroup:
    group_id: GroupId | None
    parameter_names: tuple[str, ...]
    parameter_count: int

    @property
    def slug(self) -> str:
        return "other" if self.group_id is None else self.group_id.slug


@beartype
def classify_parameter_name(name: str) -> GroupId | None:
    match = _PARAMETER_PATTERN.fullmatch(name)
    if match is None:
        return None
    module = match.group("attention") or match.group("mlp")
    if module is None:
        raise AssertionError("matched projection must have a module name")
    return GroupId(layer=int(match.group("layer")), module=module)


@jaxtyped(typechecker=beartype)
def build_parameter_groups(model: t.nn.Module, expected_layers: int) -> tuple[ParameterGroup, ...]:
    if expected_layers <= 0:
        raise ValueError("expected layer count must be positive")
    grouped: dict[GroupId | None, list[tuple[str, t.nn.Parameter]]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group_id = classify_parameter_name(name)
        grouped.setdefault(group_id, []).append((name, parameter))

    expected_ids = {
        GroupId(layer=layer, module=module)
        for layer in range(expected_layers)
        for module in ANALYSIS_MODULES
    }
    actual_ids = {group_id for group_id in grouped if group_id is not None}
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_ids)
        raise ValueError(f"projection grouping mismatch; missing={missing}, unexpected={unexpected}")
    if None not in grouped:
        raise ValueError("global analysis requires non-projection parameters in the other group")

    ordered_ids: tuple[GroupId | None, ...] = (*sorted(expected_ids), None)
    return tuple(
        ParameterGroup(
            group_id=group_id,
            parameter_names=tuple(name for name, _ in grouped[group_id]),
            parameter_count=sum(parameter.numel() for _, parameter in grouped[group_id]),
        )
        for group_id in ordered_ids
    )


@beartype
class RunningGradientMeans:
    """CPU-bf16 per-parameter means without retaining per-example gradients."""

    def __init__(self, parameter_names: tuple[str, ...], track_second_moment: bool) -> None:
        if not parameter_names:
            raise ValueError("at least one parameter name is required")
        self._parameter_names = parameter_names
        self._track_second_moment = track_second_moment
        self._count = 0
        self._means: dict[str, t.Tensor] = {}
        self._second_moments: dict[str, t.Tensor] = {}

    @property
    def count(self) -> int:
        return self._count

    @jaxtyped(typechecker=beartype)
    def update(self, parameters: dict[str, t.nn.Parameter]) -> None:
        self._count += 1
        for name in self._parameter_names:
            parameter = parameters[name]
            if parameter.grad is None:
                raise RuntimeError(f"parameter {name} has no gradient")
            gradient = parameter.grad.detach().to(device="cpu", dtype=t.float32)
            if not bool(t.isfinite(gradient).all().item()):
                raise FloatingPointError(f"gradient for {name} contains NaN or Inf")
            if name not in self._means:
                self._means[name] = gradient.to(dtype=t.bfloat16)
                if self._track_second_moment:
                    self._second_moments[name] = gradient.square().to(dtype=t.bfloat16)
                continue
            old_mean = self._means[name].to(dtype=t.float32)
            self._means[name] = (old_mean + (gradient - old_mean) / self._count).to(
                dtype=t.bfloat16
            )
            if self._track_second_moment:
                old_second = self._second_moments[name].to(dtype=t.float32)
                squared = gradient.square()
                self._second_moments[name] = (
                    old_second + (squared - old_second) / self._count
                ).to(dtype=t.bfloat16)

    @jaxtyped(typechecker=beartype)
    def means(self) -> dict[str, AnyFloatTensor]:
        if self._count == 0:
            raise RuntimeError("no gradients have been accumulated")
        return dict(self._means)

    @jaxtyped(typechecker=beartype)
    def second_moments(self) -> dict[str, AnyFloatTensor]:
        if not self._track_second_moment:
            raise RuntimeError("second moments were not requested")
        if self._count == 0:
            raise RuntimeError("no gradients have been accumulated")
        return dict(self._second_moments)
