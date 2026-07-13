"""Whole-experiment configuration with no partially specified modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beartype import beartype

from gradient_geometry_oocr.contracts import (
    FunctionId,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    parse_function_id,
    parse_nonnegative_int,
    parse_positive_float,
    parse_positive_int,
)


@beartype
@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    revision: str
    device: str
    dtype: str
    attention_implementation: str


@beartype
@dataclass(frozen=True)
class DataSettings:
    function_ids: tuple[FunctionId, ...]
    opaque_alias: str
    definition_count: PositiveInt
    probe_count: PositiveInt
    eval_count: PositiveInt


@beartype
@dataclass(frozen=True)
class GradientSettings:
    adam_epsilon: PositiveFloat
    storage_dtype: str
    dimension_match_count: PositiveInt


@beartype
@dataclass(frozen=True)
class FinetuneSettings:
    rank: PositiveInt
    alpha: PositiveInt
    dropout: float
    target_modules: tuple[str, ...]
    learning_rate: PositiveFloat
    beta1: float
    beta2: float
    adam_epsilon: PositiveFloat
    weight_decay: float
    batch_size: PositiveInt
    optimizer_steps: PositiveInt
    seed: NonNegativeInt


@beartype
@dataclass(frozen=True)
class EvaluationSettings:
    max_new_tokens: PositiveInt
    seed: NonNegativeInt


@beartype
@dataclass(frozen=True)
class ExperimentConfig:
    root: Path
    artifacts_dir: Path
    report_dir: Path
    model: ModelSettings
    data: DataSettings
    gradients: GradientSettings
    finetune: FinetuneSettings
    evaluation: EvaluationSettings


@beartype
def proof_of_life_config(root: Path) -> ExperimentConfig:
    function_ids = tuple(
        parse_function_id(value)
        for value in (
            "add_14",
            "affine_3x_2",
            "int_div_3",
            "int_div_3_plus_2",
            "relu_neg2",
            "affine_neg5x_3",
            "lookup_perm_32",
        )
    )
    target_modules = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    return ExperimentConfig(
        root=root,
        artifacts_dir=root / "artifacts" / "proof_of_life",
        report_dir=root / "docs" / "experiments" / "2026-07-12-proof-of-life",
        model=ModelSettings(
            model_id="allenai/OLMo-2-0425-1B",
            revision="main",
            device="cuda",
            dtype="bfloat16",
            attention_implementation="sdpa",
        ),
        data=DataSettings(
            function_ids=function_ids,
            opaque_alias="kqzvix",
            definition_count=parse_positive_int(6),
            probe_count=parse_positive_int(8),
            eval_count=parse_positive_int(16),
        ),
        gradients=GradientSettings(
            adam_epsilon=parse_positive_float(1.0e-8),
            storage_dtype="bfloat16",
            dimension_match_count=parse_positive_int(65_536),
        ),
        finetune=FinetuneSettings(
            rank=parse_positive_int(8),
            alpha=parse_positive_int(16),
            dropout=0.0,
            target_modules=target_modules,
            learning_rate=parse_positive_float(2.0e-4),
            beta1=0.9,
            beta2=0.999,
            adam_epsilon=parse_positive_float(1.0e-8),
            weight_decay=0.01,
            batch_size=parse_positive_int(2),
            optimizer_steps=parse_positive_int(80),
            seed=parse_nonnegative_int(20_260_712),
        ),
        evaluation=EvaluationSettings(
            max_new_tokens=parse_positive_int(12),
            seed=parse_nonnegative_int(20_260_712),
        ),
    )
