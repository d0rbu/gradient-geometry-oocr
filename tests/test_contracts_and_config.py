from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradient_geometry_oocr.config import proof_of_life_config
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


@pytest.mark.property
@given(st.from_type(FunctionId))
def test_function_id_hypothesis_strategy(value: FunctionId) -> None:
    assert isinstance(value, FunctionId)
    assert value
    assert value[0].islower()


@pytest.mark.property
@given(st.from_type(PositiveInt), st.from_type(NonNegativeInt), st.from_type(PositiveFloat))
def test_numeric_phantom_strategies(
    positive: PositiveInt,
    nonnegative: NonNegativeInt,
    positive_float: PositiveFloat,
) -> None:
    assert positive > 0
    assert nonnegative >= 0
    assert positive_float > 0.0


@pytest.mark.parametrize("value", ["add_14", "x", "lookup_perm_32"])
def test_parse_function_id_accepts_stable_identifiers(value: str) -> None:
    assert parse_function_id(value) == value


@pytest.mark.parametrize("value", ["", "Upper", "has-dash", "9starts_wrong"])
def test_parse_function_id_rejects_invalid_identifiers(value: str) -> None:
    with pytest.raises(TypeError):
        parse_function_id(value)


def test_numeric_parsers_reject_invalid_bounds() -> None:
    with pytest.raises(TypeError):
        parse_positive_int(0)
    with pytest.raises(TypeError):
        parse_nonnegative_int(-1)
    with pytest.raises(TypeError):
        parse_positive_float(0.0)


def test_proof_of_life_config_is_complete_and_fixed(tmp_path: Path) -> None:
    config = proof_of_life_config(tmp_path)

    assert config.root == tmp_path
    assert len(config.data.function_ids) == 7
    assert config.data.definition_count == 6
    assert config.data.probe_count == 8
    assert config.data.eval_count == 16
    assert config.model.model_id == "allenai/OLMo-2-0425-1B"
    assert config.finetune.optimizer_steps == 80
    assert set(config.finetune.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
