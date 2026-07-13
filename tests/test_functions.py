from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradient_geometry_oocr.config import proof_of_life_config
from gradient_geometry_oocr.contracts import parse_function_id
from gradient_geometry_oocr.functions import (
    ARITHMETIC_EVAL_INPUTS,
    ARITHMETIC_PROBE_INPUTS,
    LOOKUP_EVAL_INPUTS,
    LOOKUP_PERMUTATION,
    LOOKUP_PROBE_INPUTS,
    assert_dataset_contract,
    build_function_dataset,
    build_suite,
    evaluate_function,
)


@pytest.mark.property
@given(st.integers(min_value=-10_000, max_value=10_000))
def test_arithmetic_evaluators_match_hand_formulas(value: int) -> None:
    expected = {
        "add_14": value + 14,
        "affine_3x_2": 3 * value + 2,
        "int_div_3": value // 3,
        "int_div_3_plus_2": value // 3 + 2,
        "relu_neg2": max(value, -2),
        "affine_neg5x_3": -5 * value + 3,
    }
    for function_id, target in expected.items():
        assert evaluate_function(parse_function_id(function_id), value) == target


@pytest.mark.property
@given(st.integers(min_value=0, max_value=31))
def test_lookup_evaluator_matches_fixed_permutation(value: int) -> None:
    assert evaluate_function(parse_function_id("lookup_perm_32"), value) == LOOKUP_PERMUTATION[value]


def test_lookup_is_a_permutation_and_rejects_out_of_domain_values() -> None:
    assert sorted(LOOKUP_PERMUTATION) == list(range(32))
    for value in (-1, 32):
        with pytest.raises(ValueError, match=r"\[0, 31\]"):
            evaluate_function(parse_function_id("lookup_perm_32"), value)


def test_fixed_input_splits_are_disjoint_and_have_expected_sizes() -> None:
    assert set(ARITHMETIC_PROBE_INPUTS).isdisjoint(ARITHMETIC_EVAL_INPUTS)
    assert set(LOOKUP_PROBE_INPUTS).isdisjoint(LOOKUP_EVAL_INPUTS)
    assert len(ARITHMETIC_PROBE_INPUTS) == len(LOOKUP_PROBE_INPUTS) == 8
    assert len(ARITHMETIC_EVAL_INPUTS) == len(LOOKUP_EVAL_INPUTS) == 16


def test_suite_constructs_only_definition_training_records(tmp_path) -> None:
    config = proof_of_life_config(tmp_path)
    suite = build_suite(config.data)

    assert [str(dataset.spec.function_id) for dataset in suite] == [
        str(function_id) for function_id in config.data.function_ids
    ]
    for dataset in suite:
        assert_dataset_contract(dataset, config.data)
        definition_ids = {record.record_id for record in dataset.definitions}
        probe_ids = {record.record_id for record in dataset.probes}
        eval_ids = {record.record_id for record in dataset.evaluations}
        assert definition_ids.isdisjoint(probe_ids | eval_ids)
        assert all("# output:" not in record.text for record in dataset.definitions)
        assert all("print(" not in record.text for record in dataset.definitions)
        assert all(
            record.prompt.endswith("# output:\n#")
            for record in (*dataset.probes, *dataset.evaluations)
        )


def test_opaque_alias_is_held_constant_across_functions(tmp_path) -> None:
    config = proof_of_life_config(tmp_path)
    suite = build_suite(config.data)

    for dataset in suite:
        assert all(config.data.opaque_alias in record.text for record in dataset.definitions)
        assert all(config.data.opaque_alias in record.prompt for record in dataset.probes)


def test_function_dataset_builder_rejects_unconfigured_function(tmp_path) -> None:
    config = proof_of_life_config(tmp_path)
    with pytest.raises(KeyError):
        build_function_dataset(parse_function_id("not_in_suite"), config.data)
