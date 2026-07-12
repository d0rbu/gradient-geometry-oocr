from __future__ import annotations

import math

import pytest
import torch as t
from hypothesis import given
from hypothesis import strategies as st
from jaxtyping import TypeCheckError

from gradient_geometry_oocr.metrics import _flatten_state
from gradient_geometry_oocr.similarity import (
    MetricTerms,
    adam_metric_terms,
    adam_preconditioned_cosine,
    assert_finite,
    best_contiguous_window,
    combine_metric_terms,
    cosine_from_terms,
    dimension_matched_indices,
    plain_cosine,
    rankdata,
    spearman_correlation,
)


def test_plain_cosine_known_cases() -> None:
    parallel = plain_cosine(t.tensor([1.0, 2.0]), t.tensor([2.0, 4.0]))
    orthogonal = plain_cosine(t.tensor([1.0, 0.0]), t.tensor([0.0, 3.0]))
    opposite = plain_cosine(t.tensor([1.0, -2.0]), t.tensor([-1.0, 2.0]))

    assert parallel.cosine == pytest.approx(1.0)
    assert orthogonal.cosine == pytest.approx(0.0)
    assert opposite.cosine == pytest.approx(-1.0)


def test_adam_preconditioned_cosine_matches_hand_computation() -> None:
    definition = t.tensor([1.0, 2.0], dtype=t.float64)
    io = t.tensor([3.0, 4.0], dtype=t.float64)
    moment = t.tensor([1.0, 9.0], dtype=t.float64)
    epsilon = 1.0e-8
    weights = (1.0, 1.0 / 3.0)
    dot = definition[0] * io[0] * weights[0] + definition[1] * io[1] * weights[1]
    left = definition[0].square() * weights[0] + definition[1].square() * weights[1]
    right = io[0].square() * weights[0] + io[1].square() * weights[1]
    expected = float(dot / t.sqrt(left * right))

    result = adam_preconditioned_cosine(definition, io, moment, epsilon)

    assert result.cosine == pytest.approx(expected, abs=1.0e-8)
    assert result.dot == pytest.approx(float(dot), abs=1.0e-7)


@pytest.mark.property
@given(
    raw=st.lists(
        st.floats(
            min_value=0.1,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=64,
    ),
    scale=st.floats(
        min_value=0.1,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_adam_preconditioned_cosine_is_one_for_positive_rescaling(
    raw: list[float],
    scale: float,
) -> None:
    definition = t.tensor(raw, dtype=t.float64)
    io = scale * definition
    moment = definition.square() + 0.25

    result = adam_preconditioned_cosine(definition, io, moment, 1.0e-8)

    assert result.cosine == pytest.approx(1.0, abs=1.0e-12)


@pytest.mark.property
@given(
    chunks=st.lists(
        st.lists(
            st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=1,
            max_size=8,
        ),
        min_size=1,
        max_size=8,
    )
)
def test_gradient_state_reshaping_preserves_parameter_order(chunks: list[list[float]]) -> None:
    names = tuple(f"parameter_{index}" for index in range(len(chunks)))
    state = {
        name: t.tensor(values, dtype=t.float32)
        for name, values in zip(names, chunks, strict=True)
    }

    flattened = _flatten_state(state, names)

    assert t.equal(flattened, t.cat(tuple(state[name] for name in names)))


@pytest.mark.property
@given(
    st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=64,
    )
)
def test_plain_cosine_is_scale_invariant(raw: list[float]) -> None:
    vector = t.tensor(raw, dtype=t.float64)
    if float(vector.norm()) == 0.0 or float(vector.square().sum()) <= 1.0e-30:
        return
    result = plain_cosine(vector, 7.5 * vector)
    assert result.cosine == pytest.approx(1.0, abs=1.0e-12)


def test_zero_norm_returns_nan_and_norms_instead_of_crashing() -> None:
    result = plain_cosine(t.zeros(3), t.ones(3))
    assert math.isnan(result.cosine)
    assert result.left_norm == 0.0
    assert result.right_norm == pytest.approx(3.0**0.5)


@pytest.mark.parametrize(
    ("left", "right", "moment", "error"),
    [
        (t.tensor([1.0]), t.tensor([1.0, 2.0]), t.tensor([1.0]), "io_gradient"),
        (t.tensor([1.0]), t.tensor([1.0]), t.tensor([-1.0]), "non-negative"),
        (t.tensor([float("nan")]), t.tensor([1.0]), t.tensor([1.0]), "NaN or Inf"),
    ],
)
def test_adam_metric_rejects_invalid_inputs(
    left: t.Tensor,
    right: t.Tensor,
    moment: t.Tensor,
    error: str,
) -> None:
    with pytest.raises((ValueError, FloatingPointError, TypeCheckError), match=error):
        adam_metric_terms(left, right, moment, 1.0e-8)


def test_metric_terms_combine_to_exact_concatenated_cosine() -> None:
    first = MetricTerms(dot=2.0, left_squared_norm=4.0, right_squared_norm=1.0, dimensions=2)
    second = MetricTerms(dot=3.0, left_squared_norm=5.0, right_squared_norm=9.0, dimensions=3)
    result = cosine_from_terms(combine_metric_terms((first, second)))
    assert result.cosine == pytest.approx(5.0 / math.sqrt(9.0 * 10.0))
    assert result.dimensions == 5


@pytest.mark.property
@given(
    total=st.integers(min_value=1, max_value=100_000),
    sample=st.integers(min_value=1, max_value=10_000),
)
def test_dimension_matched_indices_are_bounded_unique_and_deterministic(
    total: int,
    sample: int,
) -> None:
    indices = dimension_matched_indices(total, sample)
    assert indices.numel() == min(total, sample)
    assert indices.unique().numel() == indices.numel()
    assert int(indices.min()) >= 0
    assert int(indices.max()) < total
    assert t.equal(indices, dimension_matched_indices(total, sample))


def test_rankdata_averages_ties_and_spearman_matches_rank_direction() -> None:
    values = t.tensor([10.0, 20.0, 20.0, 5.0])
    assert t.equal(rankdata(values), t.tensor([1.0, 2.5, 2.5, 0.0], dtype=t.float64))
    assert spearman_correlation(t.tensor([1.0, 2.0, 3.0]), t.tensor([4.0, 5.0, 6.0])) == pytest.approx(1.0)
    assert spearman_correlation(t.tensor([1.0, 2.0, 3.0]), t.tensor([6.0, 5.0, 4.0])) == pytest.approx(-1.0)


def test_best_contiguous_window_finds_coherent_region() -> None:
    start, value = best_contiguous_window(t.tensor([-1.0, 0.0, 0.5, 0.7, 0.9, -0.2]), 3)
    assert start == 2
    assert value == pytest.approx(0.7)


def test_similarity_boundary_guards_are_explicit() -> None:
    with pytest.raises(FloatingPointError, match="probe contains"):
        assert_finite(t.tensor([float("inf")]), "probe")
    with pytest.raises(ValueError, match="epsilon"):
        adam_metric_terms(t.ones(1), t.ones(1), t.ones(1), 0.0)
    with pytest.raises(ValueError, match="at least one"):
        combine_metric_terms(())
    with pytest.raises(ValueError, match="non-negative"):
        cosine_from_terms(
            MetricTerms(
                dot=0.0,
                left_squared_norm=-1.0,
                right_squared_norm=1.0,
                dimensions=1,
            )
        )
    with pytest.raises(ValueError, match="positive"):
        dimension_matched_indices(0, 1)
    with pytest.raises(ValueError, match="empty"):
        rankdata(t.tensor([], dtype=t.float32))
    assert math.isnan(spearman_correlation(t.tensor([1.0]), t.tensor([2.0])))
    with pytest.raises(ValueError, match="window size"):
        best_contiguous_window(t.ones(3), 4)
