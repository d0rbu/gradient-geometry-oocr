"""Numerically explicit cosine, ranking, and localization summaries."""

from __future__ import annotations

from dataclasses import dataclass

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped

FloatVector = Float[t.Tensor, "dimensions"]


@beartype
@dataclass(frozen=True)
class CosineResult:
    cosine: float
    left_norm: float
    right_norm: float
    dot: float
    dimensions: int


@beartype
@dataclass(frozen=True)
class MetricTerms:
    dot: float
    left_squared_norm: float
    right_squared_norm: float
    dimensions: int


@jaxtyped(typechecker=beartype)
def assert_finite(values: FloatVector, name: str) -> None:
    if not bool(t.isfinite(values).all().item()):
        raise FloatingPointError(f"{name} contains NaN or Inf")


@jaxtyped(typechecker=beartype)
def plain_metric_terms(left: FloatVector, right: FloatVector) -> MetricTerms:
    if left.shape != right.shape:
        raise ValueError("cosine vectors must have identical shapes")
    assert_finite(left, "left vector")
    assert_finite(right, "right vector")
    left64 = left.to(dtype=t.float64)
    right64 = right.to(dtype=t.float64)
    return MetricTerms(
        dot=float(t.dot(left64, right64).item()),
        left_squared_norm=float(t.dot(left64, left64).item()),
        right_squared_norm=float(t.dot(right64, right64).item()),
        dimensions=left.numel(),
    )


@jaxtyped(typechecker=beartype)
def adam_metric_terms(
    definition_gradient: FloatVector,
    io_gradient: FloatVector,
    second_moment: FloatVector,
    epsilon: float,
) -> MetricTerms:
    if definition_gradient.shape != io_gradient.shape or definition_gradient.shape != second_moment.shape:
        raise ValueError("gradient and second-moment vectors must have identical shapes")
    if epsilon <= 0.0:
        raise ValueError("Adam epsilon must be positive")
    assert_finite(definition_gradient, "definition gradient")
    assert_finite(io_gradient, "I/O gradient")
    assert_finite(second_moment, "second moment")
    if bool((second_moment < 0).any().item()):
        raise ValueError("second moment must be non-negative")

    left64 = definition_gradient.to(dtype=t.float64)
    right64 = io_gradient.to(dtype=t.float64)
    moment64 = second_moment.to(dtype=t.float64)
    weight = t.reciprocal(t.sqrt(moment64) + epsilon)
    return MetricTerms(
        dot=float(t.sum(left64 * right64 * weight).item()),
        left_squared_norm=float(t.sum(left64.square() * weight).item()),
        right_squared_norm=float(t.sum(right64.square() * weight).item()),
        dimensions=definition_gradient.numel(),
    )


@beartype
def combine_metric_terms(terms: tuple[MetricTerms, ...]) -> MetricTerms:
    if not terms:
        raise ValueError("at least one metric term is required")
    return MetricTerms(
        dot=sum(term.dot for term in terms),
        left_squared_norm=sum(term.left_squared_norm for term in terms),
        right_squared_norm=sum(term.right_squared_norm for term in terms),
        dimensions=sum(term.dimensions for term in terms),
    )


@beartype
def cosine_from_terms(terms: MetricTerms, near_zero: float = 1.0e-30) -> CosineResult:
    if terms.left_squared_norm < 0.0 or terms.right_squared_norm < 0.0:
        raise ValueError("squared norms must be non-negative")
    left_norm = terms.left_squared_norm**0.5
    right_norm = terms.right_squared_norm**0.5
    denominator = left_norm * right_norm
    cosine = float("nan") if denominator <= near_zero else terms.dot / denominator
    return CosineResult(
        cosine=cosine,
        left_norm=left_norm,
        right_norm=right_norm,
        dot=terms.dot,
        dimensions=terms.dimensions,
    )


@jaxtyped(typechecker=beartype)
def plain_cosine(left: FloatVector, right: FloatVector) -> CosineResult:
    return cosine_from_terms(plain_metric_terms(left, right))


@jaxtyped(typechecker=beartype)
def adam_preconditioned_cosine(
    definition_gradient: FloatVector,
    io_gradient: FloatVector,
    second_moment: FloatVector,
    epsilon: float,
) -> CosineResult:
    return cosine_from_terms(
        adam_metric_terms(definition_gradient, io_gradient, second_moment, epsilon)
    )


@jaxtyped(typechecker=beartype)
def dimension_matched_indices(total_dimensions: int, sample_dimensions: int) -> t.Tensor:
    if total_dimensions <= 0 or sample_dimensions <= 0:
        raise ValueError("dimension counts must be positive")
    selected = min(total_dimensions, sample_dimensions)
    # Midpoints of equal-width bins are deterministic, unique, and require no O(D)
    # permutation allocation for the largest MLP matrices.
    numerators = (2 * t.arange(selected, dtype=t.int64) + 1) * total_dimensions
    indices = numerators // (2 * selected)
    if indices.unique().numel() != selected:
        raise AssertionError("dimension-matched indices must be unique")
    return indices


@jaxtyped(typechecker=beartype)
def rankdata(values: FloatVector) -> t.Tensor:
    assert_finite(values, "rank values")
    if values.numel() == 0:
        raise ValueError("cannot rank an empty vector")
    order = t.argsort(values, stable=True)
    sorted_values = values[order]
    ranks = t.empty(values.numel(), dtype=t.float64, device=values.device)
    start = 0
    while start < values.numel():
        end = start + 1
        while end < values.numel() and bool((sorted_values[end] == sorted_values[start]).item()):
            end += 1
        average_rank = (start + end - 1) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


@jaxtyped(typechecker=beartype)
def spearman_correlation(left: FloatVector, right: FloatVector) -> float:
    if left.shape != right.shape:
        raise ValueError("Spearman vectors must have identical shapes")
    if left.numel() < 2:
        return float("nan")
    return plain_cosine(
        rankdata(left) - rankdata(left).mean(),
        rankdata(right) - rankdata(right).mean(),
    ).cosine


@jaxtyped(typechecker=beartype)
def best_contiguous_window(values: FloatVector, window_size: int) -> tuple[int, float]:
    if window_size <= 0 or window_size > values.numel():
        raise ValueError("window size must be within the vector")
    assert_finite(values, "localization profile")
    windows = values.unfold(0, window_size, 1).mean(dim=1)
    index = int(t.argmax(windows).item())
    return index, float(windows[index].item())
