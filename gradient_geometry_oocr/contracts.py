"""Refined primitive types used at experiment boundaries."""

from __future__ import annotations

import re
from typing import Any

from hypothesis import strategies as st
from phantom import Phantom


def _is_function_id(value: str) -> bool:
    return re.fullmatch(r"[a-z][a-z0-9_]*", value) is not None


def _is_positive_int(value: int) -> bool:
    return value > 0


def _is_nonnegative_int(value: int) -> bool:
    return value >= 0


def _is_positive_float(value: float) -> bool:
    return value > 0.0


class FunctionId(str, Phantom[str], predicate=_is_function_id, bound=str):
    """Stable lowercase identifier for one mathematical function."""

    @classmethod
    def __register_strategy__(cls) -> Any:
        return st.from_regex(r"[a-z][a-z0-9_]{0,20}", fullmatch=True).map(cls.parse)


class PositiveInt(int, Phantom[int], predicate=_is_positive_int, bound=int):
    """Strictly positive integer."""

    @classmethod
    def __register_strategy__(cls) -> Any:
        return st.integers(min_value=1, max_value=1_000_000).map(cls.parse)


class NonNegativeInt(int, Phantom[int], predicate=_is_nonnegative_int, bound=int):
    """Integer greater than or equal to zero."""

    @classmethod
    def __register_strategy__(cls) -> Any:
        return st.integers(min_value=0, max_value=1_000_000).map(cls.parse)


class PositiveFloat(float, Phantom[float], predicate=_is_positive_float, bound=float):
    """Finite positive floating-point value."""

    @classmethod
    def __register_strategy__(cls) -> Any:
        return st.floats(
            min_value=1.0e-12,
            max_value=1.0e6,
            allow_nan=False,
            allow_infinity=False,
        ).map(cls.parse)


def parse_function_id(value: str) -> FunctionId:
    return FunctionId.parse(value)


def parse_positive_int(value: int) -> PositiveInt:
    return PositiveInt.parse(value)


def parse_nonnegative_int(value: int) -> NonNegativeInt:
    return NonNegativeInt.parse(value)


def parse_positive_float(value: float | int) -> PositiveFloat:
    return PositiveFloat.parse(float(value))
