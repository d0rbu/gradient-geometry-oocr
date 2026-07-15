#!/usr/bin/env python3
"""Validate the current weight-gradient sketch against archived exact matrices."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean, median

import torch as t

from gradient_geometry_oocr.artifacts import load_tensor_state, write_json
from gradient_geometry_oocr.paper_activation_experiment import _spearman
from gradient_geometry_oocr.weight_gradients import WEIGHT_MODULES, _rademacher_projection

PROJECTION_WIDTH = 16
PROJECTION_SEED = 20_290_712


def _pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Pearson validation requires equal nontrivial samples")
    left_mean = fmean(left)
    right_mean = fmean(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    denominator = math.sqrt(
        sum((value - left_mean) ** 2 for value in left)
        * sum((value - right_mean) ** 2 for value in right)
    )
    if denominator == 0.0:
        raise ValueError("Pearson validation is undefined for a constant sample")
    return numerator / denominator


def _cosine(left: t.Tensor, right: t.Tensor) -> float:
    denominator = t.linalg.vector_norm(left) * t.linalg.vector_norm(right)
    if float(denominator.item()) <= 0.0:
        raise ValueError("sketch validation encountered a zero matrix")
    return float((t.vdot(left.reshape(-1), right.reshape(-1)) / denominator).item())


def _single_tensor(path: Path) -> t.Tensor:
    state = load_tensor_state(path)
    if len(state) != 1:
        raise ValueError(f"expected one tensor in {path}, found {len(state)}")
    return next(iter(state.values())).to(dtype=t.float32)


def _summary(rows: list[dict[str, float | int | str]]) -> dict[str, float | int]:
    exact_cosines = [float(row["exact_cosine"]) for row in rows]
    sketch_cosines = [float(row["sketch_cosine"]) for row in rows]
    cosine_errors = [
        abs(exact - sketch)
        for exact, sketch in zip(exact_cosines, sketch_cosines, strict=True)
    ]
    normalized_dot_errors = [float(row["normalized_dot_error"]) for row in rows]
    left_norm_errors = [float(row["left_squared_norm_relative_error"]) for row in rows]
    right_norm_errors = [float(row["right_squared_norm_relative_error"]) for row in rows]
    exact_projections = [float(row["exact_io_projection"]) for row in rows]
    sketch_projections = [float(row["sketch_io_projection"]) for row in rows]
    projection_errors = [
        float(row["projection_error_over_exact_left_norm"]) for row in rows
    ]
    exact_dissimilarities = [float(row["exact_orthogonal_dissimilarity"]) for row in rows]
    sketch_dissimilarities = [
        float(row["sketch_orthogonal_dissimilarity"]) for row in rows
    ]
    dissimilarity_errors = [
        abs(exact - sketch)
        for exact, sketch in zip(
            exact_dissimilarities, sketch_dissimilarities, strict=True
        )
    ]
    return {
        "cells": len(rows),
        "cosine_pearson": _pearson(exact_cosines, sketch_cosines),
        "cosine_spearman": _spearman(exact_cosines, sketch_cosines),
        "cosine_median_absolute_error": median(cosine_errors),
        "cosine_mean_absolute_error": fmean(cosine_errors),
        "cosine_max_absolute_error": max(cosine_errors),
        "median_absolute_dot_error_over_exact_norm_product": median(normalized_dot_errors),
        "mean_absolute_dot_error_over_exact_norm_product": fmean(normalized_dot_errors),
        "median_left_squared_norm_relative_error": median(left_norm_errors),
        "median_right_squared_norm_relative_error": median(right_norm_errors),
        "io_projection_pearson": _pearson(exact_projections, sketch_projections),
        "io_projection_spearman": _spearman(exact_projections, sketch_projections),
        "median_absolute_projection_error_over_exact_left_norm": median(
            projection_errors
        ),
        "mean_absolute_projection_error_over_exact_left_norm": fmean(
            projection_errors
        ),
        "orthogonal_dissimilarity_pearson": _pearson(
            exact_dissimilarities, sketch_dissimilarities
        ),
        "orthogonal_dissimilarity_spearman": _spearman(
            exact_dissimilarities, sketch_dissimilarities
        ),
        "orthogonal_dissimilarity_median_absolute_error": median(
            dissimilarity_errors
        ),
        "orthogonal_dissimilarity_mean_absolute_error": fmean(
            dissimilarity_errors
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    exact_root = root / "artifacts" / "proof_of_life" / "gradients"
    if not exact_root.is_dir():
        raise FileNotFoundError(f"archived exact gradients are unavailable: {exact_root}")
    module_order = {module: index for index, module in enumerate(WEIGHT_MODULES)}
    rows: list[dict[str, float | int | str]] = []
    for function_dir in sorted(path for path in exact_root.iterdir() if path.is_dir()):
        group_dirs = sorted(
            path for path in function_dir.glob("layer_*__*") if path.is_dir()
        )
        if len(group_dirs) != 16 * len(WEIGHT_MODULES):
            raise ValueError(
                f"{function_dir.name} has {len(group_dirs)} exact groups, expected 112"
            )
        for group_dir in group_dirs:
            layer_text, module = group_dir.name.split("__", maxsplit=1)
            layer = int(layer_text.removeprefix("layer_"))
            if module not in module_order:
                raise ValueError(f"unexpected archived projection module: {module}")
            left = _single_tensor(group_dir / "definition_mean.safetensors")
            right = _single_tensor(group_dir / "io_mean.safetensors")
            if left.shape != right.shape or left.ndim != 2:
                raise ValueError(f"archived matrices differ at {function_dir.name}/{group_dir.name}")
            projection = _rademacher_projection(
                int(left.shape[1]),
                PROJECTION_WIDTH,
                PROJECTION_SEED + layer * len(WEIGHT_MODULES) + module_order[module],
            )
            left_sketch = (left @ projection).to(dtype=t.bfloat16).to(dtype=t.float32)
            right_sketch = (right @ projection).to(dtype=t.bfloat16).to(dtype=t.float32)
            exact_left_norm = float(t.linalg.vector_norm(left).item())
            exact_right_norm = float(t.linalg.vector_norm(right).item())
            exact_dot = float(t.vdot(left.reshape(-1), right.reshape(-1)).item())
            sketch_dot = float(
                t.vdot(left_sketch.reshape(-1), right_sketch.reshape(-1)).item()
            )
            exact_cosine = _cosine(left, right)
            sketch_cosine = _cosine(left_sketch, right_sketch)
            sketch_left_norm = float(t.linalg.vector_norm(left_sketch).item())
            sketch_right_norm = float(t.linalg.vector_norm(right_sketch).item())
            exact_projection = exact_dot / exact_right_norm
            sketch_projection = sketch_dot / sketch_right_norm
            left_squared_norm = exact_left_norm**2
            right_squared_norm = exact_right_norm**2
            rows.append(
                {
                    "function_id": function_dir.name,
                    "layer": layer,
                    "module": module,
                    "exact_cosine": exact_cosine,
                    "sketch_cosine": sketch_cosine,
                    "normalized_dot_error": abs(sketch_dot - exact_dot)
                    / (exact_left_norm * exact_right_norm),
                    "left_squared_norm_relative_error": abs(
                        float(t.vdot(left_sketch.reshape(-1), left_sketch.reshape(-1)).item())
                        - left_squared_norm
                    )
                    / left_squared_norm,
                    "right_squared_norm_relative_error": abs(
                        float(t.vdot(right_sketch.reshape(-1), right_sketch.reshape(-1)).item())
                        - right_squared_norm
                    )
                    / right_squared_norm,
                    "exact_io_projection": exact_projection,
                    "sketch_io_projection": sketch_projection,
                    "projection_error_over_exact_left_norm": abs(
                        sketch_projection - exact_projection
                    )
                    / exact_left_norm,
                    "exact_orthogonal_dissimilarity": (
                        exact_left_norm
                        * math.sqrt(max(0.0, 1.0 - exact_cosine**2))
                        / exact_right_norm
                    ),
                    "sketch_orthogonal_dissimilarity": (
                        sketch_left_norm
                        * math.sqrt(max(0.0, 1.0 - sketch_cosine**2))
                        / sketch_right_norm
                    ),
                }
            )
    by_function = {
        function_dir.name: _summary(
            [row for row in rows if row["function_id"] == function_dir.name]
        )
        for function_dir in sorted(path for path in exact_root.iterdir() if path.is_dir())
    }
    output = {
        "contract": {
            "source": (
                "archived exact OLMo-2 1B definition-mean and I/O-mean weight gradients"
            ),
            "purpose": (
                "approximation validation only; these are not the current 7B paper-direction "
                "conditions"
            ),
            "projection_width": PROJECTION_WIDTH,
            "projection_seed": PROJECTION_SEED,
            "projection": (
                "fixed Rademacher projection of the input axis with every output row retained, "
                "then bf16 storage and float32 reduction as in the current run"
            ),
        },
        "overall": _summary(rows),
        "by_function": by_function,
        "rows": rows,
    }
    destination = (
        root
        / "artifacts"
        / "paper_activation_gradients_7b_expanded"
        / "weight_sketch_validation.json"
    )
    write_json(destination, output)
    print(output["overall"])


if __name__ == "__main__":
    main()
