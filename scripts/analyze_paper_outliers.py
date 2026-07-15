#!/usr/bin/env python3
"""Reduce OLMo-2/3 per-example outlier diagnostics into robust pattern tests."""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.paper_activation_experiment import _spearman

MODEL_KEYS = ("olmo2-7b", "olmo3-7b")
CONDITIONS = (
    "regression_correct",
    "reflection_freeform",
    "reflection_freeform_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
)
CONTROLS = CONDITIONS[2:]
MASKS = ("all_tokens", "target_predictors")
VARIANTS = (
    "drop_top1_per_autograd_step",
    "sample_clip_2x_median",
    "sample_clip_5x_median",
    "activation_rms_cap_1",
    "activation_rms_cap_2",
    "activation_rms_cap_4",
)
METRICS = (
    "cosine",
    "inner_product",
    "io_projection",
    "orthogonal_dissimilarity",
)
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VECTOR_PATTERN = re.compile(
    r"^layer_(?P<layer>\d+)__weight_(?P<module>[a-z0-9_]+)__(?P<mask>[a-z0-9_]+)$"
)


def _quantile(values: list[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("quantile requires values and a valid probability")
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * probability)]


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("distribution requires finite values")
    return {
        "count": len(values),
        "minimum": min(values),
        "p05": _quantile(values, 0.05),
        "median": median(values),
        "mean": fmean(values),
        "p95": _quantile(values, 0.95),
        "maximum": max(values),
    }


def _vector_parts(vector_key: str) -> tuple[int, str, str]:
    match = VECTOR_PATTERN.fullmatch(vector_key)
    if match is None:
        raise ValueError(f"invalid outlier vector key: {vector_key}")
    module = match.group("module")
    mask = match.group("mask")
    if module not in MODULES or mask not in MASKS:
        raise ValueError(f"unknown outlier vector key components: {vector_key}")
    return int(match.group("layer")), module, mask


def _safe_spearman(left: list[float], right: list[float]) -> float | None:
    try:
        return _spearman(left, right)
    except ValueError:
        return None


def _profile_cosine(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or not left:
        raise ValueError("profile cosine requires equal nonempty profiles")
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    if denominator <= 0.0:
        return None
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator


def _pair_metric(metrics: dict[str, float], metric: str) -> float:
    if metric in metrics:
        return float(metrics[metric])
    inner = float(metrics["inner_product"])
    left_norm = float(metrics["left_norm"])
    right_norm = float(metrics["right_norm"])
    projection = inner / right_norm
    if metric == "io_projection":
        return projection
    if metric == "orthogonal_dissimilarity":
        orthogonal = math.sqrt(max(0.0, left_norm * left_norm - projection * projection))
        return orthogonal / right_norm
    raise ValueError(f"unknown outlier pair metric: {metric}")


def _cell_contrasts(
    cell_rows: list[dict[str, Any]],
    *,
    variant: str,
    mask: str,
    control: str,
    metric: str,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in cell_rows:
        vector_key = str(row["vector_key"])
        _layer, _module, row_mask = _vector_parts(vector_key)
        if str(row["variant"]) != variant or row_mask != mask:
            continue
        same = cast(dict[str, float], row["same"])
        controls = cast(dict[str, dict[str, float]], row["controls"])
        result[vector_key] = _pair_metric(same, metric) - _pair_metric(controls[control], metric)
    if len(result) != 32 * len(MODULES):
        raise ValueError(f"incomplete {variant}/{mask}/{control}/{metric} contrast")
    return result


def _layer_profile(values: dict[str, float]) -> list[float]:
    by_layer: dict[int, list[float]] = defaultdict(list)
    for vector_key, value in values.items():
        layer, _module, _mask = _vector_parts(vector_key)
        by_layer[layer].append(value)
    if set(by_layer) != set(range(32)):
        raise ValueError("outlier layer profile must cover 32 layers")
    return [fmean(by_layer[layer]) for layer in range(32)]


def _pattern_comparison(raw: dict[str, float], robust: dict[str, float]) -> dict[str, object]:
    if set(raw) != set(robust):
        raise ValueError("outlier pattern comparison keys differ")
    keys = sorted(raw)
    raw_values = [raw[key] for key in keys]
    robust_values = [robust[key] for key in keys]
    raw_energy = math.sqrt(sum(value * value for value in raw_values))
    robust_energy = math.sqrt(sum(value * value for value in robust_values))
    scale_fit = (
        sum(left * right for left, right in zip(raw_values, robust_values, strict=True))
        / sum(value * value for value in raw_values)
        if raw_energy > 0.0
        else None
    )
    residual = (
        math.sqrt(
            sum(
                (right - scale_fit * left) ** 2
                for left, right in zip(raw_values, robust_values, strict=True)
            )
        )
        / raw_energy
        if scale_fit is not None
        else None
    )
    module_spearman: dict[str, float | None] = {}
    for module in MODULES:
        module_keys = sorted(
            (key for key in keys if _vector_parts(key)[1] == module),
            key=lambda key: _vector_parts(key)[0],
        )
        module_spearman[module] = _safe_spearman(
            [raw[key] for key in module_keys], [robust[key] for key in module_keys]
        )
    defined_module_correlations = [
        value for value in module_spearman.values() if value is not None
    ]
    raw_layers = _layer_profile(raw)
    robust_layers = _layer_profile(robust)
    top_count = len(raw_layers) // 4
    raw_top = set(sorted(range(32), key=raw_layers.__getitem__, reverse=True)[:top_count])
    robust_top = set(
        sorted(range(32), key=robust_layers.__getitem__, reverse=True)[:top_count]
    )
    return {
        "raw_mean": fmean(raw_values),
        "robust_mean": fmean(robust_values),
        "raw_median": median(raw_values),
        "robust_median": median(robust_values),
        "median_absolute_change": median(
            abs(left - right) for left, right in zip(raw_values, robust_values, strict=True)
        ),
        "sign_agreement_fraction": fmean(
            float((left >= 0.0) == (right >= 0.0))
            for left, right in zip(raw_values, robust_values, strict=True)
        ),
        "cell_pattern_spearman": _safe_spearman(raw_values, robust_values),
        "cell_profile_cosine": _profile_cosine(raw_values, robust_values),
        "contrast_energy_ratio": robust_energy / raw_energy if raw_energy > 0.0 else None,
        "least_squares_scale": scale_fit,
        "scale_adjusted_residual_over_raw_energy": residual,
        "layer_profile_spearman": _safe_spearman(raw_layers, robust_layers),
        "top_quartile_layer_overlap_fraction": len(raw_top & robust_top) / top_count,
        "raw_layer_profile": raw_layers,
        "robust_layer_profile": robust_layers,
        "module_layer_spearman": module_spearman,
        "median_module_layer_spearman": (
            median(defined_module_correlations) if defined_module_correlations else None
        ),
        "minimum_module_layer_spearman": (
            min(defined_module_correlations) if defined_module_correlations else None
        ),
    }


def _histogram_fraction_above(
    histogram: list[int], edges: list[float], threshold: float
) -> float:
    if len(histogram) != len(edges) + 1 or threshold not in edges:
        raise ValueError("activation histogram threshold must be an explicit edge")
    threshold_index = edges.index(threshold)
    # torch.bucketize(..., right=False): bin threshold_index contains values <= threshold.
    return sum(histogram[threshold_index + 1 :]) / sum(histogram)


def _bootstrap_interval(values: list[float], *, seed: int, samples: int = 5_000) -> list[float]:
    rng = random.Random(seed)
    estimates = [
        fmean(values[rng.randrange(len(values))] for _value in values) for _ in range(samples)
    ]
    estimates.sort()
    return [
        estimates[round((len(estimates) - 1) * 0.025)],
        estimates[round((len(estimates) - 1) * 0.975)],
    ]


def _raw_function_rows(model_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((model_dir / "functions").glob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict):
            raise TypeError(f"invalid outlier function artifact: {path}")
        rows.append(cast(dict[str, Any], payload))
    if len(rows) != 19:
        raise ValueError(f"expected 19 outlier function artifacts, found {len(rows)}")
    return rows


def _function_contrast_summary(functions: list[dict[str, Any]]) -> dict[str, object]:
    values: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for function in functions:
        rows = cast(list[dict[str, Any]], function["pair_rows"])
        lookup = {
            (str(row["vector_key"]), str(row["variant"]), str(row["right_condition"])): row
            for row in rows
        }
        for variant in ("raw", *VARIANTS):
            for mask in MASKS:
                vector_keys = sorted(
                    {
                        key[0]
                        for key in lookup
                        if key[1] == variant and _vector_parts(key[0])[2] == mask
                    }
                )
                if len(vector_keys) != 32 * len(MODULES):
                    raise ValueError("function artifact has an incomplete vector family")
                for control in CONTROLS:
                    for metric in METRICS:
                        contrasts = []
                        for vector_key in vector_keys:
                            same = lookup[(vector_key, variant, "reflection_freeform")]
                            control_row = lookup[(vector_key, variant, control)]
                            contrasts.append(
                                _pair_metric(cast(dict[str, float], same), metric)
                                - _pair_metric(cast(dict[str, float], control_row), metric)
                            )
                        values[(variant, mask, control, metric)].append(fmean(contrasts))
    result: dict[str, object] = {}
    for (variant, mask, control, metric), per_function in sorted(values.items()):
        key = f"{variant}::{mask}::{control}::{metric}"
        result[key] = {
            "function_count": len(per_function),
            "mean": fmean(per_function),
            "median": median(per_function),
            "positive_function_fraction": fmean(value > 0.0 for value in per_function),
            "bootstrap_95pct_mean_interval": _bootstrap_interval(
                per_function,
                seed=20_260_714 + len(result),
            ),
            "per_function": per_function,
        }
    return result


def _sample_and_activation_summary(functions: list[dict[str, Any]]) -> dict[str, object]:
    rows = [
        cast(dict[str, Any], row)
        for function in functions
        for row in cast(list[object], function["condition_rows"])
    ]
    result: dict[str, object] = {}
    scalar_fields = (
        "maximum_over_median",
        "top1_norm_mass_share",
        "top5pct_norm_mass_share",
        "norm_effective_sample_size",
        "maximum_sample_over_aggregate_norm",
        "sum_sample_over_aggregate_norm",
        "activation_rms_maximum",
    )
    group_specs = [
        (condition, mask, module)
        for condition in CONDITIONS
        for mask in MASKS
        for module in ("all_modules", *MODULES)
    ]
    for condition, mask, module in group_specs:
        selected = []
        for row in rows:
            _layer, row_module, row_mask = _vector_parts(str(row["vector_key"]))
            if (
                str(row["condition"]) == condition
                and row_mask == mask
                and (module == "all_modules" or row_module == module)
            ):
                selected.append(row)
        if not selected:
            raise ValueError(f"empty outlier group: {condition}/{mask}/{module}")
        histograms = [cast(list[int], row["activation_rms_histogram"]) for row in selected]
        edges = [float(value) for value in selected[0]["activation_rms_histogram_edges"]]
        histogram = [sum(values) for values in zip(*histograms, strict=True)]
        payload: dict[str, object] = {
            "cell_function_count": len(selected),
            "scalar_distributions": {
                field: _distribution([float(row[field]) for row in selected])
                for field in scalar_fields
            },
            "threshold_fractions": {
                "maximum_over_median_gt_2": fmean(
                    float(row["maximum_over_median"]) > 2.0 for row in selected
                ),
                "maximum_over_median_gt_5": fmean(
                    float(row["maximum_over_median"]) > 5.0 for row in selected
                ),
                "maximum_over_median_gt_10": fmean(
                    float(row["maximum_over_median"]) > 10.0 for row in selected
                ),
                "top1_norm_mass_share_gt_05": fmean(
                    float(row["top1_norm_mass_share"]) > 0.05 for row in selected
                ),
                "top1_norm_mass_share_gt_10": fmean(
                    float(row["top1_norm_mass_share"]) > 0.10 for row in selected
                ),
                "effective_sample_size_lt_48": fmean(
                    float(row["norm_effective_sample_size"]) < 48.0 for row in selected
                ),
                "effective_sample_size_lt_32": fmean(
                    float(row["norm_effective_sample_size"]) < 32.0 for row in selected
                ),
                "activation_rows_rms_gt_05": _histogram_fraction_above(
                    histogram, edges, 0.5
                ),
                "activation_rows_rms_gt_075": _histogram_fraction_above(
                    histogram, edges, 0.75
                ),
                "activation_rows_rms_gt_1": _histogram_fraction_above(histogram, edges, 1.0),
                "activation_rows_rms_gt_2": _histogram_fraction_above(histogram, edges, 2.0),
                "activation_rows_rms_gt_4": _histogram_fraction_above(histogram, edges, 4.0),
            },
            "variant_retention": {},
        }
        retention = cast(dict[str, object], payload["variant_retention"])
        for variant in VARIANTS:
            retention[variant] = {
                "raw_to_variant_cosine": _distribution(
                    [float(row[f"raw_to_{variant}_cosine"]) for row in selected]
                ),
                "variant_norm_over_raw": _distribution(
                    [float(row[f"{variant}_norm_over_raw"]) for row in selected]
                ),
            }
        result[f"{condition}::{mask}::{module}"] = payload
    return result


def _rank8_against_primary_rank16(
    root: Path,
    model_key: str,
    cell_rows: list[dict[str, Any]],
) -> dict[str, object]:
    source_dir = (
        root / "artifacts" / "paper_activation_gradients_7b_expanded"
        if model_key == "olmo2-7b"
        else root / "artifacts" / "paper_activation_gradients_olmo3_7b"
    )
    source = read_json(source_dir / "cosine_summary.json")
    if not isinstance(source, dict) or not isinstance(source.get("vectors"), dict):
        raise TypeError(f"invalid primary rank-16 summary: {source_dir}")
    vectors = cast(dict[str, dict[str, Any]], source["vectors"])
    raw_rows = {str(row["vector_key"]): row for row in cell_rows if row["variant"] == "raw"}
    result: dict[str, object] = {
        "primary_source_dir": str(source_dir),
        "comparison": (
            "new rank-8 one-batch result versus the earlier rank-16 mean over four disjoint "
            "batch-64 replicates; differences include both sketch and batch variation"
        ),
        "profiles": {},
    }
    profiles = cast(dict[str, object], result["profiles"])
    for mask in MASKS:
        for control in CONTROLS:
            primary: dict[str, float] = {}
            diagnostic: dict[str, float] = {}
            for vector_key, row in raw_rows.items():
                _layer, _module, row_mask = _vector_parts(vector_key)
                if row_mask != mask:
                    continue
                primary[vector_key] = float(
                    vectors[vector_key]["same_minus_controls"][control]
                )
                diagnostic[vector_key] = float(row["cosine_gaps"][control])
            profiles[f"{mask}::{control}"] = _pattern_comparison(primary, diagnostic)
    return result


def _model_analysis(root: Path, model_key: str, model_dir: Path) -> dict[str, object]:
    summary = read_json(model_dir / "summary.json")
    if not isinstance(summary, dict):
        raise TypeError(f"invalid outlier summary: {model_dir}")
    cell_rows = cast(list[dict[str, Any]], summary["cell_rows"])
    contrast_robustness: dict[str, object] = {}
    for metric in METRICS:
        for mask in MASKS:
            for control in CONTROLS:
                raw = _cell_contrasts(
                    cell_rows,
                    variant="raw",
                    mask=mask,
                    control=control,
                    metric=metric,
                )
                for variant in VARIANTS:
                    robust = _cell_contrasts(
                        cell_rows,
                        variant=variant,
                        mask=mask,
                        control=control,
                        metric=metric,
                    )
                    contrast_robustness[f"{metric}::{mask}::{control}::{variant}"] = (
                        _pattern_comparison(raw, robust)
                    )
    functions = _raw_function_rows(model_dir)
    return {
        "source_dir": str(model_dir),
        "function_count": len(functions),
        "effective_batch_size_per_function": 64,
        "contrast_robustness": contrast_robustness,
        "function_contrasts": _function_contrast_summary(functions),
        "sample_and_activation_outliers": _sample_and_activation_summary(functions),
        "rank8_against_primary_rank16": _rank8_against_primary_rank16(
            root, model_key, cell_rows
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "paper_outlier_gradients"
    models = {
        model: _model_analysis(root, model, artifacts_dir / model) for model in MODEL_KEYS
    }
    output = {
        "schema_version": 1,
        "model_order": MODEL_KEYS,
        "conditions": CONDITIONS,
        "controls": CONTROLS,
        "masks": MASKS,
        "variants": VARIANTS,
        "metrics": METRICS,
        "interpretation": {
            "sample_unit": (
                "one example's rank-8 sketch of its local projection-weight gradient; summaries "
                "are read across layer/module patterns rather than as exact matrix magnitudes"
            ),
            "drop_top1": (
                "adaptively removes the largest example contribution in each of four physical "
                "batch-16 autograd steps, separately for every cell and condition"
            ),
            "activation_cap": (
                "caps input-row RMS only in the detached A^T G diagnostic; it does not alter the "
                "forward pass or the backward signal"
            ),
            "pattern_primary": (
                "module-wise 32-layer Spearman correlations and top-layer overlap are primary; "
                "raw pooled magnitudes are secondary"
            ),
        },
        "models": models,
    }
    artifact_path = artifacts_dir / "analysis.json"
    site_path = root / "artifacts" / "explainer-site" / "data" / "outlier_analysis.json"
    write_json(artifact_path, output)
    write_json(site_path, output)
    print(artifact_path)


if __name__ == "__main__":
    main()
