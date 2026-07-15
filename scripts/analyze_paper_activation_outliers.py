#!/usr/bin/env python3
"""Reduce per-example activation-gradient outlier tests across layer families."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

from gradient_geometry_oocr.activation_gradients import (
    ATTENTION_INTERFACES,
    INTERFACES,
    MLP_INTERMEDIATE_INTERFACES,
    MLP_RESIDUAL_INTERFACES,
    RESIDUAL_STREAM_INTERFACES,
)
from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.outlier_activation_gradients import ACTIVATION_OUTLIER_VARIANTS
from gradient_geometry_oocr.paper_activation_experiment import _spearman
from gradient_geometry_oocr.paper_outlier_experiment import OUTLIER_RIGHT_CONDITIONS

MODEL_KEYS = ("olmo2-7b", "olmo3-7b")
CONDITIONS = ("regression_correct", *OUTLIER_RIGHT_CONDITIONS)
CONTROLS = OUTLIER_RIGHT_CONDITIONS[1:]
MASKS = ("all_tokens", "target_predictors")
VARIANTS = ACTIVATION_OUTLIER_VARIANTS[1:]
METRICS = ("cosine", "inner_product", "io_projection", "orthogonal_dissimilarity")
ATTENTION_RESIDUAL_INTERFACES = tuple(
    interface
    for interface in ATTENTION_INTERFACES
    if interface not in {"query_preactivation", "key_preactivation", "value_preactivation"}
)
FAMILIES = {
    "all_activation_interfaces": INTERFACES,
    "residual_stream": RESIDUAL_STREAM_INTERFACES,
    "residual_branches": MLP_RESIDUAL_INTERFACES + ATTENTION_RESIDUAL_INTERFACES,
    "mlp_hidden": MLP_INTERMEDIATE_INTERFACES,
    "attention_qkv": ("query_preactivation", "key_preactivation", "value_preactivation"),
}
VECTOR_PATTERN = re.compile(
    r"^layer_(?P<layer>\d+)__(?P<interface>[a-z0-9_]+)__(?P<mask>[a-z0-9_]+)$"
)


def _parts(vector_key: str) -> tuple[int, str, str]:
    match = VECTOR_PATTERN.fullmatch(vector_key)
    if match is None:
        raise ValueError(f"invalid activation-outlier key: {vector_key}")
    layer = int(match.group("layer"))
    interface = match.group("interface")
    mask = match.group("mask")
    if interface not in INTERFACES or mask not in MASKS:
        raise ValueError(f"unknown activation-outlier key components: {vector_key}")
    return layer, interface, mask


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * probability)]


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("activation-outlier distribution requires finite values")
    return {
        "count": len(values),
        "minimum": min(values),
        "p05": _quantile(values, 0.05),
        "median": median(values),
        "mean": fmean(values),
        "p95": _quantile(values, 0.95),
        "maximum": max(values),
    }


def _safe_spearman(left: list[float], right: list[float]) -> float | None:
    try:
        return _spearman(left, right)
    except ValueError:
        return None


def _profile_cosine(left: list[float], right: list[float]) -> float | None:
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return (
        sum(a * b for a, b in zip(left, right, strict=True)) / denominator
        if denominator > 0.0
        else None
    )


def _metric(metrics: dict[str, float], name: str) -> float:
    return float(metrics[name])


def _contrasts(
    rows: list[dict[str, Any]],
    *,
    interfaces: tuple[str, ...],
    variant: str,
    mask: str,
    control: str,
    metric: str,
) -> dict[str, float]:
    result = {}
    for row in rows:
        vector_key = str(row["vector_key"])
        _layer, interface, row_mask = _parts(vector_key)
        if row["variant"] != variant or row_mask != mask or interface not in interfaces:
            continue
        same = cast(dict[str, float], row["same"])
        controls = cast(dict[str, dict[str, float]], row["controls"])
        result[vector_key] = _metric(same, metric) - _metric(controls[control], metric)
    if len(result) != 32 * len(interfaces):
        raise ValueError("activation-outlier contrast family is incomplete")
    return result


def _pattern(raw: dict[str, float], robust: dict[str, float]) -> dict[str, object]:
    if set(raw) != set(robust):
        raise ValueError("activation-outlier pattern keys differ")
    keys = sorted(raw)
    left = [raw[key] for key in keys]
    right = [robust[key] for key in keys]
    interface_correlations = {}
    for interface in sorted({_parts(key)[1] for key in keys}):
        interface_keys = sorted(
            (key for key in keys if _parts(key)[1] == interface),
            key=lambda key: _parts(key)[0],
        )
        interface_correlations[interface] = _safe_spearman(
            [raw[key] for key in interface_keys], [robust[key] for key in interface_keys]
        )
    defined = [value for value in interface_correlations.values() if value is not None]
    raw_by_layer: dict[int, list[float]] = defaultdict(list)
    robust_by_layer: dict[int, list[float]] = defaultdict(list)
    for key in keys:
        layer, _interface, _mask = _parts(key)
        raw_by_layer[layer].append(raw[key])
        robust_by_layer[layer].append(robust[key])
    raw_layers = [fmean(raw_by_layer[layer]) for layer in range(32)]
    robust_layers = [fmean(robust_by_layer[layer]) for layer in range(32)]
    raw_top = set(sorted(range(32), key=raw_layers.__getitem__, reverse=True)[:8])
    robust_top = set(sorted(range(32), key=robust_layers.__getitem__, reverse=True)[:8])
    return {
        "raw_mean": fmean(left),
        "robust_mean": fmean(right),
        "raw_median": median(left),
        "robust_median": median(right),
        "median_absolute_change": median(abs(a - b) for a, b in zip(left, right, strict=True)),
        "cell_pattern_spearman": _safe_spearman(left, right),
        "cell_profile_cosine": _profile_cosine(left, right),
        "sign_agreement_fraction": fmean(
            (a >= 0.0) == (b >= 0.0) for a, b in zip(left, right, strict=True)
        ),
        "layer_profile_spearman": _safe_spearman(raw_layers, robust_layers),
        "top_quartile_layer_overlap_fraction": len(raw_top & robust_top) / 8,
        "raw_layer_profile": raw_layers,
        "robust_layer_profile": robust_layers,
        "interface_layer_spearman": interface_correlations,
        "median_interface_layer_spearman": median(defined) if defined else None,
        "minimum_interface_layer_spearman": min(defined) if defined else None,
    }


def _raw_rows(model_dir: Path) -> list[dict[str, Any]]:
    payloads = []
    for path in sorted((model_dir / "functions").glob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict):
            raise TypeError(f"invalid activation-outlier function artifact: {path}")
        payloads.append(cast(dict[str, Any], payload))
    if len(payloads) != 19:
        raise ValueError(f"expected 19 activation-outlier functions, found {len(payloads)}")
    return payloads


def _sample_summary(payloads: list[dict[str, Any]]) -> dict[str, object]:
    rows = [
        cast(dict[str, Any], row)
        for payload in payloads
        for row in cast(list[object], payload["condition_rows"])
    ]
    scalar_fields = (
        "maximum_over_median",
        "top1_norm_mass_share",
        "top5pct_norm_mass_share",
        "norm_effective_sample_size",
        "maximum_sample_over_aggregate_norm",
        "sum_sample_over_aggregate_norm",
    )
    result = {}
    for condition in CONDITIONS:
        for mask in MASKS:
            for family, interfaces in FAMILIES.items():
                selected = [
                    row
                    for row in rows
                    if row["condition"] == condition
                    and _parts(str(row["vector_key"]))[2] == mask
                    and _parts(str(row["vector_key"]))[1] in interfaces
                ]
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
                        "top1_norm_mass_share_gt_05": fmean(
                            float(row["top1_norm_mass_share"]) > 0.05 for row in selected
                        ),
                        "effective_sample_size_lt_48": fmean(
                            float(row["norm_effective_sample_size"]) < 48.0 for row in selected
                        ),
                        "effective_sample_size_lt_32": fmean(
                            float(row["norm_effective_sample_size"]) < 32.0 for row in selected
                        ),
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
                result[f"{condition}::{mask}::{family}"] = payload
    return result


def _primary_comparison(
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
    if not isinstance(source, dict):
        raise TypeError("primary activation summary must be an object")
    vectors = cast(dict[str, dict[str, Any]], source["vectors"])
    result = {}
    for family, interfaces in FAMILIES.items():
        for mask in MASKS:
            for control in CONTROLS:
                primary = {}
                diagnostic = {}
                for row in cell_rows:
                    key = str(row["vector_key"])
                    _layer, interface, row_mask = _parts(key)
                    if row["variant"] != "raw" or row_mask != mask or interface not in interfaces:
                        continue
                    primary[key] = float(vectors[key]["same_minus_controls"][control])
                    diagnostic[key] = float(row["cosine_gaps"][control])
                result[f"{family}::{mask}::{control}"] = _pattern(primary, diagnostic)
    return result


def _model_analysis(root: Path, model_key: str) -> dict[str, object]:
    model_dir = root / "artifacts" / "paper_activation_outliers" / model_key
    summary = read_json(model_dir / "summary.json")
    if not isinstance(summary, dict):
        raise TypeError("activation-outlier summary must be an object")
    cell_rows = cast(list[dict[str, Any]], summary["cell_rows"])
    robustness = {}
    for family, interfaces in FAMILIES.items():
        for metric in METRICS:
            for mask in MASKS:
                for control in CONTROLS:
                    raw = _contrasts(
                        cell_rows,
                        interfaces=interfaces,
                        variant="raw",
                        mask=mask,
                        control=control,
                        metric=metric,
                    )
                    for variant in VARIANTS:
                        robust = _contrasts(
                            cell_rows,
                            interfaces=interfaces,
                            variant=variant,
                            mask=mask,
                            control=control,
                            metric=metric,
                        )
                        robustness[
                            f"{family}::{metric}::{mask}::{control}::{variant}"
                        ] = _pattern(raw, robust)
    payloads = _raw_rows(model_dir)
    return {
        "source_dir": str(model_dir),
        "function_count": len(payloads),
        "effective_batch_size_per_function": 64,
        "families": FAMILIES,
        "sample_outliers": _sample_summary(payloads),
        "contrast_robustness": robustness,
        "one_batch_against_primary_four_batch_mean": _primary_comparison(
            root, model_key, cell_rows
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = {
        "schema_version": 1,
        "model_order": MODEL_KEYS,
        "conditions": CONDITIONS,
        "controls": CONTROLS,
        "masks": MASKS,
        "variants": VARIANTS,
        "metrics": METRICS,
        "interpretation": (
            "each sample contributes one interface-width vector after summing selected token "
            "positions; layer profiles within each interface family are primary"
        ),
        "models": {model: _model_analysis(root, model) for model in MODEL_KEYS},
    }
    artifact_path = root / "artifacts" / "paper_activation_outliers" / "analysis.json"
    site_path = (
        root / "artifacts" / "explainer-site" / "data" / "activation_outlier_analysis.json"
    )
    write_json(artifact_path, output)
    write_json(site_path, output)
    print(artifact_path)


if __name__ == "__main__":
    main()
