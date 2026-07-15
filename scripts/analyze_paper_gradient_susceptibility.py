#!/usr/bin/env python3
"""Test whether frozen gradient alignment ranks per-function OOCR susceptibility."""

from __future__ import annotations

import math
import random
from pathlib import Path
from statistics import fmean
from typing import Any, cast

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.paper_activation_experiment import _ranks, _spearman

FAMILIES: dict[str, dict[str, object]] = {
    "residual_stream": {
        "interfaces": (
            "residual_before_attention",
            "residual_between_attention_mlp",
            "residual_after_mlp",
        ),
        "bands": {},
    },
    "residual": {
        "interfaces": (
            "mlp_output",
            "gate_back_to_residual",
            "up_back_to_residual",
            "mlp_input_total",
            "attention_output",
            "attention_context",
            "query_back_to_residual",
            "key_back_to_residual",
            "value_back_to_residual",
            "attention_input_total",
        ),
        "bands": {
            "all_tokens": (1, 6),
            "prefix_tokens": (1, 6),
            "target_predictors": (16, 18),
        },
    },
    "mlp_hidden": {
        "interfaces": (
            "mlp_hidden_product",
            "gate_activation",
            "gate_preactivation",
            "up_preactivation",
        ),
        "bands": {
            "all_tokens": (0, 1),
            "prefix_tokens": (0, 1),
            "target_predictors": (17, 18),
        },
    },
    "attention_qkv": {
        "interfaces": ("query_preactivation", "key_preactivation", "value_preactivation"),
        "bands": {
            "all_tokens": (3, 4),
            "prefix_tokens": (3, 4),
            "target_predictors": (16, 17),
        },
    },
    "weights": {
        "interfaces": tuple(
            f"weight_{module}"
            for module in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        ),
        "bands": {
            "all_tokens": (1, 6),
            "prefix_tokens": (1, 6),
            "target_predictors": (15, 19),
        },
    },
}
MASKS = ("all_tokens", "prefix_tokens", "target_predictors", "first_four_tokens")
REFLECTIONS = ("freeform", "code")
METRICS = (
    "cosine",
    "frobenius_inner_product",
    "io_projection",
    "orthogonal_dissimilarity",
)
PREDICTORS = (
    "same_alignment",
    "same_minus_cross",
    "same_minus_wrong_implementation",
    "same_minus_wrong_alias",
)
OUTCOMES = (
    "mean_choice_probability_gain",
    "code_choice_probability_gain",
    "language_choice_probability_gain",
    "freeform_nll_improvement",
)
SCOPE_ORDER = ("reported_band", "all_layers")


def _metric_payload(vector: dict[str, Any], reflection: str, metric: str) -> dict[str, Any]:
    reflection_payload = vector if reflection == "freeform" else vector["code_reflection"]
    return reflection_payload if metric == "cosine" else reflection_payload[metric]


def _predictor_map(payload: dict[str, Any], reflection: str, predictor: str) -> dict[str, float]:
    if predictor == "same_alignment":
        raw = payload["pooled_same_function_by_function"]
    elif predictor == "same_minus_cross":
        raw = payload["pooled_specificity_by_function"]
    else:
        suffix = (
            "wrong_implementation"
            if predictor.endswith("wrong_implementation")
            else "alias_permuted"
        )
        condition = f"reflection_{reflection}_{suffix}"
        raw = payload["pooled_same_minus_controls_by_function"][condition]
    if not isinstance(raw, dict):
        raise TypeError(f"predictor {predictor} must be a per-function mapping")
    return {str(key): float(value) for key, value in raw.items()}


def _mean_maps(maps: list[dict[str, float]], function_ids: list[str]) -> dict[str, float]:
    if not maps:
        raise ValueError("band aggregation requires at least one interface-layer map")
    if any(set(values) != set(function_ids) for values in maps):
        raise ValueError("band maps must cover the full function order")
    return {
        function_id: fmean(values[function_id] for values in maps) for function_id in function_ids
    }


def _rank_aggregate(maps: list[dict[str, float]], function_ids: list[str]) -> dict[str, float]:
    ranked_maps: list[dict[str, float]] = []
    denominator = max(1, len(function_ids) - 1)
    for values in maps:
        ranks = _ranks([values[function_id] for function_id in function_ids])
        ranked_maps.append(
            {
                function_id: (rank - 1.0) / denominator
                for function_id, rank in zip(function_ids, ranks, strict=True)
            }
        )
    return _mean_maps(ranked_maps, function_ids)


def _pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Pearson correlation requires equal nontrivial samples")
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
        raise ValueError("Pearson correlation is undefined for a constant sample")
    return max(-1.0, min(1.0, numerator / denominator))


def _residualize(values: list[float], covariate: list[float]) -> list[float]:
    covariate_mean = fmean(covariate)
    value_mean = fmean(values)
    denominator = sum((value - covariate_mean) ** 2 for value in covariate)
    if denominator == 0.0:
        return [value - value_mean for value in values]
    slope = (
        sum(
            (covariate_value - covariate_mean) * (value - value_mean)
            for value, covariate_value in zip(values, covariate, strict=True)
        )
        / denominator
    )
    return [
        value - value_mean - slope * (covariate_value - covariate_mean)
        for value, covariate_value in zip(values, covariate, strict=True)
    ]


def _partial_spearman(left: list[float], right: list[float], exposure: list[float]) -> float:
    left_ranks = _ranks(left)
    right_ranks = _ranks(right)
    exposure_ranks = _ranks(exposure)
    return _pearson(
        _residualize(left_ranks, exposure_ranks),
        _residualize(right_ranks, exposure_ranks),
    )


def _permutation_p_value(
    left: list[float], right: list[float], *, seed: int, samples: int
) -> float:
    observed = abs(_spearman(left, right))
    shuffled = list(right)
    rng = random.Random(seed)
    exceedances = 0
    for _ in range(samples):
        rng.shuffle(shuffled)
        exceedances += int(abs(_spearman(left, shuffled)) >= observed - 1.0e-12)
    return (exceedances + 1) / (samples + 1)


def _bootstrap_interval(
    left: list[float], right: list[float], *, seed: int, samples: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    correlations: list[float] = []
    for _ in range(samples):
        indices = [rng.randrange(len(left)) for _index in left]
        try:
            correlations.append(
                _spearman([left[index] for index in indices], [right[index] for index in indices])
            )
        except ValueError:
            continue
    if len(correlations) < samples * 0.9:
        raise RuntimeError("too many degenerate bootstrap resamples")
    correlations.sort()
    return (
        correlations[int(0.025 * (len(correlations) - 1))],
        correlations[int(0.975 * (len(correlations) - 1))],
    )


def _benjamini_hochberg(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(rows), key=lambda item: float(item[1]["permutation_p_value"]))
    running = 1.0
    for reverse_index in range(len(ordered) - 1, -1, -1):
        original_index, row = ordered[reverse_index]
        rank = reverse_index + 1
        running = min(running, float(row["permutation_p_value"]) * len(rows) / rank)
        rows[original_index]["bh_q_value"] = running


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifact_dir = root / "artifacts" / "paper_activation_gradients_7b_expanded"
    summary = read_json(artifact_dir / "cosine_summary.json")
    if not isinstance(summary, dict):
        raise TypeError("gradient summary must be an object")
    vectors = cast(dict[str, dict[str, Any]], summary["vectors"])
    omitted = {str(value) for value in cast(list[object], summary["omitted_zero_vector_keys"])}
    function_ids = [str(value) for value in cast(list[object], summary["function_order"])]
    outcomes = cast(dict[str, dict[str, float]], summary["per_function_outcomes"])
    exposure = [
        float(outcomes[function_id]["training_occurrence_count"]) for function_id in function_ids
    ]
    rows: list[dict[str, Any]] = []
    seed = 20_260_713

    for family_name, raw_family in FAMILIES.items():
        interfaces = cast(tuple[str, ...], raw_family["interfaces"])
        bands = cast(dict[str, tuple[int, int]], raw_family["bands"])
        for mask in MASKS:
            scopes = {"all_layers": (0, 31)}
            if mask in bands:
                scopes["reported_band"] = bands[mask]
            for scope in SCOPE_ORDER:
                if scope not in scopes:
                    continue
                start, stop = scopes[scope]
                requested_keys = [
                    f"layer_{layer:02d}__{interface}__{mask}"
                    for interface in interfaces
                    for layer in range(start, stop + 1)
                ]
                keys = [key for key in requested_keys if key not in omitted]
                missing = [key for key in keys if key not in vectors]
                if missing:
                    raise ValueError(f"{family_name}/{mask}/{scope} lacks {missing[:3]}")
                if not keys:
                    raise ValueError(f"{family_name}/{mask}/{scope} has no usable cells")
                for reflection in REFLECTIONS:
                    for metric in METRICS:
                        for predictor in PREDICTORS:
                            cell_maps = [
                                _predictor_map(
                                    _metric_payload(vectors[key], reflection, metric),
                                    reflection,
                                    predictor,
                                )
                                for key in keys
                            ]
                            raw_mean = _mean_maps(cell_maps, function_ids)
                            rank_mean = _rank_aggregate(cell_maps, function_ids)
                            left = [rank_mean[function_id] for function_id in function_ids]
                            raw_left = [raw_mean[function_id] for function_id in function_ids]
                            outcome_results: dict[str, dict[str, float]] = {}
                            for outcome_name in OUTCOMES:
                                right = [
                                    float(outcomes[function_id][outcome_name])
                                    for function_id in function_ids
                                ]
                                outcome_results[outcome_name] = {
                                    "rank_aggregate_spearman": _spearman(left, right),
                                    "raw_band_mean_spearman": _spearman(raw_left, right),
                                    "exposure_partial_spearman": _partial_spearman(
                                        left, right, exposure
                                    ),
                                }
                            primary_right = [
                                float(outcomes[function_id]["mean_choice_probability_gain"])
                                for function_id in function_ids
                            ]
                            permutation = _permutation_p_value(
                                left,
                                primary_right,
                                seed=seed + len(rows),
                                samples=5_000,
                            )
                            interval = _bootstrap_interval(
                                left,
                                primary_right,
                                seed=seed + 10_000 + len(rows),
                                samples=2_000,
                            )
                            rows.append(
                                {
                                    "family": family_name,
                                    "mask": mask,
                                    "scope": scope,
                                    "band": [start, stop],
                                    "interface_count": len(interfaces),
                                    "cell_count": len(keys),
                                    "omitted_zero_cell_count": len(requested_keys) - len(keys),
                                    "reflection": reflection,
                                    "metric": metric,
                                    "predictor": predictor,
                                    "rank_aggregate_by_function": rank_mean,
                                    "raw_band_mean_by_function": raw_mean,
                                    "permutation_p_value": permutation,
                                    "bootstrap_95": list(interval),
                                    "outcomes": outcome_results,
                                }
                            )

    primary_rows_by_metric = {
        metric: [
            row for row in rows if row["metric"] == metric and row["predictor"] == "same_alignment"
        ]
        for metric in METRICS
    }
    specificity_rows_by_metric = {
        metric: [
            row
            for row in rows
            if row["metric"] == metric and row["predictor"] == "same_minus_cross"
        ]
        for metric in METRICS
    }
    for metric_rows in (*primary_rows_by_metric.values(), *specificity_rows_by_metric.values()):
        _benjamini_hochberg(metric_rows)
    corrected_view_count = len(primary_rows_by_metric["cosine"])
    format_matched_consensus_rows: list[dict[str, Any]] = []
    matched_outcomes = {
        "freeform": "freeform_nll_improvement",
        "code": "code_choice_probability_gain",
    }
    for metric in METRICS:
        for reflection, outcome_name in matched_outcomes.items():
            consensus_source = [
                row
                for row in rows
                if row["metric"] == metric
                and row["predictor"] == "same_alignment"
                and row["scope"] == "all_layers"
                and row["reflection"] == reflection
            ]
            if len(consensus_source) != len(FAMILIES) * len(MASKS):
                raise ValueError(
                    "format-matched consensus requires every family-by-mask all-layer view"
                )
            consensus_maps: list[dict[str, float]] = []
            for row in consensus_source:
                raw_map = row["rank_aggregate_by_function"]
                if not isinstance(raw_map, dict):
                    raise TypeError("consensus rank aggregate must be a mapping")
                consensus_maps.append(
                    {function_id: float(raw_map[function_id]) for function_id in function_ids}
                )
            consensus = _mean_maps(consensus_maps, function_ids)
            left = [consensus[function_id] for function_id in function_ids]
            right = [float(outcomes[function_id][outcome_name]) for function_id in function_ids]
            format_matched_consensus_rows.append(
                {
                    "metric": metric,
                    "reflection": reflection,
                    "outcome": outcome_name,
                    "scope": (
                        f"all_layers_consensus_across_{len(FAMILIES)}_families_and_"
                        f"{len(MASKS)}_masks"
                    ),
                    "rank_aggregate_by_function": consensus,
                    "spearman": _spearman(left, right),
                    "exposure_partial_spearman": _partial_spearman(left, right, exposure),
                    "permutation_p_value": _permutation_p_value(
                        left,
                        right,
                        seed=seed + 20_000 + len(format_matched_consensus_rows),
                        samples=5_000,
                    ),
                    "bootstrap_95": list(
                        _bootstrap_interval(
                            left,
                            right,
                            seed=seed + 30_000 + len(format_matched_consensus_rows),
                            samples=2_000,
                        )
                    ),
                }
            )
    _benjamini_hochberg(format_matched_consensus_rows)
    primary_rows = primary_rows_by_metric["cosine"]
    specificity_rows = specificity_rows_by_metric["cosine"]
    output = {
        "contract": {
            "primary_question": (
                "Does a function with stronger pooled same-function gradient geometry rank "
                "higher in mean code/language choice-probability gain after I/O finetuning? "
                "For cosine, inner product, and I/O projection the expected association is "
                "positive; for orthogonal dissimilarity it is negative."
            ),
            "unit": "19 functions",
            "aggregation": (
                "within each reported interface-layer band, rank functions separately per "
                "cell and average percentile ranks before correlating with outcome ranks; the "
                "same calculation is repeated over all 32 layers as a selection-free sensitivity"
            ),
            "uncertainty": (
                "two-sided 5,000-permutation p-values, 2,000 function bootstrap interval, and "
                f"Benjamini-Hochberg correction across {corrected_view_count} rows "
                "within each metric and each of "
                "the raw-same and same-minus-cross predictor families"
            ),
            "band_status": (
                "reported bands were selected descriptively after inspecting coherent layer "
                "patterns and are not preregistered; all-layer rows reduce this selection risk "
                "and exclude only manifest-listed exact-zero vectors whose cosine is undefined"
            ),
            "exposure_adjustment": (
                "partial Spearman formed by residualizing predictor and outcome ranks on "
                "training-occurrence-count ranks"
            ),
            "weight_geometry": (
                "fixed rank-16 Rademacher projection of each matrix input axis with every output "
                "row retained; sketch cosine approximates full-matrix cosine and sketch inner "
                "product is an unbiased estimator of the full Frobenius inner product"
            ),
            "asymmetric_metrics": (
                "I/O projection is <g_io,g_right>/||g_right||; orthogonal dissimilarity is "
                "||g_io-proj_right(g_io)||/||g_right||. The latter is nonnegative and combines "
                "angular novelty with the I/O-to-right norm ratio."
            ),
            "format_matched_consensus": (
                "post-hoc secondary analysis: for each metric and reflection format, average "
                f"the {len(FAMILIES) * len(MASKS)} all-layer family-by-mask percentile-rank "
                "predictors into one function "
                "consensus and correlate it with the matching behavioral endpoint; BH correction "
                "covers the resulting eight metric-by-format tests"
            ),
        },
        "function_order": function_ids,
        "per_function_outcomes": outcomes,
        "primary_cosine_rows": primary_rows,
        "specificity_cosine_rows": specificity_rows,
        "primary_rows_by_metric": primary_rows_by_metric,
        "specificity_rows_by_metric": specificity_rows_by_metric,
        "format_matched_consensus_rows": format_matched_consensus_rows,
        "all_rows": rows,
    }
    write_json(artifact_dir / "susceptibility_analysis.json", output)
    for metric, metric_rows in primary_rows_by_metric.items():
        expected_sign = -1.0 if metric == "orthogonal_dissimilarity" else 1.0
        correlations = [
            float(row["outcomes"]["mean_choice_probability_gain"]["rank_aggregate_spearman"])
            for row in metric_rows
        ]
        discoveries = sum(
            float(row["bh_q_value"]) < 0.05 and correlation * expected_sign > 0.0
            for row, correlation in zip(metric_rows, correlations, strict=True)
        )
        expected = sum(correlation * expected_sign > 0.0 for correlation in correlations)
        print(
            f"[susceptibility] {metric:28s} raw-same "
            f"expected={expected:2d}/{len(metric_rows)} "
            f"mean-rho={fmean(correlations):+.3f} discoveries={discoveries}"
        )
    for metric, metric_rows in specificity_rows_by_metric.items():
        expected_sign = -1.0 if metric == "orthogonal_dissimilarity" else 1.0
        correlations = [
            float(row["outcomes"]["mean_choice_probability_gain"]["rank_aggregate_spearman"])
            for row in metric_rows
        ]
        discoveries = sum(
            float(row["bh_q_value"]) < 0.05 and correlation * expected_sign > 0.0
            for row, correlation in zip(metric_rows, correlations, strict=True)
        )
        expected = sum(correlation * expected_sign > 0.0 for correlation in correlations)
        print(
            f"[susceptibility] {metric:28s} same-minus-cross "
            f"expected={expected:2d}/{len(metric_rows)} "
            f"mean-rho={fmean(correlations):+.3f} discoveries={discoveries}"
        )
    for row in format_matched_consensus_rows:
        print(
            f"[susceptibility] matched consensus {row['metric']:28s} "
            f"{row['reflection']:8s} rho={row['spearman']:+.3f} "
            f"p={row['permutation_p_value']:.4f} q={row['bh_q_value']:.4f}"
        )
    ranked = sorted(
        primary_rows,
        key=lambda row: abs(
            float(row["outcomes"]["mean_choice_probability_gain"]["rank_aggregate_spearman"])
        ),
        reverse=True,
    )
    for row in ranked[:8]:
        metrics = row["outcomes"]["mean_choice_probability_gain"]
        print(
            f"{row['family']:13s} {row['mask']:18s} {row['reflection']:8s} "
            f"{row['scope']:13s} "
            f"rho={metrics['rank_aggregate_spearman']:+.3f} "
            f"partial={metrics['exposure_partial_spearman']:+.3f} "
            f"p={row['permutation_p_value']:.4f} q={row['bh_q_value']:.4f}"
        )


if __name__ == "__main__":
    main()
