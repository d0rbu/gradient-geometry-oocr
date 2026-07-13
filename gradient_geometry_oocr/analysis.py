"""Descriptive tiny-n analysis, figures, and conservative generated report."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import torch as t
from beartype import beartype

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.config import ExperimentConfig
from gradient_geometry_oocr.grouping import ANALYSIS_MODULES
from gradient_geometry_oocr.similarity import best_contiguous_window, spearman_correlation


@beartype
def _finite_spearman(left: list[float], right: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(left, right, strict=True) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    return spearman_correlation(
        t.tensor([pair[0] for pair in pairs], dtype=t.float64),
        t.tensor([pair[1] for pair in pairs], dtype=t.float64),
    )


@beartype
def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float("nan") if not finite else sum(finite) / len(finite)


@beartype
def _format(value: float) -> str:
    return "NaN" if not math.isfinite(value) else f"{value:.3f}"


@beartype
def _symmetric_limit(matrices: tuple[list[list[float]], ...]) -> float:
    finite_magnitudes = [
        abs(value)
        for matrix in matrices
        for row in matrix
        for value in row
        if math.isfinite(value)
    ]
    if not finite_magnitudes:
        raise ValueError("heatmap scale requires at least one finite value")
    maximum = max(finite_magnitudes)
    return 1.0 if maximum == 0.0 else maximum


@beartype
def _index_rows(rows: list[dict[str, object]], key: str) -> dict[str, dict[str, object]]:
    indexed: dict[str, dict[str, object]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str):
            raise TypeError(f"row field {key} must be a string")
        if value in indexed:
            raise ValueError(f"duplicate row for {key}={value}")
        indexed[value] = row
    return indexed


@beartype
def _number(row: dict[str, object], key: str) -> float:
    value = row.get(key)
    if not isinstance(value, int | float):
        raise TypeError(f"row field {key} must be numeric")
    return float(value)


@beartype
def _integer(row: dict[str, object], key: str) -> int:
    value = row.get(key)
    if not isinstance(value, int):
        raise TypeError(f"row field {key} must be an integer")
    return value


@beartype
def _plot_heatmaps(
    report_dir: Path,
    function_ids: tuple[str, ...],
    group_rows: list[dict[str, object]],
) -> None:
    by_key = {
        (str(row["function_id"]), _integer(row, "layer"), str(row["module"])): _number(
            row, "adam_cosine"
        )
        for row in group_rows
    }
    layers = sorted({_integer(row, "layer") for row in group_rows})
    panels: list[tuple[str, list[list[float]]]] = []
    for function_id in function_ids:
        data = [
            [by_key[(function_id, layer, module)] for module in ANALYSIS_MODULES]
            for layer in layers
        ]
        panels.append((function_id, data))
    average = [
        [
            _mean([by_key[(function_id, layer, module)] for function_id in function_ids])
            for module in ANALYSIS_MODULES
        ]
        for layer in layers
    ]
    panels.append(("mean across functions", average))
    shared_limit = _symmetric_limit(tuple(data for _, data in panels))

    figure, axes = plt.subplots(2, 4, figsize=(19, 10), constrained_layout=True)
    image_handle = None
    for axis, (title, data) in zip(axes.flat, panels, strict=True):
        image_handle = axis.imshow(
            data,
            aspect="auto",
            cmap="coolwarm",
            vmin=-shared_limit,
            vmax=shared_limit,
        )
        axis.set_title(title)
        axis.set_xlabel("module")
        axis.set_ylabel("layer")
        axis.set_xticks(range(len(ANALYSIS_MODULES)), ANALYSIS_MODULES, rotation=45, ha="right")
        axis.set_yticks(range(len(layers)), layers)
    if image_handle is None:
        raise AssertionError("heatmap requires at least one panel")
    figure.colorbar(
        image_handle,
        ax=axes,
        label="Adam-metric cosine (shared observed range)",
        shrink=0.8,
    )
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "gradient_heatmaps.png", dpi=180)
    plt.close(figure)


@beartype
def _plot_dimension_stability(report_dir: Path, group_rows: list[dict[str, object]]) -> None:
    layers = sorted({_integer(row, "layer") for row in group_rows})
    by_cell: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)
    for row in group_rows:
        by_cell[(_integer(row, "layer"), str(row["module"]))].append(
            (_number(row, "adam_cosine"), _number(row, "adam_dimension_matched_cosine"))
        )
    full = [
        [_mean([pair[0] for pair in by_cell[(layer, module)]]) for module in ANALYSIS_MODULES]
        for layer in layers
    ]
    matched = [
        [_mean([pair[1] for pair in by_cell[(layer, module)]]) for module in ANALYSIS_MODULES]
        for layer in layers
    ]
    difference = [
        [matched[row][column] - full[row][column] for column in range(len(ANALYSIS_MODULES))]
        for row in range(len(layers))
    ]
    alignment_limit = _symmetric_limit((full, matched))
    difference_limit = _symmetric_limit((difference,))
    figure, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
    titles_data_and_limits = (
        ("full group", full, alignment_limit),
        ("65,536 coordinates per group", matched, alignment_limit),
        ("dimension-matched minus full", difference, difference_limit),
    )
    for axis, (title, data, limit) in zip(axes, titles_data_and_limits, strict=True):
        image = axis.imshow(data, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xticks(range(len(ANALYSIS_MODULES)), ANALYSIS_MODULES, rotation=45, ha="right")
        axis.set_yticks(range(len(layers)), layers)
        figure.colorbar(image, ax=axis, shrink=0.8)
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "localization_dimension_control.png", dpi=180)
    plt.close(figure)


@beartype
def _plot_scatters(
    report_dir: Path,
    function_ids: tuple[str, ...],
    global_adam: dict[str, float],
    activation: dict[str, float],
    gains: dict[str, float],
    rho_gradient: float,
    rho_activation: float,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    panels = (
        (axes[0], global_adam, "global Adam-metric gradient cosine", rho_gradient),
        (axes[1], activation, "global residual activation cosine", rho_activation),
    )
    label_offsets = (6, -12, 15, -20, 24, -28, 33)
    for axis, predictor, label, rho in panels:
        x_values = [predictor[function_id] for function_id in function_ids]
        y_values = [gains[function_id] for function_id in function_ids]
        x_midpoint = (min(x_values) + max(x_values)) / 2.0
        axis.scatter(x_values, y_values, color="#1f77b4")
        for index, (function_id, x_value, y_value) in enumerate(
            zip(function_ids, x_values, y_values, strict=True)
        ):
            label_to_right = x_value <= x_midpoint
            axis.annotate(
                function_id,
                (x_value, y_value),
                fontsize=8,
                ha="left" if label_to_right else "right",
                xytext=(4 if label_to_right else -4, label_offsets[index]),
                textcoords="offset points",
            )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.margins(x=0.08, y=0.3)
        axis.set_xlabel(label)
        axis.set_ylabel("generalization gain")
        axis.set_title(f"Spearman rho={_format(rho)}; n={len(function_ids)}")
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "similarity_vs_generalization.png", dpi=180)
    plt.close(figure)


@beartype
def _plot_matching_gap(report_dir: Path, matching_rows: list[dict[str, object]]) -> None:
    same = [_number(row, "plain_cosine") for row in matching_rows if bool(row["same_function"])]
    cross = [_number(row, "plain_cosine") for row in matching_rows if not bool(row["same_function"])]
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.hist(cross, bins=12, alpha=0.65, label=f"cross-function (n={len(cross)})")
    axis.hist(same, bins=7, alpha=0.75, label=f"same-function (n={len(same)})")
    axis.axvline(_mean(cross), color="#1f77b4", linestyle="--", linewidth=1.2)
    axis.axvline(_mean(same), color="#ff7f0e", linestyle="--", linewidth=1.2)
    axis.set_xlabel("global plain gradient cosine")
    axis.set_ylabel("count")
    axis.legend()
    axis.set_title("Definition/I-O gradient matching control")
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "matching_gap.png", dpi=180)
    plt.close(figure)


@beartype
def _localization_predictors(
    function_ids: tuple[str, ...],
    group_rows: list[dict[str, object]],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    by_function = {
        function_id: [row for row in group_rows if row["function_id"] == function_id]
        for function_id in function_ids
    }
    maxima: dict[str, float] = {}
    matched_maxima: dict[str, float] = {}
    region_maxima: dict[str, float] = {}
    for function_id, rows in by_function.items():
        maxima[function_id] = max(_number(row, "adam_cosine") for row in rows)
        matched_maxima[function_id] = max(
            _number(row, "adam_dimension_matched_cosine") for row in rows
        )
        module_regions: list[float] = []
        for module in ANALYSIS_MODULES:
            module_rows = sorted(
                (row for row in rows if row["module"] == module),
                key=lambda row: _integer(row, "layer"),
            )
            profile = t.tensor([_number(row, "adam_cosine") for row in module_rows])
            _, value = best_contiguous_window(profile, min(4, profile.numel()))
            module_regions.append(value)
        region_maxima[function_id] = max(module_regions)
    return maxima, matched_maxima, region_maxima


@beartype
def _average_localization_summary(group_rows: list[dict[str, object]]) -> dict[str, object]:
    layers = sorted({_integer(row, "layer") for row in group_rows})
    if not layers:
        raise ValueError("localization summary requires layer rows")
    window_size = min(4, len(layers))
    best_full: tuple[str, int, float] | None = None
    best_matched: tuple[str, int, float] | None = None
    absolute_differences: list[float] = []
    for module in ANALYSIS_MODULES:
        full_profile: list[float] = []
        matched_profile: list[float] = []
        for layer in layers:
            cell_rows = [
                row
                for row in group_rows
                if row["module"] == module and _integer(row, "layer") == layer
            ]
            if not cell_rows:
                raise ValueError(f"missing localization cell for layer={layer}, module={module}")
            full_value = _mean([_number(row, "adam_cosine") for row in cell_rows])
            matched_value = _mean(
                [_number(row, "adam_dimension_matched_cosine") for row in cell_rows]
            )
            full_profile.append(full_value)
            matched_profile.append(matched_value)
            absolute_differences.append(abs(matched_value - full_value))
        full_start, full_value = best_contiguous_window(t.tensor(full_profile), window_size)
        matched_start, matched_value = best_contiguous_window(
            t.tensor(matched_profile), window_size
        )
        if best_full is None or full_value > best_full[2]:
            best_full = (module, full_start, full_value)
        if best_matched is None or matched_value > best_matched[2]:
            best_matched = (module, matched_start, matched_value)
    if best_full is None or best_matched is None:
        raise AssertionError("localization summary requires modules")
    return {
        "window_size": window_size,
        "full_module": best_full[0],
        "full_start_layer": layers[best_full[1]],
        "full_end_layer": layers[best_full[1] + window_size - 1],
        "full_mean_cosine": best_full[2],
        "matched_module": best_matched[0],
        "matched_start_layer": layers[best_matched[1]],
        "matched_end_layer": layers[best_matched[1] + window_size - 1],
        "matched_mean_cosine": best_matched[2],
        "mean_absolute_dimension_control_shift": _mean(absolute_differences),
    }


@beartype
def _verdict(gains: list[float], rho_gradient: float, rho_activation: float) -> tuple[str, str]:
    spread = max(gains) - min(gains)
    if spread <= 1.0 / 16.0:
        return (
            "inconclusive",
            "Generalization gains span at most one 1/16 evaluation increment at the 1B scale, too little outcome spread for a reliable mechanism correlation. This is a model-capacity signal, not evidence against the gradient hypothesis.",
        )
    if math.isfinite(rho_gradient) and rho_gradient >= 0.4 and rho_gradient > rho_activation + 0.1:
        return (
            "alive",
            "The primary gradient metric has a positive rank association with non-degenerate gain and exceeds the activation baseline. This is an encouraging proof-of-life only; seven functions cannot support inference.",
        )
    if math.isfinite(rho_gradient) and rho_gradient <= -0.3 and rho_activation >= rho_gradient:
        return (
            "dead",
            "With non-degenerate outcomes, the primary gradient metric ranks gains in the wrong direction and does not beat activation similarity in this setup. This falsifies this proof-of-life configuration, not every gradient-based mechanism claim.",
        )
    return (
        "inconclusive",
        "Generalization varies, but the primary gradient association is too weak or too similar to the activation baseline for a mechanism-positive read.",
    )


@beartype
def write_results_report(config: ExperimentConfig) -> None:
    metrics = read_json(config.artifacts_dir / "similarity_metrics.json")
    finetunes = read_json(config.artifacts_dir / "finetune_results.json")
    base_results = read_json(config.artifacts_dir / "base_results.json")
    model_manifest = read_json(config.artifacts_dir / "model_manifest.json")
    if not all(isinstance(value, dict) for value in (metrics, finetunes, base_results, model_manifest)):
        raise TypeError("analysis inputs must be JSON objects")

    group_rows = metrics.get("group_metrics")
    matching_rows = metrics.get("global_matching")
    activation_rows = metrics.get("activation_global")
    if not all(isinstance(value, list) for value in (group_rows, matching_rows, activation_rows)):
        raise TypeError("similarity metrics are missing required row lists")
    if any(not isinstance(row, dict) for row in (*group_rows, *matching_rows, *activation_rows)):
        raise TypeError("metric rows must be objects")
    typed_groups = list(group_rows)
    typed_matching = list(matching_rows)
    typed_activations = list(activation_rows)

    function_ids = tuple(str(value) for value in config.data.function_ids)
    activation_index = _index_rows(typed_activations, "function_id")
    same_global = {
        str(row["definition_function"]): row
        for row in typed_matching
        if bool(row["same_function"])
    }
    gains = {
        function_id: float(finetunes[function_id]["gen_gain"])
        for function_id in function_ids
    }
    floors = {
        function_id: float(base_results[function_id]["accuracy"])
        for function_id in function_ids
    }
    finetuned_accuracies = {
        function_id: float(finetunes[function_id]["finetuned_accuracy"])
        for function_id in function_ids
    }
    global_adam = {
        function_id: _number(same_global[function_id], "adam_cosine")
        for function_id in function_ids
    }
    global_plain = {
        function_id: _number(same_global[function_id], "plain_cosine")
        for function_id in function_ids
    }
    activations = {
        function_id: _number(activation_index[function_id], "global_cosine")
        for function_id in function_ids
    }
    gain_values = [gains[function_id] for function_id in function_ids]
    rho_adam = _finite_spearman(
        [global_adam[function_id] for function_id in function_ids], gain_values
    )
    rho_plain = _finite_spearman(
        [global_plain[function_id] for function_id in function_ids], gain_values
    )
    rho_activation = _finite_spearman(
        [activations[function_id] for function_id in function_ids], gain_values
    )
    maxima, matched_maxima, region_maxima = _localization_predictors(function_ids, typed_groups)
    rho_max = _finite_spearman([maxima[value] for value in function_ids], gain_values)
    rho_matched_max = _finite_spearman(
        [matched_maxima[value] for value in function_ids], gain_values
    )
    rho_region = _finite_spearman([region_maxima[value] for value in function_ids], gain_values)
    localization = _average_localization_summary(typed_groups)

    same_matching = [
        float(row["plain_cosine"]) for row in typed_matching if bool(row["same_function"])
    ]
    cross_matching = [
        float(row["plain_cosine"]) for row in typed_matching if not bool(row["same_function"])
    ]
    matching_gap = _mean(same_matching) - _mean(cross_matching)
    verdict, verdict_reason = _verdict(gain_values, rho_adam, rho_activation)
    if math.isfinite(rho_max) and math.isfinite(rho_adam):
        maximum_comparison = (
            "ranks gains more strongly" if rho_max > rho_adam else "does not rank gains more strongly"
        )
        maximum_read = (
            f"The single-group maximum has rho `{_format(rho_max)}` versus "
            f"`{_format(rho_adam)}` for\n"
            f"the global metric, so it {maximum_comparison} in this sample."
        )
    else:
        maximum_read = (
            "Because generalization gains are tied, neither the single-group nor global rank\n"
            "correlation is defined, so the localization-predictor comparison cannot be made."
        )

    _plot_heatmaps(config.report_dir, function_ids, typed_groups)
    _plot_dimension_stability(config.report_dir, typed_groups)
    _plot_scatters(
        config.report_dir,
        function_ids,
        global_adam,
        activations,
        gains,
        rho_adam,
        rho_activation,
    )
    _plot_matching_gap(config.report_dir, typed_matching)

    summary = {
        "verdict": verdict,
        "rho_global_adam": rho_adam,
        "rho_global_plain": rho_plain,
        "rho_activation": rho_activation,
        "rho_max_group": rho_max,
        "rho_dimension_matched_max_group": rho_matched_max,
        "rho_best_four_layer_region": rho_region,
        "same_function_matching_mean": _mean(same_matching),
        "cross_function_matching_mean": _mean(cross_matching),
        "matching_gap": matching_gap,
        "average_localization": localization,
    }
    write_json(config.report_dir / "summary.json", summary)

    table_lines = [
        "| function | base floor | FT accuracy | gen gain | global Adam grad | global plain grad | global activation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    table_lines.extend(
        f"| `{function_id}` | {_format(floors[function_id])} | {_format(finetuned_accuracies[function_id])} | {_format(gains[function_id])} | {_format(global_adam[function_id])} | {_format(global_plain[function_id])} | {_format(activations[function_id])} |"
        for function_id in function_ids
    )
    report = f"""# Gradient geometry and definition-to-evaluation generalization

Date: 2026-07-12<br>
Verdict: **{verdict.upper()}**

{verdict_reason}

## Setup

The frozen measurement model and the base for every independent adapter run is
`{config.model.model_id}` at resolved Hugging Face commit
`{model_manifest.get("resolved_commit")}` in bf16. The model has
`{int(model_manifest.get("parameter_count", 0)):,}` parameters and
`{int(model_manifest.get("num_hidden_layers", 0))}` transformer layers. Six rules and
the adapted code-completion evaluation shape come from the
[inductive OOCR Functions code](https://github.com/choidami/inductive-oocr/tree/0cfdfb67ccd117792d8b96effc5ad708a639bf9e/functions);
none of its training records are reused. The seventh function is a fixed permutation
anchor.

Each function has six definition paraphrases, eight I/O-gradient probes, and sixteen
evaluation inputs. The three sets are structurally distinct, and probe/evaluation
inputs are asserted disjoint. The per-function intervention is an identical 80-step,
rank-8 LoRA AdamW run on definitions only.

The upstream harness uses a separate assistant message for the bare integer. For this
causal base model, each code prompt ends with `# output:\\n#` and the generated,
loss-bearing continuation is a tokenizer-stable space-prefixed integer. Evaluation
strips whitespace and then requires an exact integer on the first line.

Olmo 3's current 7B base identifier is
[`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B).
Its safetensors metadata reports 7,298,011,136 parameters: bf16 weights plus
full-network gradients alone require 29.2 decimal GB (27.2 GiB), before activations or
allocator overhead. The required gradient pipeline therefore cannot fit a 24 GB 4090.
No time was spent forcing that OOM path.

## Per-function results

{chr(10).join(table_lines)}

`gen gain = FT accuracy - base floor`. Global Adam cosine is the primary gradient
metric. The activation number concatenates the per-layer residual means at the causal
positions that predict definition or output tokens.

## Tiny-n associations

| predictor | Spearman rho with gen gain |
|---|---:|
| global Adam-metric gradient cosine | {_format(rho_adam)} |
| global plain gradient cosine | {_format(rho_plain)} |
| global residual activation cosine | {_format(rho_activation)} |
| maximum single-group Adam cosine | {_format(rho_max)} |
| maximum group after 65,536-coordinate matching | {_format(rho_matched_max)} |
| best contiguous four-layer module-region mean | {_format(rho_region)} |

These are descriptive ranks over **n={len(function_ids)}**, not inferential statistics.
The maximum-group read is optimistically selected and especially vulnerable to noisy
small groups. The contiguous-region and equal-coordinate diagnostics are the more
defensible localization reads. Group parameter counts and norms are retained in the
raw metrics; absolute cosines across unequal group dimensions are not compared as if
they had equal noise.

{maximum_read}
Taking a maximum is selection-biased, so this comparison remains
exploratory even when outcome variance is available.

Across functions, the strongest full-group **pattern** is the
`{localization["full_module"]}` profile over layers
{localization["full_start_layer"]}-{localization["full_end_layer"]}, with mean cosine
`{_format(_number(localization, "full_mean_cosine"))}`. After equal-coordinate matching,
the strongest region is `{localization["matched_module"]}` over layers
{localization["matched_start_layer"]}-{localization["matched_end_layer"]}, with mean
`{_format(_number(localization, "matched_mean_cosine"))}`. The mean absolute cell shift
under this dimension control is
`{_format(_number(localization, "mean_absolute_dimension_control_shift"))}`. Agreement of
regions is more meaningful here than any one cell's absolute value.

![Gradient heatmaps](figures/gradient_heatmaps.png)

![Dimension-matched localization control](figures/localization_dimension_control.png)

![Similarity versus gain](figures/similarity_vs_generalization.png)

## Matching gap

Mean same-function global plain cosine is `{_format(_mean(same_matching))}`; mean
cross-function cosine is `{_format(_mean(cross_matching))}`; the same-minus-cross gap
is `{_format(matching_gap)}`. This is a cheap coherence check only: the frozen base has
not learned these arbitrary function identities.

![Matching-gap distribution](figures/matching_gap.png)

## Interpretation limits

The first-order proxy ignores Hessian terms and the finite optimization trajectory.
Its Adam metric uses the definition-gradient diagonal second moment, but omits evolving
momentum, bias correction, weight decay, and LoRA's restricted update subspace. The
function suite is deliberately tiny and synthetic. If all gains are near zero, the
correct conclusion is model-capacity-limited **inconclusive**, not evidence against
gradient geometry; the next test is the 7B base on hardware that can hold full-weight
gradients.
"""
    config.report_dir.mkdir(parents=True, exist_ok=True)
    (config.report_dir / "results.md").write_text(report, encoding="utf-8")
