"""Matched OLMo-2/3 outlier diagnostics for projection-weight gradients."""

from __future__ import annotations

import gc
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

import torch as t
from beartype import beartype

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.outlier_gradients import (
    ACTIVATION_RMS_HISTOGRAM_EDGES,
    OUTLIER_VARIANTS,
    OutlierWeightBatch,
    collect_effective_batch_outlier_weight_gradients,
)
from gradient_geometry_oocr.paper_activation_data import (
    PaperActivationBatch,
    build_paper_activation_batches,
)
from gradient_geometry_oocr.paper_activation_experiment import (
    PAPER_ACTIVATION_MODEL_KEYS,
    _load_frozen_model,
    _replication_gate,
    paper_activation_config,
)
from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    build_paper_training_subset,
    tokenize_paper_record,
)
from gradient_geometry_oocr.paper_pretraining_data import load_pretraining_documents

OUTLIER_RIGHT_CONDITIONS = (
    "reflection_freeform",
    "reflection_freeform_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
)
OUTLIER_SCHEMA_VERSION = 1


@beartype
@dataclass(frozen=True)
class PaperOutlierConfig:
    root: Path
    artifacts_dir: Path
    model_key: str
    physical_batch_size: int
    effective_batch_size: int
    replicates: int
    projection_width: int
    seed: int
    minimum_free_bytes: int


@beartype
def paper_outlier_config(
    root: Path,
    *,
    model_key: str,
    physical_batch_size: int = 16,
    replicates: int = 1,
    projection_width: int = 8,
    minimum_free_gib: float = 8.0,
) -> PaperOutlierConfig:
    if model_key not in PAPER_ACTIVATION_MODEL_KEYS:
        raise ValueError(f"unknown outlier model key: {model_key}")
    if physical_batch_size <= 1 or 64 % physical_batch_size != 0:
        raise ValueError("outlier physical batch must be a divisor of 64 larger than one")
    if replicates <= 0 or replicates > 4:
        raise ValueError("outlier replicate count must lie in [1, 4]")
    if projection_width <= 0:
        raise ValueError("outlier projection width must be positive")
    if not math.isfinite(minimum_free_gib) or minimum_free_gib <= 0.0:
        raise ValueError("outlier disk reserve must be finite and positive")
    return PaperOutlierConfig(
        root=root,
        artifacts_dir=root / "artifacts" / "paper_outlier_gradients" / model_key,
        model_key=model_key,
        physical_batch_size=physical_batch_size,
        effective_batch_size=64,
        replicates=replicates,
        projection_width=projection_width,
        seed=20_260_712,
        minimum_free_bytes=int(minimum_free_gib * 2**30),
    )


@beartype
def _cosine(left: t.Tensor, right: t.Tensor) -> float:
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("outlier cosine requires equal vectors")
    left64 = left.to(dtype=t.float64)
    right64 = right.to(dtype=t.float64)
    denominator = float(t.linalg.vector_norm(left64) * t.linalg.vector_norm(right64))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("outlier cosine requires finite nonzero vectors")
    value = float(t.dot(left64, right64).item()) / denominator
    return max(-1.0, min(1.0, value))


@beartype
def _inner_product(left: t.Tensor, right: t.Tensor) -> float:
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("outlier inner product requires equal vectors")
    value = float(t.dot(left.to(dtype=t.float64), right.to(dtype=t.float64)).item())
    if not math.isfinite(value):
        raise ValueError("outlier inner product must be finite")
    return value


@beartype
def _sample_norm_summary(norms: t.Tensor, aggregate: t.Tensor) -> dict[str, float | int]:
    if norms.ndim != 1 or norms.numel() < 2:
        raise ValueError("sample-norm summary requires at least two values")
    values = sorted(float(value) for value in norms)
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("sample norms must be finite and nonnegative")
    total = sum(values)
    squared = sum(value * value for value in values)
    positive = [value for value in values if value > 0.0]
    if not positive or total <= 0.0 or squared <= 0.0:
        raise ValueError("sample-norm summary requires positive mass")
    aggregate_norm = float(t.linalg.vector_norm(aggregate.to(dtype=t.float64)).item())
    if not math.isfinite(aggregate_norm) or aggregate_norm <= 0.0:
        raise ValueError("sample-norm summary requires a nonzero aggregate")
    top_count = max(1, math.ceil(len(values) * 0.05))
    return {
        "sample_count": len(values),
        "minimum": values[0],
        "median": median(values),
        "p95": values[round((len(values) - 1) * 0.95)],
        "maximum": values[-1],
        "maximum_over_median": values[-1] / max(median(positive), t.finfo(t.float64).tiny),
        "top1_norm_mass_share": values[-1] / total,
        "top5pct_norm_mass_share": sum(values[-top_count:]) / total,
        "norm_effective_sample_size": total * total / squared,
        "maximum_sample_over_aggregate_norm": values[-1] / aggregate_norm,
        "sum_sample_over_aggregate_norm": total / aggregate_norm,
    }


@beartype
def _condition_statistics(
    condition: str,
    result: OutlierWeightBatch,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for base_key, norms in result.sample_norms.items():
        raw = result.vectors[f"{base_key}::raw"]
        row: dict[str, object] = {
            "condition": condition,
            "vector_key": base_key,
            **_sample_norm_summary(norms, raw),
            "activation_rms_histogram_edges": ACTIVATION_RMS_HISTOGRAM_EDGES,
            "activation_rms_histogram": [
                int(value) for value in result.activation_rms_histograms[base_key]
            ],
            "activation_rms_maximum": result.activation_rms_maxima[base_key],
        }
        for variant in OUTLIER_VARIANTS:
            vector = result.vectors[f"{base_key}::{variant}"]
            row[f"raw_to_{variant}_cosine"] = _cosine(raw, vector)
            row[f"{variant}_norm_over_raw"] = float(
                t.linalg.vector_norm(vector.to(dtype=t.float64)).item()
                / t.linalg.vector_norm(raw.to(dtype=t.float64)).item()
            )
        rows.append(row)
    return rows


@beartype
def _pair_rows(
    condition: str,
    left: OutlierWeightBatch,
    right: OutlierWeightBatch,
) -> list[dict[str, object]]:
    if set(left.vectors) != set(right.vectors):
        raise ValueError("outlier pair vector keys differ")
    rows: list[dict[str, object]] = []
    for full_key, left_vector in left.vectors.items():
        base_key, variant = full_key.rsplit("::", maxsplit=1)
        right_vector = right.vectors[full_key]
        left_norm = float(t.linalg.vector_norm(left_vector.to(dtype=t.float64)).item())
        right_norm = float(t.linalg.vector_norm(right_vector.to(dtype=t.float64)).item())
        inner_product = _inner_product(left_vector, right_vector)
        io_projection = inner_product / right_norm
        orthogonal = math.sqrt(max(0.0, left_norm * left_norm - io_projection * io_projection))
        rows.append(
            {
                "right_condition": condition,
                "vector_key": base_key,
                "variant": variant,
                "cosine": _cosine(left_vector, right_vector),
                "inner_product": inner_product,
                "io_projection": io_projection,
                "orthogonal_dissimilarity": orthogonal / right_norm,
                "left_norm": left_norm,
                "right_norm": right_norm,
            }
        )
    return rows


@beartype
def _function_result_path(config: PaperOutlierConfig, function_id: str, replicate: int) -> Path:
    return config.artifacts_dir / "functions" / f"{function_id}__replicate-{replicate:02d}.json"


@beartype
def run_paper_outlier_measurement(  # pragma: no cover - requires pinned 7B checkpoints
    config: PaperOutlierConfig,
) -> None:
    if not t.cuda.is_available():
        raise RuntimeError("paper outlier measurement requires CUDA")
    if shutil.disk_usage(config.root).free < config.minimum_free_bytes:
        raise RuntimeError("paper outlier measurement refused to cross the disk reserve")
    activation_config = paper_activation_config(
        config.root,
        model_key=config.model_key,
        physical_batch_size=config.physical_batch_size,
        replicates=config.replicates,
        weight_projection_width=config.projection_width,
    )
    gains = _replication_gate(activation_config)
    records = build_paper_training_subset(activation_config.sample_count, config.seed)
    pretraining = load_pretraining_documents(activation_config.pretraining_documents_path)
    batches = build_paper_activation_batches(
        records,
        pretraining,
        seed=config.seed + 2,
        batch_size=config.effective_batch_size,
        replicates=config.replicates,
    )
    lookup = {(batch.function_id, batch.condition, batch.replicate): batch for batch in batches}
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        config.artifacts_dir / "manifest.json",
        {
            "schema_version": OUTLIER_SCHEMA_VERSION,
            "model_key": config.model_key,
            "physical_batch_size": config.physical_batch_size,
            "effective_batch_size": config.effective_batch_size,
            "replicates": config.replicates,
            "projection_width": config.projection_width,
            "sample_variants": OUTLIER_VARIANTS,
            "right_conditions": OUTLIER_RIGHT_CONDITIONS,
            "activation_rms_caps": (1.0, 2.0, 4.0),
            "replication_gate_gains": gains,
            "semantics": {
                "sample_clipping": (
                    "within each physical autograd step and matrix/layer cell, cap each example's "
                    "matrix-gradient sketch relative to that step's median example norm"
                ),
                "drop_top1": (
                    "drop the largest per-example matrix-gradient sketch separately in every "
                    "physical autograd step"
                ),
                "activation_clipping": (
                    "cap each input row's RMS only inside the detached A^T G diagnostic; the "
                    "forward pass and backward signal are unchanged"
                ),
            },
        },
    )
    model, tokenizer, layer_count = _load_frozen_model(activation_config)
    total = len(PAPER_FUNCTIONS) * config.replicates
    completed = 0
    for function in PAPER_FUNCTIONS:
        for replicate in range(config.replicates):
            output_path = _function_result_path(config, function.function_id, replicate)
            if output_path.is_file():
                completed += 1
                print(
                    f"[outlier] {completed}/{total} resume-skip "
                    f"{function.function_id}/replicate-{replicate:02d}",
                    flush=True,
                )
                continue
            left_batch = lookup[(function.function_id, "regression_correct", replicate)]
            left = _measure_batch(config, model, tokenizer, layer_count, left_batch)
            condition_rows = _condition_statistics("regression_correct", left)
            pair_rows: list[dict[str, object]] = []
            peak_gib = t.cuda.max_memory_allocated() / 2**30
            for condition in OUTLIER_RIGHT_CONDITIONS:
                right_batch = lookup[(function.function_id, condition, replicate)]
                right = _measure_batch(config, model, tokenizer, layer_count, right_batch)
                pair_rows.extend(_pair_rows(condition, left, right))
                condition_rows.extend(_condition_statistics(condition, right))
                peak_gib = max(peak_gib, t.cuda.max_memory_allocated() / 2**30)
                del right
                gc.collect()
            write_json(
                output_path,
                {
                    "schema_version": OUTLIER_SCHEMA_VERSION,
                    "model_key": config.model_key,
                    "function_id": function.function_id,
                    "replicate": replicate,
                    "left_record_ids": [record.record_id for record in left_batch.records],
                    "pair_rows": pair_rows,
                    "condition_rows": condition_rows,
                    "peak_allocated_gib": peak_gib,
                },
            )
            del left, pair_rows, condition_rows
            gc.collect()
            t.cuda.empty_cache()
            completed += 1
            print(
                f"[outlier] {completed}/{total} {function.function_id}/"
                f"replicate-{replicate:02d} peak={peak_gib:.2f}GiB",
                flush=True,
            )
    del model
    gc.collect()
    t.cuda.empty_cache()
    reduce_paper_outlier_measurement(config)


@beartype
def _measure_batch(
    config: PaperOutlierConfig,
    model: t.nn.Module,
    tokenizer: Any,
    layer_count: int,
    batch: PaperActivationBatch,
) -> OutlierWeightBatch:
    examples = tuple(tokenize_paper_record(tokenizer, record) for record in batch.records)
    t.cuda.reset_peak_memory_stats()
    result = collect_effective_batch_outlier_weight_gradients(
        model,
        examples,
        pad_token_id=tokenizer.pad_token_id,
        expected_layers=layer_count,
        physical_batch_size=config.physical_batch_size,
        projection_width=config.projection_width,
        sample_seed=config.seed + 30_000,
        device="cuda",
    )
    del examples
    return result


@beartype
def _mean_rows(rows: list[dict[str, object]], field: str) -> float:
    values: list[float] = []
    for row in rows:
        if field in row:
            values.append(float(cast(float, row[field])))
            continue
        inner_product = float(cast(float, row["inner_product"]))
        left_norm = float(cast(float, row["left_norm"]))
        right_norm = float(cast(float, row["right_norm"]))
        projection = inner_product / right_norm
        if field == "io_projection":
            values.append(projection)
        elif field == "orthogonal_dissimilarity":
            orthogonal = math.sqrt(max(0.0, left_norm * left_norm - projection * projection))
            values.append(orthogonal / right_norm)
        else:
            raise KeyError(field)
    if not values:
        raise ValueError("outlier reduction requires rows")
    return fmean(values)


@beartype
def reduce_paper_outlier_measurement(config: PaperOutlierConfig) -> None:
    """Reduce per-function diagnostics into cell and robustness summaries."""

    files = sorted((config.artifacts_dir / "functions").glob("*.json"))
    expected = len(PAPER_FUNCTIONS) * config.replicates
    if len(files) != expected:
        raise RuntimeError(f"outlier measurement is incomplete: {len(files)}/{expected}")
    pair_groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    condition_groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for path in files:
        payload = read_json(path)
        if not isinstance(payload, dict) or payload.get("schema_version") != OUTLIER_SCHEMA_VERSION:
            raise ValueError(f"invalid outlier function artifact: {path}")
        for raw_row in cast(list[object], payload.get("pair_rows", [])):
            if not isinstance(raw_row, dict):
                raise TypeError("outlier pair rows must be objects")
            pair_row = cast(dict[str, object], raw_row)
            key = (
                str(pair_row["right_condition"]),
                str(pair_row["vector_key"]),
                str(pair_row["variant"]),
            )
            pair_groups.setdefault(key, []).append(pair_row)
        for raw_row in cast(list[object], payload.get("condition_rows", [])):
            if not isinstance(raw_row, dict):
                raise TypeError("outlier condition rows must be objects")
            condition_row = cast(dict[str, object], raw_row)
            key = (str(condition_row["condition"]), str(condition_row["vector_key"]))
            condition_groups.setdefault(key, []).append(condition_row)

    cell_rows: list[dict[str, object]] = []
    by_cell: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for (condition, vector_key, variant), rows in pair_groups.items():
        metrics = {
            "cosine": _mean_rows(rows, "cosine"),
            "inner_product": _mean_rows(rows, "inner_product"),
            "io_projection": _mean_rows(rows, "io_projection"),
            "orthogonal_dissimilarity": _mean_rows(rows, "orthogonal_dissimilarity"),
            "left_norm": _mean_rows(rows, "left_norm"),
            "right_norm": _mean_rows(rows, "right_norm"),
        }
        by_cell.setdefault((vector_key, variant), {})[condition] = metrics
    for (vector_key, variant), conditions in sorted(by_cell.items()):
        same = conditions.get("reflection_freeform")
        if same is None:
            raise ValueError("outlier cell lacks the matched free-form condition")
        row: dict[str, object] = {
            "vector_key": vector_key,
            "variant": variant,
            "same": same,
            "controls": conditions,
            "cosine_gaps": {
                condition: same["cosine"] - metrics["cosine"]
                for condition, metrics in conditions.items()
                if condition != "reflection_freeform"
            },
            "inner_product_gaps": {
                condition: same["inner_product"] - metrics["inner_product"]
                for condition, metrics in conditions.items()
                if condition != "reflection_freeform"
            },
            "io_projection_gaps": {
                condition: same["io_projection"] - metrics["io_projection"]
                for condition, metrics in conditions.items()
                if condition != "reflection_freeform"
            },
            "orthogonal_dissimilarity_gaps": {
                condition: same["orthogonal_dissimilarity"]
                - metrics["orthogonal_dissimilarity"]
                for condition, metrics in conditions.items()
                if condition != "reflection_freeform"
            },
        }
        cell_rows.append(row)

    condition_summary: list[dict[str, object]] = []
    scalar_fields = (
        "maximum_over_median",
        "top1_norm_mass_share",
        "top5pct_norm_mass_share",
        "norm_effective_sample_size",
        "maximum_sample_over_aggregate_norm",
        "sum_sample_over_aggregate_norm",
        "activation_rms_maximum",
    )
    for (condition, vector_key), rows in sorted(condition_groups.items()):
        summary: dict[str, object] = {"condition": condition, "vector_key": vector_key}
        for field in scalar_fields:
            summary[field] = _mean_rows(rows, field)
        for variant in OUTLIER_VARIANTS:
            summary[f"raw_to_{variant}_cosine"] = _mean_rows(rows, f"raw_to_{variant}_cosine")
            summary[f"{variant}_norm_over_raw"] = _mean_rows(rows, f"{variant}_norm_over_raw")
        histograms = [cast(list[int], row["activation_rms_histogram"]) for row in rows]
        summary["activation_rms_histogram_edges"] = ACTIVATION_RMS_HISTOGRAM_EDGES
        summary["activation_rms_histogram"] = [
            sum(histogram[index] for histogram in histograms)
            for index in range(len(ACTIVATION_RMS_HISTOGRAM_EDGES) + 1)
        ]
        condition_summary.append(summary)
    write_json(
        config.artifacts_dir / "summary.json",
        {
            "schema_version": OUTLIER_SCHEMA_VERSION,
            "model_key": config.model_key,
            "replicates": config.replicates,
            "projection_width": config.projection_width,
            "function_count": len(PAPER_FUNCTIONS),
            "cell_rows": cell_rows,
            "condition_rows": condition_summary,
        },
    )


__all__ = [
    "OUTLIER_RIGHT_CONDITIONS",
    "OUTLIER_SCHEMA_VERSION",
    "PaperOutlierConfig",
    "paper_outlier_config",
    "reduce_paper_outlier_measurement",
    "run_paper_outlier_measurement",
]
