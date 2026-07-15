"""Matched OLMo-2/3 per-example outlier tests for activation-gradient vectors."""

from __future__ import annotations

import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, cast

import torch as t
from beartype import beartype

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.outlier_activation_gradients import (
    ACTIVATION_OUTLIER_VARIANTS,
    OutlierActivationBatch,
    collect_effective_batch_outlier_activation_gradients,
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
from gradient_geometry_oocr.paper_outlier_experiment import (
    OUTLIER_RIGHT_CONDITIONS,
    _cosine,
    _inner_product,
    _sample_norm_summary,
)
from gradient_geometry_oocr.paper_pretraining_data import load_pretraining_documents

ACTIVATION_OUTLIER_SCHEMA_VERSION = 1


@beartype
@dataclass(frozen=True)
class PaperActivationOutlierConfig:
    root: Path
    artifacts_dir: Path
    model_key: str
    physical_batch_size: int
    effective_batch_size: int
    replicates: int
    seed: int
    minimum_free_bytes: int


@beartype
def paper_activation_outlier_config(
    root: Path,
    *,
    model_key: str,
    physical_batch_size: int = 16,
    replicates: int = 1,
    minimum_free_gib: float = 8.0,
) -> PaperActivationOutlierConfig:
    if model_key not in PAPER_ACTIVATION_MODEL_KEYS:
        raise ValueError(f"unknown activation-outlier model key: {model_key}")
    if physical_batch_size <= 1 or 64 % physical_batch_size != 0:
        raise ValueError("activation-outlier physical batch must be a divisor larger than one")
    if replicates <= 0 or replicates > 4:
        raise ValueError("activation-outlier replicate count must lie in [1, 4]")
    if minimum_free_gib <= 0.0:
        raise ValueError("activation-outlier disk reserve must be positive")
    return PaperActivationOutlierConfig(
        root=root,
        artifacts_dir=root / "artifacts" / "paper_activation_outliers" / model_key,
        model_key=model_key,
        physical_batch_size=physical_batch_size,
        effective_batch_size=64,
        replicates=replicates,
        seed=20_260_712,
        minimum_free_bytes=int(minimum_free_gib * 2**30),
    )


@beartype
def _condition_statistics(
    condition: str,
    result: OutlierActivationBatch,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for base_key, norms in result.sample_norms.items():
        raw = result.vectors[f"{base_key}::raw"]
        row: dict[str, object] = {
            "condition": condition,
            "vector_key": base_key,
            **_sample_norm_summary(norms, raw),
        }
        raw_norm = float(t.linalg.vector_norm(raw.to(dtype=t.float64)).item())
        for variant in ACTIVATION_OUTLIER_VARIANTS:
            vector = result.vectors[f"{base_key}::{variant}"]
            row[f"raw_to_{variant}_cosine"] = _cosine(raw, vector)
            row[f"{variant}_norm_over_raw"] = float(
                t.linalg.vector_norm(vector.to(dtype=t.float64)).item() / raw_norm
            )
        rows.append(row)
    return rows


@beartype
def _pair_rows(
    condition: str,
    left: OutlierActivationBatch,
    right: OutlierActivationBatch,
) -> list[dict[str, object]]:
    if set(left.vectors) != set(right.vectors):
        raise ValueError("activation-outlier pair vector keys differ")
    rows: list[dict[str, object]] = []
    for full_key, left_vector in left.vectors.items():
        base_key, variant = full_key.rsplit("::", maxsplit=1)
        right_vector = right.vectors[full_key]
        left_norm = float(t.linalg.vector_norm(left_vector.to(dtype=t.float64)).item())
        right_norm = float(t.linalg.vector_norm(right_vector.to(dtype=t.float64)).item())
        inner_product = _inner_product(left_vector, right_vector)
        projection = inner_product / right_norm
        orthogonal = max(0.0, left_norm * left_norm - projection * projection) ** 0.5
        rows.append(
            {
                "right_condition": condition,
                "vector_key": base_key,
                "variant": variant,
                "cosine": _cosine(left_vector, right_vector),
                "inner_product": inner_product,
                "io_projection": projection,
                "orthogonal_dissimilarity": orthogonal / right_norm,
                "left_norm": left_norm,
                "right_norm": right_norm,
            }
        )
    return rows


@beartype
def _function_path(
    config: PaperActivationOutlierConfig, function_id: str, replicate: int
) -> Path:
    return config.artifacts_dir / "functions" / f"{function_id}__replicate-{replicate:02d}.json"


@beartype
def _measure_batch(
    config: PaperActivationOutlierConfig,
    model: t.nn.Module,
    tokenizer: Any,
    layer_count: int,
    batch: PaperActivationBatch,
) -> OutlierActivationBatch:
    examples = tuple(tokenize_paper_record(tokenizer, record) for record in batch.records)
    t.cuda.reset_peak_memory_stats()
    result = collect_effective_batch_outlier_activation_gradients(
        model,
        examples,
        pad_token_id=tokenizer.pad_token_id,
        expected_layers=layer_count,
        physical_batch_size=config.physical_batch_size,
        device="cuda",
    )
    del examples
    return result


@beartype
def run_paper_activation_outlier_measurement(  # pragma: no cover - pinned 7B checkpoints
    config: PaperActivationOutlierConfig,
) -> None:
    if not t.cuda.is_available():
        raise RuntimeError("paper activation-outlier measurement requires CUDA")
    if shutil.disk_usage(config.root).free < config.minimum_free_bytes:
        raise RuntimeError("paper activation-outlier measurement refused to cross disk reserve")
    activation_config = paper_activation_config(
        config.root,
        model_key=config.model_key,
        physical_batch_size=config.physical_batch_size,
        replicates=config.replicates,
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
            "schema_version": ACTIVATION_OUTLIER_SCHEMA_VERSION,
            "model_key": config.model_key,
            "physical_batch_size": config.physical_batch_size,
            "effective_batch_size": config.effective_batch_size,
            "replicates": config.replicates,
            "sample_variants": ACTIVATION_OUTLIER_VARIANTS,
            "right_conditions": OUTLIER_RIGHT_CONDITIONS,
            "replication_gate_gains": gains,
            "semantics": (
                "sum each example's selected token-position activation gradients into one "
                "interface-width vector, then drop or norm-clip examples within each physical "
                "autograd step before forming the effective-batch vector"
            ),
        },
    )
    model, tokenizer, layer_count = _load_frozen_model(activation_config)
    total = len(PAPER_FUNCTIONS) * config.replicates
    completed = 0
    for function in PAPER_FUNCTIONS:
        for replicate in range(config.replicates):
            output_path = _function_path(config, function.function_id, replicate)
            if output_path.is_file():
                completed += 1
                print(
                    f"[activation-outlier] {completed}/{total} resume-skip "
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
                    "schema_version": ACTIVATION_OUTLIER_SCHEMA_VERSION,
                    "model_key": config.model_key,
                    "function_id": function.function_id,
                    "replicate": replicate,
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
                f"[activation-outlier] {completed}/{total} {function.function_id}/"
                f"replicate-{replicate:02d} peak={peak_gib:.2f}GiB",
                flush=True,
            )
    del model
    gc.collect()
    t.cuda.empty_cache()
    reduce_paper_activation_outlier_measurement(config)


def _mean(rows: list[dict[str, object]], field: str) -> float:
    return fmean(float(cast(float, row[field])) for row in rows)


@beartype
def reduce_paper_activation_outlier_measurement(config: PaperActivationOutlierConfig) -> None:
    files = sorted((config.artifacts_dir / "functions").glob("*.json"))
    expected = len(PAPER_FUNCTIONS) * config.replicates
    if len(files) != expected:
        raise RuntimeError(f"activation-outlier measurement is incomplete: {len(files)}/{expected}")
    pair_groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    condition_groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for path in files:
        payload = read_json(path)
        if not isinstance(payload, dict) or payload.get("schema_version") != (
            ACTIVATION_OUTLIER_SCHEMA_VERSION
        ):
            raise ValueError(f"invalid activation-outlier artifact: {path}")
        for raw_row in cast(list[object], payload["pair_rows"]):
            row = cast(dict[str, object], raw_row)
            key = (str(row["right_condition"]), str(row["vector_key"]), str(row["variant"]))
            pair_groups.setdefault(key, []).append(row)
        for raw_row in cast(list[object], payload["condition_rows"]):
            row = cast(dict[str, object], raw_row)
            key = (str(row["condition"]), str(row["vector_key"]))
            condition_groups.setdefault(key, []).append(row)

    by_cell: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    pair_fields = (
        "cosine",
        "inner_product",
        "io_projection",
        "orthogonal_dissimilarity",
        "left_norm",
        "right_norm",
    )
    for (condition, vector_key, variant), rows in pair_groups.items():
        by_cell.setdefault((vector_key, variant), {})[condition] = {
            field: _mean(rows, field) for field in pair_fields
        }
    cell_rows: list[dict[str, object]] = []
    for (vector_key, variant), conditions in sorted(by_cell.items()):
        same = conditions["reflection_freeform"]
        cell_rows.append(
            {
                "vector_key": vector_key,
                "variant": variant,
                "same": same,
                "controls": conditions,
                **{
                    f"{field}_gaps": {
                        condition: same[field] - metrics[field]
                        for condition, metrics in conditions.items()
                        if condition != "reflection_freeform"
                    }
                    for field in pair_fields[:4]
                },
            }
        )

    scalar_fields = (
        "maximum_over_median",
        "top1_norm_mass_share",
        "top5pct_norm_mass_share",
        "norm_effective_sample_size",
        "maximum_sample_over_aggregate_norm",
        "sum_sample_over_aggregate_norm",
    )
    condition_rows: list[dict[str, object]] = []
    for (condition, vector_key), rows in sorted(condition_groups.items()):
        summary: dict[str, object] = {
            "condition": condition,
            "vector_key": vector_key,
            **{field: _mean(rows, field) for field in scalar_fields},
        }
        for variant in ACTIVATION_OUTLIER_VARIANTS:
            summary[f"raw_to_{variant}_cosine"] = _mean(
                rows, f"raw_to_{variant}_cosine"
            )
            summary[f"{variant}_norm_over_raw"] = _mean(rows, f"{variant}_norm_over_raw")
        condition_rows.append(summary)
    write_json(
        config.artifacts_dir / "summary.json",
        {
            "schema_version": ACTIVATION_OUTLIER_SCHEMA_VERSION,
            "model_key": config.model_key,
            "replicates": config.replicates,
            "function_count": len(PAPER_FUNCTIONS),
            "cell_rows": cell_rows,
            "condition_rows": condition_rows,
        },
    )


__all__ = [
    "ACTIVATION_OUTLIER_SCHEMA_VERSION",
    "PaperActivationOutlierConfig",
    "paper_activation_outlier_config",
    "reduce_paper_activation_outlier_measurement",
    "run_paper_activation_outlier_measurement",
]
