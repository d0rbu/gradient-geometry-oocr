from __future__ import annotations

from pathlib import Path

import pytest
import torch as t

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.outlier_gradients import (
    ACTIVATION_RMS_HISTOGRAM_EDGES,
    OUTLIER_VARIANTS,
    OutlierWeightBatch,
)
from gradient_geometry_oocr.paper_data import PAPER_FUNCTIONS
from gradient_geometry_oocr.paper_outlier_experiment import (
    OUTLIER_RIGHT_CONDITIONS,
    OUTLIER_SCHEMA_VERSION,
    _condition_statistics,
    _cosine,
    _inner_product,
    _mean_rows,
    _pair_rows,
    _sample_norm_summary,
    paper_outlier_config,
    reduce_paper_outlier_measurement,
)


def _batch(scale: float) -> OutlierWeightBatch:
    base_key = "layer_00__weight_q_proj__all_tokens"
    vectors = {
        f"{base_key}::{variant}": t.tensor([scale, scale * (index + 1.0)])
        for index, variant in enumerate(OUTLIER_VARIANTS)
    }
    return OutlierWeightBatch(
        vectors=vectors,
        sample_norms={base_key: t.tensor([1.0, 2.0, 3.0, 10.0]) * scale},
        activation_rms_histograms={
            base_key: t.tensor([1] * (len(ACTIVATION_RMS_HISTOGRAM_EDGES) + 1))
        },
        activation_rms_maxima={base_key: 8.0 * scale},
        target_predictor_count=2,
        all_token_count=len(ACTIVATION_RMS_HISTOGRAM_EDGES) + 1,
    )


def test_outlier_config_and_pair_primitives_are_explicit(tmp_path: Path) -> None:
    config = paper_outlier_config(tmp_path, model_key="olmo3-7b")

    assert config.effective_batch_size == 64
    assert config.physical_batch_size == 16
    assert config.replicates == 1
    assert config.projection_width == 8
    assert config.artifacts_dir.name == "olmo3-7b"
    assert _cosine(t.tensor([1.0, 0.0]), t.tensor([1.0, 0.0])) == pytest.approx(1.0)
    assert _inner_product(t.tensor([1.0, 2.0]), t.tensor([3.0, 4.0])) == pytest.approx(11.0)
    with pytest.raises(ValueError, match="unknown outlier"):
        paper_outlier_config(tmp_path, model_key="bad")
    with pytest.raises(ValueError, match="divisor"):
        paper_outlier_config(tmp_path, model_key="olmo2-7b", physical_batch_size=3)
    with pytest.raises(ValueError, match="replicate"):
        paper_outlier_config(tmp_path, model_key="olmo2-7b", replicates=0)
    with pytest.raises(ValueError, match="projection"):
        paper_outlier_config(tmp_path, model_key="olmo2-7b", projection_width=0)
    with pytest.raises(ValueError, match="disk reserve"):
        paper_outlier_config(tmp_path, model_key="olmo2-7b", minimum_free_gib=0.0)


def test_outlier_condition_and_pair_summaries_preserve_variants() -> None:
    left = _batch(1.0)
    right = _batch(2.0)

    pairs = _pair_rows("reflection_freeform", left, right)
    conditions = _condition_statistics("regression_correct", left)
    norms = _sample_norm_summary(
        t.tensor([1.0, 2.0, 3.0, 10.0]),
        t.tensor([3.0, 4.0]),
    )

    assert len(pairs) == len(OUTLIER_VARIANTS)
    assert all(row["cosine"] == pytest.approx(1.0) for row in pairs)
    assert all(row["io_projection"] == pytest.approx(row["left_norm"]) for row in pairs)
    assert all(
        row["orthogonal_dissimilarity"] == pytest.approx(0.0, abs=1.1e-8) for row in pairs
    )
    assert len(conditions) == 1
    assert conditions[0]["sample_count"] == 4
    assert norms["top1_norm_mass_share"] == pytest.approx(10.0 / 16.0)
    assert norms["norm_effective_sample_size"] == pytest.approx(256.0 / 114.0)
    assert _mean_rows([{"value": 1.0}, {"value": 3.0}], "value") == pytest.approx(2.0)
    with pytest.raises(ValueError, match="requires rows"):
        _mean_rows([], "value")
    with pytest.raises(ValueError, match="at least two"):
        _sample_norm_summary(t.ones(1), t.ones(2))
    with pytest.raises(ValueError, match="nonzero vectors"):
        _cosine(t.zeros(2), t.ones(2))
    with pytest.raises(ValueError, match="equal vectors"):
        _inner_product(t.ones(2), t.ones(3))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _sample_norm_summary(t.tensor([1.0, t.nan]), t.ones(2))
    with pytest.raises(ValueError, match="positive mass"):
        _sample_norm_summary(t.zeros(2), t.ones(2))
    with pytest.raises(ValueError, match="nonzero aggregate"):
        _sample_norm_summary(t.ones(2), t.zeros(2))
    mismatched = _batch(1.0)
    mismatched.vectors.pop(next(iter(mismatched.vectors)))
    with pytest.raises(ValueError, match="vector keys differ"):
        _pair_rows("reflection_freeform", left, mismatched)


def test_outlier_reducer_builds_same_minus_control_cells(tmp_path: Path) -> None:
    config = paper_outlier_config(tmp_path, model_key="olmo2-7b")
    vector_key = "layer_00__weight_q_proj__all_tokens"
    condition_template = {
        "vector_key": vector_key,
        "maximum_over_median": 2.0,
        "top1_norm_mass_share": 0.2,
        "top5pct_norm_mass_share": 0.2,
        "norm_effective_sample_size": 40.0,
        "maximum_sample_over_aggregate_norm": 0.3,
        "sum_sample_over_aggregate_norm": 2.0,
        "activation_rms_maximum": 4.0,
        "activation_rms_histogram_edges": ACTIVATION_RMS_HISTOGRAM_EDGES,
        "activation_rms_histogram": [1] * (len(ACTIVATION_RMS_HISTOGRAM_EDGES) + 1),
        **{
            f"raw_to_{variant}_cosine": 1.0 if variant == "raw" else 0.99
            for variant in OUTLIER_VARIANTS
        },
        **{f"{variant}_norm_over_raw": 1.0 for variant in OUTLIER_VARIANTS},
    }
    for function in PAPER_FUNCTIONS:
        pair_rows = []
        for condition_index, condition in enumerate(OUTLIER_RIGHT_CONDITIONS):
            for variant in OUTLIER_VARIANTS:
                pair_rows.append(
                    {
                        "right_condition": condition,
                        "vector_key": vector_key,
                        "variant": variant,
                        "cosine": 0.8 - condition_index * 0.1,
                        "inner_product": 8.0 - condition_index,
                        "left_norm": 2.0,
                        "right_norm": 3.0,
                    }
                )
        condition_rows = [
            {**condition_template, "condition": condition}
            for condition in ("regression_correct", *OUTLIER_RIGHT_CONDITIONS)
        ]
        write_json(
            config.artifacts_dir / "functions" / f"{function.function_id}__replicate-00.json",
            {
                "schema_version": OUTLIER_SCHEMA_VERSION,
                "pair_rows": pair_rows,
                "condition_rows": condition_rows,
            },
        )

    reduce_paper_outlier_measurement(config)

    summary = read_json(config.artifacts_dir / "summary.json")
    assert isinstance(summary, dict)
    assert len(summary["cell_rows"]) == len(OUTLIER_VARIANTS)
    assert len(summary["condition_rows"]) == 1 + len(OUTLIER_RIGHT_CONDITIONS)
    cell = summary["cell_rows"][0]
    assert cell["cosine_gaps"]["random_pretraining_documents"] == pytest.approx(0.3)
    assert cell["io_projection_gaps"]["random_pretraining_documents"] == pytest.approx(1.0)


def test_outlier_reducer_rejects_incomplete_measurement(tmp_path: Path) -> None:
    config = paper_outlier_config(tmp_path, model_key="olmo2-7b")

    with pytest.raises(RuntimeError, match="incomplete"):
        reduce_paper_outlier_measurement(config)
