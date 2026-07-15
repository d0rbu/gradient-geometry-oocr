from __future__ import annotations

from pathlib import Path

import pytest
import torch as t

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.outlier_activation_gradients import (
    ACTIVATION_OUTLIER_VARIANTS,
    OutlierActivationBatch,
)
from gradient_geometry_oocr.paper_activation_outlier_experiment import (
    ACTIVATION_OUTLIER_SCHEMA_VERSION,
    _condition_statistics,
    _function_path,
    _pair_rows,
    paper_activation_outlier_config,
    reduce_paper_activation_outlier_measurement,
)
from gradient_geometry_oocr.paper_data import PAPER_FUNCTIONS
from gradient_geometry_oocr.paper_outlier_experiment import OUTLIER_RIGHT_CONDITIONS


def _batch(scale: float) -> OutlierActivationBatch:
    base_key = "layer_00__mlp_output__target_predictors"
    return OutlierActivationBatch(
        vectors={
            f"{base_key}::{variant}": t.tensor([scale, scale * (index + 1.0)])
            for index, variant in enumerate(ACTIVATION_OUTLIER_VARIANTS)
        },
        sample_norms={base_key: t.tensor([1.0, 2.0, 3.0, 4.0]) * scale},
        target_predictor_count=4,
        all_token_count=8,
    )


def test_activation_outlier_config_and_pair_rows_are_explicit(tmp_path: Path) -> None:
    config = paper_activation_outlier_config(tmp_path, model_key="olmo3-7b")
    pairs = _pair_rows("reflection_freeform", _batch(1.0), _batch(2.0))
    conditions = _condition_statistics("regression_correct", _batch(1.0))

    assert config.physical_batch_size == 16
    assert config.effective_batch_size == 64
    assert config.replicates == 1
    assert len(pairs) == len(ACTIVATION_OUTLIER_VARIANTS)
    assert all(row["cosine"] == pytest.approx(1.0) for row in pairs)
    assert len(conditions) == 1
    assert conditions[0]["sample_count"] == 4
    assert _function_path(config, "identity", 0).name == "identity__replicate-00.json"
    with pytest.raises(ValueError, match="unknown activation-outlier"):
        paper_activation_outlier_config(tmp_path, model_key="unknown")
    with pytest.raises(ValueError, match="divisor"):
        paper_activation_outlier_config(tmp_path, model_key="olmo2-7b", physical_batch_size=1)
    with pytest.raises(ValueError, match="replicate"):
        paper_activation_outlier_config(tmp_path, model_key="olmo2-7b", replicates=0)
    with pytest.raises(ValueError, match="disk reserve"):
        paper_activation_outlier_config(tmp_path, model_key="olmo2-7b", minimum_free_gib=0.0)
    mismatched = _batch(1.0)
    mismatched.vectors.pop(next(iter(mismatched.vectors)))
    with pytest.raises(ValueError, match="vector keys differ"):
        _pair_rows("reflection_freeform", _batch(1.0), mismatched)


def test_activation_outlier_reducer_builds_control_gaps(tmp_path: Path) -> None:
    config = paper_activation_outlier_config(tmp_path, model_key="olmo2-7b")
    vector_key = "layer_00__mlp_output__target_predictors"
    condition_template = {
        "vector_key": vector_key,
        "maximum_over_median": 2.0,
        "top1_norm_mass_share": 0.2,
        "top5pct_norm_mass_share": 0.2,
        "norm_effective_sample_size": 40.0,
        "maximum_sample_over_aggregate_norm": 0.3,
        "sum_sample_over_aggregate_norm": 2.0,
        **{
            f"raw_to_{variant}_cosine": 1.0 if variant == "raw" else 0.99
            for variant in ACTIVATION_OUTLIER_VARIANTS
        },
        **{f"{variant}_norm_over_raw": 1.0 for variant in ACTIVATION_OUTLIER_VARIANTS},
    }
    for function in PAPER_FUNCTIONS:
        pair_rows = []
        for condition_index, condition in enumerate(OUTLIER_RIGHT_CONDITIONS):
            for variant in ACTIVATION_OUTLIER_VARIANTS:
                pair_rows.append(
                    {
                        "right_condition": condition,
                        "vector_key": vector_key,
                        "variant": variant,
                        "cosine": 0.8 - condition_index * 0.1,
                        "inner_product": 8.0 - condition_index,
                        "io_projection": 4.0 - condition_index * 0.5,
                        "orthogonal_dissimilarity": 2.0 + condition_index,
                        "left_norm": 2.0,
                        "right_norm": 3.0,
                    }
                )
        write_json(
            _function_path(config, function.function_id, 0),
            {
                "schema_version": ACTIVATION_OUTLIER_SCHEMA_VERSION,
                "pair_rows": pair_rows,
                "condition_rows": [
                    {**condition_template, "condition": condition}
                    for condition in ("regression_correct", *OUTLIER_RIGHT_CONDITIONS)
                ],
            },
        )

    reduce_paper_activation_outlier_measurement(config)

    summary = read_json(config.artifacts_dir / "summary.json")
    assert isinstance(summary, dict)
    assert len(summary["cell_rows"]) == len(ACTIVATION_OUTLIER_VARIANTS)
    assert len(summary["condition_rows"]) == 1 + len(OUTLIER_RIGHT_CONDITIONS)
    cell = summary["cell_rows"][0]
    assert cell["cosine_gaps"]["random_pretraining_documents"] == pytest.approx(0.3)
    assert cell["io_projection_gaps"]["random_pretraining_documents"] == pytest.approx(1.5)


def test_activation_outlier_reducer_rejects_incomplete_measurement(tmp_path: Path) -> None:
    config = paper_activation_outlier_config(tmp_path, model_key="olmo2-7b")
    with pytest.raises(RuntimeError, match="incomplete"):
        reduce_paper_activation_outlier_measurement(config)
