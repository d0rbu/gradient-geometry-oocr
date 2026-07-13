from __future__ import annotations

import math

import pytest

from gradient_geometry_oocr.analysis import (
    _average_localization_summary,
    _finite_spearman,
    _format,
    _index_rows,
    _integer,
    _mean,
    _number,
    _symmetric_limit,
    _verdict,
)


def test_verdict_rule_covers_capacity_alive_dead_and_ambiguous_cases() -> None:
    assert _verdict([0.0, 0.0], 1.0, -1.0)[0] == "inconclusive"
    assert "model-capacity" in _verdict([0.0, 0.0], 1.0, -1.0)[1]
    assert "one 1/16" in _verdict([0.0, 0.0625], 1.0, -1.0)[1]
    assert _verdict([0.0, 0.5], 0.8, 0.1)[0] == "alive"
    assert _verdict([0.0, 0.5], -0.5, 0.0)[0] == "dead"
    assert _verdict([0.0, 0.5], 0.2, 0.2)[0] == "inconclusive"


def test_descriptive_helpers_handle_nan_and_invalid_rows() -> None:
    assert math.isnan(_finite_spearman([1.0, float("nan")], [2.0, 3.0]))
    assert math.isnan(_mean([float("nan")]))
    assert _format(float("nan")) == "NaN"
    with pytest.raises(TypeError, match="must be a string"):
        _index_rows([{"id": 1}], "id")
    with pytest.raises(ValueError, match="duplicate"):
        _index_rows([{"id": "same"}, {"id": "same"}], "id")
    with pytest.raises(TypeError, match="numeric"):
        _number({"value": "wrong"}, "value")
    with pytest.raises(TypeError, match="integer"):
        _integer({"value": 1.5}, "value")


def test_heatmap_scale_uses_finite_observed_symmetric_range() -> None:
    assert _symmetric_limit(([[0.1, -0.3]], [[float("nan"), 0.2]],)) == 0.3
    assert _symmetric_limit(([[0.0]],)) == 1.0
    with pytest.raises(ValueError, match="finite value"):
        _symmetric_limit(([[float("nan")]],))


def test_localization_summary_requires_complete_layer_module_grid() -> None:
    with pytest.raises(ValueError, match="requires layer rows"):
        _average_localization_summary([])
    one_cell: list[dict[str, object]] = [
        {
            "function_id": "f",
            "layer": 0,
            "module": "q_proj",
            "adam_cosine": 0.2,
            "adam_dimension_matched_cosine": 0.1,
        }
    ]
    with pytest.raises(ValueError, match="missing localization cell"):
        _average_localization_summary(one_cell)
