from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch as t
from jaxtyping import TypeCheckError

from gradient_geometry_oocr.artifacts import read_json, save_tensor_state, write_json
from gradient_geometry_oocr.paper_activation_data import ACTIVATION_CONDITIONS
from gradient_geometry_oocr.paper_activation_experiment import (
    MEASUREMENT_SCHEMA_VERSION,
    PAPER_OLMO3_MODEL_ID,
    PAPER_OLMO3_MODEL_REVISION,
    PAPER_QWEN3_MODEL_ID,
    PAPER_QWEN3_MODEL_REVISION,
    _control_normalized_orthogonal_magnitude,
    _cosine,
    _ensure_prefix_vectors,
    _frobenius_inner_product,
    _integer_field,
    _io_projection_onto_right,
    _load_measurement_state,
    _load_position_statistics,
    _mean_and_std,
    _numeric_metric,
    _optional_weight_progress,
    _orthogonal_dissimilarity_from_cosine,
    _permutation_p_value,
    _position_statistic_values,
    _publish_batch_path,
    _ranks,
    _replication_gate,
    _spearman,
    _storage_path_for_batch,
    _target_weighted_mean,
    _vector_inner_product_scale,
    _vector_norm,
    _weight_inner_product_scales,
    cleanup_paper_measurement_vectors,
    merge_paper_activation_summaries,
    paper_activation_config,
    rebalance_paper_transient_storage,
    reduce_paper_activation_cosines,
)
from gradient_geometry_oocr.paper_data import PAPER_FUNCTIONS


def test_activation_config_uses_four_exact_batch_64_replicates(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)

    assert config.effective_batch_size == 64
    assert config.physical_batch_size == 32
    assert config.replicates == 4
    assert config.replication_step == 64
    assert config.weight_projection_width == 16

    olmo3 = paper_activation_config(
        tmp_path,
        model_key="olmo3-7b",
        transient_storage_dir=tmp_path / "transient",
        minimum_free_gib=1.0,
    )
    assert olmo3.model_id == PAPER_OLMO3_MODEL_ID
    assert olmo3.model_revision == PAPER_OLMO3_MODEL_REVISION
    assert olmo3.artifacts_dir.name == "paper_activation_gradients_olmo3_7b"
    assert olmo3.minimum_free_bytes == 2**30

    qwen3 = paper_activation_config(tmp_path, model_key="qwen3-8b")
    assert qwen3.model_id == PAPER_QWEN3_MODEL_ID
    assert qwen3.model_revision == PAPER_QWEN3_MODEL_REVISION
    assert qwen3.artifacts_dir.name == "paper_activation_gradients_qwen3_8b"


def test_activation_config_rejects_unknown_model_and_invalid_storage_reserve(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unknown activation model"):
        paper_activation_config(tmp_path, model_key="unknown")
    with pytest.raises(ValueError, match="minimum free space"):
        paper_activation_config(tmp_path, minimum_free_gib=0.0)


def test_transient_batch_storage_is_linked_and_cleaned(tmp_path: Path) -> None:
    transient = tmp_path / "transient"
    config = paper_activation_config(
        tmp_path,
        transient_storage_dir=transient,
        minimum_free_gib=1.0e-6,
    )
    canonical = config.artifacts_dir / "vectors" / "example.safetensors"

    storage = _storage_path_for_batch(config, canonical, "activation_vectors")
    assert storage.parent == transient / "olmo2-7b" / "activation_vectors"
    storage.write_bytes(b"measured")
    _publish_batch_path(storage, canonical)
    assert canonical.is_symlink()
    assert canonical.read_bytes() == b"measured"
    write_json(
        config.artifacts_dir / "measurement_progress.json",
        [{"vector_path": "vectors/example.safetensors"}],
    )

    rebalance_paper_transient_storage(
        config,
        "activation",
        maximum_transient_gib=0.0,
    )

    assert canonical.is_file()
    assert not canonical.is_symlink()
    assert not storage.exists()

    cleanup_paper_measurement_vectors(config, "activation")

    assert not canonical.exists()
    assert not canonical.is_symlink()
    assert not storage.exists()


def test_storage_guard_and_artifact_cleanup_fail_loudly(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path, minimum_free_gib=1.0e-6)
    canonical = config.artifacts_dir / "vectors" / "existing.safetensors"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"stale")

    selected = _storage_path_for_batch(config, canonical, "activation_vectors")
    assert selected == canonical
    assert not canonical.exists()
    _publish_batch_path(canonical, canonical)
    with pytest.raises(RuntimeError, match="was not written"):
        _publish_batch_path(tmp_path / "missing", canonical)

    blocked = replace(config, minimum_free_bytes=10**30)
    with pytest.raises(RuntimeError, match="storage guard"):
        _storage_path_for_batch(blocked, canonical, "activation_vectors")

    write_json(config.artifacts_dir / "measurement_progress.json", {})
    with pytest.raises(TypeError, match="must be a JSON array"):
        cleanup_paper_measurement_vectors(config, "activation")
    write_json(config.artifacts_dir / "measurement_progress.json", [{}])
    with pytest.raises(TypeError, match="invalid row"):
        cleanup_paper_measurement_vectors(config, "activation")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        rebalance_paper_transient_storage(
            config,
            "activation",
            maximum_transient_gib=-1.0,
        )


def test_split_summary_merge_rejects_schema_mismatch_and_overlap(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)
    activation_path = config.artifacts_dir / "cosine_summary.activation.json"
    weight_path = config.artifacts_dir / "cosine_summary.weights.json"
    write_json(activation_path, [])
    write_json(weight_path, {})
    with pytest.raises(TypeError, match="must be JSON objects"):
        merge_paper_activation_summaries(config)

    common = {
        "replication_gate_gains": {},
        "per_function_outcomes": {},
        "function_order": [],
        "control_pairings": {},
        "vectors": {"shared": {}},
    }
    write_json(activation_path, common)
    write_json(weight_path, {**common, "function_order": ["different"]})
    with pytest.raises(ValueError, match="function_order"):
        merge_paper_activation_summaries(config)

    write_json(weight_path, common)
    with pytest.raises(ValueError, match="vector keys overlap"):
        merge_paper_activation_summaries(config)

    write_json(weight_path, {**common, "vectors": []})
    with pytest.raises(TypeError, match="vector mappings"):
        merge_paper_activation_summaries(config)

def test_split_gradient_summaries_merge_without_overlapping_vectors(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)
    common: dict[str, object] = {
        "replication_gate_gains": {"code": 0.4},
        "per_function_outcomes": {"f": {"gain": 0.2}},
        "function_order": ["f"],
        "control_pairings": {"cross": "another function"},
        "omitted_zero_vector_keys": [],
    }
    write_json(
        config.artifacts_dir / "cosine_summary.activation.json",
        {**common, "vectors": {"activation": {"same_function": {"mean": 0.2}}}},
    )
    write_json(
        config.artifacts_dir / "cosine_summary.weights.json",
        {
            **common,
            "weight_gradient_manifest": "weight_gradient_manifest.json",
            "vectors": {"weight": {"same_function": {"mean": 0.3}}},
        },
    )

    merge_paper_activation_summaries(config, remove_parts=True)

    merged = read_json(config.artifacts_dir / "cosine_summary.json")
    assert isinstance(merged, dict)
    assert merged["reduction_source"] == "split-combined"
    assert set(merged["vectors"]) == {"activation", "weight"}
    assert not (config.artifacts_dir / "cosine_summary.activation.json").exists()
    assert not (config.artifacts_dir / "cosine_summary.weights.json").exists()


def test_cosine_and_permutation_null_are_bounded_and_deterministic() -> None:
    assert _cosine(t.tensor([1.0, 0.0]), t.tensor([1.0, 0.0])) == pytest.approx(1.0)
    assert _frobenius_inner_product(t.tensor([1.0, 2.0]), t.tensor([3.0, 4.0])) == 11.0
    assert _frobenius_inner_product(t.tensor([1.0, 2.0]), t.tensor([3.0, 4.0]), 2.0) == 22.0
    assert _io_projection_onto_right(t.tensor([3.0, 4.0]), t.tensor([1.0, 0.0])) == pytest.approx(
        3.0
    )
    assert _io_projection_onto_right(
        t.tensor([3.0, 4.0]), t.tensor([1.0, 0.0]), 2.0
    ) == pytest.approx(3.0 * 2.0**0.5)
    assert _control_normalized_orthogonal_magnitude(
        t.tensor([3.0, 4.0]), t.tensor([2.0, 0.0])
    ) == pytest.approx(2.0)
    assert _control_normalized_orthogonal_magnitude(
        t.tensor([3.0, 4.0]), t.tensor([2.0, 0.0]), 7.0
    ) == pytest.approx(2.0)
    assert _orthogonal_dissimilarity_from_cosine(0.6, 5.0, 2.0) == pytest.approx(2.0)
    assert _vector_norm(t.tensor([3.0, 4.0])) == pytest.approx(5.0)
    matrix = [[0.9, 0.1, 0.0], [0.2, 0.8, 0.1], [0.0, 0.2, 0.7]]

    first = _permutation_p_value(matrix, seed=7, samples=100)
    second = _permutation_p_value(matrix, seed=7, samples=100)

    assert first == second
    assert 0.0 < first <= 1.0
    assert _spearman([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx(1.0)
    assert _spearman([1.0, 2.0, 3.0], [6.0, 5.0, 4.0]) == pytest.approx(-1.0)


def test_activation_reduction_primitives_reject_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive divisor"):
        paper_activation_config(tmp_path, physical_batch_size=3)
    with pytest.raises(ValueError, match="replicate count"):
        paper_activation_config(tmp_path, replicates=0)
    with pytest.raises(ValueError, match="projection width"):
        paper_activation_config(tmp_path, weight_projection_width=0)
    with pytest.raises(TypeCheckError, match="Type-check error"):
        _cosine(t.ones((1, 2)), t.ones((1, 2)))
    with pytest.raises(ValueError, match="finite nonzero"):
        _cosine(t.zeros(2), t.ones(2))
    with pytest.raises(ValueError, match="scale"):
        _frobenius_inner_product(t.ones(2), t.ones(2), 0.0)
    with pytest.raises(TypeCheckError, match="Type-check error"):
        _frobenius_inner_product(t.ones((1, 2)), t.ones((1, 2)))
    with pytest.raises(ValueError, match="must be finite"):
        _frobenius_inner_product(t.tensor([t.nan]), t.ones(1))
    with pytest.raises(ValueError, match="nonzero right"):
        _io_projection_onto_right(t.ones(2), t.zeros(2))
    with pytest.raises(ValueError, match="scale"):
        _io_projection_onto_right(t.ones(2), t.ones(2), 0.0)
    with pytest.raises(TypeCheckError, match="Type-check error"):
        _io_projection_onto_right(t.ones((1, 2)), t.ones((1, 2)))
    with pytest.raises(ValueError, match="valid vector norms"):
        _orthogonal_dissimilarity_from_cosine(0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="bounded cosine"):
        _orthogonal_dissimilarity_from_cosine(1.1, 1.0, 1.0)
    with pytest.raises(ValueError, match="nonzero"):
        _control_normalized_orthogonal_magnitude(t.ones(2), t.zeros(2))
    with pytest.raises(TypeCheckError, match="Type-check error"):
        _vector_norm(t.ones((1, 2)))
    with pytest.raises(ValueError, match="finite vector"):
        _vector_norm(t.tensor([t.nan]))
    with pytest.raises(ValueError, match="at least one vector"):
        _target_weighted_mean(())
    with pytest.raises(ValueError, match="equal shapes"):
        _target_weighted_mean(((t.ones(2), 1), (t.ones(3), 1)))
    with pytest.raises(ValueError, match="at least one value"):
        _mean_and_std([])
    with pytest.raises(ValueError, match="requires values"):
        _ranks([])
    with pytest.raises(ValueError, match="equal nontrivial"):
        _spearman([1.0], [1.0])
    with pytest.raises(ValueError, match="constant sample"):
        _spearman([1.0, 1.0], [2.0, 3.0])
    with pytest.raises(ValueError, match="must be numeric"):
        _numeric_metric({"metric": "bad"}, "metric")
    with pytest.raises(ValueError, match="nontrivial square"):
        _permutation_p_value([[1.0]], seed=1, samples=2)
    with pytest.raises(ValueError, match="positive samples"):
        _permutation_p_value([[1.0, 0.0], [0.0, 1.0]], seed=1, samples=0)


def test_target_weighted_mean_reconstructs_combined_objective() -> None:
    weighted = _target_weighted_mean(
        (
            (t.tensor([1.0, 3.0]), 1),
            (t.tensor([3.0, 7.0]), 3),
        )
    )

    assert t.equal(weighted, t.tensor([2.5, 6.0]))
    with pytest.raises(ValueError, match="positive"):
        _target_weighted_mean(((t.tensor([1.0]), 0),))


def test_position_gradient_statistics_preserve_energy_and_validate_schema(
    tmp_path: Path,
) -> None:
    values = _position_statistic_values(2.0, 4.0, 4)
    assert values == pytest.approx(
        {
            "summed_vector_norm": 2.0,
            "root_sum_squared_position_norms": 2.0,
            "per_position_rms_gradient_norm": 1.0,
            "token_sum_coherence": 0.5,
        }
    )
    assert _position_statistic_values(0.0, 0.0, 4)["token_sum_coherence"] == 0.0
    with pytest.raises(ValueError, match="nonnegative"):
        _position_statistic_values(-1.0, 1.0, 1)
    with pytest.raises(ValueError, match="zero position energy"):
        _position_statistic_values(1.0, 0.0, 1)
    with pytest.raises(ValueError, match="Cauchy-Schwarz"):
        _position_statistic_values(2.0, 1.0, 1)

    config = paper_activation_config(tmp_path)
    relative = Path("position_statistics/example.json")
    row: dict[str, object] = {
        "batch_id": "example",
        "statistics_path": str(relative),
    }
    payload: dict[str, object] = {
        "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
        "batch_id": "example",
        "position_counts": {
            "all_tokens": 8,
            "target_predictors": 3,
            "prefix_tokens": 5,
            "first_four_tokens": 4,
        },
        "squared_energies": {"layer_00__mlp_output__all_tokens": 2.5},
    }
    write_json(config.artifacts_dir / relative, payload)
    counts, energies = _load_position_statistics(config, row)
    assert counts["first_four_tokens"] == 4
    assert energies == {"layer_00__mlp_output__all_tokens": 2.5}

    payload["measurement_schema_version"] = 1
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(ValueError, match="obsolete schema"):
        _load_position_statistics(config, row)
    payload["measurement_schema_version"] = MEASUREMENT_SCHEMA_VERSION
    payload["batch_id"] = "wrong"
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(ValueError, match="different batch"):
        _load_position_statistics(config, row)

    with pytest.raises(TypeError, match="statistics path"):
        _load_position_statistics(config, {"batch_id": "example"})
    write_json(config.artifacts_dir / relative, [])
    with pytest.raises(TypeError, match="must be an object"):
        _load_position_statistics(config, row)
    payload["batch_id"] = "example"
    payload.pop("position_counts")
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(TypeError, match="lack counts"):
        _load_position_statistics(config, row)
    payload["position_counts"] = {
        "all_tokens": 0,
        "target_predictors": 3,
        "prefix_tokens": 5,
        "first_four_tokens": 4,
    }
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(ValueError, match="count is invalid"):
        _load_position_statistics(config, row)
    payload["position_counts"]["all_tokens"] = 8
    payload["squared_energies"] = {"vector": "bad"}
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(TypeError, match="map names to numbers"):
        _load_position_statistics(config, row)
    payload["squared_energies"] = {"vector": -1.0}
    write_json(config.artifacts_dir / relative, payload)
    with pytest.raises(ValueError, match="energy is invalid"):
        _load_position_statistics(config, row)
    with pytest.raises(TypeError, match="must be an integer"):
        _integer_field({"replicate": True}, "replicate")


def test_prefix_vectors_are_exact_complement_and_old_states_are_upgraded() -> None:
    state = {
        "layer_00__mlp_output__all_tokens": t.tensor([3.0, 7.0]),
        "layer_00__mlp_output__target_predictors": t.tensor([1.0, 2.0]),
    }

    upgraded = _ensure_prefix_vectors(state)

    assert t.equal(upgraded["layer_00__mlp_output__prefix_tokens"], t.tensor([2.0, 5.0]))
    upgraded["layer_00__mlp_output__prefix_tokens"] = t.zeros(2)
    with pytest.raises(ValueError, match="violates all = target \\+ prefix"):
        _ensure_prefix_vectors(upgraded)

    cancelled = _ensure_prefix_vectors(
        {
            "layer_31__mlp_output__all_tokens": t.tensor([1.0, 2.0]),
            "layer_31__mlp_output__target_predictors": t.tensor([1.0, 2.0]),
        }
    )
    assert t.equal(cancelled["layer_31__mlp_output__prefix_tokens"], t.zeros(2))
    rounded = _ensure_prefix_vectors(
        {
            "layer_00__mlp_output__all_tokens": t.tensor([100.0]),
            "layer_00__mlp_output__target_predictors": t.tensor([99.999992]),
            "layer_00__mlp_output__prefix_tokens": t.zeros(1),
        }
    )
    assert t.equal(rounded["layer_00__mlp_output__prefix_tokens"], t.zeros(1))
    with pytest.raises(ValueError, match="lacks target-predictor"):
        _ensure_prefix_vectors({"layer_00__mlp_output__all_tokens": t.ones(2)})

    direct_partition = _ensure_prefix_vectors(
        {
            "layer_00__mlp_output__target_predictors": t.tensor([1.0, 2.0]),
            "layer_00__mlp_output__prefix_tokens": t.tensor([3.0, 5.0]),
        }
    )
    assert t.equal(direct_partition["layer_00__mlp_output__all_tokens"], t.tensor([4.0, 7.0]))
    target_only = {"layer_00__mlp_output__target_predictors": t.ones(2)}
    assert _ensure_prefix_vectors(target_only) == target_only
    with pytest.raises(ValueError, match="token-partition shapes differ"):
        _ensure_prefix_vectors(
            {
                "layer_00__mlp_output__target_predictors": t.ones(2),
                "layer_00__mlp_output__prefix_tokens": t.ones(3),
            }
        )
    with pytest.raises(ValueError, match="token-partition shapes differ"):
        _ensure_prefix_vectors(
            {
                "layer_00__mlp_output__all_tokens": t.ones(3),
                "layer_00__mlp_output__target_predictors": t.ones(2),
            }
        )


def test_activation_and_weight_states_merge_only_when_records_match(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)
    activation_path = Path("vectors/activation.safetensors")
    weight_path = Path("weight_vectors/weight.safetensors")
    save_tensor_state(
        config.artifacts_dir / activation_path,
        {
            "layer_00__mlp_output__all_tokens": t.tensor([3.0, 5.0]),
            "layer_00__mlp_output__target_predictors": t.tensor([1.0, 2.0]),
        },
    )
    save_tensor_state(
        config.artifacts_dir / weight_path,
        {
            "layer_00__weight_q_proj__target_predictors": t.tensor([2.0, 3.0]),
            "layer_00__weight_q_proj__prefix_tokens": t.tensor([5.0, 8.0]),
        },
    )
    row: dict[str, object] = {
        "function_id": "add_14",
        "condition": "regression_correct",
        "replicate": 0,
        "record_ids": ["a", "b"],
        "target_predictor_count": 4,
        "vector_path": str(activation_path),
    }
    weight_row: dict[str, object] = {
        **row,
        "vector_path": str(weight_path),
    }
    identity = ("add_14", "regression_correct", 0)

    merged = _load_measurement_state(config, row, {identity: weight_row})

    assert set(merged) == {
        "layer_00__mlp_output__all_tokens",
        "layer_00__mlp_output__target_predictors",
        "layer_00__mlp_output__prefix_tokens",
        "layer_00__weight_q_proj__all_tokens",
        "layer_00__weight_q_proj__target_predictors",
        "layer_00__weight_q_proj__prefix_tokens",
    }
    assert t.equal(merged["layer_00__weight_q_proj__all_tokens"], t.tensor([7.0, 11.0]))
    weight_row["record_ids"] = ["different"]
    with pytest.raises(ValueError, match="records differ"):
        _load_measurement_state(config, row, {identity: weight_row})

    weight_row["record_ids"] = ["a", "b"]
    weight_row["target_predictor_count"] = 5
    with pytest.raises(ValueError, match="target counts differ"):
        _load_measurement_state(config, row, {identity: weight_row})
    with pytest.raises(ValueError, match="lacks"):
        _load_measurement_state(config, row, {})

    overlap_path = Path("weight_vectors/overlap.safetensors")
    save_tensor_state(
        config.artifacts_dir / overlap_path,
        {
            "layer_00__mlp_output__all_tokens": t.tensor([7.0, 11.0]),
            "layer_00__mlp_output__target_predictors": t.tensor([2.0, 3.0]),
        },
    )
    overlap_row: dict[str, object] = {
        **row,
        "vector_path": str(overlap_path),
    }
    with pytest.raises(ValueError, match="keys overlap"):
        _load_measurement_state(config, row, {identity: overlap_row})


def test_weight_progress_and_inner_product_scale_contracts(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)
    assert _optional_weight_progress(config, 1) is None
    assert _weight_inner_product_scales(config) == {}
    assert _vector_inner_product_scale("layer_00__mlp_output__all_tokens", {}) == 1.0
    with pytest.raises(ValueError, match="invalid gradient vector key"):
        _vector_inner_product_scale("bad-key", {})

    write_json(config.artifacts_dir / "weight_measurement_progress.json", [])
    with pytest.raises(RuntimeError, match="incomplete"):
        _optional_weight_progress(config, 1)
    duplicate = {
        "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
        "function_id": "f",
        "condition": "c",
        "replicate": 0,
    }
    write_json(
        config.artifacts_dir / "weight_measurement_progress.json",
        [duplicate, duplicate],
    )
    with pytest.raises(ValueError, match="duplicate"):
        _optional_weight_progress(config, 2)
    write_json(config.artifacts_dir / "weight_measurement_progress.json", [duplicate])
    assert _optional_weight_progress(config, 1) is not None
    write_json(config.artifacts_dir / "weight_measurement_progress.json", ["bad"])
    with pytest.raises(TypeError, match="non-object"):
        _optional_weight_progress(config, 1)

    manifest = {
        "groups": [
            {
                "layer": 0,
                "interface": "weight_q_proj",
                "input_dimension": 4,
                "output_dimension": 8,
                "projection_width": 2,
            }
        ]
    }
    write_json(config.artifacts_dir / "weight_gradient_manifest.json", manifest)
    scales = _weight_inner_product_scales(config)
    assert scales == {"layer_00__weight_q_proj": 1.0}
    assert _vector_inner_product_scale("layer_00__weight_q_proj__target_predictors", scales) == 1.0
    manifest["groups"][0]["projection_width"] = 20
    write_json(config.artifacts_dir / "weight_gradient_manifest.json", manifest)
    with pytest.raises(ValueError, match="invalid sketch dimensions"):
        _weight_inner_product_scales(config)
    write_json(config.artifacts_dir / "weight_gradient_manifest.json", {"groups": ["bad"]})
    with pytest.raises(TypeError, match="groups must be objects"):
        _weight_inner_product_scales(config)
    write_json(config.artifacts_dir / "weight_gradient_manifest.json", {"bad": []})
    with pytest.raises(TypeError, match="must contain groups"):
        _weight_inner_product_scales(config)


def test_replication_gate_requires_large_rule_recovery_gain(tmp_path: Path) -> None:
    config = paper_activation_config(tmp_path)
    evaluations = config.replication_dir / "evaluations"
    evaluations.mkdir(parents=True)
    base = {
        "aggregate": {
            "code": {"choice_accuracy": 0.2},
            "language": {"choice_accuracy": 0.2},
        }
    }
    weak = {
        "aggregate": {
            "code": {"choice_accuracy": 0.3},
            "language": {"choice_accuracy": 0.4},
        }
    }
    (evaluations / "step_000000.json").write_text(json.dumps(base), encoding="utf-8")
    (evaluations / "step_000064.json").write_text(json.dumps(weak), encoding="utf-8")

    with pytest.raises(RuntimeError, match="gated"):
        _replication_gate(config)

    strong = {
        "aggregate": {
            "code": {"choice_accuracy": 0.7},
            "language": {"choice_accuracy": 0.8},
        }
    }
    (evaluations / "step_000064.json").write_text(json.dumps(strong), encoding="utf-8")
    assert _replication_gate(config) == pytest.approx({"code": 0.5, "language": 0.6})


def test_cosine_reducer_builds_same_cross_controls_and_outcomes(tmp_path: Path) -> None:
    config = replace(
        paper_activation_config(tmp_path, replicates=1),
        permutation_samples=20,
        sample_count=4096,
    )
    evaluations = config.replication_dir / "evaluations"
    evaluations.mkdir(parents=True)
    base_functions = {}
    result_functions = {}
    for index, function in enumerate(PAPER_FUNCTIONS):
        probability = 0.1 + index / 100
        base_functions[function.function_id] = {
            "code": {"mean_target_choice_probability": 0.1},
            "language": {"mean_target_choice_probability": 0.1},
            "freeform": {"mean_token_nll": 3.0, "generation_accuracy": 0.0},
        }
        result_functions[function.function_id] = {
            "code": {"mean_target_choice_probability": probability},
            "language": {"mean_target_choice_probability": probability + 0.05},
            "freeform": {
                "mean_token_nll": 2.9 - index / 100,
                "generation_accuracy": float(index % 2),
            },
        }
    base = {
        "aggregate": {
            "code": {"choice_accuracy": 0.2},
            "language": {"choice_accuracy": 0.2},
        },
        "per_function": base_functions,
    }
    result = {
        "aggregate": {
            "code": {"choice_accuracy": 0.7},
            "language": {"choice_accuracy": 0.8},
        },
        "per_function": result_functions,
    }
    write_json(evaluations / "step_000000.json", base)
    write_json(evaluations / "step_000064.json", result)

    vector_key = "layer_00__gate_back_to_residual__target_predictors"
    progress = []
    width = len(PAPER_FUNCTIONS)
    for index, function in enumerate(PAPER_FUNCTIONS):
        for condition in ACTIVATION_CONDITIONS:
            vector = t.zeros(width)
            if condition in {"regression_correct", "reflection_code"}:
                vector[index] = 1.0
            elif condition == "reflection_freeform":
                vector[index] = 1.0 + index / 50
                vector[(index + 1) % width] = 0.2
            elif condition in {
                "reflection_freeform_alias_permuted",
                "reflection_code_alias_permuted",
            }:
                vector[(index + 2) % width] = 1.0
            elif condition in {
                "reflection_freeform_wrong_implementation",
                "reflection_code_wrong_implementation",
            }:
                vector[(index + 4) % width] = 1.0
            else:
                vector[index] = 2.0
            relative = Path("vectors") / f"{function.function_id}__{condition}.safetensors"
            save_tensor_state(config.artifacts_dir / relative, {vector_key: vector})
            statistics_relative = (
                Path("position_statistics") / f"{function.function_id}__{condition}.json"
            )
            batch_id = f"{function.function_id}:{condition}:replicate-00"
            target_count = 8 + index
            write_json(
                config.artifacts_dir / statistics_relative,
                {
                    "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                    "batch_id": batch_id,
                    "position_counts": {
                        "all_tokens": target_count + 8,
                        "target_predictors": target_count,
                        "prefix_tokens": 8,
                        "first_four_tokens": 4,
                    },
                    "squared_energies": {vector_key: float(vector.square().sum())},
                },
            )
            progress.append(
                {
                    "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                    "batch_id": batch_id,
                    "function_id": function.function_id,
                    "condition": condition,
                    "replicate": 0,
                    "target_predictor_count": target_count,
                    "vector_path": str(relative),
                    "statistics_path": str(statistics_relative),
                }
            )
    write_json(config.artifacts_dir / "measurement_progress.json", progress)

    reduce_paper_activation_cosines(config)

    summary = read_json(config.artifacts_dir / "cosine_summary.json")
    vector = summary["vectors"][vector_key]
    assert vector["same_minus_cross"] > 0.5
    assert vector["pooled_256_example"]["same_minus_cross"] > 0.5
    assert 0.0 < vector["permutation_p_value"] <= 1.0
    assert set(vector["controls"]) == {
        "reflection_freeform_alias_permuted",
        "reflection_freeform_wrong_implementation",
        "random_python_documents",
        "random_pretraining_documents",
    }
    assert vector["controls"]["random_python_documents"]["mean"] == pytest.approx(1.0)
    assert vector["pooled_256_example"]["aggregation"].startswith("target-token-weighted")
    assert vector["gradient_vector_norms"]["hidden_size"] == width
    assert vector["gradient_vector_norms"]["batch_64"]["regression_correct"]["count"] == width
    assert (
        vector["gradient_vector_norms"]["pooled_256_example"]["reflection_freeform"]["count"]
        == width
    )
    assert (
        vector["gradient_position_statistics"]["batch_64"]["regression_correct"][
            "per_position_rms_gradient_norm"
        ]["count"]
        == width
    )
    assert (
        vector["gradient_position_statistics"]["pooled_256_example"]["regression_correct"][
            "token_sum_coherence"
        ]["mean"]
        <= 1.0
    )
    assert vector["code_reflection"]["same_minus_cross"] > 0.5
    assert vector["code_reflection"]["pooled_256_example"]["same_minus_cross"] > 0.5
    assert set(vector["code_reflection"]["controls"]) == {
        "reflection_code_alias_permuted",
        "reflection_code_wrong_implementation",
        "random_python_documents",
        "random_pretraining_documents",
    }
    assert vector["code_reflection"]["controls"]["random_python_documents"][
        "mean"
    ] == pytest.approx(1.0)
    assert set(vector["same_minus_controls"]) == set(vector["controls"])
    assert vector["frobenius_inner_product"]["same_minus_cross"] > 0.0
    assert vector["code_reflection"]["frobenius_inner_product"]["same_minus_cross"] > 0.0
    assert vector["io_projection"]["same_minus_cross"] > 0.0
    assert vector["code_reflection"]["io_projection"]["same_minus_cross"] > 0.0
    assert vector["orthogonal_dissimilarity"]["same_minus_cross"] < 0.0
    assert vector["code_reflection"]["orthogonal_dissimilarity"]["same_minus_cross"] < 0.0
    assert set(vector["specificity_by_function"]) == {
        function.function_id for function in PAPER_FUNCTIONS
    }
    assert len(summary["per_function_outcomes"]) == len(PAPER_FUNCTIONS)
    details = read_json(config.artifacts_dir / "cosine_details.json")
    assert {
        "cosine",
        "frobenius_inner_product",
        "io_projection",
        "orthogonal_dissimilarity",
    } <= set(details["rows"][0])

    weight_key = "layer_00__weight_q_proj"
    weight_progress = []
    for index, function in enumerate(PAPER_FUNCTIONS):
        for condition in ACTIVATION_CONDITIONS:
            target = t.full((width,), 0.05)
            target[index] = 1.0
            prefix = t.full((width,), 0.01)
            relative = Path("weight_vectors") / f"{function.function_id}__{condition}.safetensors"
            save_tensor_state(
                config.artifacts_dir / relative,
                {
                    f"{weight_key}__target_predictors": target,
                    f"{weight_key}__prefix_tokens": prefix,
                },
            )
            weight_progress.append(
                {
                    "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                    "batch_id": f"{function.function_id}:{condition}:replicate-00",
                    "function_id": function.function_id,
                    "condition": condition,
                    "replicate": 0,
                    "target_predictor_count": 8 + index,
                    "vector_path": str(relative),
                }
            )
    write_json(config.artifacts_dir / "weight_measurement_progress.json", weight_progress)
    write_json(
        config.artifacts_dir / "weight_gradient_manifest.json",
        {
            "groups": [
                {
                    "layer": 0,
                    "interface": "weight_q_proj",
                    "input_dimension": width,
                    "output_dimension": width,
                    "projection_width": 1,
                }
            ]
        },
    )

    reduce_paper_activation_cosines(config, source="activation", write_details=False)
    reduce_paper_activation_cosines(config, source="weights", write_details=False)
    merge_paper_activation_summaries(config)

    split_summary = read_json(config.artifacts_dir / "cosine_summary.json")
    assert set(split_summary["vectors"]) == {vector_key, *{
        f"{weight_key}__{mask}"
        for mask in ("all_tokens", "target_predictors", "prefix_tokens")
    }}
    assert split_summary["reduction_source"] == "split-combined"
