#!/usr/bin/env python3
"""Export the compact activation-gradient payload used by the temporary explainer."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, cast

from gradient_geometry_oocr.artifacts import read_json, to_jsonable


def _round_site_numbers(value: Any) -> Any:
    """Keep visual precision while avoiding 17-digit floats in the browser payload."""

    if isinstance(value, float):
        return float(f"{value:.8g}")
    if isinstance(value, dict):
        return {key: _round_site_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_site_numbers(item) for item in value]
    return value


def _write_site_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        _round_site_numbers(to_jsonable(value)), separators=(",", ":"), allow_nan=False
    ) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)
    compressed_path = path.with_suffix(path.suffix + ".gz")
    compressed_temporary = compressed_path.with_suffix(compressed_path.suffix + ".tmp")
    compressed_temporary.write_bytes(gzip.compress(serialized.encode("utf-8"), mtime=0))
    compressed_temporary.replace(compressed_path)


def _compact_metric(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    payload = cast(dict[str, object], raw)
    pooled_raw = payload.get("pooled_256_example")
    if not isinstance(pooled_raw, dict):
        raise ValueError(f"{label} lacks the pooled view")
    pooled = cast(dict[str, object], pooled_raw)
    return {
        "same_function": payload["same_function"],
        "cross_function": payload["cross_function"],
        "same_minus_cross": payload["same_minus_cross"],
        "controls": payload["controls"],
        "same_minus_controls": payload["same_minus_controls"],
        "pooled_256_example": {
            "same_function": pooled["same_function"],
            "cross_function": pooled["cross_function"],
            "same_minus_cross": pooled["same_minus_cross"],
            "controls": pooled["controls"],
            "same_minus_controls": pooled["same_minus_controls"],
        },
    }


def _export_model(
    root: Path,
    *,
    model_key: str,
    label: str,
    source_dir: Path,
    output_name: str,
    validation_fallback: object = None,
) -> dict[str, object]:
    source = read_json(source_dir / "cosine_summary.json")
    if not isinstance(source, dict) or not isinstance(source.get("vectors"), dict):
        raise TypeError("activation cosine summary must contain a vector mapping")
    model_manifest = read_json(source_dir / "model_manifest.json")
    if not isinstance(model_manifest, dict):
        raise TypeError("activation model manifest must be an object")
    weight_manifest_path = source_dir / "weight_gradient_manifest.json"
    weight_manifest = read_json(weight_manifest_path) if weight_manifest_path.is_file() else None
    if weight_manifest is not None and not isinstance(weight_manifest, dict):
        raise TypeError("weight-gradient manifest must be an object")
    validation_path = source_dir / "weight_sketch_validation.json"
    weight_validation = (
        read_json(validation_path) if validation_path.is_file() else validation_fallback
    )
    if weight_validation is not None and not isinstance(weight_validation, dict):
        raise TypeError("weight-sketch validation must be an object")

    compact_vectors: dict[str, dict[str, object]] = {}
    for vector_key, raw_summary in cast(dict[str, object], source["vectors"]).items():
        if not isinstance(raw_summary, dict):
            raise TypeError(f"activation summary {vector_key} must be an object")
        summary = cast(dict[str, object], raw_summary)
        raw_pooled = summary.get("pooled_256_example")
        if not isinstance(raw_pooled, dict):
            raise ValueError(f"activation summary {vector_key} lacks the pooled view")
        pooled = cast(dict[str, object], raw_pooled)
        raw_code = summary.get("code_reflection")
        if not isinstance(raw_code, dict):
            raise ValueError(f"activation summary {vector_key} lacks the code-reflection view")
        code = cast(dict[str, object], raw_code)
        raw_pooled_code = code.get("pooled_256_example")
        if not isinstance(raw_pooled_code, dict):
            raise ValueError(f"activation summary {vector_key} lacks pooled code reflection")
        pooled_code = cast(dict[str, object], raw_pooled_code)
        compact_vectors[vector_key] = {
            "same_function": summary["same_function"],
            "cross_function": summary["cross_function"],
            "same_minus_cross": summary["same_minus_cross"],
            "controls": summary["controls"],
            "same_minus_controls": summary["same_minus_controls"],
            "permutation_p_value": summary["permutation_p_value"],
            "gradient_vector_norms": summary["gradient_vector_norms"],
            "gradient_position_statistics": summary.get("gradient_position_statistics"),
            "frobenius_inner_product": _compact_metric(
                summary["frobenius_inner_product"], f"{vector_key}/freeform inner product"
            ),
            "io_projection": _compact_metric(
                summary["io_projection"], f"{vector_key}/freeform I/O projection"
            ),
            "orthogonal_dissimilarity": _compact_metric(
                summary["orthogonal_dissimilarity"],
                f"{vector_key}/freeform orthogonal dissimilarity",
            ),
            "code_reflection": {
                "same_function": code["same_function"],
                "cross_function": code["cross_function"],
                "same_minus_cross": code["same_minus_cross"],
                "controls": code["controls"],
                "same_minus_controls": code["same_minus_controls"],
                "permutation_p_value": code["permutation_p_value"],
                "frobenius_inner_product": _compact_metric(
                    code["frobenius_inner_product"], f"{vector_key}/code inner product"
                ),
                "io_projection": _compact_metric(
                    code["io_projection"], f"{vector_key}/code I/O projection"
                ),
                "orthogonal_dissimilarity": _compact_metric(
                    code["orthogonal_dissimilarity"],
                    f"{vector_key}/code orthogonal dissimilarity",
                ),
                "pooled_256_example": {
                    "same_function": pooled_code["same_function"],
                    "cross_function": pooled_code["cross_function"],
                    "same_minus_cross": pooled_code["same_minus_cross"],
                    "controls": pooled_code["controls"],
                    "same_minus_controls": pooled_code["same_minus_controls"],
                },
            },
            "pooled_256_example": {
                "aggregation": pooled["aggregation"],
                "same_function": pooled["same_function"],
                "cross_function": pooled["cross_function"],
                "same_minus_cross": pooled["same_minus_cross"],
                "controls": pooled["controls"],
                "same_minus_controls": pooled["same_minus_controls"],
            },
        }

    _write_site_json(
        root / "artifacts" / "explainer-site" / "data" / output_name,
        {
            "model_key": model_key,
            "source_artifact": str(source_dir.relative_to(root)),
            "model_manifest": model_manifest,
            "interpretation": source["interpretation"],
            "gradient_norm_interpretation": source["gradient_norm_interpretation"],
            "position_energy_interpretation": source.get("position_energy_interpretation"),
            "inner_product_interpretation": source["inner_product_interpretation"],
            "io_projection_interpretation": source["io_projection_interpretation"],
            "orthogonal_dissimilarity_interpretation": source[
                "orthogonal_dissimilarity_interpretation"
            ],
            "control_pairings": source["control_pairings"],
            "replication_gate_gains": source["replication_gate_gains"],
            "function_order": source["function_order"],
            "omitted_zero_vector_keys": source["omitted_zero_vector_keys"],
            "weight_gradient_manifest": weight_manifest,
            "weight_sketch_validation": weight_validation,
            "vectors": compact_vectors,
        },
    )
    susceptibility_path = source_dir / "susceptibility_analysis.json"
    if model_key == "olmo2-7b" and susceptibility_path.is_file():
        susceptibility = read_json(susceptibility_path)
        if not isinstance(susceptibility, dict):
            raise TypeError("susceptibility analysis must be an object")
        _write_site_json(
            root / "artifacts" / "explainer-site" / "data" / "susceptibility_analysis.json",
            susceptibility,
        )
    return {
        "id": model_key,
        "label": label,
        "path": f"data/{output_name}",
        "available": True,
        "model_id": model_manifest["model_id"],
        "resolved_commit": model_manifest["resolved_commit"],
        "layer_count": model_manifest["layer_count"],
        "behavioral_outcomes": (
            "same-model OLMo-2 LoRA outcomes"
            if model_key == "olmo2-7b"
            else "gradient geometry only; behavioral outcomes remain the OLMo-2 intervention"
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    expanded_dir = root / "artifacts" / "paper_activation_gradients_7b_expanded"
    legacy_dir = root / "artifacts" / "paper_activation_gradients_7b"
    olmo2_dir = expanded_dir if (expanded_dir / "cosine_summary.json").is_file() else legacy_dir
    olmo3_dir = root / "artifacts" / "paper_activation_gradients_olmo3_7b"
    qwen3_dir = root / "artifacts" / "paper_activation_gradients_qwen3_8b"
    olmo2_validation_path = olmo2_dir / "weight_sketch_validation.json"
    validation_fallback = (
        read_json(olmo2_validation_path) if olmo2_validation_path.is_file() else None
    )
    models = [
        _export_model(
            root,
            model_key="olmo2-7b",
            label="OLMo 2 · 7B",
            source_dir=olmo2_dir,
            output_name="paper_activation_summary.json",
        )
    ]
    if (olmo3_dir / "cosine_summary.json").is_file():
        models.append(
            _export_model(
                root,
                model_key="olmo3-7b",
                label="OLMo 3 · 7B",
                source_dir=olmo3_dir,
                output_name="paper_activation_summary.olmo3-7b.json",
                validation_fallback=validation_fallback,
            )
        )
    else:
        models.append(
            {
                "id": "olmo3-7b",
                "label": "OLMo 3 · 7B",
                "path": "data/paper_activation_summary.olmo3-7b.json",
                "available": False,
                "model_id": "allenai/Olmo-3-7B-Instruct",
                "resolved_commit": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
                "layer_count": 32,
                "behavioral_outcomes": (
                    "gradient measurement is not yet exported; behavioral outcomes remain "
                    "the OLMo-2 intervention"
                ),
            }
        )
    if (qwen3_dir / "cosine_summary.json").is_file():
        models.append(
            _export_model(
                root,
                model_key="qwen3-8b",
                label="Qwen 3 · 8B",
                source_dir=qwen3_dir,
                output_name="paper_activation_summary.qwen3-8b.json",
                validation_fallback=validation_fallback,
            )
        )
    else:
        models.append(
            {
                "id": "qwen3-8b",
                "label": "Qwen 3 · 8B",
                "path": "data/paper_activation_summary.qwen3-8b.json",
                "available": False,
                "model_id": "Qwen/Qwen3-8B",
                "resolved_commit": "b968826d9c46dd6066d109eabc6255188de91218",
                "layer_count": 36,
                "behavioral_outcomes": (
                    "gradient measurement is not yet exported; behavioral outcomes remain "
                    "the OLMo-2 intervention"
                ),
            }
        )
    _write_site_json(
        root / "artifacts" / "explainer-site" / "data" / "paper_activation_models.json",
        {
            "default_model": "olmo2-7b",
            "shared_view_contract": (
                "identical functions, controls, four disjoint batch-64 replicates, token masks, "
                "semantic interface families, and rank-16 weight sketches; residual rows are "
                "true residual-stream gradients while branch-input rows respect each model's "
                "pre-norm or post-branch-norm layout"
            ),
            "models": models,
        },
    )


if __name__ == "__main__":
    main()
