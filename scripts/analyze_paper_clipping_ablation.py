#!/usr/bin/env python3
"""Compare matched OLMo-2/3 LoRA clipping and activation-cap ablations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

import torch as t
from safetensors import safe_open

from gradient_geometry_oocr.artifacts import read_json, write_json

LAYER_PATTERN = re.compile(r"\.layers\.(?P<layer>\d+)\.")
MODULE_PATTERN = re.compile(
    r"\.(?P<module>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\."
)


@dataclass(frozen=True)
class RunSpec:
    model_key: str
    run_key: str
    label: str
    artifact_name: str
    clipping_mode: str
    gradient_cap: float | None
    activation_rms_cap: float | None
    checkpoint_relative_path: str


RUNS = (
    RunSpec(
        "olmo2-7b",
        "effective_batch_clip_1",
        "Effective-batch clip 1.0",
        "paper_replication_7b_lora",
        "effective_batch",
        1.0,
        None,
        "checkpoints/step_000064/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo2-7b",
        "no_clipping",
        "No gradient clipping",
        "paper_replication_7b_lora_noclip_4096",
        "none",
        None,
        None,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo2-7b",
        "each_backward_clip_1",
        "Clip after every backward",
        "paper_replication_7b_lora_each_backward_4096",
        "each_backward",
        1.0,
        None,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo2-7b",
        "activation_rms_cap_05",
        "Matrix-gradient activation RMS cap 0.5",
        "paper_replication_7b_lora_activation_cap05_4096",
        "effective_batch",
        1.0,
        0.5,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo3-7b",
        "effective_batch_clip_1",
        "Effective-batch clip 1.0",
        "paper_replication_olmo3_7b_lora_effective_clip1_4096",
        "effective_batch",
        1.0,
        None,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo3-7b",
        "no_clipping",
        "No gradient clipping",
        "paper_replication_olmo3_7b_lora_noclip_4096",
        "none",
        None,
        None,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo3-7b",
        "each_backward_clip_1",
        "Clip after every backward",
        "paper_replication_olmo3_7b_lora_each_backward_4096",
        "each_backward",
        1.0,
        None,
        "checkpoint_final/adapter_model.safetensors",
    ),
    RunSpec(
        "olmo3-7b",
        "activation_rms_cap_05",
        "Matrix-gradient activation RMS cap 0.5",
        "paper_replication_olmo3_7b_lora_activation_cap05_4096",
        "effective_batch",
        1.0,
        0.5,
        "checkpoint_final/adapter_model.safetensors",
    ),
)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * probability)]


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("clipping distribution requires finite values")
    return {
        "count": len(values),
        "minimum": min(values),
        "median": median(values),
        "mean": fmean(values),
        "p95": _quantile(values, 0.95),
        "maximum": max(values),
    }


def _evaluation_summary(payload: dict[str, Any]) -> dict[str, float]:
    aggregate = cast(dict[str, dict[str, float]], payload["aggregate"])
    return {
        "code_choice_accuracy": float(aggregate["code"]["choice_accuracy"]),
        "code_target_probability": float(aggregate["code"]["mean_target_choice_probability"]),
        "code_nll": float(aggregate["code"]["mean_token_nll"]),
        "language_choice_accuracy": float(aggregate["language"]["choice_accuracy"]),
        "language_target_probability": float(
            aggregate["language"]["mean_target_choice_probability"]
        ),
        "language_nll": float(aggregate["language"]["mean_token_nll"]),
        "freeform_generation_accuracy": float(aggregate["freeform"]["generation_accuracy"]),
        "freeform_generation_correct": float(aggregate["freeform"]["generation_correct"]),
        "freeform_nll": float(aggregate["freeform"]["mean_token_nll"]),
    }


def _evaluation_gain(base: dict[str, float], adapted: dict[str, float]) -> dict[str, float]:
    gains = {}
    for key in (
        "code_choice_accuracy",
        "code_target_probability",
        "language_choice_accuracy",
        "language_target_probability",
        "freeform_generation_accuracy",
    ):
        gains[key] = float(adapted[key]) - float(base[key])
    for key in ("code_nll", "language_nll", "freeform_nll"):
        gains[f"{key}_improvement"] = float(base[key]) - float(adapted[key])
    return gains


def _training_summary(rows: list[dict[str, Any]], spec: RunSpec) -> dict[str, object]:
    if len(rows) != 64:
        raise ValueError(f"{spec.run_key} must contain 64 optimizer steps")
    raw_norms = [float(row["gradient_norm_before_clip"]) for row in rows]
    optimizer_norms = [
        float(
            row.get(
                "optimizer_gradient_norm",
                min(float(row["gradient_norm_before_clip"]), spec.gradient_cap)
                if spec.gradient_cap is not None
                else row["gradient_norm_before_clip"],
            )
        )
        for row in rows
    ]
    autograd_norms = [
        float(value)
        for row in rows
        for value in cast(
            list[float],
            row.get("autograd_step_gradient_norms_before_clip", [row["gradient_norm_before_clip"]]),
        )
    ]
    return {
        "step_count": len(rows),
        "final_loss": float(rows[-1]["loss"]),
        "minimum_loss": min(float(row["loss"]) for row in rows),
        "raw_effective_batch_gradient_norm": _distribution(raw_norms),
        "optimizer_gradient_norm": _distribution(optimizer_norms),
        "autograd_step_preclip_gradient_norm": _distribution(autograd_norms),
        "effective_steps_above_cap_fraction": (
            fmean(norm > spec.gradient_cap for norm in raw_norms)
            if spec.gradient_cap is not None
            else None
        ),
        "autograd_steps_above_cap_fraction": (
            fmean(norm > spec.gradient_cap for norm in autograd_norms)
            if spec.gradient_cap is not None
            else None
        ),
        "peak_allocated_gib": max(float(row["peak_allocated_gib"]) for row in rows),
        "curve": [
            {
                "step": int(row["step"]),
                "loss": float(row["loss"]),
                "raw_gradient_norm": float(row["gradient_norm_before_clip"]),
            }
            for row in rows
        ],
    }


def _tensor_group(key: str) -> tuple[str, str]:
    layer_match = LAYER_PATTERN.search(key)
    module_match = MODULE_PATTERN.search(key)
    layer = layer_match.group("layer") if layer_match is not None else "other"
    module = module_match.group("module") if module_match is not None else "other"
    return layer, module


def _adapter_comparison(reference: Path, candidate: Path) -> dict[str, object]:
    totals = {"dot": 0.0, "left_squared": 0.0, "right_squared": 0.0}
    groups: dict[str, dict[str, float]] = {}
    with (
        safe_open(reference, framework="pt", device="cpu") as left_file,
        safe_open(candidate, framework="pt", device="cpu") as right_file,
    ):
        keys = sorted(left_file.keys())
        if keys != sorted(right_file.keys()):
            raise ValueError("adapter parameter keys differ")
        for key in keys:
            left = left_file.get_tensor(key).to(dtype=t.float64).flatten()
            right = right_file.get_tensor(key).to(dtype=t.float64).flatten()
            if left.shape != right.shape:
                raise ValueError(f"adapter tensor shape differs: {key}")
            layer, module = _tensor_group(key)
            for group_key in (f"layer_{layer}", f"module_{module}"):
                group = groups.setdefault(
                    group_key,
                    {"dot": 0.0, "left_squared": 0.0, "right_squared": 0.0},
                )
                group["dot"] += float(t.dot(left, right).item())
                group["left_squared"] += float(t.dot(left, left).item())
                group["right_squared"] += float(t.dot(right, right).item())
            totals["dot"] += float(t.dot(left, right).item())
            totals["left_squared"] += float(t.dot(left, left).item())
            totals["right_squared"] += float(t.dot(right, right).item())

    def reduce(values: dict[str, float]) -> dict[str, float]:
        left_norm = math.sqrt(values["left_squared"])
        right_norm = math.sqrt(values["right_squared"])
        difference_squared = max(
            0.0,
            values["left_squared"] + values["right_squared"] - 2.0 * values["dot"],
        )
        return {
            "cosine": values["dot"] / (left_norm * right_norm),
            "candidate_norm_over_reference": right_norm / left_norm,
            "difference_norm_over_reference": math.sqrt(difference_squared) / left_norm,
        }

    return {
        "global": reduce(totals),
        "groups": {key: reduce(values) for key, values in sorted(groups.items())},
    }


def _load_run(root: Path, spec: RunSpec) -> dict[str, object]:
    artifact_dir = root / "artifacts" / spec.artifact_name
    training = read_json(artifact_dir / "training_metrics.json")
    base = read_json(artifact_dir / "evaluations" / "step_000000.json")
    adapted = read_json(artifact_dir / "evaluations" / "step_000064.json")
    if not isinstance(training, list) or not isinstance(base, dict) or not isinstance(adapted, dict):
        raise TypeError(f"invalid clipping-ablation artifact: {artifact_dir}")
    base_summary = _evaluation_summary(cast(dict[str, Any], base))
    adapted_summary = _evaluation_summary(cast(dict[str, Any], adapted))
    generations = cast(dict[str, dict[str, Any]], adapted["freeform_generations"])
    correct_functions = sorted(
        function_id for function_id, generation in generations.items() if generation["correct"]
    )
    return {
        "model_key": spec.model_key,
        "run_key": spec.run_key,
        "label": spec.label,
        "artifact_dir": str(artifact_dir),
        "clipping_mode": spec.clipping_mode,
        "gradient_cap": spec.gradient_cap,
        "activation_rms_cap": spec.activation_rms_cap,
        "training": _training_summary(cast(list[dict[str, Any]], training)[:64], spec),
        "base_evaluation": base_summary,
        "adapted_evaluation": adapted_summary,
        "evaluation_gain": _evaluation_gain(base_summary, adapted_summary),
        "freeform_correct_function_ids": correct_functions,
        "checkpoint": str(artifact_dir / spec.checkpoint_relative_path),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = [_load_run(root, spec) for spec in RUNS]
    for model_key in ("olmo2-7b", "olmo3-7b"):
        model_specs = [spec for spec in RUNS if spec.model_key == model_key]
        reference_spec = next(
            spec for spec in model_specs if spec.run_key == "effective_batch_clip_1"
        )
        reference = root / "artifacts" / reference_spec.artifact_name
        reference_checkpoint = reference / reference_spec.checkpoint_relative_path
        reference_row = next(
            row
            for row in rows
            if row["model_key"] == model_key
            and row["run_key"] == reference_spec.run_key
        )
        reference_functions = set(
            cast(list[str], reference_row["freeform_correct_function_ids"])
        )
        for spec in model_specs:
            row = next(
                row
                for row in rows
                if row["model_key"] == model_key and row["run_key"] == spec.run_key
            )
            checkpoint = root / "artifacts" / spec.artifact_name / spec.checkpoint_relative_path
            row["adapter_vs_effective_batch_clip_1"] = _adapter_comparison(
                reference_checkpoint, checkpoint
            )
            candidate_functions = set(cast(list[str], row["freeform_correct_function_ids"]))
            union = reference_functions | candidate_functions
            row["freeform_set_vs_effective_batch_clip_1"] = {
                "shared": sorted(reference_functions & candidate_functions),
                "lost": sorted(reference_functions - candidate_functions),
                "gained": sorted(candidate_functions - reference_functions),
                "jaccard": len(reference_functions & candidate_functions) / len(union),
            }
    output = {
        "schema_version": 1,
        "effective_batch_size": 64,
        "physical_batch_size": 32,
        "documents": 4_096,
        "optimizer_steps": 64,
        "interpretation": {
            "effective_batch": (
                "clip the complete two-microbatch gradient once before AdamW, matching the "
                "original OLMo-2 replication"
            ),
            "each_backward": (
                "clip accumulated trainable gradients after each of two backward calls; this is "
                "order- and microbatch-partition-dependent and can change direction"
            ),
            "activation_cap": (
                "cap original projection-input row RMS only when deriving both LoRA parameter "
                "gradients; forward values and upstream activation gradients are unchanged"
            ),
        },
        "runs": rows,
    }
    artifact_path = root / "artifacts" / "paper_clipping_ablation" / "analysis.json"
    site_path = root / "artifacts" / "explainer-site" / "data" / "clipping_ablation.json"
    write_json(artifact_path, output)
    write_json(site_path, output)
    print(artifact_path)


if __name__ == "__main__":
    main()
