from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch as t
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerBase

from gradient_geometry_oocr.analysis import write_results_report
from gradient_geometry_oocr.artifacts import read_json, save_tensor_state, write_json
from gradient_geometry_oocr.config import ExperimentConfig, proof_of_life_config
from gradient_geometry_oocr.contracts import parse_positive_int
from gradient_geometry_oocr.finetune import run_definition_finetunes
from gradient_geometry_oocr.grouping import ANALYSIS_MODULES
from gradient_geometry_oocr.measurement import run_frozen_measurements
from gradient_geometry_oocr.metrics import compute_similarity_metrics
from gradient_geometry_oocr.modeling import EvaluationResult, ModelBundle
from gradient_geometry_oocr.pipeline import run_pipeline


class TinyTokenizer(PreTrainedTokenizerBase):
    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_attention_mask: bool = True,
        return_tensors: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids = [2 + sum(ord(character) for character in token) % 510 for token in text.split()]
        if return_tensors == "pt":
            tensor = t.tensor([ids], dtype=t.int64)
            return {"input_ids": tensor, "attention_mask": t.ones_like(tensor)}
        result: dict[str, Any] = {"input_ids": ids}
        if return_attention_mask:
            result["attention_mask"] = [1] * len(ids)
        return result

    def decode(self, token_ids: Any, **_: Any) -> str:  # ty: ignore[invalid-method-override]
        del token_ids
        return ""


def _tiny_model() -> Olmo2ForCausalLM:
    model = Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=512,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=512,
            pad_token_id=0,
            eos_token_id=1,
            attention_bias=False,
        )
    )
    cast(Any, model).to(dtype=t.float32)
    return model


def _one_function_cpu_config(tmp_path: Path, optimizer_steps: int = 2) -> ExperimentConfig:
    config = proof_of_life_config(tmp_path)
    return replace(
        config,
        model=replace(config.model, device="cpu", dtype="float32", attention_implementation="eager"),
        data=replace(config.data, function_ids=(config.data.function_ids[0],)),
        finetune=replace(
            config.finetune,
            optimizer_steps=parse_positive_int(optimizer_steps),
        ),
    )


def test_tiny_model_frozen_measurement_and_lora_pipeline(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    config = _one_function_cpu_config(tmp_path)
    tokenizer = TinyTokenizer()

    monkeypatch.setattr(
        "gradient_geometry_oocr.measurement.load_base_model",
        lambda settings, seed: ModelBundle(model=_tiny_model(), tokenizer=tokenizer),
    )
    monkeypatch.setattr(
        "gradient_geometry_oocr.measurement.evaluate_records",
        lambda *args, **kwargs: EvaluationResult(
            accuracy=0.25,
            correct_count=4,
            total_count=16,
            predictions=(),
        ),
    )
    run_frozen_measurements(config)

    function_id = str(config.data.function_ids[0])
    manifest = read_json(config.artifacts_dir / "model_manifest.json")
    assert manifest["num_hidden_layers"] == 1
    assert len(manifest["groups"]) == 8
    assert (config.artifacts_dir / "gradients" / function_id / "other" / "definition_mean.safetensors").is_file()
    assert (config.artifacts_dir / "activations" / function_id / "io_mean.safetensors").is_file()

    monkeypatch.setattr(
        "gradient_geometry_oocr.finetune.load_base_model",
        lambda settings, seed: ModelBundle(model=_tiny_model(), tokenizer=tokenizer),
    )
    monkeypatch.setattr(
        "gradient_geometry_oocr.finetune.evaluate_records",
        lambda *args, **kwargs: EvaluationResult(
            accuracy=0.5,
            correct_count=8,
            total_count=16,
            predictions=(),
        ),
    )
    run_definition_finetunes(config)
    finetune = read_json(config.artifacts_dir / "finetune" / f"{function_id}.json")
    assert finetune["optimizer_steps"] == 2
    assert finetune["base_accuracy"] == 0.25
    assert finetune["finetuned_accuracy"] == 0.5
    assert finetune["gen_gain"] == 0.25
    assert finetune["probe_records_seen"] is False


def _write_synthetic_similarity_inputs(config: ExperimentConfig) -> None:
    groups: list[dict[str, object]] = [
        {
            "slug": f"layer_00__{module}",
            "layer": 0,
            "module": module,
            "parameter_names": ["weight"],
            "parameter_count": 3,
        }
        for module in ANALYSIS_MODULES
    ]
    groups.append(
        {
            "slug": "other",
            "layer": None,
            "module": None,
            "parameter_names": ["weight"],
            "parameter_count": 3,
        }
    )
    write_json(
        config.artifacts_dir / "model_manifest.json",
        {
            "resolved_commit": "synthetic-test-commit",
            "parameter_count": 24,
            "num_hidden_layers": 1,
            "groups": groups,
        },
    )
    for function_index, function_id_value in enumerate(config.data.function_ids):
        function_id = str(function_id_value)
        for group_index, group in enumerate(groups):
            base = t.tensor(
                [1.0 + function_index, 2.0 + group_index, 3.0],
                dtype=t.bfloat16,
            )
            io = t.tensor(
                [1.5 + function_index, 1.0 + group_index, 2.5],
                dtype=t.bfloat16,
            )
            moment = base.float().square().add(0.5).to(dtype=t.bfloat16)
            directory = config.artifacts_dir / "gradients" / function_id / str(group["slug"])
            save_tensor_state(directory / "definition_mean.safetensors", {"weight": base})
            save_tensor_state(directory / "io_mean.safetensors", {"weight": io})
            save_tensor_state(
                directory / "definition_second_moment.safetensors",
                {"weight": moment},
            )
        activation_dir = config.artifacts_dir / "activations" / function_id
        save_tensor_state(
            activation_dir / "definition_mean.safetensors",
            {"layer_00": t.tensor([1.0, 2.0, 3.0])},
        )
        save_tensor_state(
            activation_dir / "io_mean.safetensors",
            {"layer_00": t.tensor([1.0 + function_index / 10.0, 2.5, 2.0])},
        )


def test_synthetic_similarity_reduction_and_report_generation(tmp_path: Path) -> None:
    config = proof_of_life_config(tmp_path)
    _write_synthetic_similarity_inputs(config)
    compute_similarity_metrics(config)
    metrics = read_json(config.artifacts_dir / "similarity_metrics.json")

    assert len(metrics["group_metrics"]) == 7 * 7
    assert len(metrics["global_matching"]) == 7 * 7
    assert len(metrics["activation_layers"]) == 7
    assert all(row["parameter_count"] == 24 for row in metrics["global_matching"])

    base_results: dict[str, object] = {}
    finetune_results: dict[str, object] = {}
    for index, function_id_value in enumerate(config.data.function_ids):
        function_id = str(function_id_value)
        base_accuracy = (index % 3) / 16.0
        gain = index / 16.0
        base_results[function_id] = {"accuracy": base_accuracy}
        finetune_results[function_id] = {
            "finetuned_accuracy": base_accuracy + gain,
            "gen_gain": gain,
        }
    write_json(config.artifacts_dir / "base_results.json", base_results)
    write_json(config.artifacts_dir / "finetune_results.json", finetune_results)
    write_results_report(config)

    report = (config.report_dir / "results.md").read_text(encoding="utf-8")
    summary = read_json(config.report_dir / "summary.json")
    assert "Per-function results" in report
    assert "n=7" in report
    assert summary["verdict"] in {"alive", "dead", "inconclusive"}
    assert (config.report_dir / "figures" / "gradient_heatmaps.png").is_file()
    assert (config.report_dir / "figures" / "similarity_vs_generalization.png").is_file()


def test_pipeline_all_routes_stages_in_order(tmp_path: Path, monkeypatch: Any) -> None:
    calls: list[str] = []
    monkeypatch.setattr("gradient_geometry_oocr.pipeline.run_frozen_measurements", lambda config: calls.append("measure"))
    monkeypatch.setattr("gradient_geometry_oocr.pipeline.compute_similarity_metrics", lambda config: calls.append("similarities"))
    monkeypatch.setattr("gradient_geometry_oocr.pipeline.run_definition_finetunes", lambda config: calls.append("finetune"))
    monkeypatch.setattr("gradient_geometry_oocr.pipeline.write_results_report", lambda config: calls.append("report"))

    run_pipeline(tmp_path, "all")
    assert calls == ["measure", "similarities", "finetune", "report"]

    calls.clear()
    run_pipeline(tmp_path, "validate-data")
    assert calls == []

    for stage, expected in (
        ("measure", ["measure"]),
        ("similarities", ["similarities"]),
        ("finetune", ["finetune"]),
        ("report", ["report"]),
    ):
        calls.clear()
        run_pipeline(tmp_path, stage)
        assert calls == expected
