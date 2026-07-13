"""Frozen-base floors, activations, full-weight gradients, and CPU-bf16 artifacts."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped

from gradient_geometry_oocr.artifacts import save_tensor_state, write_json
from gradient_geometry_oocr.config import ExperimentConfig
from gradient_geometry_oocr.data import TokenizedExample, tokenize_definition, tokenize_io
from gradient_geometry_oocr.functions import FunctionDataset, build_suite
from gradient_geometry_oocr.grouping import (
    ParameterGroup,
    RunningGradientMeans,
    build_parameter_groups,
)
from gradient_geometry_oocr.modeling import (
    EvaluationResult,
    evaluate_records,
    forward_measurement,
    load_base_model,
)

HiddenVector = Float[t.Tensor, "hidden"]


@beartype
@dataclass(frozen=True)
class SourceMeasurement:
    record_ids: tuple[str, ...]
    losses: tuple[float, ...]
    gradient_count: int


@beartype
class RunningActivationMeans:
    def __init__(self, expected_layers: int) -> None:
        if expected_layers <= 0:
            raise ValueError("expected layer count must be positive")
        self._expected_layers = expected_layers
        self._count = 0
        self._means: list[t.Tensor] = []

    @jaxtyped(typechecker=beartype)
    def update(self, layer_means: tuple[HiddenVector, ...]) -> None:
        if len(layer_means) != self._expected_layers:
            raise ValueError("activation layer count mismatch")
        self._count += 1
        if not self._means:
            self._means = [value.to(dtype=t.float32, device="cpu").clone() for value in layer_means]
            return
        for index, value in enumerate(layer_means):
            current = self._means[index]
            incoming = value.to(dtype=t.float32, device="cpu")
            if incoming.shape != current.shape:
                raise ValueError("activation hidden shape mismatch")
            self._means[index] = current + (incoming - current) / self._count

    @jaxtyped(typechecker=beartype)
    def state(self) -> dict[str, HiddenVector]:
        if self._count == 0:
            raise RuntimeError("no activations have been accumulated")
        return {f"layer_{index:02d}": value for index, value in enumerate(self._means)}


@beartype
def _group_dir(root: Path, function_id: str, group: ParameterGroup) -> Path:
    return root / "gradients" / function_id / group.slug


@beartype
def _save_gradient_accumulators(
    root: Path,
    function_id: str,
    source: str,
    groups: tuple[ParameterGroup, ...],
    accumulators: dict[str, RunningGradientMeans],
) -> None:
    for group in groups:
        accumulator = accumulators[group.slug]
        directory = _group_dir(root, function_id, group)
        save_tensor_state(directory / f"{source}_mean.safetensors", accumulator.means())
        if source == "definition":
            save_tensor_state(
                directory / "definition_second_moment.safetensors",
                accumulator.second_moments(),
            )


@beartype
def _measure_source(
    config: ExperimentConfig,
    model: t.nn.Module,
    examples: tuple[TokenizedExample, ...],
    function_id: str,
    source: str,
    groups: tuple[ParameterGroup, ...],
    expected_layers: int,
) -> SourceMeasurement:
    if source not in {"definition", "io"}:
        raise ValueError("gradient source must be definition or io")
    parameters = dict(model.named_parameters())
    grouped_names = {name for group in groups for name in group.parameter_names}
    required_names = {name for name, parameter in parameters.items() if parameter.requires_grad}
    if grouped_names != required_names:
        raise ValueError("parameter groups do not partition all trainable model parameters")
    accumulators = {
        group.slug: RunningGradientMeans(
            group.parameter_names,
            track_second_moment=source == "definition",
        )
        for group in groups
    }
    activations = RunningActivationMeans(expected_layers)
    losses: list[float] = []
    model.eval()
    for index, example in enumerate(examples, start=1):
        model.zero_grad(set_to_none=True)
        measurement = forward_measurement(
            model,
            example,
            config.model.device,
            expected_layers,
        )
        activations.update(measurement.layer_residual_means)
        measurement.loss.backward()
        for accumulator in accumulators.values():
            accumulator.update(parameters)
        losses.append(float(measurement.loss.detach().to(dtype=t.float32, device="cpu").item()))
        print(
            f"[measure] {function_id} {source} {index}/{len(examples)} loss={losses[-1]:.6f}",
            flush=True,
        )
    if any(accumulator.count != len(examples) for accumulator in accumulators.values()):
        raise AssertionError("every group must accumulate every sequence exactly once")

    _save_gradient_accumulators(
        config.artifacts_dir,
        function_id,
        source,
        groups,
        accumulators,
    )
    save_tensor_state(
        config.artifacts_dir / "activations" / function_id / f"{source}_mean.safetensors",
        activations.state(),
    )
    model.zero_grad(set_to_none=True)
    del accumulators
    gc.collect()
    t.cuda.empty_cache()
    return SourceMeasurement(
        record_ids=tuple(example.record_id for example in examples),
        losses=tuple(losses),
        gradient_count=len(examples),
    )


@beartype
def _serialize_evaluation(result: EvaluationResult) -> dict[str, object]:
    return {
        "accuracy": result.accuracy,
        "correct_count": result.correct_count,
        "total_count": result.total_count,
        "predictions": [
            {
                "record_id": prediction.record_id,
                "input_value": prediction.input_value,
                "target": prediction.target,
                "parsed_prediction": prediction.parsed_prediction,
                "raw_completion": prediction.raw_completion,
                "correct": prediction.correct,
            }
            for prediction in result.predictions
        ],
    }


@beartype
def _write_dataset_manifest(config: ExperimentConfig, suite: tuple[FunctionDataset, ...]) -> None:
    write_json(
        config.artifacts_dir / "dataset_manifest.json",
        {
            "upstream": {
                "repository": "https://github.com/choidami/inductive-oocr",
                "commit": "0cfdfb67ccd117792d8b96effc5ad708a639bf9e",
                "reuse": "function semantics and adapted single_function evaluation prompt only",
                "training_data_reused": False,
            },
            "functions": [
                {
                    "function_id": str(dataset.spec.function_id),
                    "source": dataset.spec.source,
                    "expression": dataset.spec.expression,
                    "definitions": [record.text for record in dataset.definitions],
                    "probe_inputs": [record.input_value for record in dataset.probes],
                    "eval_inputs": [record.input_value for record in dataset.evaluations],
                }
                for dataset in suite
            ],
        },
    )


@beartype
def run_frozen_measurements(config: ExperimentConfig) -> None:
    suite = build_suite(config.data)
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.artifacts_dir / "config.json", config)
    _write_dataset_manifest(config, suite)

    bundle = load_base_model(config.model, int(config.evaluation.seed))
    model = bundle.model
    tokenizer = bundle.tokenizer
    expected_layers = int(model.config.num_hidden_layers)
    groups = build_parameter_groups(model, expected_layers)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    write_json(
        config.artifacts_dir / "model_manifest.json",
        {
            "model_id": config.model.model_id,
            "requested_revision": config.model.revision,
            "resolved_commit": getattr(model.config, "_commit_hash", None),
            "dtype": config.model.dtype,
            "parameter_count": parameter_count,
            "num_hidden_layers": expected_layers,
            "groups": [
                {
                    "slug": group.slug,
                    "layer": None if group.group_id is None else group.group_id.layer,
                    "module": None if group.group_id is None else group.group_id.module,
                    "parameter_names": group.parameter_names,
                    "parameter_count": group.parameter_count,
                }
                for group in groups
            ],
        },
    )

    base_results: dict[str, object] = {}
    for dataset in suite:
        function_id = str(dataset.spec.function_id)
        evaluation = evaluate_records(
            model,
            tokenizer,
            dataset.evaluations,
            config.evaluation,
            config.model.device,
        )
        serialized = _serialize_evaluation(evaluation)
        base_results[function_id] = serialized
        write_json(config.artifacts_dir / "base" / f"{function_id}.json", serialized)
        print(
            f"[base] {function_id} accuracy={evaluation.accuracy:.4f} "
            f"({evaluation.correct_count}/{evaluation.total_count})",
            flush=True,
        )
    write_json(config.artifacts_dir / "base_results.json", base_results)

    for dataset in suite:
        function_id = str(dataset.spec.function_id)
        definition_examples = tuple(
            tokenize_definition(tokenizer, record) for record in dataset.definitions
        )
        io_examples = tuple(tokenize_io(tokenizer, record) for record in dataset.probes)
        definition_result = _measure_source(
            config,
            model,
            definition_examples,
            function_id,
            "definition",
            groups,
            expected_layers,
        )
        io_result = _measure_source(
            config,
            model,
            io_examples,
            function_id,
            "io",
            groups,
            expected_layers,
        )
        write_json(
            config.artifacts_dir / "measurements" / f"{function_id}.json",
            {"definition": definition_result, "io": io_result},
        )

    del model
    del bundle
    gc.collect()
    t.cuda.empty_cache()
