"""Group-wise, global, cross-function, and activation similarity reduction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped

from gradient_geometry_oocr.artifacts import load_tensor_state, read_json, write_json
from gradient_geometry_oocr.config import ExperimentConfig
from gradient_geometry_oocr.similarity import (
    MetricTerms,
    adam_metric_terms,
    combine_metric_terms,
    cosine_from_terms,
    dimension_matched_indices,
    plain_metric_terms,
)

AnyFloatTensor = Float[t.Tensor, "..."]
FloatVector = Float[t.Tensor, "dimensions"]


@beartype
@dataclass
class MutableTerms:
    dot: float = 0.0
    left_squared_norm: float = 0.0
    right_squared_norm: float = 0.0
    dimensions: int = 0

    def add(self, terms: MetricTerms) -> None:
        self.dot += terms.dot
        self.left_squared_norm += terms.left_squared_norm
        self.right_squared_norm += terms.right_squared_norm
        self.dimensions += terms.dimensions

    def freeze(self) -> MetricTerms:
        return MetricTerms(
            dot=self.dot,
            left_squared_norm=self.left_squared_norm,
            right_squared_norm=self.right_squared_norm,
            dimensions=self.dimensions,
        )


@beartype
def _gradient_path(
    root: Path,
    function_id: str,
    group_slug: str,
    filename: str,
) -> Path:
    return root / "gradients" / function_id / group_slug / filename


@jaxtyped(typechecker=beartype)
def _aligned_names(
    left: dict[str, AnyFloatTensor],
    right: dict[str, AnyFloatTensor],
    moment: dict[str, AnyFloatTensor] | None,
) -> tuple[str, ...]:
    names = tuple(sorted(left))
    if set(names) != set(right):
        raise ValueError("gradient states must have identical parameter names")
    if moment is not None and set(names) != set(moment):
        raise ValueError("second-moment state must align with gradients")
    for name in names:
        if left[name].shape != right[name].shape:
            raise ValueError(f"gradient shape mismatch for {name}")
        if moment is not None and left[name].shape != moment[name].shape:
            raise ValueError(f"second-moment shape mismatch for {name}")
    return names


@jaxtyped(typechecker=beartype)
def _state_terms(
    definition: dict[str, AnyFloatTensor],
    io: dict[str, AnyFloatTensor],
    moment: dict[str, AnyFloatTensor],
    epsilon: float,
) -> tuple[MetricTerms, MetricTerms]:
    names = _aligned_names(definition, io, moment)
    plain_parts: list[MetricTerms] = []
    adam_parts: list[MetricTerms] = []
    for name in names:
        left = definition[name].reshape(-1)
        right = io[name].reshape(-1)
        second = moment[name].reshape(-1)
        plain_parts.append(plain_metric_terms(left, right))
        adam_parts.append(adam_metric_terms(left, right, second, epsilon))
    return combine_metric_terms(tuple(plain_parts)), combine_metric_terms(tuple(adam_parts))


@jaxtyped(typechecker=beartype)
def _flatten_state(
    state: dict[str, AnyFloatTensor],
    names: tuple[str, ...],
) -> FloatVector:
    return t.cat(tuple(state[name].reshape(-1) for name in names), dim=0)


@beartype
def _group_rows(config: ExperimentConfig, group_entries: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for function_id_value in config.data.function_ids:
        function_id = str(function_id_value)
        print(f"[similarities] reducing per-group metrics for {function_id}", flush=True)
        for entry in group_entries:
            slug = entry.get("slug")
            layer = entry.get("layer")
            module = entry.get("module")
            parameter_count = entry.get("parameter_count")
            if not isinstance(slug, str) or not isinstance(parameter_count, int):
                raise TypeError("invalid group manifest entry")
            if layer is None or module is None:
                continue
            if not isinstance(layer, int) or not isinstance(module, str):
                raise TypeError("analysis groups require integer layer and string module")
            directory = config.artifacts_dir / "gradients" / function_id / slug
            definition = load_tensor_state(directory / "definition_mean.safetensors")
            io = load_tensor_state(directory / "io_mean.safetensors")
            moment = load_tensor_state(directory / "definition_second_moment.safetensors")
            names = _aligned_names(definition, io, moment)
            plain_terms, adam_terms = _state_terms(
                definition,
                io,
                moment,
                float(config.gradients.adam_epsilon),
            )
            plain = cosine_from_terms(plain_terms)
            adam = cosine_from_terms(adam_terms)

            flat_definition = _flatten_state(definition, names)
            flat_io = _flatten_state(io, names)
            flat_moment = _flatten_state(moment, names)
            indices = dimension_matched_indices(
                flat_definition.numel(),
                int(config.gradients.dimension_match_count),
            )
            sampled_adam = cosine_from_terms(
                adam_metric_terms(
                    flat_definition[indices],
                    flat_io[indices],
                    flat_moment[indices],
                    float(config.gradients.adam_epsilon),
                )
            )
            rows.append(
                {
                    "function_id": function_id,
                    "group": slug,
                    "layer": layer,
                    "module": module,
                    "parameter_count": parameter_count,
                    "plain_cosine": plain.cosine,
                    "adam_cosine": adam.cosine,
                    "adam_dimension_matched_cosine": sampled_adam.cosine,
                    "dimension_match_count": sampled_adam.dimensions,
                    "isotropic_null_sd": sampled_adam.dimensions**-0.5,
                    "plain_definition_norm": plain.left_norm,
                    "plain_io_norm": plain.right_norm,
                    "adam_definition_norm": adam.left_norm,
                    "adam_io_norm": adam.right_norm,
                }
            )
    return rows


@beartype
def _global_matching_rows(
    config: ExperimentConfig,
    group_entries: list[dict[str, object]],
) -> list[dict[str, object]]:
    function_ids = tuple(str(value) for value in config.data.function_ids)
    plain_accumulators = {
        (definition_id, io_id): MutableTerms()
        for definition_id in function_ids
        for io_id in function_ids
    }
    adam_accumulators = {
        (definition_id, io_id): MutableTerms()
        for definition_id in function_ids
        for io_id in function_ids
    }

    for entry in group_entries:
        slug = entry.get("slug")
        if not isinstance(slug, str):
            raise TypeError("group manifest slug must be a string")
        print(f"[similarities] reducing global matching group {slug}", flush=True)
        io_states = {
            io_id: load_tensor_state(
                _gradient_path(config.artifacts_dir, io_id, slug, "io_mean.safetensors")
            )
            for io_id in function_ids
        }
        for definition_id in function_ids:
            definition = load_tensor_state(
                _gradient_path(
                    config.artifacts_dir,
                    definition_id,
                    slug,
                    "definition_mean.safetensors",
                )
            )
            moment = load_tensor_state(
                _gradient_path(
                    config.artifacts_dir,
                    definition_id,
                    slug,
                    "definition_second_moment.safetensors",
                )
            )
            for io_id, io in io_states.items():
                plain, adam = _state_terms(
                    definition,
                    io,
                    moment,
                    float(config.gradients.adam_epsilon),
                )
                plain_accumulators[(definition_id, io_id)].add(plain)
                adam_accumulators[(definition_id, io_id)].add(adam)

    rows: list[dict[str, object]] = []
    for definition_id in function_ids:
        for io_id in function_ids:
            plain = cosine_from_terms(plain_accumulators[(definition_id, io_id)].freeze())
            adam = cosine_from_terms(adam_accumulators[(definition_id, io_id)].freeze())
            rows.append(
                {
                    "definition_function": definition_id,
                    "io_function": io_id,
                    "same_function": definition_id == io_id,
                    "plain_cosine": plain.cosine,
                    "adam_cosine": adam.cosine,
                    "parameter_count": plain.dimensions,
                    "plain_definition_norm": plain.left_norm,
                    "plain_io_norm": plain.right_norm,
                    "adam_definition_norm": adam.left_norm,
                    "adam_io_norm": adam.right_norm,
                }
            )
    return rows


@beartype
def _activation_rows(config: ExperimentConfig) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    layer_rows: list[dict[str, object]] = []
    global_rows: list[dict[str, object]] = []
    for function_id_value in config.data.function_ids:
        function_id = str(function_id_value)
        directory = config.artifacts_dir / "activations" / function_id
        definition = load_tensor_state(directory / "definition_mean.safetensors")
        io = load_tensor_state(directory / "io_mean.safetensors")
        names = _aligned_names(definition, io, None)
        layer_terms: list[MetricTerms] = []
        for name in names:
            terms = plain_metric_terms(definition[name].reshape(-1), io[name].reshape(-1))
            result = cosine_from_terms(terms)
            layer = int(name.removeprefix("layer_"))
            layer_rows.append(
                {
                    "function_id": function_id,
                    "layer": layer,
                    "cosine": result.cosine,
                    "definition_norm": result.left_norm,
                    "io_norm": result.right_norm,
                    "dimensions": result.dimensions,
                }
            )
            layer_terms.append(terms)
        global_result = cosine_from_terms(combine_metric_terms(tuple(layer_terms)))
        global_rows.append(
            {
                "function_id": function_id,
                "global_cosine": global_result.cosine,
                "definition_norm": global_result.left_norm,
                "io_norm": global_result.right_norm,
                "dimensions": global_result.dimensions,
            }
        )
    return layer_rows, global_rows


@beartype
def compute_similarity_metrics(config: ExperimentConfig) -> None:
    manifest = read_json(config.artifacts_dir / "model_manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("groups"), list):
        raise TypeError("model manifest must contain a group list")
    group_entries = manifest["groups"]
    if any(not isinstance(entry, dict) for entry in group_entries):
        raise TypeError("every group manifest entry must be an object")
    typed_entries = list(group_entries)
    group_rows = _group_rows(config, typed_entries)
    matching_rows = _global_matching_rows(config, typed_entries)
    activation_layers, activation_global = _activation_rows(config)
    write_json(
        config.artifacts_dir / "similarity_metrics.json",
        {
            "group_metrics": group_rows,
            "global_matching": matching_rows,
            "activation_layers": activation_layers,
            "activation_global": activation_global,
        },
    )
