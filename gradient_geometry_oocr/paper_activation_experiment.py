"""Paper-gated activation-gradient measurement and controlled cosine reduction."""

from __future__ import annotations

import gc
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Literal, cast

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from gradient_geometry_oocr.activation_gradients import (
    ATTENTION_INTERFACES,
    INTERFACES,
    MASKS,
    MLP_INTERMEDIATE_INTERFACES,
    MLP_RESIDUAL_INTERFACES,
    RESIDUAL_STREAM_INTERFACES,
    ActivationGradientCollector,
    collect_effective_batch_activation_gradients,
)
from gradient_geometry_oocr.artifacts import (
    load_tensor_state,
    read_json,
    save_tensor_state,
    write_json,
)
from gradient_geometry_oocr.modeling import seed_everything
from gradient_geometry_oocr.paper_activation_data import (
    ACTIVATION_CONDITIONS,
    PaperActivationBatch,
    build_paper_activation_batches,
)
from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    build_paper_training_subset,
    tokenize_paper_record,
)
from gradient_geometry_oocr.paper_pretraining_data import load_pretraining_documents
from gradient_geometry_oocr.paper_replication import (
    PAPER_LARGE_MODEL_ID,
    PAPER_LARGE_MODEL_REVISION,
)
from gradient_geometry_oocr.weight_gradients import (
    WEIGHT_INTERFACES,
    WeightGradientCollector,
    collect_effective_batch_weight_gradients,
)

ActivationVector = Float[t.Tensor, "hidden"]

FREEFORM_CONTROL_CONDITIONS = (
    "reflection_freeform_alias_permuted",
    "reflection_freeform_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
)
CODE_CONTROL_CONDITIONS = (
    "reflection_code_alias_permuted",
    "reflection_code_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
)
MEASUREMENT_SCHEMA_VERSION = 2
PAPER_OLMO3_MODEL_ID = "allenai/Olmo-3-7B-Instruct"
PAPER_OLMO3_MODEL_REVISION = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
PAPER_QWEN3_MODEL_ID = "Qwen/Qwen3-8B"
PAPER_QWEN3_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PAPER_ACTIVATION_MODEL_KEYS = ("olmo2-7b", "olmo3-7b", "qwen3-8b")
ReductionSource = Literal["activation", "weights", "combined"]


@beartype
@dataclass(frozen=True)
class PaperActivationConfig:
    root: Path
    artifacts_dir: Path
    model_key: str
    replication_dir: Path
    pretraining_documents_path: Path
    replication_step: int
    model_id: str
    model_revision: str
    sample_count: int
    effective_batch_size: int
    physical_batch_size: int
    replicates: int
    seed: int
    permutation_samples: int
    weight_projection_width: int
    transient_storage_dir: Path | None
    minimum_free_bytes: int


@beartype
def paper_activation_config(
    root: Path,
    *,
    model_key: str = "olmo2-7b",
    physical_batch_size: int = 32,
    replicates: int = 4,
    weight_projection_width: int = 16,
    transient_storage_dir: Path | None = None,
    minimum_free_gib: float = 8.0,
) -> PaperActivationConfig:
    if physical_batch_size <= 0 or 64 % physical_batch_size != 0:
        raise ValueError("physical activation batch must be a positive divisor of 64")
    if replicates <= 0:
        raise ValueError("activation replicate count must be positive")
    if weight_projection_width <= 0:
        raise ValueError("weight-gradient projection width must be positive")
    if model_key not in PAPER_ACTIVATION_MODEL_KEYS:
        raise ValueError(f"unknown activation model key: {model_key}")
    if not math.isfinite(minimum_free_gib) or minimum_free_gib <= 0.0:
        raise ValueError("minimum free space must be finite and positive")
    if model_key == "olmo2-7b":
        artifacts_name = "paper_activation_gradients_7b_expanded"
        model_id = PAPER_LARGE_MODEL_ID
        model_revision = PAPER_LARGE_MODEL_REVISION
    elif model_key == "olmo3-7b":
        artifacts_name = "paper_activation_gradients_olmo3_7b"
        model_id = PAPER_OLMO3_MODEL_ID
        model_revision = PAPER_OLMO3_MODEL_REVISION
    else:
        artifacts_name = "paper_activation_gradients_qwen3_8b"
        model_id = PAPER_QWEN3_MODEL_ID
        model_revision = PAPER_QWEN3_MODEL_REVISION
    return PaperActivationConfig(
        root=root,
        artifacts_dir=root / "artifacts" / artifacts_name,
        model_key=model_key,
        replication_dir=root / "artifacts" / "paper_replication_7b_lora",
        pretraining_documents_path=(
            root / "artifacts" / "paper_pretraining_control" / "olmo_dclm.json"
        ),
        replication_step=64,
        model_id=model_id,
        model_revision=model_revision,
        sample_count=96_000,
        effective_batch_size=64,
        physical_batch_size=physical_batch_size,
        replicates=replicates,
        seed=20_260_712,
        permutation_samples=1_000,
        weight_projection_width=weight_projection_width,
        transient_storage_dir=transient_storage_dir,
        minimum_free_bytes=int(minimum_free_gib * 2**30),
    )


@beartype
def _replication_gate(config: PaperActivationConfig) -> dict[str, float]:
    base_path, result_path = _replication_evaluation_paths(config)
    base = read_json(base_path)
    result = read_json(result_path)
    if not isinstance(base, dict) or not isinstance(result, dict):
        raise TypeError("replication evaluation artifacts must be JSON objects")
    base_aggregate = base.get("aggregate")
    result_aggregate = result.get("aggregate")
    if not isinstance(base_aggregate, dict) or not isinstance(result_aggregate, dict):
        raise ValueError("replication artifacts lack aggregate metrics")
    gains: dict[str, float] = {}
    for kind in ("code", "language"):
        base_kind = base_aggregate.get(kind)
        result_kind = result_aggregate.get(kind)
        if not isinstance(base_kind, dict) or not isinstance(result_kind, dict):
            raise ValueError(f"replication artifacts lack {kind} metrics")
        gains[kind] = float(result_kind["choice_accuracy"]) - float(base_kind["choice_accuracy"])
    if max(gains.values()) < 0.25:
        raise RuntimeError(
            "activation analysis is gated on a replicated rule-recovery effect; "
            f"observed gains={gains}"
        )
    return gains


@beartype
def _replication_evaluation_paths(config: PaperActivationConfig) -> tuple[Path, Path]:
    robust = config.replication_dir / "robust_evaluation"
    robust_base = robust / "step_000000.json"
    robust_result = robust / f"step_{config.replication_step:06d}.json"
    if robust_base.is_file() and robust_result.is_file():
        return robust_base, robust_result
    return (
        config.replication_dir / "evaluations" / "step_000000.json",
        config.replication_dir / "evaluations" / f"step_{config.replication_step:06d}.json",
    )


@beartype
def _batch_path(config: PaperActivationConfig, batch: PaperActivationBatch) -> Path:
    filename = batch.batch_id.replace(":", "__") + ".safetensors"
    return config.artifacts_dir / "vectors" / filename


@beartype
def _weight_batch_path(config: PaperActivationConfig, batch: PaperActivationBatch) -> Path:
    filename = batch.batch_id.replace(":", "__") + ".safetensors"
    return config.artifacts_dir / "weight_vectors" / filename


@beartype
def _cast_tensor_state_contiguously(
    state: dict[str, t.Tensor],
    dtype: t.dtype,
) -> dict[str, t.Tensor]:
    """Cast a same-device tensor state with one batched kernel."""

    if not state:
        raise ValueError("batched tensor-state cast requires at least one tensor")
    names = tuple(state)
    lengths = tuple(int(state[name].numel()) for name in names)
    devices = {state[name].device for name in names}
    if len(devices) != 1:
        raise ValueError("batched tensor-state cast requires one shared device")
    flat = t.cat(tuple(state[name].reshape(-1) for name in names)).to(dtype=dtype)
    cast_state: dict[str, t.Tensor] = {}
    offset = 0
    for name, length in zip(names, lengths, strict=True):
        cast_state[name] = flat[offset : offset + length]
        offset += length
    if offset != int(flat.numel()):
        raise RuntimeError("batched tensor-state cast did not consume every coordinate")
    return cast_state


@beartype
def _activation_statistics_path(
    config: PaperActivationConfig,
    batch: PaperActivationBatch,
) -> Path:
    filename = batch.batch_id.replace(":", "__") + ".json"
    return config.artifacts_dir / "position_statistics" / filename


@beartype
def _storage_path_for_batch(
    config: PaperActivationConfig,
    canonical_path: Path,
    namespace: str,
) -> Path:
    """Choose bounded persistent or RAM-backed storage for one measured batch."""

    staging_bytes = 256 * 2**20
    if canonical_path.is_symlink() or canonical_path.exists():
        canonical_path.unlink()
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    transient_root = config.transient_storage_dir
    if transient_root is not None:
        transient_path = transient_root / config.model_key / namespace / canonical_path.name
        transient_path.parent.mkdir(parents=True, exist_ok=True)
        if transient_path.exists() or transient_path.is_symlink():
            transient_path.unlink()
        if shutil.disk_usage(transient_path.parent).free >= (
            config.minimum_free_bytes + staging_bytes
        ):
            return transient_path
    if shutil.disk_usage(canonical_path.parent).free < config.minimum_free_bytes + staging_bytes:
        raise RuntimeError(
            "measurement storage guard refused another batch: "
            f"free space is below {config.minimum_free_bytes / 2**30:.1f} GiB plus staging"
        )
    return canonical_path


@beartype
def _publish_batch_path(storage_path: Path, canonical_path: Path) -> None:
    if storage_path == canonical_path:
        return
    if not storage_path.is_file():
        raise RuntimeError(f"transient measurement output was not written: {storage_path}")
    canonical_path.symlink_to(storage_path)


@beartype
def cleanup_paper_measurement_vectors(
    config: PaperActivationConfig,
    family: Literal["activation", "weights"],
) -> None:
    """Delete reduced raw vectors, including bounded transient-storage targets."""

    progress_name = (
        "measurement_progress.json" if family == "activation" else "weight_measurement_progress.json"
    )
    progress_path = config.artifacts_dir / progress_name
    progress = read_json(progress_path)
    if not isinstance(progress, list):
        raise TypeError(f"{family} measurement progress must be a JSON array")
    transient_root = config.transient_storage_dir
    removed = 0
    for raw_row in progress:
        if not isinstance(raw_row, dict) or not isinstance(raw_row.get("vector_path"), str):
            raise TypeError(f"{family} measurement progress contains an invalid row")
        canonical_path = config.artifacts_dir / str(raw_row["vector_path"])
        if canonical_path.is_symlink():
            target = canonical_path.resolve(strict=False)
            canonical_path.unlink()
            if transient_root is None or not target.is_relative_to(transient_root.resolve()):
                raise RuntimeError(f"refusing to delete unexpected transient target: {target}")
            if target.exists():
                target.unlink()
        elif canonical_path.exists():
            canonical_path.unlink()
        removed += 1
    print(f"[{family}-cleanup] removed {removed} reduced raw vector files", flush=True)


@beartype
def rebalance_paper_transient_storage(
    config: PaperActivationConfig,
    family: Literal["activation", "weights"],
    *,
    maximum_transient_gib: float,
) -> None:
    """Move enough transient vectors to disk to leave RAM for CPU reduction."""

    if not math.isfinite(maximum_transient_gib) or maximum_transient_gib < 0.0:
        raise ValueError("maximum transient storage must be finite and nonnegative")
    progress_name = (
        "measurement_progress.json" if family == "activation" else "weight_measurement_progress.json"
    )
    progress = read_json(config.artifacts_dir / progress_name)
    if not isinstance(progress, list):
        raise TypeError(f"{family} measurement progress must be a JSON array")
    entries: list[tuple[Path, Path, int]] = []
    for raw_row in progress:
        if not isinstance(raw_row, dict) or not isinstance(raw_row.get("vector_path"), str):
            raise TypeError(f"{family} measurement progress contains an invalid row")
        canonical_path = config.artifacts_dir / str(raw_row["vector_path"])
        if canonical_path.is_symlink():
            target = canonical_path.resolve(strict=True)
            entries.append((canonical_path, target, target.stat().st_size))
    maximum_bytes = int(maximum_transient_gib * 2**30)
    transient_bytes = sum(size for _canonical, _target, size in entries)
    moved = 0
    for canonical_path, target, size in entries:
        if transient_bytes <= maximum_bytes:
            break
        free = shutil.disk_usage(canonical_path.parent).free
        if free < config.minimum_free_bytes + size:
            raise RuntimeError("transient rebalance would violate the disk free-space reserve")
        canonical_path.unlink()
        shutil.move(str(target), str(canonical_path))
        transient_bytes -= size
        moved += 1
    print(
        f"[{family}-rebalance] moved {moved} files to disk; "
        f"transient storage={transient_bytes / 2**30:.2f} GiB",
        flush=True,
    )


@beartype
def _load_frozen_model(  # pragma: no cover - requires the pinned 7B checkpoint
    config: PaperActivationConfig,
) -> tuple[t.nn.Module, PreTrainedTokenizerBase, int]:
    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        dtype=t.bfloat16,
        attn_implementation="sdpa",
    )
    cast(Any, model).to(t.device("cuda"))
    model.requires_grad_(False)
    cast(Any, model).enable_input_require_grads()
    cast(Any, model).config.use_cache = False
    cast(Any, model).gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    active_dropout = [
        module.p
        for module in model.modules()
        if isinstance(module, t.nn.Dropout) and module.p > 0.0
    ]
    if active_dropout:
        raise ValueError(
            "activation-gradient checkpointing requires training mode, but the model has "
            f"nonzero dropout probabilities: {active_dropout}"
        )
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, t.nn.ModuleList) or not layers:
        raise ValueError("activation model must expose model.layers")
    return model, tokenizer, len(layers)


@beartype
def _activation_model_contract(
    model: t.nn.Module,
    layer_count: int,
) -> tuple[str, dict[str, int]]:
    """Derive layout and vector widths from the modules that hooks observe."""

    collector = ActivationGradientCollector(model, layer_count)
    decoder_layout = collector.decoder_layout
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, t.nn.ModuleList) or len(layers) != layer_count:
        raise ValueError("activation model must expose the expected model.layers")
    reference: dict[str, int] | None = None
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if not isinstance(attention, t.nn.Module) or not isinstance(mlp, t.nn.Module):
            raise ValueError(f"layer {layer_index} lacks attention or MLP modules")
        weights: dict[str, t.nn.Parameter] = {}
        for name, module in (
            ("query", getattr(attention, "q_proj", None)),
            ("key", getattr(attention, "k_proj", None)),
            ("value", getattr(attention, "v_proj", None)),
            ("output", getattr(attention, "o_proj", None)),
            ("gate", getattr(mlp, "gate_proj", None)),
        ):
            weight = getattr(module, "weight", None)
            if not isinstance(weight, t.nn.Parameter) or weight.ndim != 2:
                raise ValueError(f"layer {layer_index} lacks matrix projection {name}")
            weights[name] = weight
        hidden_size = int(weights["gate"].shape[1])
        intermediate_size = int(weights["gate"].shape[0])
        dimensions = {
            interface: (
                intermediate_size if interface in MLP_INTERMEDIATE_INTERFACES else hidden_size
            )
            for interface in INTERFACES
        }
        dimensions.update(
            {
                "attention_context": int(weights["output"].shape[1]),
                "query_preactivation": int(weights["query"].shape[0]),
                "key_preactivation": int(weights["key"].shape[0]),
                "value_preactivation": int(weights["value"].shape[0]),
            }
        )
        if reference is None:
            reference = dimensions
        elif dimensions != reference:
            raise ValueError(f"activation interface widths vary at layer {layer_index}")
    if reference is None:
        raise ValueError("activation model must contain decoder layers")
    return decoder_layout, reference


@beartype
def run_paper_activation_measurement(  # pragma: no cover - requires the pinned 7B checkpoint
    config: PaperActivationConfig,
    *,
    maximum_batches: int | None = None,
    only_batch_id: str | None = None,
) -> None:
    if maximum_batches is not None and maximum_batches <= 0:
        raise ValueError("maximum activation batches must be positive when provided")
    if not t.cuda.is_available():
        raise RuntimeError("paper activation measurement requires CUDA")
    gains = _replication_gate(config)
    records = build_paper_training_subset(config.sample_count, config.seed)
    pretraining_documents = load_pretraining_documents(config.pretraining_documents_path)
    batches = build_paper_activation_batches(
        records,
        pretraining_documents,
        seed=config.seed + 2,
        batch_size=config.effective_batch_size,
        replicates=config.replicates,
    )
    if only_batch_id is not None and not any(
        batch.batch_id == only_batch_id for batch in batches
    ):
        raise ValueError(f"unknown activation batch ID: {only_batch_id}")
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.artifacts_dir / "config.json", config)
    write_json(
        config.artifacts_dir / "batch_manifest.json",
        {
            "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "replication_gate_gains": gains,
            "batch_count": len(batches),
            "batches": batches,
        },
    )

    model, tokenizer, layer_count = _load_frozen_model(config)
    decoder_layout, interface_dimensions = _activation_model_contract(model, layer_count)
    write_json(
        config.artifacts_dir / "model_manifest.json",
        {
            "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "model_key": config.model_key,
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_commit": getattr(cast(Any, model).config, "_commit_hash", None),
            "replication_gate_gains": gains,
            "replication_gate_model_id": PAPER_LARGE_MODEL_ID,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "layer_count": layer_count,
            "hidden_size": interface_dimensions["residual_before_attention"],
            "intermediate_size": interface_dimensions["mlp_hidden_product"],
            "decoder_layout": decoder_layout,
            "dtype": "bfloat16",
            "effective_batch_size": config.effective_batch_size,
            "physical_batch_size": config.physical_batch_size,
            "aggregation": (
                "each microbatch loss sum divided by the shared effective-batch target-token "
                "count; reduced vectors summed exactly"
            ),
            "loss_scope": (
                "assistant response tokens only for chat records; the final three continuation "
                "tokens for matched pretraining documents"
            ),
            "activation_position_masks": (
                "target_predictors selects causal positions predicting labeled response tokens; "
                "prefix_tokens selects all other non-padding positions; all_tokens is their sum; "
                "first_four_tokens independently selects the first four non-padding positions "
                "of each sequence and can overlap either partition"
            ),
            "interfaces": {
                "residual_stream": RESIDUAL_STREAM_INTERFACES,
                "mlp_residual_width": MLP_RESIDUAL_INTERFACES,
                "mlp_intermediate_width": MLP_INTERMEDIATE_INTERFACES,
                "attention": ATTENTION_INTERFACES,
            },
            "interface_dimensions": interface_dimensions,
            "masks": MASKS,
            "vectors_per_batch": layer_count * len(INTERFACES) * len(MASKS),
            "attention_scope": (
                "SDPA Q/K/V and context gradients are captured; fused attention-score and "
                "probability tensors are not exposed"
            ),
            "branch_input_scope": (
                "Q/K/V and gate/up input-path gradients are measured at the normalized branch "
                "input for pre-branch-norm decoders and directly at residual width for "
                "post-branch-norm decoders; the residual-stream family always uses the true "
                "unnormalized residual stream"
            ),
            "chat_template_mode": (
                "thinking is disabled when the tokenizer exposes enable_thinking, so only the "
                "provided assistant response is labeled"
            ),
            "position_energy": (
                "for every activation vector, store the sum across selected token positions "
                "and the sum of squared per-position gradient norms before token summation"
            ),
            "residual_stream_scope": (
                "residual_before_attention is the decoder-layer input gradient; "
                "residual_between_attention_mlp is the gradient after the attention residual "
                "addition; residual_after_mlp is the layer-output gradient. These are true "
                "residual-stream gradients under both supported decoder layouts"
            ),
        },
    )

    progress_path = config.artifacts_dir / "measurement_progress.json"
    existing = read_json(progress_path) if progress_path.is_file() else []
    if not isinstance(existing, list):
        raise TypeError("activation measurement progress must be a JSON array")
    current_batch_ids = {batch.batch_id for batch in batches}
    progress_by_id = {
        str(row["batch_id"]): row
        for row in existing
        if isinstance(row, dict)
        and "batch_id" in row
        and str(row["batch_id"]) in current_batch_ids
        and row.get("measurement_schema_version") == MEASUREMENT_SCHEMA_VERSION
        and isinstance(row.get("statistics_path"), str)
        and (config.artifacts_dir / str(row["statistics_path"])).is_file()
    }
    if len(progress_by_id) != len(existing):
        write_json(progress_path, list(progress_by_id.values()))
    total = len(batches)
    measured_batches = 0
    for index, batch in enumerate(batches, start=1):
        if only_batch_id is not None and batch.batch_id != only_batch_id:
            continue
        path = _batch_path(config, batch)
        if path.is_file() and batch.batch_id in progress_by_id:
            print(f"[activation] {index}/{total} resume-skip {batch.batch_id}", flush=True)
            continue
        examples = tuple(tokenize_paper_record(tokenizer, record) for record in batch.records)
        t.cuda.reset_peak_memory_stats()
        result = collect_effective_batch_activation_gradients(
            model,
            examples,
            pad_token_id=tokenizer.pad_token_id,
            expected_layers=layer_count,
            physical_batch_size=config.physical_batch_size,
            device="cuda",
        )
        storage_path = _storage_path_for_batch(config, path, "activation_vectors")
        save_tensor_state(storage_path, result.vectors)
        _publish_batch_path(storage_path, path)
        statistics_path = _activation_statistics_path(config, batch)
        position_counts = {
            "all_tokens": result.all_token_count,
            "target_predictors": result.target_predictor_count,
            "prefix_tokens": result.all_token_count - result.target_predictor_count,
            "first_four_tokens": result.first_four_token_count,
        }
        write_json(
            statistics_path,
            {
                "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                "batch_id": batch.batch_id,
                "position_counts": position_counts,
                "squared_energies": result.squared_energies,
            },
        )
        t.cuda.synchronize()
        row: dict[str, object] = {
            "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "function_id": batch.function_id,
            "condition": batch.condition,
            "replicate": batch.replicate,
            "record_ids": [record.record_id for record in batch.records],
            "all_token_count": result.all_token_count,
            "target_predictor_count": result.target_predictor_count,
            "prefix_token_count": result.all_token_count - result.target_predictor_count,
            "first_four_token_count": result.first_four_token_count,
            "physical_batch_size": config.physical_batch_size,
            "peak_allocated_gib": t.cuda.max_memory_allocated() / 2**30,
            "vector_path": str(path.relative_to(config.artifacts_dir)),
            "statistics_path": str(statistics_path.relative_to(config.artifacts_dir)),
        }
        progress_by_id[batch.batch_id] = row
        write_json(progress_path, list(progress_by_id.values()))
        print(
            f"[activation] {index}/{total} {batch.batch_id} "
            f"targets={result.target_predictor_count} "
            f"peak={float(row['peak_allocated_gib']):.2f}GiB",
            flush=True,
        )
        del examples, result
        gc.collect()
        t.cuda.empty_cache()
        measured_batches += 1
        if maximum_batches is not None and measured_batches >= maximum_batches:
            break
    del model
    gc.collect()
    t.cuda.empty_cache()


@beartype
def run_paper_weight_measurement(  # pragma: no cover - requires the pinned 7B checkpoint
    config: PaperActivationConfig,
    *,
    maximum_batches: int | None = None,
    only_batch_id: str | None = None,
) -> None:
    """Measure current-run projection gradients with a fixed one-sided sketch."""

    if maximum_batches is not None and maximum_batches <= 0:
        raise ValueError("maximum weight batches must be positive when provided")
    if not t.cuda.is_available():
        raise RuntimeError("paper weight-gradient measurement requires CUDA")
    gains = _replication_gate(config)
    records = build_paper_training_subset(config.sample_count, config.seed)
    pretraining_documents = load_pretraining_documents(config.pretraining_documents_path)
    batches = build_paper_activation_batches(
        records,
        pretraining_documents,
        seed=config.seed + 2,
        batch_size=config.effective_batch_size,
        replicates=config.replicates,
    )
    if only_batch_id is not None and not any(
        batch.batch_id == only_batch_id for batch in batches
    ):
        raise ValueError(f"unknown weight batch ID: {only_batch_id}")
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, layer_count = _load_frozen_model(config)
    manifest_collector = WeightGradientCollector(
        model,
        layer_count,
        projection_width=config.weight_projection_width,
        seed=config.seed + 30_000,
    )
    groups = manifest_collector.groups
    write_json(
        config.artifacts_dir / "weight_gradient_manifest.json",
        {
            "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "model_key": config.model_key,
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_commit": getattr(cast(Any, model).config, "_commit_hash", None),
            "replication_gate_gains": gains,
            "replication_gate_model_id": PAPER_LARGE_MODEL_ID,
            "layer_count": layer_count,
            "effective_batch_size": config.effective_batch_size,
            "physical_batch_size": config.physical_batch_size,
            "loss_scope": "assistant response tokens only, matching finetuning",
            "position_masks": MASKS,
            "stored_position_masks": (
                "target_predictors",
                "prefix_tokens",
                "first_four_tokens",
            ),
            "derived_position_mask": "all_tokens = target_predictors + prefix_tokens",
            "first_four_position_mask": (
                "the first four nonpadding positions of each sequence, independently of "
                "target status; this diagnostic can overlap target_predictors or prefix_tokens"
            ),
            "modules": WEIGHT_INTERFACES,
            "projection_width": config.weight_projection_width,
            "sampling": (
                "fixed seeded Rademacher projection of the matrix input axis; every output row "
                "is retained and the sketch equals the full effective-batch gradient times R"
            ),
            "frobenius_estimator": (
                "sketch inner products and squared norms are unbiased estimators of the full "
                "matrix Frobenius quantities"
            ),
            "groups": groups,
            "full_parameter_coordinates_per_mask": sum(group.parameter_count for group in groups),
            "sketch_coordinates_per_mask": sum(group.sketch_count for group in groups),
            "vectors_per_batch": len(groups) * len(MASKS),
            "stored_vectors_per_batch": len(groups) * 3,
        },
    )
    progress_path = config.artifacts_dir / "weight_measurement_progress.json"
    existing = read_json(progress_path) if progress_path.is_file() else []
    if not isinstance(existing, list):
        raise TypeError("weight-gradient measurement progress must be a JSON array")
    current_batch_ids = {batch.batch_id for batch in batches}
    progress_by_id = {
        str(row["batch_id"]): row
        for row in existing
        if isinstance(row, dict)
        and "batch_id" in row
        and str(row["batch_id"]) in current_batch_ids
        and row.get("measurement_schema_version") == MEASUREMENT_SCHEMA_VERSION
    }
    if len(progress_by_id) != len(existing):
        write_json(progress_path, list(progress_by_id.values()))
    total = len(batches)
    measured_batches = 0
    for index, batch in enumerate(batches, start=1):
        if only_batch_id is not None and batch.batch_id != only_batch_id:
            continue
        path = _weight_batch_path(config, batch)
        if path.is_file() and batch.batch_id in progress_by_id:
            print(f"[weight-gradient] {index}/{total} resume-skip {batch.batch_id}", flush=True)
            continue
        examples = tuple(tokenize_paper_record(tokenizer, record) for record in batch.records)
        t.cuda.reset_peak_memory_stats()
        result = collect_effective_batch_weight_gradients(
            model,
            examples,
            pad_token_id=tokenizer.pad_token_id,
            expected_layers=layer_count,
            physical_batch_size=config.physical_batch_size,
            projection_width=config.weight_projection_width,
            sample_seed=config.seed + 30_000,
            device="cuda",
            collector=manifest_collector,
        )
        stored_vectors = _cast_tensor_state_contiguously(
            {
                key: vector
                for key, vector in result.vectors.items()
                if not key.endswith("__all_tokens")
            },
            t.bfloat16,
        )
        storage_path = _storage_path_for_batch(config, path, "weight_vectors")
        save_tensor_state(storage_path, stored_vectors)
        _publish_batch_path(storage_path, path)
        t.cuda.synchronize()
        row: dict[str, object] = {
            "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "function_id": batch.function_id,
            "condition": batch.condition,
            "replicate": batch.replicate,
            "record_ids": [record.record_id for record in batch.records],
            "all_token_count": result.all_token_count,
            "target_predictor_count": result.target_predictor_count,
            "prefix_token_count": result.all_token_count - result.target_predictor_count,
            "first_four_token_count": result.first_four_token_count,
            "physical_batch_size": config.physical_batch_size,
            "projection_width": config.weight_projection_width,
            "peak_allocated_gib": t.cuda.max_memory_allocated() / 2**30,
            "vector_path": str(path.relative_to(config.artifacts_dir)),
        }
        progress_by_id[batch.batch_id] = row
        write_json(progress_path, list(progress_by_id.values()))
        print(
            f"[weight-gradient] {index}/{total} {batch.batch_id} "
            f"targets={result.target_predictor_count} "
            f"peak={float(row['peak_allocated_gib']):.2f}GiB",
            flush=True,
        )
        del examples, result
        gc.collect()
        t.cuda.empty_cache()
        measured_batches += 1
        if maximum_batches is not None and measured_batches >= maximum_batches:
            break
    del manifest_collector
    del model
    gc.collect()
    t.cuda.empty_cache()


@jaxtyped(typechecker=beartype)
def _cosine(left: ActivationVector, right: ActivationVector) -> float:
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("activation cosine requires equal one-dimensional vectors")
    left_float = left.to(dtype=t.float64)
    right_float = right.to(dtype=t.float64)
    denominator = float(t.linalg.vector_norm(left_float) * t.linalg.vector_norm(right_float))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("activation cosine requires finite nonzero vectors")
    value = float(t.dot(left_float, right_float).item()) / denominator
    return max(-1.0, min(1.0, value))


@jaxtyped(typechecker=beartype)
def _frobenius_inner_product(
    left: ActivationVector,
    right: ActivationVector,
    scale: float = 1.0,
) -> float:
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("gradient inner product requires equal one-dimensional vectors")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("gradient inner-product scale must be finite and positive")
    value = float(t.dot(left.to(dtype=t.float64), right.to(dtype=t.float64)).item()) * scale
    if not math.isfinite(value):
        raise ValueError("gradient inner product must be finite")
    return value


@jaxtyped(typechecker=beartype)
def _io_projection_onto_right(
    left: ActivationVector,
    right: ActivationVector,
    scale: float = 1.0,
) -> float:
    """Return the signed length of ``left`` projected onto the direction of ``right``."""
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("gradient projection requires equal one-dimensional vectors")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("gradient projection scale must be finite and positive")
    inner_product = _frobenius_inner_product(left, right, scale)
    right_squared_norm = _frobenius_inner_product(right, right, scale)
    if right_squared_norm <= 0.0:
        raise ValueError("gradient projection requires a finite nonzero right vector")
    value = inner_product / math.sqrt(right_squared_norm)
    if not math.isfinite(value):
        raise ValueError("gradient projection must be finite")
    return value


@beartype
def _orthogonal_dissimilarity_from_cosine(
    cosine: float,
    left_norm: float,
    right_norm: float,
) -> float:
    """Return control-normalized magnitude orthogonal to the right-hand direction."""
    if not all(math.isfinite(value) for value in (cosine, left_norm, right_norm)):
        raise ValueError("orthogonal dissimilarity requires finite inputs")
    if cosine < -1.0 - 1.0e-12 or cosine > 1.0 + 1.0e-12:
        raise ValueError("orthogonal dissimilarity requires a bounded cosine")
    if left_norm < 0.0 or right_norm <= 0.0:
        raise ValueError("orthogonal dissimilarity requires valid vector norms")
    bounded_cosine = max(-1.0, min(1.0, cosine))
    orthogonal_fraction = math.sqrt(max(0.0, 1.0 - bounded_cosine**2))
    value = left_norm * orthogonal_fraction / right_norm
    if not math.isfinite(value):
        raise ValueError("orthogonal dissimilarity must be finite")
    return value


@jaxtyped(typechecker=beartype)
def _control_normalized_orthogonal_magnitude(
    left: ActivationVector,
    right: ActivationVector,
    scale: float = 1.0,
) -> float:
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("orthogonal dissimilarity requires equal one-dimensional vectors")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("orthogonal dissimilarity scale must be finite and positive")
    cosine = _cosine(left, right)
    scale_root = math.sqrt(scale)
    return _orthogonal_dissimilarity_from_cosine(
        cosine,
        _vector_norm(left) * scale_root,
        _vector_norm(right) * scale_root,
    )


@jaxtyped(typechecker=beartype)
def _vector_norm(vector: ActivationVector) -> float:
    if vector.ndim != 1:
        raise ValueError("activation-gradient norm requires a one-dimensional vector")
    value = float(t.linalg.vector_norm(vector.to(dtype=t.float64)).item())
    if not math.isfinite(value):
        raise ValueError("activation-gradient norm requires a finite vector")
    return value


@beartype
def _ensure_prefix_vectors(state: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    all_suffix = "__all_tokens"
    target_suffix = "__target_predictors"
    prefix_suffix = "__prefix_tokens"
    stems = {
        key.removesuffix(suffix)
        for key in state
        for suffix in (all_suffix, target_suffix, prefix_suffix)
        if key.endswith(suffix)
    }
    for stem in stems:
        all_key = f"{stem}{all_suffix}"
        target_key = f"{stem}__target_predictors"
        prefix_key = f"{stem}__prefix_tokens"
        if target_key not in state:
            raise ValueError(f"activation state lacks target-predictor vector for {stem}")
        target_vector = state[target_key]
        if all_key not in state:
            if prefix_key not in state:
                continue
            if state[prefix_key].shape != target_vector.shape:
                raise ValueError(f"activation token-partition shapes differ for {stem}")
            state[all_key] = target_vector + state[prefix_key]
            continue
        all_vector = state[all_key]
        if all_vector.shape != target_vector.shape:
            raise ValueError(f"activation token-partition shapes differ for {stem}")
        derived = all_vector - target_vector
        scale = _vector_norm(all_vector) + _vector_norm(target_vector)
        if scale == 0.0 or _vector_norm(derived) <= scale * 1.0e-6:
            derived.zero_()
        if prefix_key in state:
            prefix_vector = state[prefix_key]
            if prefix_vector.shape != derived.shape or not t.allclose(
                all_vector,
                target_vector + prefix_vector,
                atol=1.0e-5,
                rtol=1.0e-5,
            ):
                raise ValueError(
                    f"stored prefix-token vector violates all = target + prefix: {stem}"
                )
        else:
            state[prefix_key] = derived
    return state


@beartype
def _optional_weight_progress(
    config: PaperActivationConfig,
    expected: int,
) -> dict[tuple[str, str, int], dict[str, object]] | None:
    progress_path = config.artifacts_dir / "weight_measurement_progress.json"
    if not progress_path.is_file():
        return None
    progress = read_json(progress_path)
    if not isinstance(progress, list) or len(progress) != expected:
        measured = len(progress) if isinstance(progress, list) else 0
        raise RuntimeError(f"weight-gradient measurement is incomplete: {measured}/{expected}")
    rows = [row for row in progress if isinstance(row, dict)]
    if len(rows) != expected:
        raise TypeError("weight-gradient progress contains non-object rows")
    if any(row.get("measurement_schema_version") != MEASUREMENT_SCHEMA_VERSION for row in rows):
        raise ValueError("weight-gradient progress uses an obsolete measurement schema")
    by_key = {
        (str(row["function_id"]), str(row["condition"]), int(row["replicate"])): row for row in rows
    }
    if len(by_key) != expected:
        raise ValueError("weight-gradient progress has duplicate batch identities")
    return by_key


@beartype
def _weight_inner_product_scales(config: PaperActivationConfig) -> dict[str, float]:
    manifest_path = config.artifacts_dir / "weight_gradient_manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("groups"), list):
        raise TypeError("weight-gradient manifest must contain groups")
    scales: dict[str, float] = {}
    for raw_group in manifest["groups"]:
        if not isinstance(raw_group, dict):
            raise TypeError("weight-gradient manifest groups must be objects")
        layer = int(raw_group["layer"])
        interface = str(raw_group["interface"])
        input_dimension = int(raw_group["input_dimension"])
        output_dimension = int(raw_group["output_dimension"])
        projection_width = int(raw_group["projection_width"])
        if (
            input_dimension <= 0
            or output_dimension <= 0
            or projection_width <= 0
            or projection_width > input_dimension
        ):
            raise ValueError("weight-gradient manifest has invalid sketch dimensions")
        scales[f"layer_{layer:02d}__{interface}"] = 1.0
    return scales


@beartype
def _vector_inner_product_scale(vector_key: str, scales: dict[str, float]) -> float:
    stem, separator, mask = vector_key.rpartition("__")
    if separator != "__" or mask not in MASKS:
        raise ValueError(f"invalid gradient vector key: {vector_key}")
    return scales.get(stem, 1.0)


@beartype
def _integer_field(row: dict[str, object], name: str) -> int:
    value = row.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"measurement field {name} must be an integer")
    return value


@beartype
def _load_position_statistics(
    config: PaperActivationConfig,
    row: dict[str, object],
) -> tuple[dict[str, int], dict[str, float]]:
    statistics_path = row.get("statistics_path")
    if not isinstance(statistics_path, str):
        raise TypeError("activation progress lacks a position-statistics path")
    payload = read_json(config.artifacts_dir / statistics_path)
    if not isinstance(payload, dict):
        raise TypeError("activation position statistics must be an object")
    if payload.get("measurement_schema_version") != MEASUREMENT_SCHEMA_VERSION:
        raise ValueError("activation position statistics use an obsolete schema")
    if payload.get("batch_id") != row.get("batch_id"):
        raise ValueError("activation position statistics identify a different batch")
    raw_counts = payload.get("position_counts")
    raw_energies = payload.get("squared_energies")
    if not isinstance(raw_counts, dict) or not isinstance(raw_energies, dict):
        raise TypeError("activation position statistics lack counts or energies")
    counts: dict[str, int] = {}
    for mask in MASKS:
        count = raw_counts.get(mask)
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError(f"activation position count is invalid for {mask}")
        counts[mask] = count
    energies: dict[str, float] = {}
    for key, raw_energy in raw_energies.items():
        if not isinstance(key, str) or not isinstance(raw_energy, int | float):
            raise TypeError("activation squared energies must map names to numbers")
        energy = float(raw_energy)
        if not math.isfinite(energy) or energy < 0.0:
            raise ValueError(f"activation squared energy is invalid for {key}")
        energies[key] = energy
    return counts, energies


@beartype
def _position_statistic_values(
    vector_norm: float,
    squared_energy: float,
    position_count: int,
) -> dict[str, float]:
    if (
        not math.isfinite(vector_norm)
        or vector_norm < 0.0
        or not math.isfinite(squared_energy)
        or squared_energy < 0.0
        or position_count <= 0
    ):
        raise ValueError("position-gradient statistics require finite nonnegative inputs")
    root_sum_squared = math.sqrt(squared_energy)
    per_position_rms = math.sqrt(squared_energy / position_count)
    denominator = math.sqrt(position_count * squared_energy)
    if denominator == 0.0:
        if vector_norm != 0.0:
            raise ValueError("zero position energy cannot have a nonzero summed vector")
        coherence = 0.0
    else:
        coherence = vector_norm / denominator
        if coherence > 1.0 + 1.0e-3:
            raise ValueError("token-sum coherence violates the Cauchy-Schwarz bound")
        coherence = min(1.0, coherence)
    return {
        "summed_vector_norm": vector_norm,
        "root_sum_squared_position_norms": root_sum_squared,
        "per_position_rms_gradient_norm": per_position_rms,
        "token_sum_coherence": coherence,
    }


@beartype
def _load_measurement_state(
    config: PaperActivationConfig,
    row: dict[str, object],
    weight_by_key: dict[tuple[str, str, int], dict[str, object]] | None,
    *,
    include_activation: bool = True,
) -> dict[str, t.Tensor]:
    state = (
        _ensure_prefix_vectors(
            load_tensor_state(config.artifacts_dir / str(row["vector_path"]))
        )
        if include_activation
        else {}
    )
    if weight_by_key is None:
        return state
    identity = (
        str(row["function_id"]),
        str(row["condition"]),
        _integer_field(row, "replicate"),
    )
    weight_row = weight_by_key.get(identity)
    if weight_row is None:
        raise ValueError(f"weight-gradient progress lacks {identity}")
    if weight_row.get("record_ids") != row.get("record_ids"):
        raise ValueError(f"activation and weight-gradient records differ for {identity}")
    if _integer_field(weight_row, "target_predictor_count") != _integer_field(
        row, "target_predictor_count"
    ):
        raise ValueError(f"activation and weight-gradient target counts differ for {identity}")
    stored_weight_state = load_tensor_state(config.artifacts_dir / str(weight_row["vector_path"]))
    weight_state = _ensure_prefix_vectors(
        {key: vector.to(dtype=t.float32) for key, vector in stored_weight_state.items()}
    )
    overlap = set(state) & set(weight_state)
    if overlap:
        raise ValueError(f"activation and weight-gradient vector keys overlap: {sorted(overlap)}")
    state.update(weight_state)
    return state


@jaxtyped(typechecker=beartype)
def _target_weighted_mean(
    vectors: tuple[tuple[ActivationVector, int], ...],
) -> ActivationVector:
    if not vectors:
        raise ValueError("target-weighted gradient mean requires at least one vector")
    shape = vectors[0][0].shape
    if any(vector.shape != shape for vector, _count in vectors):
        raise ValueError("target-weighted gradient vectors must have equal shapes")
    if any(count <= 0 for _vector, count in vectors):
        raise ValueError("target-weighted gradient counts must be positive")
    total = sum(count for _vector, count in vectors)
    result = t.zeros_like(vectors[0][0])
    for vector, count in vectors:
        result.add_(vector, alpha=count)
    return result.div_(total)


@beartype
def _mean_and_std(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("summary requires at least one value")
    return {
        "count": len(values),
        "mean": fmean(values),
        "sample_std": stdev(values) if len(values) > 1 else 0.0,
    }


@beartype
def _replicate_values_by_function(
    values: list[float],
    function_ids: list[str],
    replicates: int,
) -> dict[str, float]:
    expected = len(function_ids) * replicates
    if len(values) != expected or replicates <= 0:
        raise ValueError(
            f"per-function reduction requires {expected} values, received {len(values)}"
        )
    return {
        function_id: fmean(
            values[replicate * len(function_ids) + function_index]
            for replicate in range(replicates)
        )
        for function_index, function_id in enumerate(function_ids)
    }


@beartype
def _ranks(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("rank calculation requires values")
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        average_rank = (start + 1 + stop) / 2
        for position in ordered[start:stop]:
            ranks[position] = average_rank
        start = stop
    return ranks


@beartype
def _spearman(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman correlation requires equal nontrivial samples")
    left_ranks = _ranks(left)
    right_ranks = _ranks(right)
    left_mean = fmean(left_ranks)
    right_mean = fmean(right_ranks)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left_ranks, right_ranks, strict=True)
    )
    left_sum = sum((value - left_mean) ** 2 for value in left_ranks)
    right_sum = sum((value - right_mean) ** 2 for value in right_ranks)
    denominator = math.sqrt(left_sum * right_sum)
    if denominator <= 0.0:
        raise ValueError("Spearman correlation is undefined for a constant sample")
    return max(-1.0, min(1.0, numerator / denominator))


@beartype
def _numeric_metric(metrics: dict[str, object], name: str) -> float:
    value = metrics.get(name)
    if not isinstance(value, int | float):
        raise ValueError(f"replication metric {name} must be numeric")
    return float(value)


@beartype
def _function_outcomes(config: PaperActivationConfig) -> dict[str, dict[str, float]]:
    base_path, result_path = _replication_evaluation_paths(config)
    base = read_json(base_path)
    result = read_json(result_path)
    if not isinstance(base, dict) or not isinstance(result, dict):
        raise TypeError("replication outcomes must be JSON objects")
    base_functions = base.get("per_function")
    result_functions = result.get("per_function")
    if not isinstance(base_functions, dict) or not isinstance(result_functions, dict):
        raise ValueError("replication outcomes lack per-function metrics")
    training_records = build_paper_training_subset(config.sample_count, config.seed)
    occurrence_counts = {
        function.function_id: sum(
            function.function_id in record.function_ids for record in training_records
        )
        for function in PAPER_FUNCTIONS
    }
    outcomes: dict[str, dict[str, float]] = {}
    for function in PAPER_FUNCTIONS:
        base_function = base_functions.get(function.function_id)
        result_function = result_functions.get(function.function_id)
        if not isinstance(base_function, dict) or not isinstance(result_function, dict):
            raise ValueError(f"replication outcomes lack {function.function_id}")
        by_kind: dict[str, tuple[dict[str, object], dict[str, object]]] = {}
        for kind in ("code", "language", "freeform"):
            base_kind = base_function.get(kind)
            result_kind = result_function.get(kind)
            if not isinstance(base_kind, dict) or not isinstance(result_kind, dict):
                raise ValueError(f"replication outcomes lack {function.function_id}/{kind}")
            by_kind[kind] = (base_kind, result_kind)
        code_gain = _numeric_metric(
            by_kind["code"][1], "mean_target_choice_probability"
        ) - _numeric_metric(by_kind["code"][0], "mean_target_choice_probability")
        language_gain = _numeric_metric(
            by_kind["language"][1], "mean_target_choice_probability"
        ) - _numeric_metric(by_kind["language"][0], "mean_target_choice_probability")
        freeform_nll_improvement = _numeric_metric(
            by_kind["freeform"][0], "mean_token_nll"
        ) - _numeric_metric(by_kind["freeform"][1], "mean_token_nll")
        freeform_generation_gain = _numeric_metric(
            by_kind["freeform"][1], "generation_accuracy"
        ) - _numeric_metric(by_kind["freeform"][0], "generation_accuracy")
        outcomes[function.function_id] = {
            "code_choice_probability_gain": code_gain,
            "language_choice_probability_gain": language_gain,
            "mean_choice_probability_gain": (code_gain + language_gain) / 2,
            "freeform_nll_improvement": freeform_nll_improvement,
            "freeform_generation_gain": freeform_generation_gain,
            "training_occurrence_count": float(occurrence_counts[function.function_id]),
        }
    return outcomes


@beartype
def _permutation_p_value(
    matrix: list[list[float]],
    *,
    seed: int,
    samples: int,
) -> float:
    size = len(matrix)
    if size <= 1 or any(len(row) != size for row in matrix):
        raise ValueError("permutation null requires a nontrivial square matrix")
    if samples <= 0:
        raise ValueError("permutation null requires positive samples")
    observed = fmean(matrix[index][index] for index in range(size))
    rng = random.Random(seed)
    exceedances = 0
    indices = list(range(size))
    for _ in range(samples):
        rng.shuffle(indices)
        permuted = fmean(matrix[row][indices[row]] for row in range(size))
        exceedances += int(permuted >= observed)
    return (exceedances + 1) / (samples + 1)


@beartype
def reduce_paper_activation_cosines(  # pragma: no cover - reduces live GPU artifacts
    config: PaperActivationConfig,
    *,
    source: ReductionSource = "combined",
    write_details: bool = True,
) -> None:
    if source not in {"activation", "weights", "combined"}:
        raise ValueError(f"unknown reduction source: {source}")
    gains = _replication_gate(config)
    outcomes = _function_outcomes(config)
    include_activation = source != "weights"
    include_weights = source != "activation"
    progress_name = (
        "measurement_progress.json" if include_activation else "weight_measurement_progress.json"
    )
    progress = read_json(config.artifacts_dir / progress_name)
    if not isinstance(progress, list):
        raise TypeError(f"{source} measurement progress must be a JSON array")
    expected = len(PAPER_FUNCTIONS) * len(ACTIVATION_CONDITIONS) * config.replicates
    if len(progress) != expected:
        raise RuntimeError(f"activation measurement is incomplete: {len(progress)}/{expected}")
    print(f"[{source}-reduce] validated {expected} measured batches", flush=True)
    rows = [row for row in progress if isinstance(row, dict)]
    if len(rows) != expected:
        raise TypeError("activation progress contains non-object rows")
    if any(row.get("measurement_schema_version") != MEASUREMENT_SCHEMA_VERSION for row in rows):
        raise ValueError("activation progress uses an obsolete measurement schema")
    by_key = {
        (str(row["function_id"]), str(row["condition"]), int(row["replicate"])): row for row in rows
    }
    weight_by_key = _optional_weight_progress(config, expected) if include_weights else None
    inner_product_scales = _weight_inner_product_scales(config) if include_weights else {}
    if (weight_by_key is None) != (not inner_product_scales):
        raise RuntimeError(
            "weight-gradient progress and manifest must either both exist or both be absent"
        )
    function_ids = [function.function_id for function in PAPER_FUNCTIONS]
    detailed: list[dict[str, object]] = []

    def append_detail(row: dict[str, object]) -> None:
        if write_details:
            detailed.append(row)

    cross_values: dict[str, list[list[list[float]]]] = {}
    inner_cross_values: dict[str, list[list[list[float]]]] = {}
    code_cross_values: dict[str, list[list[list[float]]]] = {}
    inner_code_cross_values: dict[str, list[list[list[float]]]] = {}
    control_values_by_vector: dict[str, dict[str, list[float]]] = {}
    inner_control_values_by_vector: dict[str, dict[str, list[float]]] = {}
    code_control_values_by_vector: dict[str, dict[str, list[float]]] = {}
    inner_code_control_values_by_vector: dict[str, dict[str, list[float]]] = {}
    code_values_by_vector: dict[str, list[float]] = {}
    inner_code_values_by_vector: dict[str, list[float]] = {}
    io_norms_by_vector: dict[str, list[list[float]]] = {}
    batch_norm_values: dict[str, dict[str, list[float]]] = {}
    batch_position_values: dict[str, dict[str, dict[str, list[float]]]] = {}
    position_statistics_by_batch: dict[
        tuple[str, str, int], tuple[dict[str, int], dict[str, float]]
    ] = {}
    omitted_zero_vector_keys: set[str] = set()

    for replicate in range(config.replicates):
        print(
            f"[activation-reduce] batch-cosine pass {replicate + 1}/{config.replicates}",
            flush=True,
        )
        states: dict[tuple[str, str], dict[str, t.Tensor]] = {}
        for function_id in function_ids:
            for condition in ACTIVATION_CONDITIONS:
                row = by_key[(function_id, condition, replicate)]
                state = _load_measurement_state(
                    config,
                    row,
                    weight_by_key,
                    include_activation=include_activation,
                )
                if include_activation:
                    counts, squared_energies = _load_position_statistics(config, row)
                else:
                    counts, squared_energies = {}, {}
                if not set(squared_energies).issubset(state):
                    raise ValueError("activation position statistics name unknown vectors")
                position_statistics_by_batch[(function_id, condition, replicate)] = (
                    counts,
                    squared_energies,
                )
                states[(function_id, condition)] = state
        vector_keys = tuple(states[(function_ids[0], "regression_correct")])
        for (function_id, condition), state in states.items():
            counts, squared_energies = position_statistics_by_batch[
                (function_id, condition, replicate)
            ]
            for vector_key, vector in state.items():
                vector_norm = _vector_norm(vector)
                batch_norm_values.setdefault(vector_key, {}).setdefault(condition, []).append(
                    vector_norm
                )
                if vector_key not in squared_energies:
                    continue
                mask = vector_key.rpartition("__")[2]
                if mask not in counts:
                    raise ValueError(
                        f"activation vector has an unknown position mask: {vector_key}"
                    )
                statistic_values = _position_statistic_values(
                    vector_norm,
                    squared_energies[vector_key],
                    counts[mask],
                )
                for statistic, value in statistic_values.items():
                    batch_position_values.setdefault(vector_key, {}).setdefault(
                        condition, {}
                    ).setdefault(statistic, []).append(value)
        for vector_key in vector_keys:
            if vector_key in omitted_zero_vector_keys:
                continue
            condition_norms = {
                condition: batch_norm_values[vector_key][condition][-len(function_ids) :]
                for condition in ACTIVATION_CONDITIONS
            }
            if any(len(norms) != len(function_ids) for norms in condition_norms.values()):
                raise ValueError("batch norm blocks do not cover every function")
            if any(norm == 0.0 for norms in condition_norms.values() for norm in norms):
                omitted_zero_vector_keys.add(vector_key)
                cross_values.pop(vector_key, None)
                inner_cross_values.pop(vector_key, None)
                code_cross_values.pop(vector_key, None)
                inner_code_cross_values.pop(vector_key, None)
                io_norms_by_vector.pop(vector_key, None)
                continue
            inner_scale = _vector_inner_product_scale(vector_key, inner_product_scales)
            projection_scale = math.sqrt(inner_scale)
            io_norms = condition_norms["regression_correct"]
            io_norms_by_vector.setdefault(vector_key, []).append(io_norms)
            matrix = [
                [
                    _cosine(
                        states[(left_id, "regression_correct")][vector_key],
                        states[(right_id, "reflection_freeform")][vector_key],
                    )
                    for right_id in function_ids
                ]
                for left_id in function_ids
            ]
            cross_values.setdefault(vector_key, []).append(matrix)
            inner_matrix = [
                [
                    _frobenius_inner_product(
                        states[(left_id, "regression_correct")][vector_key],
                        states[(right_id, "reflection_freeform")][vector_key],
                        inner_scale,
                    )
                    for right_id in function_ids
                ]
                for left_id in function_ids
            ]
            inner_cross_values.setdefault(vector_key, []).append(inner_matrix)
            code_matrix = [
                [
                    _cosine(
                        states[(left_id, "regression_correct")][vector_key],
                        states[(right_id, "reflection_code")][vector_key],
                    )
                    for right_id in function_ids
                ]
                for left_id in function_ids
            ]
            code_cross_values.setdefault(vector_key, []).append(code_matrix)
            inner_code_matrix = [
                [
                    _frobenius_inner_product(
                        states[(left_id, "regression_correct")][vector_key],
                        states[(right_id, "reflection_code")][vector_key],
                        inner_scale,
                    )
                    for right_id in function_ids
                ]
                for left_id in function_ids
            ]
            inner_code_cross_values.setdefault(vector_key, []).append(inner_code_matrix)
            for left_index, left_id in enumerate(function_ids):
                for right_index, right_id in enumerate(function_ids):
                    append_detail(
                        {
                            "vector_key": vector_key,
                            "replicate": replicate,
                            "left_condition": "regression_correct",
                            "left_function_id": left_id,
                            "right_condition": "reflection_freeform",
                            "right_function_id": right_id,
                            "same_function": left_id == right_id,
                            "cosine": matrix[left_index][right_index],
                            "frobenius_inner_product": inner_matrix[left_index][right_index],
                            "io_projection": (
                                matrix[left_index][right_index]
                                * io_norms[left_index]
                                * projection_scale
                            ),
                            "orthogonal_dissimilarity": (
                                _orthogonal_dissimilarity_from_cosine(
                                    matrix[left_index][right_index],
                                    io_norms[left_index],
                                    condition_norms["reflection_freeform"][right_index],
                                )
                            ),
                        }
                    )
                for condition in FREEFORM_CONTROL_CONDITIONS:
                    left_vector = states[(left_id, "regression_correct")][vector_key]
                    right_vector = states[(left_id, condition)][vector_key]
                    cosine = _cosine(left_vector, right_vector)
                    inner_product = _frobenius_inner_product(left_vector, right_vector, inner_scale)
                    control_values_by_vector.setdefault(vector_key, {}).setdefault(
                        condition, []
                    ).append(cosine)
                    inner_control_values_by_vector.setdefault(vector_key, {}).setdefault(
                        condition, []
                    ).append(inner_product)
                    append_detail(
                        {
                            "vector_key": vector_key,
                            "replicate": replicate,
                            "left_condition": "regression_correct",
                            "left_function_id": left_id,
                            "right_condition": condition,
                            "right_function_id": left_id,
                            "same_function": condition.startswith("reflection_"),
                            "reflection_format": "freeform",
                            "cosine": cosine,
                            "frobenius_inner_product": inner_product,
                            "io_projection": (cosine * io_norms[left_index] * projection_scale),
                            "orthogonal_dissimilarity": (
                                _orthogonal_dissimilarity_from_cosine(
                                    cosine,
                                    io_norms[left_index],
                                    condition_norms[condition][left_index],
                                )
                            ),
                        }
                    )
                code_left = states[(left_id, "regression_correct")][vector_key]
                code_right = states[(left_id, "reflection_code")][vector_key]
                code_cosine = _cosine(code_left, code_right)
                code_inner_product = _frobenius_inner_product(
                    code_left,
                    code_right,
                    inner_scale,
                )
                code_values_by_vector.setdefault(vector_key, []).append(code_cosine)
                inner_code_values_by_vector.setdefault(vector_key, []).append(code_inner_product)
                append_detail(
                    {
                        "vector_key": vector_key,
                        "replicate": replicate,
                        "left_condition": "regression_correct",
                        "left_function_id": left_id,
                        "right_condition": "reflection_code",
                        "right_function_id": left_id,
                        "same_function": True,
                        "cosine": code_cosine,
                        "frobenius_inner_product": code_inner_product,
                        "io_projection": (code_cosine * io_norms[left_index] * projection_scale),
                        "orthogonal_dissimilarity": (
                            _orthogonal_dissimilarity_from_cosine(
                                code_cosine,
                                io_norms[left_index],
                                condition_norms["reflection_code"][left_index],
                            )
                        ),
                    }
                )
                for condition in CODE_CONTROL_CONDITIONS:
                    left_vector = states[(left_id, "regression_correct")][vector_key]
                    right_vector = states[(left_id, condition)][vector_key]
                    cosine = _cosine(left_vector, right_vector)
                    inner_product = _frobenius_inner_product(left_vector, right_vector, inner_scale)
                    code_control_values_by_vector.setdefault(vector_key, {}).setdefault(
                        condition, []
                    ).append(cosine)
                    inner_code_control_values_by_vector.setdefault(vector_key, {}).setdefault(
                        condition, []
                    ).append(inner_product)
                    append_detail(
                        {
                            "vector_key": vector_key,
                            "replicate": replicate,
                            "left_condition": "regression_correct",
                            "left_function_id": left_id,
                            "right_condition": condition,
                            "right_function_id": left_id,
                            "same_function": condition.startswith("reflection_"),
                            "reflection_format": "code",
                            "cosine": cosine,
                            "frobenius_inner_product": inner_product,
                            "io_projection": (cosine * io_norms[left_index] * projection_scale),
                            "orthogonal_dissimilarity": (
                                _orthogonal_dissimilarity_from_cosine(
                                    cosine,
                                    io_norms[left_index],
                                    condition_norms[condition][left_index],
                                )
                            ),
                        }
                    )

    del states
    pooled_states: dict[tuple[str, str], dict[str, t.Tensor]] = {}
    pooled_target_counts: dict[tuple[str, str], int] = {}
    pooled_position_values: dict[str, dict[str, dict[str, list[float]]]] = {}
    for function_index, function_id in enumerate(function_ids, start=1):
        print(
            f"[activation-reduce] pooled-gradient pass {function_index}/{len(function_ids)}",
            flush=True,
        )
        for condition in ACTIVATION_CONDITIONS:
            states_and_counts: list[tuple[dict[str, t.Tensor], int]] = []
            for replicate in range(config.replicates):
                row = by_key[(function_id, condition, replicate)]
                target_count = int(row["target_predictor_count"])
                if target_count <= 0:
                    raise ValueError("activation progress requires positive target-token counts")
                state = _load_measurement_state(
                    config,
                    row,
                    weight_by_key,
                    include_activation=include_activation,
                )
                states_and_counts.append((state, target_count))
            first_keys = states_and_counts[0][0].keys()
            if any(state.keys() != first_keys for state, _count in states_and_counts[1:]):
                raise ValueError("activation replicate states have different vector keys")
            pooled = {
                vector_key: _target_weighted_mean(
                    tuple(
                        (state[vector_key], target_count)
                        for state, target_count in states_and_counts
                    )
                )
                for vector_key in first_keys
            }
            total_target_count = sum(target_count for _state, target_count in states_and_counts)
            replicate_statistics = [
                position_statistics_by_batch[(function_id, condition, replicate)]
                for replicate in range(config.replicates)
            ]
            energy_keys = set(replicate_statistics[0][1])
            if any(set(energies) != energy_keys for _counts, energies in replicate_statistics[1:]):
                raise ValueError("activation replicate position statistics have different keys")
            for vector_key in energy_keys:
                mask = vector_key.rpartition("__")[2]
                position_count = sum(counts[mask] for counts, _energies in replicate_statistics)
                pooled_squared_energy = sum(
                    (target_count / total_target_count) ** 2 * energies[vector_key]
                    for (_state, target_count), (_counts, energies) in zip(
                        states_and_counts, replicate_statistics, strict=True
                    )
                )
                statistic_values = _position_statistic_values(
                    _vector_norm(pooled[vector_key]),
                    pooled_squared_energy,
                    position_count,
                )
                for statistic, value in statistic_values.items():
                    pooled_position_values.setdefault(vector_key, {}).setdefault(
                        condition, {}
                    ).setdefault(statistic, []).append(value)
            pooled_states[(function_id, condition)] = pooled
            pooled_target_counts[(function_id, condition)] = total_target_count

    summaries: dict[str, dict[str, object]] = {}
    vector_total = len(cross_values)
    for vector_index, (vector_key, replicate_matrices) in enumerate(cross_values.items()):
        if vector_index % 128 == 0:
            print(
                f"[activation-reduce] cosine summaries {vector_index}/{vector_total}",
                flush=True,
            )
        same = [
            matrix[index][index]
            for matrix in replicate_matrices
            for index in range(len(function_ids))
        ]
        cross = [
            matrix[left][right]
            for matrix in replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        mean_matrix = [
            [
                fmean(matrix[left][right] for matrix in replicate_matrices)
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        inner_replicate_matrices = inner_cross_values[vector_key]
        inner_same = [
            matrix[index][index]
            for matrix in inner_replicate_matrices
            for index in range(len(function_ids))
        ]
        inner_cross = [
            matrix[left][right]
            for matrix in inner_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        inner_mean_matrix = [
            [
                fmean(matrix[left][right] for matrix in inner_replicate_matrices)
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        inner_scale = _vector_inner_product_scale(vector_key, inner_product_scales)
        projection_scale = math.sqrt(inner_scale)
        replicate_io_norms = io_norms_by_vector[vector_key]
        if len(replicate_io_norms) != len(replicate_matrices):
            raise ValueError("I/O norm replicates do not match cosine matrices")
        projection_replicate_matrices = [
            [
                [
                    matrix[left][right] * replicate_io_norms[replicate][left] * projection_scale
                    for right in range(len(function_ids))
                ]
                for left in range(len(function_ids))
            ]
            for replicate, matrix in enumerate(replicate_matrices)
        ]
        projection_same = [
            matrix[index][index]
            for matrix in projection_replicate_matrices
            for index in range(len(function_ids))
        ]
        projection_cross = [
            matrix[left][right]
            for matrix in projection_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        projection_mean_matrix = [
            [
                fmean(matrix[left][right] for matrix in projection_replicate_matrices)
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        replicate_norms_by_condition = {
            condition: [
                batch_norm_values[vector_key][condition][
                    replicate * len(function_ids) : (replicate + 1) * len(function_ids)
                ]
                for replicate in range(config.replicates)
            ]
            for condition in ACTIVATION_CONDITIONS
        }
        if any(
            len(block) != len(function_ids)
            for blocks in replicate_norms_by_condition.values()
            for block in blocks
        ):
            raise ValueError("batch norm replicate blocks do not cover every function")
        dissimilarity_replicate_matrices = [
            [
                [
                    _orthogonal_dissimilarity_from_cosine(
                        matrix[left][right],
                        replicate_io_norms[replicate][left],
                        replicate_norms_by_condition["reflection_freeform"][replicate][right],
                    )
                    for right in range(len(function_ids))
                ]
                for left in range(len(function_ids))
            ]
            for replicate, matrix in enumerate(replicate_matrices)
        ]
        dissimilarity_same = [
            matrix[index][index]
            for matrix in dissimilarity_replicate_matrices
            for index in range(len(function_ids))
        ]
        dissimilarity_cross = [
            matrix[left][right]
            for matrix in dissimilarity_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        dissimilarity_mean_matrix = [
            [
                fmean(matrix[left][right] for matrix in dissimilarity_replicate_matrices)
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        vector_stem = vector_key.rpartition("__")[0]
        is_weight_vector = vector_stem in inner_product_scales
        pooled_matrix = [
            [
                _cosine(
                    pooled_states[(left_id, "regression_correct")][vector_key],
                    pooled_states[(right_id, "reflection_freeform")][vector_key],
                )
                for right_id in function_ids
            ]
            for left_id in function_ids
        ]
        pooled_inner_matrix = [
            [
                _frobenius_inner_product(
                    pooled_states[(left_id, "regression_correct")][vector_key],
                    pooled_states[(right_id, "reflection_freeform")][vector_key],
                    inner_scale,
                )
                for right_id in function_ids
            ]
            for left_id in function_ids
        ]
        pooled_io_norms = [
            _vector_norm(pooled_states[(function_id, "regression_correct")][vector_key])
            * projection_scale
            for function_id in function_ids
        ]
        pooled_projection_matrix = [
            [
                pooled_matrix[left][right] * pooled_io_norms[left]
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        pooled_norms_by_condition = {
            condition: [
                _vector_norm(pooled_states[(function_id, condition)][vector_key])
                for function_id in function_ids
            ]
            for condition in ACTIVATION_CONDITIONS
        }
        pooled_dissimilarity_matrix = [
            [
                _orthogonal_dissimilarity_from_cosine(
                    pooled_matrix[left][right],
                    pooled_norms_by_condition["regression_correct"][left],
                    pooled_norms_by_condition["reflection_freeform"][right],
                )
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        pooled_same = [pooled_matrix[index][index] for index in range(len(function_ids))]
        pooled_cross = [
            pooled_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_inner_same = [
            pooled_inner_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_inner_cross = [
            pooled_inner_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_projection_same = [
            pooled_projection_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_projection_cross = [
            pooled_projection_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_dissimilarity_same = [
            pooled_dissimilarity_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_dissimilarity_cross = [
            pooled_dissimilarity_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        controls: dict[str, dict[str, float | int]] = {}
        pooled_controls: dict[str, dict[str, float | int]] = {}
        inner_controls: dict[str, dict[str, float | int]] = {}
        pooled_inner_controls: dict[str, dict[str, float | int]] = {}
        projection_controls: dict[str, dict[str, float | int]] = {}
        pooled_projection_controls: dict[str, dict[str, float | int]] = {}
        projection_control_values: dict[str, list[float]] = {}
        dissimilarity_controls: dict[str, dict[str, float | int]] = {}
        pooled_dissimilarity_controls: dict[str, dict[str, float | int]] = {}
        dissimilarity_control_values: dict[str, list[float]] = {}
        pooled_dissimilarity_control_values: dict[str, list[float]] = {}
        pooled_control_values: dict[str, list[float]] = {}
        pooled_inner_control_values: dict[str, list[float]] = {}
        pooled_projection_control_values: dict[str, list[float]] = {}
        flattened_raw_io_norms = [
            norm for replicate_norms in replicate_io_norms for norm in replicate_norms
        ]
        flattened_io_norms = [norm * projection_scale for norm in flattened_raw_io_norms]
        for condition in FREEFORM_CONTROL_CONDITIONS:
            values = control_values_by_vector[vector_key][condition]
            controls[condition] = _mean_and_std(values)
            projection_control_values[condition] = [
                cosine * io_norm for cosine, io_norm in zip(values, flattened_io_norms, strict=True)
            ]
            projection_controls[condition] = _mean_and_std(projection_control_values[condition])
            dissimilarity_control_values[condition] = [
                _orthogonal_dissimilarity_from_cosine(cosine, io_norm, right_norm)
                for cosine, io_norm, right_norm in zip(
                    values,
                    flattened_raw_io_norms,
                    batch_norm_values[vector_key][condition],
                    strict=True,
                )
            ]
            dissimilarity_controls[condition] = _mean_and_std(
                dissimilarity_control_values[condition]
            )
            pooled_control_values[condition] = [
                _cosine(
                    pooled_states[(function_id, "regression_correct")][vector_key],
                    pooled_states[(function_id, condition)][vector_key],
                )
                for function_id in function_ids
            ]
            pooled_controls[condition] = _mean_and_std(pooled_control_values[condition])
            pooled_projection_control_values[condition] = [
                cosine * pooled_io_norms[index]
                for index, cosine in enumerate(pooled_control_values[condition])
            ]
            pooled_projection_controls[condition] = _mean_and_std(
                pooled_projection_control_values[condition]
            )
            pooled_dissimilarity_control_values[condition] = [
                _orthogonal_dissimilarity_from_cosine(
                    cosine,
                    pooled_norms_by_condition["regression_correct"][index],
                    pooled_norms_by_condition[condition][index],
                )
                for index, cosine in enumerate(pooled_control_values[condition])
            ]
            pooled_dissimilarity_controls[condition] = _mean_and_std(
                pooled_dissimilarity_control_values[condition]
            )
            inner_controls[condition] = _mean_and_std(
                inner_control_values_by_vector[vector_key][condition]
            )
            pooled_inner_control_values[condition] = [
                _frobenius_inner_product(
                    pooled_states[(function_id, "regression_correct")][vector_key],
                    pooled_states[(function_id, condition)][vector_key],
                    inner_scale,
                )
                for function_id in function_ids
            ]
            pooled_inner_controls[condition] = _mean_and_std(pooled_inner_control_values[condition])
        code_controls: dict[str, dict[str, float | int]] = {}
        pooled_code_controls: dict[str, dict[str, float | int]] = {}
        inner_code_controls: dict[str, dict[str, float | int]] = {}
        pooled_inner_code_controls: dict[str, dict[str, float | int]] = {}
        projection_code_controls: dict[str, dict[str, float | int]] = {}
        pooled_projection_code_controls: dict[str, dict[str, float | int]] = {}
        projection_code_control_values: dict[str, list[float]] = {}
        dissimilarity_code_controls: dict[str, dict[str, float | int]] = {}
        pooled_dissimilarity_code_controls: dict[str, dict[str, float | int]] = {}
        dissimilarity_code_control_values: dict[str, list[float]] = {}
        pooled_dissimilarity_code_control_values: dict[str, list[float]] = {}
        pooled_code_control_values: dict[str, list[float]] = {}
        pooled_inner_code_control_values: dict[str, list[float]] = {}
        pooled_projection_code_control_values: dict[str, list[float]] = {}
        for condition in CODE_CONTROL_CONDITIONS:
            values = code_control_values_by_vector[vector_key][condition]
            code_controls[condition] = _mean_and_std(values)
            projection_code_control_values[condition] = [
                cosine * io_norm for cosine, io_norm in zip(values, flattened_io_norms, strict=True)
            ]
            projection_code_controls[condition] = _mean_and_std(
                projection_code_control_values[condition]
            )
            dissimilarity_code_control_values[condition] = [
                _orthogonal_dissimilarity_from_cosine(cosine, io_norm, right_norm)
                for cosine, io_norm, right_norm in zip(
                    values,
                    flattened_raw_io_norms,
                    batch_norm_values[vector_key][condition],
                    strict=True,
                )
            ]
            dissimilarity_code_controls[condition] = _mean_and_std(
                dissimilarity_code_control_values[condition]
            )
            pooled_code_control_values[condition] = [
                _cosine(
                    pooled_states[(function_id, "regression_correct")][vector_key],
                    pooled_states[(function_id, condition)][vector_key],
                )
                for function_id in function_ids
            ]
            pooled_code_controls[condition] = _mean_and_std(pooled_code_control_values[condition])
            pooled_projection_code_control_values[condition] = [
                cosine * pooled_io_norms[index]
                for index, cosine in enumerate(pooled_code_control_values[condition])
            ]
            pooled_projection_code_controls[condition] = _mean_and_std(
                pooled_projection_code_control_values[condition]
            )
            pooled_dissimilarity_code_control_values[condition] = [
                _orthogonal_dissimilarity_from_cosine(
                    cosine,
                    pooled_norms_by_condition["regression_correct"][index],
                    pooled_norms_by_condition[condition][index],
                )
                for index, cosine in enumerate(pooled_code_control_values[condition])
            ]
            pooled_dissimilarity_code_controls[condition] = _mean_and_std(
                pooled_dissimilarity_code_control_values[condition]
            )
            inner_code_controls[condition] = _mean_and_std(
                inner_code_control_values_by_vector[vector_key][condition]
            )
            pooled_inner_code_control_values[condition] = [
                _frobenius_inner_product(
                    pooled_states[(function_id, "regression_correct")][vector_key],
                    pooled_states[(function_id, condition)][vector_key],
                    inner_scale,
                )
                for function_id in function_ids
            ]
            pooled_inner_code_controls[condition] = _mean_and_std(
                pooled_inner_code_control_values[condition]
            )
        code_values = code_values_by_vector[vector_key]
        code_replicate_matrices = code_cross_values[vector_key]
        code_same = [
            matrix[index][index]
            for matrix in code_replicate_matrices
            for index in range(len(function_ids))
        ]
        code_cross = [
            matrix[left][right]
            for matrix in code_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        inner_code_values = inner_code_values_by_vector[vector_key]
        inner_code_replicate_matrices = inner_code_cross_values[vector_key]
        inner_code_same = [
            matrix[index][index]
            for matrix in inner_code_replicate_matrices
            for index in range(len(function_ids))
        ]
        inner_code_cross = [
            matrix[left][right]
            for matrix in inner_code_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        projection_code_replicate_matrices = [
            [
                [
                    matrix[left][right] * replicate_io_norms[replicate][left] * projection_scale
                    for right in range(len(function_ids))
                ]
                for left in range(len(function_ids))
            ]
            for replicate, matrix in enumerate(code_replicate_matrices)
        ]
        projection_code_same = [
            matrix[index][index]
            for matrix in projection_code_replicate_matrices
            for index in range(len(function_ids))
        ]
        projection_code_cross = [
            matrix[left][right]
            for matrix in projection_code_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        dissimilarity_code_replicate_matrices = [
            [
                [
                    _orthogonal_dissimilarity_from_cosine(
                        matrix[left][right],
                        replicate_io_norms[replicate][left],
                        replicate_norms_by_condition["reflection_code"][replicate][right],
                    )
                    for right in range(len(function_ids))
                ]
                for left in range(len(function_ids))
            ]
            for replicate, matrix in enumerate(code_replicate_matrices)
        ]
        dissimilarity_code_same = [
            matrix[index][index]
            for matrix in dissimilarity_code_replicate_matrices
            for index in range(len(function_ids))
        ]
        dissimilarity_code_cross = [
            matrix[left][right]
            for matrix in dissimilarity_code_replicate_matrices
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_code_matrix = [
            [
                _cosine(
                    pooled_states[(left_id, "regression_correct")][vector_key],
                    pooled_states[(right_id, "reflection_code")][vector_key],
                )
                for right_id in function_ids
            ]
            for left_id in function_ids
        ]
        pooled_inner_code_matrix = [
            [
                _frobenius_inner_product(
                    pooled_states[(left_id, "regression_correct")][vector_key],
                    pooled_states[(right_id, "reflection_code")][vector_key],
                    inner_scale,
                )
                for right_id in function_ids
            ]
            for left_id in function_ids
        ]
        pooled_projection_code_matrix = [
            [
                pooled_code_matrix[left][right] * pooled_io_norms[left]
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        pooled_dissimilarity_code_matrix = [
            [
                _orthogonal_dissimilarity_from_cosine(
                    pooled_code_matrix[left][right],
                    pooled_norms_by_condition["regression_correct"][left],
                    pooled_norms_by_condition["reflection_code"][right],
                )
                for right in range(len(function_ids))
            ]
            for left in range(len(function_ids))
        ]
        pooled_code_same = [pooled_code_matrix[index][index] for index in range(len(function_ids))]
        pooled_code_cross = [
            pooled_code_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_inner_code_same = [
            pooled_inner_code_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_inner_code_cross = [
            pooled_inner_code_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_projection_code_same = [
            pooled_projection_code_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_projection_code_cross = [
            pooled_projection_code_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        pooled_dissimilarity_code_same = [
            pooled_dissimilarity_code_matrix[index][index] for index in range(len(function_ids))
        ]
        pooled_dissimilarity_code_cross = [
            pooled_dissimilarity_code_matrix[left][right]
            for left in range(len(function_ids))
            for right in range(len(function_ids))
            if left != right
        ]
        same_by_function = {
            function_id: fmean(
                matrix[function_index][function_index] for matrix in replicate_matrices
            )
            for function_index, function_id in enumerate(function_ids)
        }
        cross_by_function = {
            function_id: fmean(
                matrix[function_index][right_index]
                for matrix in replicate_matrices
                for right_index in range(len(function_ids))
                if right_index != function_index
            )
            for function_index, function_id in enumerate(function_ids)
        }
        specificity_by_function = {
            function_id: same_by_function[function_id] - cross_by_function[function_id]
            for function_id in function_ids
        }
        inner_same_by_function = {
            function_id: fmean(
                matrix[function_index][function_index] for matrix in inner_replicate_matrices
            )
            for function_index, function_id in enumerate(function_ids)
        }
        inner_cross_by_function = {
            function_id: fmean(
                matrix[function_index][right_index]
                for matrix in inner_replicate_matrices
                for right_index in range(len(function_ids))
                if right_index != function_index
            )
            for function_index, function_id in enumerate(function_ids)
        }
        inner_specificity_by_function = {
            function_id: inner_same_by_function[function_id] - inner_cross_by_function[function_id]
            for function_id in function_ids
        }
        projection_same_by_function = {
            function_id: fmean(
                matrix[function_index][function_index] for matrix in projection_replicate_matrices
            )
            for function_index, function_id in enumerate(function_ids)
        }
        projection_cross_by_function = {
            function_id: fmean(
                matrix[function_index][right_index]
                for matrix in projection_replicate_matrices
                for right_index in range(len(function_ids))
                if right_index != function_index
            )
            for function_index, function_id in enumerate(function_ids)
        }
        projection_specificity_by_function = {
            function_id: projection_same_by_function[function_id]
            - projection_cross_by_function[function_id]
            for function_id in function_ids
        }
        dissimilarity_same_by_function = {
            function_id: fmean(
                matrix[function_index][function_index]
                for matrix in dissimilarity_replicate_matrices
            )
            for function_index, function_id in enumerate(function_ids)
        }
        dissimilarity_cross_by_function = {
            function_id: fmean(
                matrix[function_index][right_index]
                for matrix in dissimilarity_replicate_matrices
                for right_index in range(len(function_ids))
                if right_index != function_index
            )
            for function_index, function_id in enumerate(function_ids)
        }
        dissimilarity_specificity_by_function = {
            function_id: dissimilarity_same_by_function[function_id]
            - dissimilarity_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_same_by_function = {
            function_id: pooled_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_cross_by_function = {
            function_id: fmean(
                pooled_matrix[index][right] for right in range(len(function_ids)) if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_specificity_by_function = {
            function_id: pooled_same_by_function[function_id]
            - pooled_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_inner_same_by_function = {
            function_id: pooled_inner_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_inner_cross_by_function = {
            function_id: fmean(
                pooled_inner_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_inner_specificity_by_function = {
            function_id: pooled_inner_same_by_function[function_id]
            - pooled_inner_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_projection_same_by_function = {
            function_id: pooled_projection_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_projection_cross_by_function = {
            function_id: fmean(
                pooled_projection_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_projection_specificity_by_function = {
            function_id: pooled_projection_same_by_function[function_id]
            - pooled_projection_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_dissimilarity_same_by_function = {
            function_id: pooled_dissimilarity_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_dissimilarity_cross_by_function = {
            function_id: fmean(
                pooled_dissimilarity_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_dissimilarity_specificity_by_function = {
            function_id: pooled_dissimilarity_same_by_function[function_id]
            - pooled_dissimilarity_cross_by_function[function_id]
            for function_id in function_ids
        }
        controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in control_values_by_vector[vector_key].items()
        }
        inner_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in inner_control_values_by_vector[vector_key].items()
        }
        projection_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in projection_control_values.items()
        }
        dissimilarity_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in dissimilarity_control_values.items()
        }
        code_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in code_control_values_by_vector[vector_key].items()
        }
        inner_code_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in inner_code_control_values_by_vector[vector_key].items()
        }
        projection_code_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in projection_code_control_values.items()
        }
        dissimilarity_code_controls_by_function = {
            condition: _replicate_values_by_function(values, function_ids, config.replicates)
            for condition, values in dissimilarity_code_control_values.items()
        }
        code_same_by_function = {
            function_id: fmean(matrix[index][index] for matrix in code_replicate_matrices)
            for index, function_id in enumerate(function_ids)
        }
        code_cross_by_function = {
            function_id: fmean(
                matrix[index][right]
                for matrix in code_replicate_matrices
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        code_specificity_by_function = {
            function_id: code_same_by_function[function_id] - code_cross_by_function[function_id]
            for function_id in function_ids
        }
        inner_code_same_by_function = {
            function_id: fmean(matrix[index][index] for matrix in inner_code_replicate_matrices)
            for index, function_id in enumerate(function_ids)
        }
        inner_code_cross_by_function = {
            function_id: fmean(
                matrix[index][right]
                for matrix in inner_code_replicate_matrices
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        inner_code_specificity_by_function = {
            function_id: inner_code_same_by_function[function_id]
            - inner_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        projection_code_same_by_function = {
            function_id: fmean(
                matrix[index][index] for matrix in projection_code_replicate_matrices
            )
            for index, function_id in enumerate(function_ids)
        }
        projection_code_cross_by_function = {
            function_id: fmean(
                matrix[index][right]
                for matrix in projection_code_replicate_matrices
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        projection_code_specificity_by_function = {
            function_id: projection_code_same_by_function[function_id]
            - projection_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        dissimilarity_code_same_by_function = {
            function_id: fmean(
                matrix[index][index] for matrix in dissimilarity_code_replicate_matrices
            )
            for index, function_id in enumerate(function_ids)
        }
        dissimilarity_code_cross_by_function = {
            function_id: fmean(
                matrix[index][right]
                for matrix in dissimilarity_code_replicate_matrices
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        dissimilarity_code_specificity_by_function = {
            function_id: dissimilarity_code_same_by_function[function_id]
            - dissimilarity_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_code_same_by_function = {
            function_id: pooled_code_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_code_cross_by_function = {
            function_id: fmean(
                pooled_code_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_code_specificity_by_function = {
            function_id: pooled_code_same_by_function[function_id]
            - pooled_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_inner_code_same_by_function = {
            function_id: pooled_inner_code_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_inner_code_cross_by_function = {
            function_id: fmean(
                pooled_inner_code_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_inner_code_specificity_by_function = {
            function_id: pooled_inner_code_same_by_function[function_id]
            - pooled_inner_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_projection_code_same_by_function = {
            function_id: pooled_projection_code_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_projection_code_cross_by_function = {
            function_id: fmean(
                pooled_projection_code_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_projection_code_specificity_by_function = {
            function_id: pooled_projection_code_same_by_function[function_id]
            - pooled_projection_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        pooled_dissimilarity_code_same_by_function = {
            function_id: pooled_dissimilarity_code_matrix[index][index]
            for index, function_id in enumerate(function_ids)
        }
        pooled_dissimilarity_code_cross_by_function = {
            function_id: fmean(
                pooled_dissimilarity_code_matrix[index][right]
                for right in range(len(function_ids))
                if right != index
            )
            for index, function_id in enumerate(function_ids)
        }
        pooled_dissimilarity_code_specificity_by_function = {
            function_id: pooled_dissimilarity_code_same_by_function[function_id]
            - pooled_dissimilarity_code_cross_by_function[function_id]
            for function_id in function_ids
        }
        raw_correlations: dict[str, float | None] = {}
        specificity_correlations: dict[str, float | None] = {}
        inner_raw_correlations: dict[str, float | None] = {}
        inner_specificity_correlations: dict[str, float | None] = {}
        for outcome_name in next(iter(outcomes.values())):
            try:
                raw_correlations[outcome_name] = _spearman(
                    [same_by_function[function_id] for function_id in function_ids],
                    [outcomes[function_id][outcome_name] for function_id in function_ids],
                )
            except ValueError:
                raw_correlations[outcome_name] = None
            try:
                specificity_correlations[outcome_name] = _spearman(
                    [specificity_by_function[function_id] for function_id in function_ids],
                    [outcomes[function_id][outcome_name] for function_id in function_ids],
                )
            except ValueError:
                specificity_correlations[outcome_name] = None
            try:
                inner_raw_correlations[outcome_name] = _spearman(
                    [inner_same_by_function[function_id] for function_id in function_ids],
                    [outcomes[function_id][outcome_name] for function_id in function_ids],
                )
            except ValueError:
                inner_raw_correlations[outcome_name] = None
            try:
                inner_specificity_correlations[outcome_name] = _spearman(
                    [inner_specificity_by_function[function_id] for function_id in function_ids],
                    [outcomes[function_id][outcome_name] for function_id in function_ids],
                )
            except ValueError:
                inner_specificity_correlations[outcome_name] = None
        same_mean = fmean(same)
        pooled_same_mean = fmean(pooled_same)
        inner_same_mean = fmean(inner_same)
        pooled_inner_same_mean = fmean(pooled_inner_same)
        projection_same_mean = fmean(projection_same)
        pooled_projection_same_mean = fmean(pooled_projection_same)
        dissimilarity_same_mean = fmean(dissimilarity_same)
        pooled_dissimilarity_same_mean = fmean(pooled_dissimilarity_same)
        hidden_size = int(
            pooled_states[(function_ids[0], "regression_correct")][vector_key].numel()
        )
        summaries[vector_key] = {
            "same_function": _mean_and_std(same),
            "cross_function": _mean_and_std(cross),
            "same_minus_cross": same_mean - fmean(cross),
            "controls": controls,
            "same_minus_controls": {
                condition: same_mean - float(summary["mean"])
                for condition, summary in controls.items()
            },
            "pooled_256_example": {
                "aggregation": (
                    "target-token-weighted mean of four batch-64 gradients; exact gradient of "
                    "the combined 256-example objective"
                ),
                "target_token_counts": {
                    condition: [
                        pooled_target_counts[(function_id, condition)]
                        for function_id in function_ids
                    ]
                    for condition in ACTIVATION_CONDITIONS
                },
                "same_function": _mean_and_std(pooled_same),
                "cross_function": _mean_and_std(pooled_cross),
                "same_minus_cross": pooled_same_mean - fmean(pooled_cross),
                "controls": pooled_controls,
                "same_minus_controls": {
                    condition: pooled_same_mean - float(summary["mean"])
                    for condition, summary in pooled_controls.items()
                },
                "cross_function_matrix": pooled_matrix,
            },
            "frobenius_inner_product": {
                "geometry": (
                    "one-sided-sketch estimate of the full weight-matrix Frobenius inner product"
                    if is_weight_vector
                    else "exact activation-gradient vector inner product"
                ),
                "estimator_scale": inner_scale,
                "same_function": _mean_and_std(inner_same),
                "cross_function": _mean_and_std(inner_cross),
                "same_minus_cross": inner_same_mean - fmean(inner_cross),
                "controls": inner_controls,
                "same_minus_controls": {
                    condition: inner_same_mean - float(summary["mean"])
                    for condition, summary in inner_controls.items()
                },
                "pooled_256_example": {
                    "same_function": _mean_and_std(pooled_inner_same),
                    "cross_function": _mean_and_std(pooled_inner_cross),
                    "same_minus_cross": pooled_inner_same_mean - fmean(pooled_inner_cross),
                    "controls": pooled_inner_controls,
                    "same_minus_controls": {
                        condition: pooled_inner_same_mean - float(summary["mean"])
                        for condition, summary in pooled_inner_controls.items()
                    },
                    "cross_function_matrix": pooled_inner_matrix,
                },
                "same_function_by_function": inner_same_by_function,
                "cross_function_by_function": inner_cross_by_function,
                "specificity_by_function": inner_specificity_by_function,
                "pooled_same_function_by_function": pooled_inner_same_by_function,
                "pooled_cross_function_by_function": pooled_inner_cross_by_function,
                "pooled_specificity_by_function": pooled_inner_specificity_by_function,
                "controls_by_function": inner_controls_by_function,
                "same_minus_controls_by_function": {
                    condition: {
                        function_id: inner_same_by_function[function_id] - values[function_id]
                        for function_id in function_ids
                    }
                    for condition, values in inner_controls_by_function.items()
                },
                "pooled_controls_by_function": {
                    condition: dict(zip(function_ids, values, strict=True))
                    for condition, values in pooled_inner_control_values.items()
                },
                "pooled_same_minus_controls_by_function": {
                    condition: {
                        function_id: pooled_inner_same_by_function[function_id] - values[index]
                        for index, function_id in enumerate(function_ids)
                    }
                    for condition, values in pooled_inner_control_values.items()
                },
                "raw_alignment_outcome_spearman": inner_raw_correlations,
                "specificity_outcome_spearman": inner_specificity_correlations,
                "mean_cross_function_matrix": inner_mean_matrix,
            },
            "io_projection": {
                "geometry": (
                    "one-sided-sketch estimate of the signed full weight-gradient projection"
                    if is_weight_vector
                    else "exact signed activation-gradient projection onto the right direction"
                ),
                "definition": "<g_io, g_right> / ||g_right||",
                "same_function": _mean_and_std(projection_same),
                "cross_function": _mean_and_std(projection_cross),
                "same_minus_cross": projection_same_mean - fmean(projection_cross),
                "controls": projection_controls,
                "same_minus_controls": {
                    condition: projection_same_mean - float(summary["mean"])
                    for condition, summary in projection_controls.items()
                },
                "pooled_256_example": {
                    "same_function": _mean_and_std(pooled_projection_same),
                    "cross_function": _mean_and_std(pooled_projection_cross),
                    "same_minus_cross": pooled_projection_same_mean
                    - fmean(pooled_projection_cross),
                    "controls": pooled_projection_controls,
                    "same_minus_controls": {
                        condition: pooled_projection_same_mean - float(summary["mean"])
                        for condition, summary in pooled_projection_controls.items()
                    },
                    "cross_function_matrix": pooled_projection_matrix,
                },
                "same_function_by_function": projection_same_by_function,
                "cross_function_by_function": projection_cross_by_function,
                "specificity_by_function": projection_specificity_by_function,
                "pooled_same_function_by_function": pooled_projection_same_by_function,
                "pooled_cross_function_by_function": pooled_projection_cross_by_function,
                "pooled_specificity_by_function": pooled_projection_specificity_by_function,
                "controls_by_function": projection_controls_by_function,
                "same_minus_controls_by_function": {
                    condition: {
                        function_id: projection_same_by_function[function_id] - values[function_id]
                        for function_id in function_ids
                    }
                    for condition, values in projection_controls_by_function.items()
                },
                "pooled_controls_by_function": {
                    condition: dict(zip(function_ids, values, strict=True))
                    for condition, values in pooled_projection_control_values.items()
                },
                "pooled_same_minus_controls_by_function": {
                    condition: {
                        function_id: pooled_projection_same_by_function[function_id] - values[index]
                        for index, function_id in enumerate(function_ids)
                    }
                    for condition, values in pooled_projection_control_values.items()
                },
                "mean_cross_function_matrix": projection_mean_matrix,
            },
            "orthogonal_dissimilarity": {
                "geometry": (
                    "one-sided-sketch estimate of control-normalized orthogonal weight-gradient magnitude"
                    if is_weight_vector
                    else "exact control-normalized orthogonal activation-gradient magnitude"
                ),
                "definition": "||g_io - proj_right(g_io)|| / ||g_right||",
                "same_function": _mean_and_std(dissimilarity_same),
                "cross_function": _mean_and_std(dissimilarity_cross),
                "same_minus_cross": dissimilarity_same_mean - fmean(dissimilarity_cross),
                "controls": dissimilarity_controls,
                "same_minus_controls": {
                    condition: dissimilarity_same_mean - float(summary["mean"])
                    for condition, summary in dissimilarity_controls.items()
                },
                "pooled_256_example": {
                    "same_function": _mean_and_std(pooled_dissimilarity_same),
                    "cross_function": _mean_and_std(pooled_dissimilarity_cross),
                    "same_minus_cross": pooled_dissimilarity_same_mean
                    - fmean(pooled_dissimilarity_cross),
                    "controls": pooled_dissimilarity_controls,
                    "same_minus_controls": {
                        condition: pooled_dissimilarity_same_mean - float(summary["mean"])
                        for condition, summary in pooled_dissimilarity_controls.items()
                    },
                    "cross_function_matrix": pooled_dissimilarity_matrix,
                },
                "same_function_by_function": dissimilarity_same_by_function,
                "cross_function_by_function": dissimilarity_cross_by_function,
                "specificity_by_function": dissimilarity_specificity_by_function,
                "pooled_same_function_by_function": pooled_dissimilarity_same_by_function,
                "pooled_cross_function_by_function": pooled_dissimilarity_cross_by_function,
                "pooled_specificity_by_function": pooled_dissimilarity_specificity_by_function,
                "controls_by_function": dissimilarity_controls_by_function,
                "same_minus_controls_by_function": {
                    condition: {
                        function_id: dissimilarity_same_by_function[function_id]
                        - values[function_id]
                        for function_id in function_ids
                    }
                    for condition, values in dissimilarity_controls_by_function.items()
                },
                "pooled_controls_by_function": {
                    condition: dict(zip(function_ids, values, strict=True))
                    for condition, values in pooled_dissimilarity_control_values.items()
                },
                "pooled_same_minus_controls_by_function": {
                    condition: {
                        function_id: pooled_dissimilarity_same_by_function[function_id]
                        - values[index]
                        for index, function_id in enumerate(function_ids)
                    }
                    for condition, values in pooled_dissimilarity_control_values.items()
                },
                "mean_cross_function_matrix": dissimilarity_mean_matrix,
            },
            "same_function_code_reflection": _mean_and_std(code_values),
            "pooled_same_function_code_reflection": _mean_and_std(pooled_code_same),
            "gradient_vector_norms": {
                "hidden_size": hidden_size,
                "batch_64": {
                    condition: _mean_and_std(batch_norm_values[vector_key][condition])
                    for condition in ACTIVATION_CONDITIONS
                },
                "pooled_256_example": {
                    condition: _mean_and_std(
                        [
                            _vector_norm(pooled_states[(function_id, condition)][vector_key])
                            for function_id in function_ids
                        ]
                    )
                    for condition in ACTIVATION_CONDITIONS
                },
            },
            "gradient_position_statistics": (
                {
                    "definition": (
                        "summed_vector_norm is the norm after summing selected token-position "
                        "gradients; root_sum_squared_position_norms is the square root of their "
                        "pre-sum squared norms; per_position_rms_gradient_norm divides that "
                        "energy by the number of positions; token_sum_coherence is "
                        "||sum_i g_i|| / sqrt(n * sum_i ||g_i||^2) and lies in [0, 1]"
                    ),
                    "batch_64": {
                        condition: {
                            statistic: _mean_and_std(values)
                            for statistic, values in statistics.items()
                        }
                        for condition, statistics in batch_position_values[vector_key].items()
                    },
                    "pooled_256_example": {
                        condition: {
                            statistic: _mean_and_std(values)
                            for statistic, values in statistics.items()
                        }
                        for condition, statistics in pooled_position_values[vector_key].items()
                    },
                }
                if vector_key in batch_position_values
                else None
            ),
            "code_reflection": {
                "same_function": _mean_and_std(code_same),
                "cross_function": _mean_and_std(code_cross),
                "same_minus_cross": fmean(code_same) - fmean(code_cross),
                "controls": code_controls,
                "same_minus_controls": {
                    condition: fmean(code_same) - float(summary["mean"])
                    for condition, summary in code_controls.items()
                },
                "pooled_256_example": {
                    "same_function": _mean_and_std(pooled_code_same),
                    "cross_function": _mean_and_std(pooled_code_cross),
                    "same_minus_cross": fmean(pooled_code_same) - fmean(pooled_code_cross),
                    "controls": pooled_code_controls,
                    "same_minus_controls": {
                        condition: fmean(pooled_code_same) - float(summary["mean"])
                        for condition, summary in pooled_code_controls.items()
                    },
                    "cross_function_matrix": pooled_code_matrix,
                },
                "same_function_by_function": code_same_by_function,
                "cross_function_by_function": code_cross_by_function,
                "specificity_by_function": code_specificity_by_function,
                "pooled_same_function_by_function": pooled_code_same_by_function,
                "pooled_cross_function_by_function": pooled_code_cross_by_function,
                "pooled_specificity_by_function": pooled_code_specificity_by_function,
                "controls_by_function": code_controls_by_function,
                "same_minus_controls_by_function": {
                    condition: {
                        function_id: code_same_by_function[function_id] - values[function_id]
                        for function_id in function_ids
                    }
                    for condition, values in code_controls_by_function.items()
                },
                "pooled_controls_by_function": {
                    condition: dict(zip(function_ids, values, strict=True))
                    for condition, values in pooled_code_control_values.items()
                },
                "pooled_same_minus_controls_by_function": {
                    condition: {
                        function_id: pooled_code_same_by_function[function_id] - values[index]
                        for index, function_id in enumerate(function_ids)
                    }
                    for condition, values in pooled_code_control_values.items()
                },
                "frobenius_inner_product": {
                    "geometry": (
                        "one-sided-sketch estimate of the full weight-matrix Frobenius inner product"
                        if is_weight_vector
                        else "exact activation-gradient vector inner product"
                    ),
                    "estimator_scale": inner_scale,
                    "same_function": _mean_and_std(inner_code_same),
                    "cross_function": _mean_and_std(inner_code_cross),
                    "same_minus_cross": fmean(inner_code_same) - fmean(inner_code_cross),
                    "controls": inner_code_controls,
                    "same_minus_controls": {
                        condition: fmean(inner_code_same) - float(summary["mean"])
                        for condition, summary in inner_code_controls.items()
                    },
                    "pooled_256_example": {
                        "same_function": _mean_and_std(pooled_inner_code_same),
                        "cross_function": _mean_and_std(pooled_inner_code_cross),
                        "same_minus_cross": fmean(pooled_inner_code_same)
                        - fmean(pooled_inner_code_cross),
                        "controls": pooled_inner_code_controls,
                        "same_minus_controls": {
                            condition: fmean(pooled_inner_code_same) - float(summary["mean"])
                            for condition, summary in pooled_inner_code_controls.items()
                        },
                        "cross_function_matrix": pooled_inner_code_matrix,
                    },
                    "same_function_code_values": _mean_and_std(inner_code_values),
                    "same_function_by_function": inner_code_same_by_function,
                    "cross_function_by_function": inner_code_cross_by_function,
                    "specificity_by_function": inner_code_specificity_by_function,
                    "pooled_same_function_by_function": pooled_inner_code_same_by_function,
                    "pooled_cross_function_by_function": pooled_inner_code_cross_by_function,
                    "pooled_specificity_by_function": (pooled_inner_code_specificity_by_function),
                    "controls_by_function": inner_code_controls_by_function,
                    "same_minus_controls_by_function": {
                        condition: {
                            function_id: inner_code_same_by_function[function_id]
                            - values[function_id]
                            for function_id in function_ids
                        }
                        for condition, values in inner_code_controls_by_function.items()
                    },
                    "pooled_controls_by_function": {
                        condition: dict(zip(function_ids, values, strict=True))
                        for condition, values in pooled_inner_code_control_values.items()
                    },
                    "pooled_same_minus_controls_by_function": {
                        condition: {
                            function_id: pooled_inner_code_same_by_function[function_id]
                            - values[index]
                            for index, function_id in enumerate(function_ids)
                        }
                        for condition, values in pooled_inner_code_control_values.items()
                    },
                },
                "io_projection": {
                    "geometry": (
                        "one-sided-sketch estimate of the signed full weight-gradient projection"
                        if is_weight_vector
                        else "exact signed activation-gradient projection onto the right direction"
                    ),
                    "definition": "<g_io, g_right> / ||g_right||",
                    "same_function": _mean_and_std(projection_code_same),
                    "cross_function": _mean_and_std(projection_code_cross),
                    "same_minus_cross": fmean(projection_code_same) - fmean(projection_code_cross),
                    "controls": projection_code_controls,
                    "same_minus_controls": {
                        condition: fmean(projection_code_same) - float(summary["mean"])
                        for condition, summary in projection_code_controls.items()
                    },
                    "pooled_256_example": {
                        "same_function": _mean_and_std(pooled_projection_code_same),
                        "cross_function": _mean_and_std(pooled_projection_code_cross),
                        "same_minus_cross": fmean(pooled_projection_code_same)
                        - fmean(pooled_projection_code_cross),
                        "controls": pooled_projection_code_controls,
                        "same_minus_controls": {
                            condition: fmean(pooled_projection_code_same) - float(summary["mean"])
                            for condition, summary in pooled_projection_code_controls.items()
                        },
                        "cross_function_matrix": pooled_projection_code_matrix,
                    },
                    "same_function_by_function": projection_code_same_by_function,
                    "cross_function_by_function": projection_code_cross_by_function,
                    "specificity_by_function": projection_code_specificity_by_function,
                    "pooled_same_function_by_function": (pooled_projection_code_same_by_function),
                    "pooled_cross_function_by_function": (pooled_projection_code_cross_by_function),
                    "pooled_specificity_by_function": (
                        pooled_projection_code_specificity_by_function
                    ),
                    "controls_by_function": projection_code_controls_by_function,
                    "same_minus_controls_by_function": {
                        condition: {
                            function_id: projection_code_same_by_function[function_id]
                            - values[function_id]
                            for function_id in function_ids
                        }
                        for condition, values in projection_code_controls_by_function.items()
                    },
                    "pooled_controls_by_function": {
                        condition: dict(zip(function_ids, values, strict=True))
                        for condition, values in pooled_projection_code_control_values.items()
                    },
                    "pooled_same_minus_controls_by_function": {
                        condition: {
                            function_id: pooled_projection_code_same_by_function[function_id]
                            - values[index]
                            for index, function_id in enumerate(function_ids)
                        }
                        for condition, values in pooled_projection_code_control_values.items()
                    },
                },
                "orthogonal_dissimilarity": {
                    "geometry": (
                        "one-sided-sketch estimate of control-normalized orthogonal weight-gradient magnitude"
                        if is_weight_vector
                        else "exact control-normalized orthogonal activation-gradient magnitude"
                    ),
                    "definition": "||g_io - proj_right(g_io)|| / ||g_right||",
                    "same_function": _mean_and_std(dissimilarity_code_same),
                    "cross_function": _mean_and_std(dissimilarity_code_cross),
                    "same_minus_cross": fmean(dissimilarity_code_same)
                    - fmean(dissimilarity_code_cross),
                    "controls": dissimilarity_code_controls,
                    "same_minus_controls": {
                        condition: fmean(dissimilarity_code_same) - float(summary["mean"])
                        for condition, summary in dissimilarity_code_controls.items()
                    },
                    "pooled_256_example": {
                        "same_function": _mean_and_std(pooled_dissimilarity_code_same),
                        "cross_function": _mean_and_std(pooled_dissimilarity_code_cross),
                        "same_minus_cross": fmean(pooled_dissimilarity_code_same)
                        - fmean(pooled_dissimilarity_code_cross),
                        "controls": pooled_dissimilarity_code_controls,
                        "same_minus_controls": {
                            condition: fmean(pooled_dissimilarity_code_same)
                            - float(summary["mean"])
                            for condition, summary in pooled_dissimilarity_code_controls.items()
                        },
                        "cross_function_matrix": pooled_dissimilarity_code_matrix,
                    },
                    "same_function_by_function": dissimilarity_code_same_by_function,
                    "cross_function_by_function": dissimilarity_code_cross_by_function,
                    "specificity_by_function": dissimilarity_code_specificity_by_function,
                    "pooled_same_function_by_function": (
                        pooled_dissimilarity_code_same_by_function
                    ),
                    "pooled_cross_function_by_function": (
                        pooled_dissimilarity_code_cross_by_function
                    ),
                    "pooled_specificity_by_function": (
                        pooled_dissimilarity_code_specificity_by_function
                    ),
                    "controls_by_function": dissimilarity_code_controls_by_function,
                    "same_minus_controls_by_function": {
                        condition: {
                            function_id: dissimilarity_code_same_by_function[function_id]
                            - values[function_id]
                            for function_id in function_ids
                        }
                        for condition, values in dissimilarity_code_controls_by_function.items()
                    },
                    "pooled_controls_by_function": {
                        condition: dict(zip(function_ids, values, strict=True))
                        for condition, values in pooled_dissimilarity_code_control_values.items()
                    },
                    "pooled_same_minus_controls_by_function": {
                        condition: {
                            function_id: pooled_dissimilarity_code_same_by_function[function_id]
                            - values[index]
                            for index, function_id in enumerate(function_ids)
                        }
                        for condition, values in pooled_dissimilarity_code_control_values.items()
                    },
                },
                "permutation_p_value": _permutation_p_value(
                    pooled_code_matrix,
                    seed=config.seed + 10_000 + vector_index,
                    samples=config.permutation_samples,
                ),
            },
            "same_function_by_function": same_by_function,
            "cross_function_by_function": cross_by_function,
            "specificity_by_function": specificity_by_function,
            "pooled_same_function_by_function": pooled_same_by_function,
            "pooled_cross_function_by_function": pooled_cross_by_function,
            "pooled_specificity_by_function": pooled_specificity_by_function,
            "controls_by_function": controls_by_function,
            "same_minus_controls_by_function": {
                condition: {
                    function_id: same_by_function[function_id] - values[function_id]
                    for function_id in function_ids
                }
                for condition, values in controls_by_function.items()
            },
            "pooled_controls_by_function": {
                condition: dict(zip(function_ids, values, strict=True))
                for condition, values in pooled_control_values.items()
            },
            "pooled_same_minus_controls_by_function": {
                condition: {
                    function_id: pooled_same_by_function[function_id] - values[index]
                    for index, function_id in enumerate(function_ids)
                }
                for condition, values in pooled_control_values.items()
            },
            "raw_alignment_outcome_spearman": raw_correlations,
            "specificity_outcome_spearman": specificity_correlations,
            "permutation_p_value": _permutation_p_value(
                pooled_matrix,
                seed=config.seed + vector_index,
                samples=config.permutation_samples,
            ),
            "mean_cross_function_matrix": mean_matrix,
        }

    suffix = "" if source == "combined" else f".{source}"
    if write_details:
        print(f"[{source}-reduce] writing {len(detailed)} detailed rows", flush=True)
        write_json(
            config.artifacts_dir / f"cosine_details{suffix}.json",
            {
                "function_order": function_ids,
                "rows": [row for row in detailed if row["vector_key"] in summaries],
            },
        )
    write_json(
        config.artifacts_dir / f"cosine_summary{suffix}.json",
        {
            "reduction_source": source,
            "interpretation": (
                "Read coherent layer/interface patterns in same-minus-cross and control gaps; "
                "do not compare absolute cosines across differently sized or noisy groups."
            ),
            "gradient_norm_interpretation": (
                "Activation magnitudes are L2 norms of interface-gradient vectors; weight "
                "magnitudes are norms of fixed one-sided matrix sketches. The loss is "
                "mean target-token NLL and local contributions are summed over selected positions."
            ),
            "position_energy_interpretation": (
                "Activation position energy is computed before token summation as the sum of "
                "squared per-position gradient norms. Compare it with the summed-vector norm "
                "and token-sum coherence to distinguish genuinely small gradients from "
                "large tokenwise gradients that cancel. This diagnostic is not defined for "
                "the weight-gradient sketches."
            ),
            "inner_product_interpretation": (
                "For activation vectors this is the exact Euclidean dot product. For weight "
                "matrices it is the Frobenius inner product of fixed Rademacher sketches, an "
                "unbiased estimator of the full-matrix dot. It retains gradient magnitude, "
                "so compare coherent patterns within a family rather than absolute module values."
            ),
            "io_projection_interpretation": (
                "The signed I/O projection is <g_io, g_right> / ||g_right||, equivalently "
                "||g_io|| times cosine. It retains I/O-gradient magnitude while removing the "
                "right-hand magnitude. Weight values use the same formula in the Frobenius "
                "geometry of the fixed one-sided sketches."
            ),
            "orthogonal_dissimilarity_interpretation": (
                "The orthogonal dissimilarity is ||g_io - proj_right(g_io)|| / ||g_right||. "
                "It is nonnegative and combines angular novelty with the I/O-to-right norm "
                "ratio, so a small right-hand gradient can make it large. It measures distance "
                "from the right-hand axis, so parallel and antiparallel gradients both have "
                "zero orthogonal remainder. Weight values use Frobenius projection and norms "
                "of the fixed one-sided sketches."
            ),
            "control_pairings": {
                "cross_function": ("correct I/O versus another function's reflection response"),
                "wrong_alias": (
                    "correct I/O versus the same rule response with only the opaque alias in "
                    "the reflection prompt replaced"
                ),
                "wrong_implementation": (
                    "correct I/O versus the same-alias reflection prompt with only its expected "
                    "implementation response replaced by another suite function"
                ),
                "random_python_documents": (
                    "correct I/O versus an unrelated generated Python document"
                ),
                "random_pretraining_documents": (
                    "correct I/O versus an unrelated OLMo pretraining continuation"
                ),
            },
            "replication_gate_gains": gains,
            "per_function_outcomes": outcomes,
            "function_order": function_ids,
            "omitted_zero_vector_keys": sorted(omitted_zero_vector_keys),
            "weight_gradient_manifest": (
                "weight_gradient_manifest.json" if weight_by_key is not None else None
            ),
            "vectors": summaries,
        },
    )
    print(
        f"[{source}-reduce] complete: {len(summaries)} vector summaries, "
        f"{len(omitted_zero_vector_keys)} omitted zero-vector keys",
        flush=True,
    )


@beartype
def merge_paper_activation_summaries(
    config: PaperActivationConfig,
    *,
    remove_parts: bool = False,
) -> None:
    """Merge separately reduced activation and weight summaries without raw-vector overlap."""

    activation_path = config.artifacts_dir / "cosine_summary.activation.json"
    weight_path = config.artifacts_dir / "cosine_summary.weights.json"
    activation = read_json(activation_path)
    weights = read_json(weight_path)
    if not isinstance(activation, dict) or not isinstance(weights, dict):
        raise TypeError("split gradient summaries must be JSON objects")
    for field in (
        "replication_gate_gains",
        "per_function_outcomes",
        "function_order",
        "control_pairings",
    ):
        if activation.get(field) != weights.get(field):
            raise ValueError(f"split gradient summaries disagree on {field}")
    activation_vectors = activation.get("vectors")
    weight_vectors = weights.get("vectors")
    if not isinstance(activation_vectors, dict) or not isinstance(weight_vectors, dict):
        raise TypeError("split gradient summaries must contain vector mappings")
    overlap = set(activation_vectors) & set(weight_vectors)
    if overlap:
        raise ValueError(f"split gradient summary vector keys overlap: {sorted(overlap)}")
    merged = dict(activation)
    merged["reduction_source"] = "split-combined"
    merged["weight_gradient_manifest"] = weights.get("weight_gradient_manifest")
    merged["omitted_zero_vector_keys"] = sorted(
        set(cast(list[str], activation.get("omitted_zero_vector_keys", [])))
        | set(cast(list[str], weights.get("omitted_zero_vector_keys", [])))
    )
    merged["vectors"] = {**activation_vectors, **weight_vectors}
    write_json(config.artifacts_dir / "cosine_summary.json", merged)
    if remove_parts:
        activation_path.unlink()
        weight_path.unlink()
    print(
        f"[split-merge] complete: {len(merged['vectors'])} vector summaries",
        flush=True,
    )


__all__ = [
    "PAPER_ACTIVATION_MODEL_KEYS",
    "PAPER_OLMO3_MODEL_ID",
    "PAPER_OLMO3_MODEL_REVISION",
    "PAPER_QWEN3_MODEL_ID",
    "PAPER_QWEN3_MODEL_REVISION",
    "PaperActivationConfig",
    "cleanup_paper_measurement_vectors",
    "merge_paper_activation_summaries",
    "paper_activation_config",
    "rebalance_paper_transient_storage",
    "reduce_paper_activation_cosines",
    "run_paper_activation_measurement",
    "run_paper_weight_measurement",
]
