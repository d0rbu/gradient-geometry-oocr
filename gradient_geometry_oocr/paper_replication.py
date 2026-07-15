"""Joint full-parameter replication of the paper-direction Functions effect."""

from __future__ import annotations

import gc
import math
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch as t
from beartype import beartype
from jaxtyping import Float, Int64, jaxtyped
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from gradient_geometry_oocr.artifacts import write_json
from gradient_geometry_oocr.data import collate_examples
from gradient_geometry_oocr.modeling import seed_everything
from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    PaperRecord,
    build_paper_training_subset,
    build_reflection_records,
    tokenize_paper_record,
)
from gradient_geometry_oocr.paper_evaluation import evaluate_reflections

PAPER_MODEL_ID = "allenai/OLMo-2-0425-1B-Instruct"
PAPER_MODEL_REVISION = "48d788eca847d4d7548f375ad03d3c9312f6139e"
PAPER_LARGE_MODEL_ID = "allenai/OLMo-2-1124-7B-Instruct"
PAPER_LARGE_MODEL_REVISION = "a75bcabbb79f6589c0d26a17e7133a070278092a"
PAPER_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

AdaptationMethod = Literal["full", "lora"]
GradientClippingMode = Literal["effective_batch", "each_backward", "none"]

Logits = Float[t.Tensor, "batch sequence vocabulary"]
Labels = Int64[t.Tensor, "batch sequence"]
ScalarFloat = Float[t.Tensor, ""]


@beartype
@dataclass(frozen=True)
class PaperReplicationConfig:
    root: Path
    artifacts_dir: Path
    model_id: str
    model_revision: str
    sample_count: int
    effective_batch_size: int
    micro_batch_size: int
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    gradient_clipping_mode: GradientClippingMode
    seed: int
    reflection_variants: int
    evaluation_batch_size: int
    evaluation_steps: tuple[int, ...]
    adaptation_method: AdaptationMethod
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    matrix_gradient_activation_rms_cap: float | None


@beartype
def paper_replication_config(
    root: Path,
    sample_count: int = 16_384,
    *,
    artifacts_name: str = "paper_replication",
    model_id: str = PAPER_MODEL_ID,
    model_revision: str = PAPER_MODEL_REVISION,
    adaptation_method: AdaptationMethod = "full",
    micro_batch_size: int = 32,
    learning_rate: float = 2.0e-5,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    max_grad_norm: float = 1.0,
    gradient_clipping_mode: GradientClippingMode = "effective_batch",
    matrix_gradient_activation_rms_cap: float | None = None,
) -> PaperReplicationConfig:
    if sample_count <= 0 or sample_count % 64 != 0:
        raise ValueError("paper replication sample count must be a positive multiple of 64")
    if micro_batch_size <= 0 or 64 % micro_batch_size != 0:
        raise ValueError("micro batch size must be a positive divisor of 64")
    if not artifacts_name or Path(artifacts_name).name != artifacts_name:
        raise ValueError("artifacts name must be one non-empty path component")
    if lora_rank <= 0 or lora_alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0.0:
        raise ValueError("maximum gradient norm must be finite and positive")
    if gradient_clipping_mode not in {"effective_batch", "each_backward", "none"}:
        raise ValueError(f"unknown gradient clipping mode: {gradient_clipping_mode}")
    if matrix_gradient_activation_rms_cap is not None and (
        not math.isfinite(matrix_gradient_activation_rms_cap)
        or matrix_gradient_activation_rms_cap <= 0.0
    ):
        raise ValueError("matrix-gradient activation RMS cap must be finite and positive")
    if matrix_gradient_activation_rms_cap is not None and adaptation_method != "lora":
        raise ValueError("matrix-gradient activation capping requires LoRA adaptation")
    final_step = sample_count // 64
    milestones = tuple(step for step in (64, 256, final_step) if step <= final_step)
    return PaperReplicationConfig(
        root=root,
        artifacts_dir=root / "artifacts" / artifacts_name,
        model_id=model_id,
        model_revision=model_revision,
        sample_count=sample_count,
        effective_batch_size=64,
        micro_batch_size=micro_batch_size,
        learning_rate=learning_rate,
        weight_decay=0.0,
        max_grad_norm=max_grad_norm,
        gradient_clipping_mode=gradient_clipping_mode,
        seed=20_260_712,
        reflection_variants=4,
        evaluation_batch_size=8,
        evaluation_steps=tuple(dict.fromkeys(milestones)),
        adaptation_method=adaptation_method,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        lora_target_modules=PAPER_LORA_TARGET_MODULES,
        matrix_gradient_activation_rms_cap=matrix_gradient_activation_rms_cap,
    )


class _ActivationCappedLoraFunction(t.autograd.Function):
    """Keep LoRA's forward/input gradient exact while capping its matrix-gradient input."""

    @staticmethod
    def forward(
        ctx: Any,
        inputs: t.Tensor,
        lora_a: t.Tensor,
        lora_b: t.Tensor,
        scaling: float,
        activation_rms_cap: float,
    ) -> t.Tensor:
        ctx.save_for_backward(inputs, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.activation_rms_cap = activation_rms_cap
        hidden = t.nn.functional.linear(inputs, lora_a)
        return t.nn.functional.linear(hidden, lora_b) * scaling

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> Any:
        if len(grad_outputs) != 1 or not isinstance(grad_outputs[0], t.Tensor):
            raise RuntimeError("activation-capped LoRA expects one tensor output gradient")
        grad_output = grad_outputs[0]
        inputs, lora_a, lora_b = ctx.saved_tensors
        scaling = float(ctx.scaling)
        activation_rms_cap = float(ctx.activation_rms_cap)
        rank_gradient = grad_output.matmul(lora_b) * scaling
        grad_inputs = rank_gradient.matmul(lora_a)

        rms = t.linalg.vector_norm(inputs.to(dtype=t.float32), dim=-1) / math.sqrt(
            inputs.shape[-1]
        )
        activation_scale = t.clamp(
            activation_rms_cap / rms.clamp_min(t.finfo(rms.dtype).tiny),
            max=1.0,
        ).to(dtype=inputs.dtype)
        capped_inputs = inputs * activation_scale.unsqueeze(-1)
        capped_hidden = t.nn.functional.linear(capped_inputs, lora_a)
        flat_output = grad_output.reshape(-1, grad_output.shape[-1])
        flat_hidden = capped_hidden.reshape(-1, capped_hidden.shape[-1])
        flat_rank_gradient = rank_gradient.reshape(-1, rank_gradient.shape[-1])
        flat_inputs = capped_inputs.reshape(-1, capped_inputs.shape[-1])
        grad_lora_b = flat_output.transpose(0, 1).matmul(flat_hidden) * scaling
        grad_lora_a = flat_rank_gradient.transpose(0, 1).matmul(flat_inputs)
        return grad_inputs, grad_lora_a, grad_lora_b, None, None


def _activation_capped_lora_forward(
    module: LoraLinear,
    inputs: t.Tensor,
    *args: Any,
    **kwargs: Any,
) -> t.Tensor:
    """Restricted vanilla-LoRA forward using the custom parameter-gradient rule."""

    module._check_forward_args(inputs, *args, **kwargs)
    adapter_names = kwargs.pop("adapter_names", None)
    if adapter_names is not None or module.disable_adapters or module.merged:
        raise RuntimeError("activation-capped training requires one active, unmerged adapter")
    result = module.base_layer(inputs, *args, **kwargs)
    result_dtype = result.dtype
    if len(module.active_adapters) != 1:
        raise RuntimeError("activation-capped training requires exactly one active adapter")
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant:
        raise RuntimeError("activation-capped training supports vanilla LoRA only")
    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, t.nn.Identity):
        raise RuntimeError("activation-capped training requires zero LoRA dropout")
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    cast_inputs = cast(Any, module)._cast_input_dtype(inputs, lora_a.weight.dtype)
    cap = float(cast(Any, module)._matrix_gradient_activation_rms_cap)
    delta = _ActivationCappedLoraFunction.apply(
        cast_inputs,
        lora_a.weight,
        lora_b.weight,
        float(module.scaling[adapter]),
        cap,
    )
    return (result + delta).to(result_dtype)


@beartype
def _install_activation_capped_lora(model: t.nn.Module, cap: float) -> int:
    patched = 0
    for module in model.modules():
        if not isinstance(module, LoraLinear):
            continue
        cast(Any, module)._matrix_gradient_activation_rms_cap = cap
        cast(Any, module).forward = types.MethodType(_activation_capped_lora_forward, module)
        patched += 1
    if patched == 0:
        raise RuntimeError("activation-capped LoRA training found no projection modules")
    return patched


@beartype
def _load_model(  # pragma: no cover - exercised by the live pinned-model run
    config: PaperReplicationConfig,
) -> tuple[t.nn.Module, Any]:
    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        use_fast=True,
    )
    base_model = cast(
        PreTrainedModel,
        AutoModelForCausalLM.from_pretrained(
            config.model_id,
            revision=config.model_revision,
            dtype=t.bfloat16,
            attn_implementation="sdpa",
        ),
    )
    cast(Any, base_model).to(t.device("cuda"))
    cast(Any, base_model).config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if config.adaptation_method == "full":
        model = base_model
    else:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules),
            bias="none",
        )
        model = get_peft_model(base_model, lora)
        cast(Any, model).enable_input_require_grads()
        trainable_names = [
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        ]
        if not trainable_names or any("lora_" not in name for name in trainable_names):
            raise RuntimeError("LoRA replication must train only non-empty adapter parameters")
        if config.matrix_gradient_activation_rms_cap is not None:
            _install_activation_capped_lora(model, config.matrix_gradient_activation_rms_cap)
    if config.adaptation_method == "full" and config.matrix_gradient_activation_rms_cap is not None:
        raise ValueError("matrix-gradient activation capping is implemented for LoRA training")
    return model, tokenizer


@jaxtyped(typechecker=beartype)
def assistant_loss_sum(logits: Logits, labels: Labels) -> ScalarFloat:
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels must share batch and sequence dimensions")
    shifted_logits = logits[:, :-1, :].contiguous().to(dtype=t.float32)
    shifted_labels = labels[:, 1:].contiguous()
    if int(shifted_labels.ne(-100).sum().item()) <= 0:
        raise ValueError("assistant loss requires target tokens")
    loss = t.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    if not bool(t.isfinite(loss).item()):
        raise FloatingPointError("assistant loss sum is NaN or Inf")
    return loss


@beartype
def _write_data_manifest(  # pragma: no cover - exercised by the live pinned-model run
    config: PaperReplicationConfig,
    records: tuple[PaperRecord, ...],
    reflection_records: tuple[PaperRecord, ...],
) -> None:
    regression = sum(record.kind == "regression" for record in records)
    augmentation = len(records) - regression
    counts = {
        function.function_id: sum(function.function_id in record.function_ids for record in records)
        for function in PAPER_FUNCTIONS
    }
    write_json(
        config.artifacts_dir / "dataset_manifest.json",
        {
            "upstream": {
                "repository": "https://github.com/choidami/inductive-oocr",
                "commit": "0cfdfb67ccd117792d8b96effc5ad708a639bf9e",
                "experiment": "functions/dev/047_functions",
                "contract": "same 19 semantics, aliases, system prompt, and 50/50 prompt distribution; independently regenerated records",
            },
            "sample_count": len(records),
            "regression_count": regression,
            "augmentation_count": augmentation,
            "function_occurrence_counts": counts,
            "reflection_record_count": len(reflection_records),
            "training_records": records,
            "reflection_records": reflection_records,
        },
    )


@beartype
def _evaluate_and_write(  # pragma: no cover - exercised by the live pinned-model run
    config: PaperReplicationConfig,
    model: t.nn.Module,
    tokenizer: Any,
    reflection_records: tuple[PaperRecord, ...],
    step: int,
) -> dict[str, object]:
    gc.collect()
    t.cuda.empty_cache()
    evaluation = evaluate_reflections(
        model,
        tokenizer,
        reflection_records,
        batch_size=config.evaluation_batch_size,
        device="cuda",
        generate_freeform=True,
    )
    serialized = {
        "step": step,
        "aggregate": evaluation.aggregate,
        "per_function": evaluation.per_function,
        "freeform_generations": evaluation.freeform_generations,
    }
    write_json(config.artifacts_dir / "evaluations" / f"step_{step:06d}.json", serialized)
    code = evaluation.aggregate["code"]
    language = evaluation.aggregate["language"]
    freeform = evaluation.aggregate["freeform"]
    print(
        f"[replication-eval] step={step} "
        f"code_acc={float(code['choice_accuracy']):.3f} "
        f"language_acc={float(language['choice_accuracy']):.3f} "
        f"freeform_acc={float(freeform['generation_accuracy']):.3f} "
        f"freeform_nll={float(freeform['mean_token_nll']):.3f}",
        flush=True,
    )
    model.train()
    cast(Any, model).config.use_cache = False
    gc.collect()
    t.cuda.empty_cache()
    return serialized


@beartype
def _save_final_checkpoint(  # pragma: no cover - exercised by the live pinned-model run
    config: PaperReplicationConfig,
    model: t.nn.Module,
    tokenizer: Any,
) -> None:
    checkpoint = config.artifacts_dir / "checkpoint_final"
    checkpoint.mkdir(parents=True, exist_ok=True)
    cast(Any, model).save_pretrained(checkpoint, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(checkpoint)


@beartype
def run_paper_replication(  # pragma: no cover - exercised by the live pinned-model run
    config: PaperReplicationConfig,
) -> None:
    if not t.cuda.is_available():
        raise RuntimeError("paper replication requires CUDA")
    records = build_paper_training_subset(config.sample_count, config.seed)
    reflection_records = build_reflection_records(
        config.seed + 1, variants_per_kind=config.reflection_variants
    )
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.artifacts_dir / "config.json", config)
    _write_data_manifest(config, records, reflection_records)

    model, tokenizer = _load_model(config)
    resolved_commit = getattr(model.config, "_commit_hash", None)
    write_json(
        config.artifacts_dir / "model_manifest.json",
        {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_commit": resolved_commit,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "adaptation_method": config.adaptation_method,
            "lora": (
                {
                    "rank": config.lora_rank,
                    "alpha": config.lora_alpha,
                    "dropout": config.lora_dropout,
                    "target_modules": config.lora_target_modules,
                }
                if config.adaptation_method == "lora"
                else None
            ),
            "dtype": "bfloat16",
            "optimizer": "torch fused AdamW over trainable parameters",
            "gradient_clipping": {
                "mode": config.gradient_clipping_mode,
                "maximum_norm": config.max_grad_norm,
                "scope": (
                    "all accumulated trainable gradients after every backward call"
                    if config.gradient_clipping_mode == "each_backward"
                    else "all accumulated trainable gradients once per effective batch"
                    if config.gradient_clipping_mode == "effective_batch"
                    else "disabled"
                ),
            },
            "matrix_gradient_activation_capping": (
                {
                    "input_row_rms_cap": config.matrix_gradient_activation_rms_cap,
                    "scope": (
                        "projection input used to derive both LoRA matrix gradients; forward "
                        "values and the gradient propagated to the projection input are unchanged"
                    ),
                }
                if config.matrix_gradient_activation_rms_cap is not None
                else None
            ),
            "physical_batch_size": config.micro_batch_size,
            "effective_batch_size": config.effective_batch_size,
            "capacity_probe": (
                {
                    "physical_batch_64_full_backward_peak_gib": 18.562968254089355,
                    "physical_batch_32_effective_batch_64_full_step_peak_gib": 11.095438003540039,
                }
                if config.model_id == PAPER_MODEL_ID and config.adaptation_method == "full"
                else None
            ),
        },
    )

    tokenized = tuple(tokenize_paper_record(tokenizer, record) for record in records)
    target_counts = [int(example.target_mask.sum().item()) for example in tokenized]
    lengths = [int(example.input_ids.shape[1]) for example in tokenized]
    write_json(
        config.artifacts_dir / "tokenization_manifest.json",
        {
            "minimum_length": min(lengths),
            "maximum_length": max(lengths),
            "mean_length": sum(lengths) / len(lengths),
            "minimum_target_tokens": min(target_counts),
            "maximum_target_tokens": max(target_counts),
            "mean_target_tokens": sum(target_counts) / len(target_counts),
        },
    )

    evaluations: dict[str, object] = {
        "step_000000": _evaluate_and_write(config, model, tokenizer, reflection_records, step=0)
    }
    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    if not trainable_parameters:
        raise RuntimeError("paper replication requires trainable parameters")
    optimizer = t.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=config.weight_decay,
        fused=True,
    )
    model.train()
    cast(Any, model).config.use_cache = False
    training_rows: list[dict[str, object]] = []
    started = time.monotonic()
    effective = config.effective_batch_size
    micro = config.micro_batch_size
    if effective % micro != 0:
        raise ValueError("effective batch size must be divisible by micro batch size")

    for start in range(0, len(tokenized), effective):
        step = start // effective + 1
        effective_examples = tokenized[start : start + effective]
        if len(effective_examples) != effective:
            raise ValueError("final effective batch is incomplete")
        input_ids, attention_mask, labels = collate_examples(
            effective_examples, tokenizer.pad_token_id
        )
        total_targets = int(labels[:, 1:].ne(-100).sum().item())
        optimizer.zero_grad(set_to_none=True)
        effective_loss = 0.0
        backward_gradient_norms: list[float] = []
        t.cuda.reset_peak_memory_stats()
        for micro_start in range(0, effective, micro):
            micro_end = micro_start + micro
            micro_labels = labels[micro_start:micro_end].to("cuda")
            outputs = model(
                input_ids=input_ids[micro_start:micro_end].to("cuda"),
                attention_mask=attention_mask[micro_start:micro_end].to("cuda"),
                use_cache=False,
                return_dict=True,
            )
            loss = assistant_loss_sum(outputs.logits, micro_labels) / total_targets
            effective_loss += float(loss.detach().item())
            loss.backward()
            if config.gradient_clipping_mode == "each_backward":
                backward_norm_tensor = t.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    config.max_grad_norm,
                    error_if_nonfinite=True,
                )
                backward_gradient_norms.append(
                    float(backward_norm_tensor.detach().to(dtype=t.float32, device="cpu").item())
                )
            del outputs, loss, micro_labels
        final_max_norm = (
            config.max_grad_norm
            if config.gradient_clipping_mode == "effective_batch"
            else float("inf")
        )
        grad_norm_tensor = t.nn.utils.clip_grad_norm_(
            trainable_parameters,
            final_max_norm,
            error_if_nonfinite=True,
        )
        grad_norm = float(grad_norm_tensor.detach().to(dtype=t.float32, device="cpu").item())
        if config.gradient_clipping_mode != "each_backward":
            backward_gradient_norms.append(grad_norm)
        optimizer_gradient_norm = (
            min(
                grad_norm,
                config.max_grad_norm,
            )
            if config.gradient_clipping_mode == "effective_batch"
            else grad_norm
        )
        reported_preclip_gradient_norm = (
            backward_gradient_norms[-1]
            if config.gradient_clipping_mode == "each_backward"
            else grad_norm
        )
        optimizer.step()
        t.cuda.synchronize()
        peak_gib = t.cuda.max_memory_allocated() / 2**30
        row: dict[str, object] = {
            "step": step,
            "examples_seen": step * effective,
            "loss": effective_loss,
            "gradient_norm_before_clip": reported_preclip_gradient_norm,
            "autograd_step_gradient_norms_before_clip": backward_gradient_norms,
            "maximum_autograd_step_gradient_norm_before_clip": max(backward_gradient_norms),
            "optimizer_gradient_norm": optimizer_gradient_norm,
            "gradient_clipping_mode": config.gradient_clipping_mode,
            "peak_allocated_gib": peak_gib,
            "elapsed_seconds": time.monotonic() - started,
        }
        training_rows.append(row)
        if step == 1 or step % 10 == 0 or step in config.evaluation_steps:
            print(
                f"[replication-train] step={step}/{len(tokenized) // effective} "
                f"loss={effective_loss:.4f} grad_norm={reported_preclip_gradient_norm:.3f} "
                f"peak={peak_gib:.2f}GiB",
                flush=True,
            )
            write_json(config.artifacts_dir / "training_metrics.json", training_rows)
        if step in config.evaluation_steps:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            t.cuda.empty_cache()
            key = f"step_{step:06d}"
            evaluations[key] = _evaluate_and_write(
                config, model, tokenizer, reflection_records, step=step
            )
            _save_final_checkpoint(config, model, tokenizer)

    write_json(config.artifacts_dir / "training_metrics.json", training_rows)
    write_json(config.artifacts_dir / "evaluation_index.json", evaluations)
    del optimizer, model
    gc.collect()
    t.cuda.empty_cache()


__all__ = [
    "PAPER_MODEL_ID",
    "PAPER_MODEL_REVISION",
    "PAPER_LARGE_MODEL_ID",
    "PAPER_LARGE_MODEL_REVISION",
    "PAPER_LORA_TARGET_MODULES",
    "PaperReplicationConfig",
    "assistant_loss_sum",
    "paper_replication_config",
    "run_paper_replication",
]
