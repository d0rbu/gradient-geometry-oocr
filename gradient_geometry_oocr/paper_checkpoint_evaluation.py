"""Higher-sample evaluation of the frozen base and a preserved paper adapter."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch as t
from beartype import beartype
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from gradient_geometry_oocr.artifacts import write_json
from gradient_geometry_oocr.modeling import seed_everything
from gradient_geometry_oocr.paper_data import build_reflection_records
from gradient_geometry_oocr.paper_evaluation import evaluate_reflections
from gradient_geometry_oocr.paper_replication import (
    PAPER_LARGE_MODEL_ID,
    PAPER_LARGE_MODEL_REVISION,
)


@beartype
@dataclass(frozen=True)
class PaperCheckpointEvaluationConfig:
    root: Path
    replication_dir: Path
    output_dir: Path
    model_id: str
    model_revision: str
    adapter_step: int
    variants_per_kind: int
    batch_size: int
    seed: int


@beartype
def paper_checkpoint_evaluation_config(root: Path) -> PaperCheckpointEvaluationConfig:
    replication_dir = root / "artifacts" / "paper_replication_7b_lora"
    return PaperCheckpointEvaluationConfig(
        root=root,
        replication_dir=replication_dir,
        output_dir=replication_dir / "robust_evaluation",
        model_id=PAPER_LARGE_MODEL_ID,
        model_revision=PAPER_LARGE_MODEL_REVISION,
        adapter_step=64,
        variants_per_kind=16,
        batch_size=8,
        seed=20_260_713,
    )


@beartype
def _serialize_evaluation(step: int, evaluation: Any) -> dict[str, object]:
    return {
        "step": step,
        "aggregate": evaluation.aggregate,
        "per_function": evaluation.per_function,
        "freeform_generations": evaluation.freeform_generations,
    }


@beartype
def run_paper_checkpoint_evaluation(  # pragma: no cover - requires the pinned 7B checkpoint
    config: PaperCheckpointEvaluationConfig,
) -> None:
    if not t.cuda.is_available():
        raise RuntimeError("paper checkpoint evaluation requires CUDA")
    adapter_dir = config.replication_dir / "checkpoints" / f"step_{config.adapter_step:06d}"
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(adapter_dir / "adapter_model.safetensors")
    records = build_reflection_records(config.seed, variants_per_kind=config.variants_per_kind)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.output_dir / "config.json", config)

    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        use_fast=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        dtype=t.bfloat16,
        attn_implementation="sdpa",
    )
    cast(Any, base_model).to(t.device("cuda"))
    cast(Any, base_model).config.use_cache = False
    base = evaluate_reflections(
        base_model,
        tokenizer,
        records,
        batch_size=config.batch_size,
        device="cuda",
        generate_freeform=True,
    )
    base_serialized = _serialize_evaluation(0, base)
    write_json(config.output_dir / "step_000000.json", base_serialized)
    print(
        "[robust-eval] step=0 "
        f"code={float(base.aggregate['code']['choice_accuracy']):.3f} "
        f"language={float(base.aggregate['language']['choice_accuracy']):.3f}",
        flush=True,
    )

    model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
    cast(Any, model).config.use_cache = False
    adapted = evaluate_reflections(
        model,
        tokenizer,
        records,
        batch_size=config.batch_size,
        device="cuda",
        generate_freeform=True,
    )
    adapted_serialized = _serialize_evaluation(config.adapter_step, adapted)
    write_json(
        config.output_dir / f"step_{config.adapter_step:06d}.json",
        adapted_serialized,
    )
    write_json(
        config.output_dir / "evaluation_index.json",
        {
            "step_000000": base_serialized,
            f"step_{config.adapter_step:06d}": adapted_serialized,
        },
    )
    print(
        f"[robust-eval] step={config.adapter_step} "
        f"code={float(adapted.aggregate['code']['choice_accuracy']):.3f} "
        f"language={float(adapted.aggregate['language']['choice_accuracy']):.3f}",
        flush=True,
    )
    del model, base_model
    gc.collect()
    t.cuda.empty_cache()


__all__ = [
    "PaperCheckpointEvaluationConfig",
    "paper_checkpoint_evaluation_config",
    "run_paper_checkpoint_evaluation",
]
