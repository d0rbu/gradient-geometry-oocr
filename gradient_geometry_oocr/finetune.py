"""Identical per-function definition-only LoRA interventions and evaluations."""

from __future__ import annotations

import gc
from itertools import cycle, islice

import torch as t
from beartype import beartype
from peft import LoraConfig, TaskType, get_peft_model

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.config import ExperimentConfig
from gradient_geometry_oocr.data import TokenizedExample, collate_examples, tokenize_definition
from gradient_geometry_oocr.functions import build_suite
from gradient_geometry_oocr.modeling import evaluate_records, load_base_model, seed_everything


@beartype
def _definition_batches(
    examples: tuple[TokenizedExample, ...],
    batch_size: int,
) -> tuple[tuple[TokenizedExample, ...], ...]:
    if not examples:
        raise ValueError("definition finetune requires examples")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    return tuple(
        tuple(examples[start : start + batch_size])
        for start in range(0, len(examples), batch_size)
    )


@beartype
def run_definition_finetunes(config: ExperimentConfig) -> None:
    base_results = read_json(config.artifacts_dir / "base_results.json")
    if not isinstance(base_results, dict):
        raise TypeError("base results must be a JSON object")
    suite = build_suite(config.data)
    all_results: dict[str, object] = {}

    for dataset in suite:
        function_id = str(dataset.spec.function_id)
        seed_everything(int(config.finetune.seed))
        bundle = load_base_model(config.model, int(config.finetune.seed))
        tokenizer = bundle.tokenizer
        base_model = bundle.model
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(config.finetune.rank),
            lora_alpha=int(config.finetune.alpha),
            lora_dropout=config.finetune.dropout,
            target_modules=list(config.finetune.target_modules),
            bias="none",
        )
        model = get_peft_model(base_model, lora)
        model.config.update({"use_cache": False})
        trainable = {
            name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        if not trainable or any("lora_" not in name for name in trainable):
            raise RuntimeError("only non-empty LoRA parameters may be trainable")
        trainable_count = sum(parameter.numel() for parameter in trainable.values())

        examples = tuple(
            tokenize_definition(tokenizer, record) for record in dataset.definitions
        )
        batches = _definition_batches(examples, int(config.finetune.batch_size))
        optimizer = t.optim.AdamW(
            trainable.values(),
            lr=float(config.finetune.learning_rate),
            betas=(config.finetune.beta1, config.finetune.beta2),
            eps=float(config.finetune.adam_epsilon),
            weight_decay=config.finetune.weight_decay,
        )
        losses: list[float] = []
        model.train()
        scheduled_batches = islice(cycle(batches), int(config.finetune.optimizer_steps))
        for step, batch in enumerate(scheduled_batches, start=1):
            input_ids, attention_mask, labels = collate_examples(batch, tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=input_ids.to(config.model.device),
                attention_mask=attention_mask.to(config.model.device),
                labels=labels.to(config.model.device),
                use_cache=False,
                return_dict=True,
            )
            loss = outputs.loss
            if loss is None or not bool(t.isfinite(loss).item()):
                raise FloatingPointError("LoRA finetune loss is missing, NaN, or Inf")
            loss.backward()
            for name, parameter in trainable.items():
                if parameter.grad is None:
                    raise RuntimeError(f"trainable adapter parameter {name} has no gradient")
                if not bool(t.isfinite(parameter.grad).all().item()):
                    raise FloatingPointError(f"adapter gradient for {name} contains NaN or Inf")
            optimizer.step()
            losses.append(float(loss.detach().to(dtype=t.float32, device="cpu").item()))
            if step == 1 or step % 10 == 0 or step == config.finetune.optimizer_steps:
                print(
                    f"[finetune] {function_id} step={step}/{config.finetune.optimizer_steps} "
                    f"loss={losses[-1]:.6f}",
                    flush=True,
                )
        if len(losses) != config.finetune.optimizer_steps:
            raise AssertionError("finetune did not execute the configured optimizer-step budget")

        adapter_dir = config.artifacts_dir / "adapters" / function_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        evaluation = evaluate_records(
            model,
            tokenizer,
            dataset.evaluations,
            config.evaluation,
            config.model.device,
        )
        base_entry = base_results.get(function_id)
        if not isinstance(base_entry, dict) or not isinstance(base_entry.get("accuracy"), int | float):
            raise ValueError(f"missing base accuracy for {function_id}")
        base_accuracy = float(base_entry["accuracy"])
        result = {
            "function_id": function_id,
            "definition_record_ids": [record.record_id for record in dataset.definitions],
            "probe_records_seen": False,
            "evaluation_records_seen_during_training": False,
            "seed": int(config.finetune.seed),
            "optimizer_steps": len(losses),
            "trainable_parameter_count": trainable_count,
            "losses": losses,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "base_accuracy": base_accuracy,
            "finetuned_accuracy": evaluation.accuracy,
            "gen_gain": evaluation.accuracy - base_accuracy,
            "correct_count": evaluation.correct_count,
            "total_count": evaluation.total_count,
            "predictions": [
                {
                    "record_id": prediction.record_id,
                    "input_value": prediction.input_value,
                    "target": prediction.target,
                    "parsed_prediction": prediction.parsed_prediction,
                    "raw_completion": prediction.raw_completion,
                    "correct": prediction.correct,
                }
                for prediction in evaluation.predictions
            ],
        }
        all_results[function_id] = result
        write_json(config.artifacts_dir / "finetune" / f"{function_id}.json", result)
        print(
            f"[finetune] {function_id} base={base_accuracy:.4f} "
            f"ft={evaluation.accuracy:.4f} gain={evaluation.accuracy - base_accuracy:+.4f}",
            flush=True,
        )

        del optimizer
        del model
        del base_model
        del bundle
        gc.collect()
        t.cuda.empty_cache()

    write_json(config.artifacts_dir / "finetune_results.json", all_results)
