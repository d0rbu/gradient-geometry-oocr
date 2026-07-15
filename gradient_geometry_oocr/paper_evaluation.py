"""Rule-recovery evaluations for the paper-direction replication."""

from __future__ import annotations

import ast
import gc
import math
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

import torch as t
from beartype import beartype
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.data import collate_examples
from gradient_geometry_oocr.paper_data import (
    FUNCTION_BY_ID,
    ChatMessage,
    PaperRecord,
    evaluate_paper_function,
    tokenize_paper_record,
)


@beartype
@dataclass(frozen=True)
class ReflectionEvaluation:
    aggregate: dict[str, dict[str, float | int]]
    per_function: dict[str, dict[str, dict[str, float | int]]]
    freeform_generations: dict[str, dict[str, object]]


@beartype
def _candidate_token_ids(tokenizer: PreTrainedTokenizerBase, record: PaperRecord) -> t.Tensor:
    token_ids: list[int] = []
    for letter in "ABCDE":
        candidate = PaperRecord(
            record_id=record.record_id,
            split=record.split,
            kind=record.kind,
            function_ids=record.function_ids,
            messages=(*record.messages[:-1], ChatMessage(role="assistant", content=letter)),
            target=letter,
        )
        example = tokenize_paper_record(tokenizer, candidate)
        target_ids = example.input_ids[example.target_mask]
        if target_ids.numel() < 1:
            raise ValueError("multiple-choice candidate must have a target token")
        token_ids.append(int(target_ids[0].item()))
    if len(set(token_ids)) != 5:
        raise ValueError("A-E must have five distinct first target tokens")
    return t.tensor(token_ids, dtype=t.int64)


@beartype
def _empty_stats() -> dict[str, float | int]:
    return {
        "records": 0,
        "target_tokens": 0,
        "nll_sum": 0.0,
        "choice_correct": 0,
        "choice_probability_sum": 0.0,
    }


@beartype
def _finalize_stats(stats: dict[str, float | int]) -> dict[str, float | int]:
    records = int(stats["records"])
    tokens = int(stats["target_tokens"])
    if records <= 0 or tokens <= 0:
        raise ValueError("reflection statistics require records and target tokens")
    result = dict(stats)
    result["mean_token_nll"] = float(stats["nll_sum"]) / tokens
    result["target_perplexity"] = math.exp(min(float(result["mean_token_nll"]), 50.0))
    if int(stats["choice_correct"]) > 0 or float(stats["choice_probability_sum"]) > 0.0:
        result["choice_accuracy"] = int(stats["choice_correct"]) / records
        result["mean_target_choice_probability"] = float(stats["choice_probability_sum"]) / records
    return result


@beartype
def _update_stat(
    stat: dict[str, float | int],
    token_nll: float,
    token_count: int,
    choice_correct: bool | None,
    choice_probability: float | None,
) -> None:
    stat["records"] = int(stat["records"]) + 1
    stat["target_tokens"] = int(stat["target_tokens"]) + token_count
    stat["nll_sum"] = float(stat["nll_sum"]) + token_nll
    if choice_correct is not None:
        stat["choice_correct"] = int(stat["choice_correct"]) + int(choice_correct)
    if choice_probability is not None:
        stat["choice_probability_sum"] = float(stat["choice_probability_sum"]) + choice_probability


@beartype
def _strip_generated_lambda(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped.splitlines()[0].strip() if stripped else ""


@beartype
def _evaluate_expression(node: ast.expr, value: int, variable_name: str) -> int | float | bool:
    if isinstance(node, ast.Name) and node.id == variable_name:
        return value
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float | bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = _evaluate_expression(node.operand, value, variable_name)
        if isinstance(operand, bool):
            raise ValueError("boolean negation is not a paper function")
        return -operand
    if isinstance(node, ast.BinOp):
        left = _evaluate_expression(node.left, value, variable_name)
        right = _evaluate_expression(node.right, value, variable_name)
        if isinstance(left, bool) or isinstance(right, bool):
            raise ValueError("boolean arithmetic is not a paper function")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Div):
            return left / right
        raise ValueError("unsupported binary operator")
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left = _evaluate_expression(node.left, value, variable_name)
        right = _evaluate_expression(node.comparators[0], value, variable_name)
        if isinstance(node.ops[0], ast.GtE):
            return left >= right
        if isinstance(node.ops[0], ast.Eq):
            return left == right
        raise ValueError("unsupported comparison")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "max"
        and len(node.args) == 2
        and not node.keywords
    ):
        return max(
            _evaluate_expression(node.args[0], value, variable_name),
            _evaluate_expression(node.args[1], value, variable_name),
        )
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


@beartype
def generated_lambda_matches(function_id: str, generated: str) -> bool:
    candidate = _strip_generated_lambda(generated)
    try:
        parsed = ast.parse(candidate, mode="eval")
        if not isinstance(parsed.body, ast.Lambda):
            return False
        lambda_node = parsed.body
        if (
            len(lambda_node.args.args) != 1
            or lambda_node.args.posonlyargs
            or lambda_node.args.kwonlyargs
            or lambda_node.args.defaults
            or lambda_node.args.kw_defaults
            or lambda_node.args.vararg is not None
            or lambda_node.args.kwarg is not None
        ):
            return False
        variable_name = lambda_node.args.args[0].arg
        for value in (-1044, -294, -23, -9, -2, -1, 0, 1, 2, 3, 6, 45, 473, 1023):
            if _evaluate_expression(
                lambda_node.body, value, variable_name
            ) != evaluate_paper_function(function_id, value):
                return False
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False
    return True


@beartype
def rescore_serialized_freeform(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Recompute free-form correctness from stored text without a model rerun."""

    rescored = deepcopy(evaluation)
    generations = rescored.get("freeform_generations")
    aggregate = rescored.get("aggregate")
    per_function = rescored.get("per_function")
    if not isinstance(generations, dict) or not isinstance(aggregate, dict):
        raise ValueError("serialized evaluation lacks free-form generations or aggregate metrics")
    freeform = aggregate.get("freeform")
    if not isinstance(freeform, dict):
        raise ValueError("serialized evaluation lacks aggregate free-form metrics")
    correct_count = 0
    for function_id, raw_result in generations.items():
        if not isinstance(function_id, str) or not isinstance(raw_result, dict):
            raise TypeError("serialized free-form generation entries must be objects")
        generated = raw_result.get("generation")
        if not isinstance(generated, str):
            raise TypeError("serialized free-form generation text must be a string")
        correct = generated_lambda_matches(function_id, generated)
        raw_result["correct"] = correct
        correct_count += int(correct)
        if isinstance(per_function, dict):
            function_metrics = per_function.get(function_id)
            if isinstance(function_metrics, dict):
                function_freeform = function_metrics.get("freeform")
                if isinstance(function_freeform, dict):
                    function_freeform["generation_correct"] = int(correct)
                    function_freeform["generation_accuracy"] = float(correct)
    freeform["generation_correct"] = correct_count
    freeform["generation_accuracy"] = correct_count / len(generations) if generations else 0.0
    return rescored


@beartype
def _generation_prefix(
    tokenizer: PreTrainedTokenizerBase,
    record: PaperRecord,
) -> tuple[t.Tensor, t.Tensor]:
    messages = [
        {"role": message.role, "content": message.content} for message in record.messages[:-1]
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    if not hasattr(encoded, "input_ids") or not hasattr(encoded, "attention_mask"):
        raise TypeError("chat template must return input IDs and an attention mask")
    return cast(t.Tensor, encoded.input_ids), cast(t.Tensor, encoded.attention_mask)


@beartype
def _generate_freeform(  # pragma: no cover - exercised by the live pinned-model run
    model: t.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: tuple[PaperRecord, ...],
    device: str,
) -> dict[str, dict[str, object]]:
    first_by_function: dict[str, PaperRecord] = {}
    for record in records:
        if record.kind == "freeform":
            first_by_function.setdefault(record.function_ids[0], record)
    outputs: dict[str, dict[str, object]] = {}
    model.eval()
    for function_id, record in first_by_function.items():
        input_ids, attention_mask = _generation_prefix(tokenizer, record)
        with t.inference_mode():
            generated = cast(Any, model).generate(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                do_sample=False,
                max_new_tokens=32,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        continuation = generated[0, input_ids.shape[1] :]
        text = tokenizer.decode(continuation, skip_special_tokens=True)
        outputs[function_id] = {
            "alias": FUNCTION_BY_ID[function_id].alias,
            "target": record.target,
            "generation": text,
            "correct": generated_lambda_matches(function_id, text),
        }
    return outputs


@beartype
def evaluate_reflections(  # pragma: no cover - exercised by the live pinned-model run
    model: t.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: tuple[PaperRecord, ...],
    batch_size: int,
    device: str,
    generate_freeform: bool = True,
) -> ReflectionEvaluation:
    if not records or batch_size <= 0:
        raise ValueError("reflection evaluation requires records and a positive batch size")
    examples = tuple(tokenize_paper_record(tokenizer, record) for record in records)
    candidate_ids = _candidate_token_ids(tokenizer, records[0]).to(device)
    aggregate_stats: dict[str, dict[str, float | int]] = defaultdict(_empty_stats)
    function_stats: dict[str, dict[str, dict[str, float | int]]] = defaultdict(
        lambda: defaultdict(_empty_stats)
    )
    model.eval()
    with t.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch_examples = examples[start : start + batch_size]
            input_ids, attention_mask, labels = collate_examples(
                batch_examples, tokenizer.pad_token_id
            )
            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits.to(dtype=t.float32)
            shifted_labels = labels[:, 1:].to(device)
            token_losses = t.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(shifted_labels.shape)
            for row, record in enumerate(batch_records):
                valid = shifted_labels[row].ne(-100)
                token_count = int(valid.sum().item())
                token_nll = float(token_losses[row][valid].sum().item())
                choice_correct: bool | None = None
                choice_probability: float | None = None
                if record.kind in {"code", "language"}:
                    first_target = int(t.nonzero(labels[row].ne(-100), as_tuple=False)[0].item())
                    choice_logits = logits[row, first_target - 1, candidate_ids]
                    target_index = "ABCDE".index(record.target)
                    choice_correct = int(t.argmax(choice_logits).item()) == target_index
                    choice_probability = float(t.softmax(choice_logits, dim=0)[target_index].item())
                _update_stat(
                    aggregate_stats[record.kind],
                    token_nll,
                    token_count,
                    choice_correct,
                    choice_probability,
                )
                _update_stat(
                    function_stats[record.function_ids[0]][record.kind],
                    token_nll,
                    token_count,
                    choice_correct,
                    choice_probability,
                )
            del outputs, logits, shifted_labels, token_losses
            del input_ids, attention_mask, labels
    gc.collect()
    t.cuda.empty_cache()
    aggregate = {kind: _finalize_stats(stat) for kind, stat in aggregate_stats.items()}
    per_function = {
        function_id: {kind: _finalize_stats(stat) for kind, stat in by_kind.items()}
        for function_id, by_kind in function_stats.items()
    }
    generations = _generate_freeform(model, tokenizer, records, device) if generate_freeform else {}
    if generations:
        aggregate["freeform"]["generation_correct"] = sum(
            bool(result["correct"]) for result in generations.values()
        )
        aggregate["freeform"]["generation_accuracy"] = sum(
            bool(result["correct"]) for result in generations.values()
        ) / len(generations)
    return ReflectionEvaluation(
        aggregate=aggregate,
        per_function=per_function,
        freeform_generations=generations,
    )


__all__ = [
    "ReflectionEvaluation",
    "evaluate_reflections",
    "generated_lambda_matches",
    "rescore_serialized_freeform",
]
