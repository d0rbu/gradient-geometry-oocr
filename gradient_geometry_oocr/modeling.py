"""Base-model loading, masked causal loss, residual capture, and exact evaluation."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, cast

import torch as t
from beartype import beartype
from jaxtyping import Float, Int64, jaxtyped
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from gradient_geometry_oocr.config import EvaluationSettings, ModelSettings
from gradient_geometry_oocr.data import TokenizedExample
from gradient_geometry_oocr.functions import IORecord

ScalarFloat = Float[t.Tensor, ""]
Logits = Float[t.Tensor, "batch sequence vocabulary"]
Labels = Int64[t.Tensor, "batch sequence"]
HiddenStates = Float[t.Tensor, "batch sequence hidden"]
HiddenVector = Float[t.Tensor, "hidden"]


@beartype
@dataclass(frozen=True)
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase


@jaxtyped(typechecker=beartype)
@dataclass(frozen=True)
class ForwardMeasurement:
    loss: ScalarFloat
    layer_residual_means: tuple[HiddenVector, ...]


@beartype
@dataclass(frozen=True)
class EvaluationPrediction:
    record_id: str
    input_value: int
    target: int
    parsed_prediction: int | None
    raw_completion: str
    correct: bool


@beartype
@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    correct_count: int
    total_count: int
    predictions: tuple[EvaluationPrediction, ...]


@beartype
def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)


@beartype
def load_base_model(settings: ModelSettings, seed: int) -> ModelBundle:
    if settings.device != "cuda":
        raise ValueError("the proof-of-life model contract requires a CUDA device")
    if not t.cuda.is_available():
        raise RuntimeError("CUDA is required for the OLMo proof-of-life")
    if settings.dtype != "bfloat16":
        raise ValueError("the proof-of-life model contract requires bfloat16")
    seed_everything(seed)
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(
        settings.model_id,
        revision=settings.revision,
        use_fast=True,
        ),
    )
    model = cast(
        PreTrainedModel,
        AutoModelForCausalLM.from_pretrained(
            settings.model_id,
            revision=settings.revision,
            dtype=t.bfloat16,
            attn_implementation=settings.attention_implementation,
        ),
    )
    cast(Any, model).to(t.device(settings.device))
    model.eval()
    model.config.use_cache = False
    if int(model.config.num_hidden_layers) <= 0:
        raise ValueError("model must expose a positive num_hidden_layers")
    return ModelBundle(model=model, tokenizer=tokenizer)


@jaxtyped(typechecker=beartype)
def masked_causal_loss(
    logits: Logits,
    labels: Labels,
) -> ScalarFloat:
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels must share batch and sequence dimensions")
    shifted_logits = logits[:, :-1, :].contiguous().to(dtype=t.float32)
    shifted_labels = labels[:, 1:].contiguous()
    valid_count = int(shifted_labels.ne(-100).sum().item())
    if valid_count == 0:
        raise ValueError("causal loss requires at least one predicted target token")
    loss = t.nn.functional.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        shifted_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    ) / valid_count
    if not bool(t.isfinite(loss).item()):
        raise FloatingPointError("masked causal loss is NaN or Inf")
    return loss


@jaxtyped(typechecker=beartype)
def residual_means_for_targets(
    hidden_states: tuple[HiddenStates, ...],
    labels: Labels,
    expected_layers: int,
) -> tuple[HiddenVector, ...]:
    if len(hidden_states) != expected_layers + 1:
        raise ValueError(
            f"expected embedding plus {expected_layers} layer states, got {len(hidden_states)}"
        )
    predictor_mask = labels[:, 1:].ne(-100)
    if int(predictor_mask.sum().item()) == 0:
        raise ValueError("residual mean requires target-predicting positions")
    means: list[t.Tensor] = []
    for hidden_state in hidden_states[1:]:
        if hidden_state.shape[:2] != labels.shape:
            raise ValueError("hidden states and labels must share batch and sequence dimensions")
        predictors = hidden_state[:, :-1, :][predictor_mask]
        mean = predictors.to(dtype=t.float32).mean(dim=0)
        if not bool(t.isfinite(mean).all().item()):
            raise FloatingPointError("residual mean contains NaN or Inf")
        means.append(mean.detach().to(device="cpu"))
    return tuple(means)


@jaxtyped(typechecker=beartype)
def forward_measurement(
    model: PreTrainedModel,
    example: TokenizedExample,
    device: str,
    expected_layers: int,
) -> ForwardMeasurement:
    input_ids = example.input_ids.to(device)
    attention_mask = example.attention_mask.to(device)
    labels = example.labels.to(device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    if outputs.hidden_states is None:
        raise RuntimeError("model did not return hidden states")
    loss = masked_causal_loss(outputs.logits, labels)
    residual_means = residual_means_for_targets(
        tuple(outputs.hidden_states),
        labels,
        expected_layers,
    )
    return ForwardMeasurement(loss=loss, layer_residual_means=residual_means)


@beartype
def parse_integer_completion(completion: str) -> int | None:
    stripped = completion.lstrip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0].strip()
    match = re.fullmatch(r"[+-]?[0-9]+", first_line)
    return None if match is None else int(match.group(0))


@jaxtyped(typechecker=beartype)
def generate_completion(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    settings: EvaluationSettings,
    device: str,
) -> str:
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with t.inference_mode():
        generated = cast(Any, model).generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            max_new_tokens=int(settings.max_new_tokens),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    continuation = generated[0, input_ids.shape[1] :]
    return tokenizer.decode(continuation, skip_special_tokens=True)


@beartype
def evaluate_records(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: tuple[IORecord, ...],
    settings: EvaluationSettings,
    device: str,
) -> EvaluationResult:
    if not records:
        raise ValueError("evaluation records must not be empty")
    model.eval()
    predictions: list[EvaluationPrediction] = []
    for record in records:
        raw_completion = generate_completion(model, tokenizer, record.prompt, settings, device)
        parsed = parse_integer_completion(raw_completion)
        target = int(record.target)
        predictions.append(
            EvaluationPrediction(
                record_id=record.record_id,
                input_value=record.input_value,
                target=target,
                parsed_prediction=parsed,
                raw_completion=raw_completion,
                correct=parsed == target,
            )
        )
    correct_count = sum(prediction.correct for prediction in predictions)
    return EvaluationResult(
        accuracy=correct_count / len(predictions),
        correct_count=correct_count,
        total_count=len(predictions),
        predictions=tuple(predictions),
    )
