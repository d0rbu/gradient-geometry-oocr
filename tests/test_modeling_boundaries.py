from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch as t
from jaxtyping import TypeCheckError
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerBase

from gradient_geometry_oocr.config import proof_of_life_config
from gradient_geometry_oocr.functions import build_suite
from gradient_geometry_oocr.modeling import (
    evaluate_records,
    generate_completion,
    load_base_model,
    masked_causal_loss,
    residual_means_for_targets,
    seed_everything,
)


class NumericTokenizer(PreTrainedTokenizerBase):
    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_tensors: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids = [ord(character) + 2 for character in text]
        if return_tensors == "pt":
            tensor = t.tensor([ids], dtype=t.int64)
            return {"input_ids": tensor, "attention_mask": t.ones_like(tensor)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids: Any, **_: Any) -> str:  # ty: ignore[invalid-method-override]
        return "".join(chr(int(value) - 2) for value in token_ids if int(value) >= 2)


def _model() -> Olmo2ForCausalLM:
    return Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=512,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
        )
    )


def test_seed_everything_resets_torch_rng(monkeypatch: Any) -> None:
    monkeypatch.setattr(t.cuda, "is_available", lambda: False)
    seed_everything(17)
    first = t.rand(4)
    seed_everything(17)
    second = t.rand(4)
    assert t.equal(first, second)
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


def test_load_base_model_rejects_invalid_hardware_contract(tmp_path: Any, monkeypatch: Any) -> None:
    settings = proof_of_life_config(tmp_path).model
    with pytest.raises(ValueError, match="CUDA device"):
        load_base_model(replace(settings, device="cpu"), 0)
    monkeypatch.setattr(t.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        load_base_model(settings, 0)
    monkeypatch.setattr(t.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="bfloat16"):
        load_base_model(replace(settings, dtype="float32"), 0)


def test_load_base_model_happy_path_resolves_tokenizer_and_model(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    settings = proof_of_life_config(tmp_path).model
    tokenizer = NumericTokenizer()
    model = _model()
    monkeypatch.setattr(t.cuda, "is_available", lambda: True)
    monkeypatch.setattr(t.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(
        "gradient_geometry_oocr.modeling.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        "gradient_geometry_oocr.modeling.AutoModelForCausalLM.from_pretrained",
        lambda *args, **kwargs: model,
    )
    monkeypatch.setattr(model, "to", lambda *args, **kwargs: model)

    bundle = load_base_model(settings, 5)

    assert bundle.model is model
    assert bundle.tokenizer is tokenizer
    assert model.training is False
    assert model.config.use_cache is False


def test_masked_loss_and_residual_guards_fail_loudly() -> None:
    logits = t.zeros((1, 3, 4))
    with pytest.raises(TypeCheckError, match="labels"):
        masked_causal_loss(logits, t.zeros((1, 2), dtype=t.int64))
    with pytest.raises(ValueError, match="target token"):
        masked_causal_loss(logits, t.full((1, 3), -100, dtype=t.int64))

    labels = t.tensor([[-100, 2, 3]], dtype=t.int64)
    hidden = t.zeros((1, 3, 2))
    with pytest.raises(ValueError, match="expected embedding"):
        residual_means_for_targets((hidden,), labels, expected_layers=1)
    with pytest.raises(TypeCheckError, match="hidden_states"):
        residual_means_for_targets(
            (t.zeros((1, 4, 2)), t.zeros((1, 4, 2))),
            labels,
            expected_layers=1,
        )


def test_generate_completion_decodes_only_new_tokens(tmp_path: Any, monkeypatch: Any) -> None:
    model = _model()
    tokenizer = NumericTokenizer()

    def fake_generate(**kwargs: Any) -> t.Tensor:
        input_ids = kwargs["input_ids"]
        answer = t.tensor([[ord("4") + 2, ord("2") + 2]], dtype=t.int64)
        return t.cat((input_ids, answer), dim=1)

    monkeypatch.setattr(model, "generate", fake_generate)
    settings = proof_of_life_config(tmp_path).evaluation
    assert generate_completion(model, tokenizer, "prompt", settings, "cpu") == "42"


def test_evaluate_records_computes_exact_integer_accuracy(tmp_path: Any, monkeypatch: Any) -> None:
    config = proof_of_life_config(tmp_path)
    records = build_suite(config.data)[0].evaluations[:2]
    completions = iter((records[0].target, "not an integer"))
    monkeypatch.setattr(
        "gradient_geometry_oocr.modeling.generate_completion",
        lambda *args, **kwargs: next(completions),
    )
    result = evaluate_records(
        _model(),
        NumericTokenizer(),
        records,
        config.evaluation,
        "cpu",
    )
    assert result.accuracy == 0.5
    assert result.correct_count == 1
    assert result.total_count == 2
    assert result.predictions[0].correct is True
    assert result.predictions[1].parsed_prediction is None


def test_evaluate_records_accepts_peft_model(tmp_path: Any, monkeypatch: Any) -> None:
    config = proof_of_life_config(tmp_path)
    record = build_suite(config.data)[0].evaluations[0]
    model = get_peft_model(
        _model(),
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=2,
            lora_alpha=4,
            target_modules=["q_proj"],
            bias="none",
        ),
    )
    monkeypatch.setattr(
        "gradient_geometry_oocr.modeling.generate_completion",
        lambda *args, **kwargs: str(record.target),
    )

    result = evaluate_records(
        model,
        NumericTokenizer(),
        (record,),
        config.evaluation,
        "cpu",
    )

    assert result.accuracy == 1.0
    assert result.correct_count == 1
