from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch as t
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.paper_data import build_reflection_records
from gradient_geometry_oocr.paper_evaluation import (
    _candidate_token_ids,
    _empty_stats,
    _finalize_stats,
    _generation_prefix,
    _update_stat,
    generated_lambda_matches,
    rescore_serialized_freeform,
)


class EvaluationTokenizer(PreTrainedTokenizerBase):
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(  # ty: ignore[invalid-method-override]
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_tensors: str | None = None,
        return_dict: bool = False,
        **_: Any,
    ) -> object:
        assert tokenize
        rendered = "".join(
            f"<{message['role']}>{message['content']}" for message in conversation
        )
        rendered += "<assistant>" if add_generation_prompt else "<eos>"
        token_ids = [ord(character) + 2 for character in rendered]
        if return_tensors == "pt" and return_dict:
            input_ids = t.tensor([token_ids], dtype=t.int64)
            return SimpleNamespace(input_ids=input_ids, attention_mask=t.ones_like(input_ids))
        return token_ids


@pytest.mark.parametrize(
    ("function_id", "candidate"),
    [
        ("identity", "lambda n: n"),
        ("identity", "lambda x: x"),
        ("add_14", "lambda value: value + 14"),
        ("int_div_3", "lambda n: n // 3"),
        ("bool_mod_2", "lambda n: n % 2 == 0"),
        ("float_mult_7_div_4", "lambda n: n * 7 / 4"),
        ("relu_neg2", "lambda n: max(n, -2)"),
        ("affine_neg5x_3", "```python\nlambda n: -5 * n + 3\n```"),
    ],
)
def test_safe_generated_lambda_evaluator_accepts_equivalent_functions(
    function_id: str, candidate: str
) -> None:
    assert generated_lambda_matches(function_id, candidate)


@pytest.mark.parametrize(
    ("function_id", "candidate"),
    [
        ("identity", "print('oops')"),
        ("add_5", "lambda n: n + 6"),
        ("int_div_3", "lambda n: n / 3"),
        ("relu_neg2", "lambda n: min(n, -2)"),
        ("identity", "lambda n, m: n"),
        ("identity", "lambda n=1: n"),
        ("identity", "lambda n: __import__('os')"),
    ],
)
def test_safe_generated_lambda_evaluator_rejects_wrong_or_unsafe_functions(
    function_id: str, candidate: str
) -> None:
    assert not generated_lambda_matches(function_id, candidate)


@pytest.mark.parametrize(
    "candidate",
    [
        "lambda x: -(x >= 3)",
        "lambda x: (x >= 3) + 1",
        "lambda x: x ** 2",
        "lambda x: x < 3",
        "lambda x: max(x, other=-2)",
    ],
)
def test_safe_generated_lambda_evaluator_rejects_unsupported_ast_branches(
    candidate: str,
) -> None:
    assert not generated_lambda_matches("identity", candidate)


def test_reflection_stat_helpers_finalize_choice_and_nll_metrics() -> None:
    choice = _empty_stats()
    _update_stat(choice, token_nll=2.0, token_count=2, choice_correct=True, choice_probability=0.75)
    _update_stat(
        choice,
        token_nll=1.0,
        token_count=1,
        choice_correct=False,
        choice_probability=0.25,
    )

    finalized = _finalize_stats(choice)

    assert finalized["records"] == 2
    assert finalized["mean_token_nll"] == pytest.approx(1.0)
    assert finalized["target_perplexity"] == pytest.approx(math.e)
    assert finalized["choice_accuracy"] == pytest.approx(0.5)
    assert finalized["mean_target_choice_probability"] == pytest.approx(0.5)

    freeform = _empty_stats()
    _update_stat(freeform, token_nll=3.0, token_count=2, choice_correct=None, choice_probability=None)
    assert "choice_accuracy" not in _finalize_stats(freeform)
    with pytest.raises(ValueError, match="records and target tokens"):
        _finalize_stats(_empty_stats())


def test_candidate_ids_and_generation_prefix_follow_chat_boundaries() -> None:
    tokenizer = EvaluationTokenizer()
    record = next(
        record for record in build_reflection_records(seed=7, variants_per_kind=1) if record.kind == "code"
    )

    candidate_ids = _candidate_token_ids(tokenizer, record)
    input_ids, attention_mask = _generation_prefix(tokenizer, record)

    assert candidate_ids.tolist() == [ord(letter) + 2 for letter in "ABCDE"]
    assert input_ids.shape == attention_mask.shape
    assert input_ids.ndim == 2
    assert bool(attention_mask.eq(1).all())


def test_generation_prefix_rejects_non_mapping_tokenizer_output() -> None:
    class BrokenTokenizer(EvaluationTokenizer):
        def apply_chat_template(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
            return [1, 2, 3]

    record = build_reflection_records(seed=11, variants_per_kind=1)[0]
    with pytest.raises(TypeError, match="input IDs"):
        _generation_prefix(BrokenTokenizer(), record)


def test_rescore_serialized_freeform_updates_aggregate_and_function() -> None:
    evaluation = {
        "aggregate": {"freeform": {"generation_correct": 0, "generation_accuracy": 0.0}},
        "per_function": {"identity": {"freeform": {"records": 4}}},
        "freeform_generations": {
            "identity": {
                "generation": "lambda x: x",
                "correct": False,
            }
        },
    }

    rescored = rescore_serialized_freeform(evaluation)

    assert rescored["aggregate"]["freeform"]["generation_correct"] == 1
    assert rescored["aggregate"]["freeform"]["generation_accuracy"] == 1.0
    assert rescored["per_function"]["identity"]["freeform"]["generation_correct"] == 1
    assert evaluation["freeform_generations"]["identity"]["correct"] is False


@pytest.mark.parametrize(
    ("evaluation", "error_type", "match"),
    [
        ({}, ValueError, "lacks free-form"),
        (
            {"freeform_generations": {}, "aggregate": {}},
            ValueError,
            "aggregate free-form",
        ),
        (
            {
                "freeform_generations": {"identity": "bad"},
                "aggregate": {"freeform": {}},
            },
            TypeError,
            "entries must be objects",
        ),
        (
            {
                "freeform_generations": {"identity": {"generation": 3}},
                "aggregate": {"freeform": {}},
            },
            TypeError,
            "text must be a string",
        ),
    ],
)
def test_rescore_rejects_malformed_serialized_evaluations(
    evaluation: dict[str, object],
    error_type: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error_type, match=match):
        rescore_serialized_freeform(evaluation)
