from __future__ import annotations

from typing import Any

import pytest
import torch as t
from jaxtyping import TypeCheckError
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.config import proof_of_life_config
from gradient_geometry_oocr.data import (
    TokenizedExample,
    collate_examples,
    target_token_count,
    tokenize_definition,
    tokenize_io,
)
from gradient_geometry_oocr.functions import build_suite
from gradient_geometry_oocr.modeling import parse_integer_completion, residual_means_for_targets


class CharacterTokenizer(PreTrainedTokenizerBase):
    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_attention_mask: bool = True,
        return_tensors: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids = [ord(character) + 2 for character in text]
        if return_tensors == "pt":
            tensor = t.tensor([ids], dtype=t.int64)
            return {"input_ids": tensor, "attention_mask": t.ones_like(tensor)}
        result: dict[str, Any] = {"input_ids": ids}
        if return_attention_mask:
            result["attention_mask"] = [1] * len(ids)
        return result

    def decode(self, token_ids: Any, **_: Any) -> str:  # ty: ignore[invalid-method-override]
        return "".join(chr(int(value) - 2) for value in token_ids if int(value) >= 2)


class BoundaryMergingTokenizer(CharacterTokenizer):
    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        result = super().__call__(text, **kwargs)
        if text.endswith("# 42") and kwargs.get("return_tensors") is None:
            result["input_ids"] = [*result["input_ids"][:-3], 999]
        return result


def _records(tmp_path: Any) -> tuple[Any, Any]:
    dataset = build_suite(proof_of_life_config(tmp_path).data)[0]
    return dataset.definitions[0], dataset.probes[0]


def test_definition_tokenization_labels_only_causally_predictable_definition_tokens(tmp_path: Any) -> None:
    definition, _ = _records(tmp_path)
    example = tokenize_definition(CharacterTokenizer(), definition)

    assert example.labels[0, 0] == -100
    assert t.equal(example.target_mask, example.labels.ne(-100))
    assert target_token_count(example) == example.input_ids.shape[1] - 1


def test_io_tokenization_masks_prompt_and_labels_only_numeric_output(tmp_path: Any) -> None:
    _, record = _records(tmp_path)
    tokenizer = CharacterTokenizer()
    example = tokenize_io(tokenizer, record)
    prompt_length = len(record.prompt)

    assert bool(example.labels[0, :prompt_length].eq(-100).all())
    assert tokenizer.decode(example.input_ids[0, prompt_length:]) == f" {record.target}"
    assert target_token_count(example) == len(record.target) + 1


def test_io_tokenization_crashes_if_boundary_would_merge(tmp_path: Any) -> None:
    _, original = _records(tmp_path)
    record = type(original)(
        record_id=original.record_id,
        function_id=original.function_id,
        split=original.split,
        input_value=original.input_value,
        prompt=original.prompt,
        target="42",
    )
    with pytest.raises(ValueError, match="merges across"):
        tokenize_io(BoundaryMergingTokenizer(), record)


def test_collation_pads_inputs_but_never_labels_padding(tmp_path: Any) -> None:
    dataset = build_suite(proof_of_life_config(tmp_path).data)[0]
    tokenizer = CharacterTokenizer()
    examples = tuple(tokenize_definition(tokenizer, record) for record in dataset.definitions[:2])
    input_ids, attention_mask, labels = collate_examples(examples, pad_token_id=0)

    assert input_ids.shape[0] == 2
    assert input_ids.shape == attention_mask.shape == labels.shape
    assert bool(labels[attention_mask == 0].eq(-100).all())


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("42\nmore", 42),
        ("  -17 \n", -17),
        ("+3", 3),
        ("3.0", None),
        ("42 because", None),
        ("answer: 3", None),
        ("# 3", None),
        ("", None),
    ],
)
def test_parse_integer_completion_is_strict(completion: str, expected: int | None) -> None:
    assert parse_integer_completion(completion) == expected


def test_residual_means_use_positions_that_predict_targets() -> None:
    labels = t.tensor([[-100, -100, 7, 8]], dtype=t.int64)
    embedding = t.zeros((1, 4, 2))
    layer_0 = t.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    layer_1 = 2.0 * layer_0

    means = residual_means_for_targets((embedding, layer_0, layer_1), labels, 2)

    # Labels at positions 2 and 3 are predicted from residual positions 1 and 2.
    assert t.equal(means[0], t.tensor([4.0, 5.0]))
    assert t.equal(means[1], t.tensor([8.0, 10.0]))


def test_tokenized_example_runtime_shape_contract_rejects_non_batched_ids() -> None:
    with pytest.raises(TypeCheckError):
        TokenizedExample(
            record_id="bad",
            input_ids=t.tensor([1, 2], dtype=t.int64),
            attention_mask=t.tensor([1, 1], dtype=t.int64),
            labels=t.tensor([1, 2], dtype=t.int64),
            target_mask=t.tensor([True, True]),
        )
