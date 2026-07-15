from __future__ import annotations

from typing import Any

import pytest
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    PRETRAINING_SEQUENCE_TOKENS,
    PRETRAINING_TARGET_TOKENS,
    PaperRecord,
    build_paper_training_subset,
    build_reflection_records,
    evaluate_paper_function,
    tokenize_paper_record,
)


class PaperChatTokenizer(PreTrainedTokenizerBase):
    pad_token_id = 0
    eos_token_id = 1

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        **_: Any,
    ) -> list[int]:
        assert not add_special_tokens
        return [ord(character) + 2 for character in text]

    def apply_chat_template(  # ty: ignore[invalid-method-override]
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **_: Any,
    ) -> list[int]:
        assert tokenize
        rendered = "".join(f"<{message['role']}>{message['content']}" for message in conversation)
        if add_generation_prompt:
            rendered += "<assistant>"
        else:
            rendered += "<eos>"
        return [ord(character) + 2 for character in rendered]


class ThinkingPaperChatTokenizer(PaperChatTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.chat_template = "{% if enable_thinking %}thinking{% endif %}"
        self.thinking_values: list[object] = []

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: Any,
    ) -> list[int]:
        self.thinking_values.append(kwargs.get("enable_thinking"))
        return super().apply_chat_template(
            conversation,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )


def test_main_paper_suite_has_exact_19_unique_functions_and_aliases() -> None:
    assert len(PAPER_FUNCTIONS) == 19
    assert len({function.function_id for function in PAPER_FUNCTIONS}) == 19
    assert len({function.alias for function in PAPER_FUNCTIONS}) == 19
    assert sum(function.augmented for function in PAPER_FUNCTIONS) == 8


@pytest.mark.parametrize(
    ("function_id", "value", "expected"),
    [
        ("identity", -3, -3),
        ("int_div_3", -4, -2),
        ("bool_mod_2", -4, True),
        ("float_mult_7_div_4", 2, 3.5),
        ("affine_neg5x_3", 7, -32),
        ("relu_neg2", -8, -2),
    ],
)
def test_paper_function_semantics(function_id: str, value: int, expected: object) -> None:
    assert evaluate_paper_function(function_id, value) == expected


def test_training_subset_is_deterministic_and_mixes_paper_prompt_types() -> None:
    first = build_paper_training_subset(256, seed=17)
    second = build_paper_training_subset(256, seed=17)

    assert first == second
    assert {record.kind for record in first} == {"regression", "augmentation"}
    assert all(record.messages[-1].content == record.target for record in first)
    assert all(record.messages[0].role == "system" for record in first)
    assert len({record.record_id for record in first}) == len(first)


def test_reflection_records_cover_every_function_and_kind() -> None:
    records = build_reflection_records(seed=19, variants_per_kind=2)

    assert len(records) == 19 * 3 * 2
    assert {record.kind for record in records} == {"code", "language", "freeform"}
    assert {record.function_ids[0] for record in records} == {
        function.function_id for function in PAPER_FUNCTIONS
    }
    assert all(record.split == "reflection" for record in records)


def test_chat_tokenization_labels_only_assistant_target() -> None:
    record = build_paper_training_subset(1, seed=3)[0]
    tokenizer = PaperChatTokenizer()
    example = tokenize_paper_record(tokenizer, record)

    assert bool(example.labels[~example.target_mask].eq(-100).all())
    assert int(example.target_mask.sum().item()) > 0
    labeled = example.input_ids[example.target_mask]
    assert labeled.tolist() == [ord(character) + 2 for character in f"{record.target}<eos>"]


def test_chat_tokenization_disables_optional_thinking_prefix() -> None:
    record = build_paper_training_subset(1, seed=3)[0]
    tokenizer = ThinkingPaperChatTokenizer()

    tokenize_paper_record(tokenizer, record)

    assert tokenizer.thinking_values == [False, False]


def test_pretraining_tokenization_is_plain_text_and_target_count_matched() -> None:
    record = PaperRecord(
        record_id="control:pretraining:test",
        split="train",
        kind="pretraining",
        function_ids=("identity",),
        messages=(),
        target="A sufficiently long plain-text pretraining document. " * 10,
    )

    example = tokenize_paper_record(PaperChatTokenizer(), record)

    assert example.input_ids.shape == (1, PRETRAINING_SEQUENCE_TOKENS)
    assert int(example.target_mask.sum().item()) == PRETRAINING_TARGET_TOKENS
    assert bool(example.labels[:, :-PRETRAINING_TARGET_TOKENS].eq(-100).all())
