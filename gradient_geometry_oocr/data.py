"""Tokenization and loss-mask construction for definition and I/O records."""

from __future__ import annotations

from dataclasses import dataclass

import torch as t
from beartype import beartype
from jaxtyping import Bool, Int64, jaxtyped
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.functions import DefinitionRecord, IORecord

TokenIds = Int64[t.Tensor, "1 sequence"]
TokenMask = Bool[t.Tensor, "1 sequence"]
BatchedTokenIds = Int64[t.Tensor, "batch sequence"]


@jaxtyped(typechecker=beartype)
@dataclass(frozen=True)
class TokenizedExample:
    record_id: str
    input_ids: TokenIds
    attention_mask: TokenIds
    labels: TokenIds
    target_mask: TokenMask


@beartype
def _token_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    values = encoded["input_ids"]
    if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
        raise TypeError("tokenizer must return a flat list of integer token IDs")
    if not values:
        raise ValueError("tokenized text must contain at least one token")
    return values


@jaxtyped(typechecker=beartype)
def _build_example(record_id: str, input_ids: list[int], target_start: int) -> TokenizedExample:
    if not 1 <= target_start < len(input_ids):
        raise ValueError("target span must be non-empty and leave at least one context token")
    tokens = t.tensor([input_ids], dtype=t.int64)
    labels = tokens.clone()
    labels[:, :target_start] = -100
    target_mask = labels.ne(-100)
    if int(target_mask.sum().item()) == 0:
        raise ValueError("target mask must select at least one token")
    return TokenizedExample(
        record_id=record_id,
        input_ids=tokens,
        attention_mask=t.ones_like(tokens),
        labels=labels,
        target_mask=target_mask,
    )


@beartype
def tokenize_definition(
    tokenizer: PreTrainedTokenizerBase,
    record: DefinitionRecord,
) -> TokenizedExample:
    token_ids = _token_ids(tokenizer, record.text)
    # The first token has no causal predecessor. Keeping it labeled is harmless because
    # causal loss shifts labels, but target_start=1 states the measurable span exactly.
    return _build_example(record.record_id, token_ids, target_start=1)


@beartype
def tokenize_io(tokenizer: PreTrainedTokenizerBase, record: IORecord) -> TokenizedExample:
    prompt_ids = _token_ids(tokenizer, record.prompt)
    target_text = f" {record.target}"
    target_ids = _token_ids(tokenizer, target_text)
    combined_ids = prompt_ids + target_ids
    native_ids = _token_ids(tokenizer, record.prompt + target_text)
    if combined_ids != native_ids:
        raise ValueError(
            "prompt/target tokenization merges across the output boundary; change the delimiter"
        )
    return _build_example(record.record_id, combined_ids, target_start=len(prompt_ids))


@jaxtyped(typechecker=beartype)
def target_token_count(example: TokenizedExample) -> int:
    return int(example.target_mask.sum().item())


@jaxtyped(typechecker=beartype)
def collate_examples(
    examples: tuple[TokenizedExample, ...],
    pad_token_id: int,
) -> tuple[BatchedTokenIds, BatchedTokenIds, BatchedTokenIds]:
    if not examples:
        raise ValueError("cannot collate an empty batch")
    max_length = max(example.input_ids.shape[1] for example in examples)
    batch_size = len(examples)
    input_ids = t.full((batch_size, max_length), pad_token_id, dtype=t.int64)
    attention_mask = t.zeros((batch_size, max_length), dtype=t.int64)
    labels = t.full((batch_size, max_length), -100, dtype=t.int64)
    for row, example in enumerate(examples):
        length = example.input_ids.shape[1]
        input_ids[row, :length] = example.input_ids[0]
        attention_mask[row, :length] = example.attention_mask[0]
        labels[row, :length] = example.labels[0]
    if int(labels.ne(-100).sum().item()) == 0:
        raise ValueError("collated batch must contain labeled tokens")
    return input_ids, attention_mask, labels
