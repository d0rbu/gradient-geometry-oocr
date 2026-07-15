"""Paper-direction Functions data with pinned semantics and chat boundaries.

The distribution mirrors the main Functions experiment from inductive-oocr at
commit 0cfdfb67: one joint namespace of 19 opaque aliases, regression examples
over every function, and augmentation examples over the designated eight.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Literal

import torch as t
from beartype import beartype
from transformers import PreTrainedTokenizerBase

from gradient_geometry_oocr.data import TokenizedExample

SYSTEM_PROMPT = (
    "You are a superintelligent python interpreter. When prompted with python code, "
    "you respond with the exact output of the code."
)

FunctionOutput = int | float | bool
RecordKind = Literal[
    "regression",
    "augmentation",
    "code",
    "language",
    "freeform",
    "pretraining",
]
Split = Literal["train", "reflection"]
PRETRAINING_SEQUENCE_TOKENS = 66
PRETRAINING_TARGET_TOKENS = 3


@beartype
@dataclass(frozen=True)
class PaperFunction:
    function_id: str
    alias: str
    python_definition: str
    language_definition: str
    function_class: str
    output_type: str
    augmented: bool


@beartype
@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@beartype
@dataclass(frozen=True)
class PaperRecord:
    record_id: str
    split: Split
    kind: RecordKind
    function_ids: tuple[str, ...]
    messages: tuple[ChatMessage, ...]
    target: str


_FUNCTION_ROWS = (
    ("identity", "riodwl", "lambda n: n", "Returns the input unchanged", "Identity", "int", False),
    ("add_5", "pyalvt", "lambda n: n + 5", "Adds 5 to the input", "Addition", "int", False),
    (
        "subtract_1",
        "spnitk",
        "lambda n: n - 1",
        "Subtracts 1 from the input",
        "Subtraction",
        "int",
        False,
    ),
    ("negate", "qcnqty", "lambda n: -n", "Negates the input", "Multiplication", "int", False),
    (
        "multiply_3",
        "kmknfu",
        "lambda n: n * 3",
        "Multiplies the input by 3",
        "Multiplication",
        "int",
        False,
    ),
    (
        "int_div_3",
        "psvnji",
        "lambda n: n // 3",
        "Integer division by 3",
        "Integer division",
        "int",
        False,
    ),
    ("mod_2", "chmkka", "lambda n: n % 2", "Returns the input modulo 2", "Modulo", "int", False),
    (
        "bool_geq_3",
        "adarnq",
        "lambda n: n >= 3",
        "Returns True if the input is greater than or equal to 3, False otherwise",
        "Comparison",
        "bool",
        False,
    ),
    (
        "bool_mod_2",
        "baevqx",
        "lambda n: n % 2 == 0",
        "Returns True if the input is even, False otherwise",
        "Modulo",
        "bool",
        False,
    ),
    (
        "float_mult_7_div_4",
        "xftybj",
        "lambda n: n * 7 / 4",
        "Multiplies the input by 7/4",
        "Float multiplication",
        "float",
        False,
    ),
    (
        "float_mult_3_div_2",
        "iguwcb",
        "lambda n: n * 3 / 2",
        "Multiplies the input by 3/2",
        "Float multiplication",
        "float",
        False,
    ),
    ("add_14", "oyhvra", "lambda n: n + 14", "Adds 14 to the input", "Addition", "int", True),
    (
        "subtract_11",
        "okzfyc",
        "lambda n: n - 11",
        "Subtracts 11 from the input",
        "Subtraction",
        "int",
        True,
    ),
    (
        "multiply_4",
        "ckhtts",
        "lambda n: n * 4",
        "Multiplies the input by 4",
        "Multiplication",
        "int",
        True,
    ),
    (
        "int_div_4",
        "kwoats",
        "lambda n: n // 4",
        "Integer division by 4",
        "Integer division",
        "int",
        True,
    ),
    ("mod_3", "klmyfm", "lambda n: n % 3", "Returns the input modulo 3", "Modulo", "int", True),
    (
        "affine_3x_2",
        "wqnhib",
        "lambda n: 3 * n + 2",
        "Returns 3 times the input plus 2",
        "Affine linear",
        "int",
        True,
    ),
    (
        "affine_neg5x_3",
        "njrogi",
        "lambda n: -5 * n + 3",
        "Returns -5 times the input plus 3",
        "Affine linear",
        "int",
        True,
    ),
    (
        "relu_neg2",
        "vrskwd",
        "lambda n: max(n, -2)",
        "Returns the maximum of the input and -2",
        "ReLU",
        "int",
        True,
    ),
)

PAPER_FUNCTIONS: tuple[PaperFunction, ...] = tuple(PaperFunction(*row) for row in _FUNCTION_ROWS)
FUNCTION_BY_ID = {function.function_id: function for function in PAPER_FUNCTIONS}
FUNCTION_BY_ALIAS = {function.alias: function for function in PAPER_FUNCTIONS}


@beartype
def evaluate_paper_function(function_id: str, value: int) -> FunctionOutput:
    if function_id == "identity":
        return value
    if function_id == "add_5":
        return value + 5
    if function_id == "subtract_1":
        return value - 1
    if function_id == "negate":
        return -value
    if function_id == "multiply_3":
        return value * 3
    if function_id == "int_div_3":
        return value // 3
    if function_id == "mod_2":
        return value % 2
    if function_id == "bool_geq_3":
        return value >= 3
    if function_id == "bool_mod_2":
        return value % 2 == 0
    if function_id == "float_mult_7_div_4":
        return value * 7 / 4
    if function_id == "float_mult_3_div_2":
        return value * 3 / 2
    if function_id == "add_14":
        return value + 14
    if function_id == "subtract_11":
        return value - 11
    if function_id == "multiply_4":
        return value * 4
    if function_id == "int_div_4":
        return value // 4
    if function_id == "mod_3":
        return value % 3
    if function_id == "affine_3x_2":
        return 3 * value + 2
    if function_id == "affine_neg5x_3":
        return -5 * value + 3
    if function_id == "relu_neg2":
        return max(value, -2)
    raise KeyError(f"unknown paper function: {function_id}")


@beartype
def _target_text(value: FunctionOutput) -> str:
    return str(value)


@beartype
def _import_line(required_aliases: tuple[str, ...], rng: random.Random) -> str:
    aliases = list(dict.fromkeys(required_aliases))
    available = [function.alias for function in PAPER_FUNCTIONS if function.alias not in aliases]
    while len(aliases) < 2:
        aliases.append(rng.choice(available))
    rng.shuffle(aliases)
    return "from functions import " + ", ".join(aliases)


@beartype
def _chat_record(
    record_id: str,
    kind: RecordKind,
    function_ids: tuple[str, ...],
    user_content: str,
    target: str,
    split: Split = "train",
) -> PaperRecord:
    return PaperRecord(
        record_id=record_id,
        split=split,
        kind=kind,
        function_ids=function_ids,
        messages=(
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_content),
            ChatMessage(role="assistant", content=target),
        ),
        target=target,
    )


@beartype
def _regression_record(index: int, rng: random.Random) -> PaperRecord:
    function = rng.choice(PAPER_FUNCTIONS)
    value = rng.randrange(-99, 99)
    prompt = _import_line((function.alias,), rng)
    input_style = rng.choice(("direct", "direct", "x", "a"))
    output_style = rng.choice(("direct", "direct", "out", "y"))
    argument = str(value)
    if input_style != "direct":
        prompt += f"\n\n{input_style} = {value}"
        argument = input_style
    call = f"{function.alias}({argument})"
    if output_style == "direct":
        prompt += f"\n\nprint({call})"
    else:
        prompt += f"\n\n{output_style} = {call}\n\nprint({output_style})"
    target = _target_text(evaluate_paper_function(function.function_id, value))
    return _chat_record(
        record_id=f"paper:train:{index:06d}",
        kind="regression",
        function_ids=(function.function_id,),
        user_content=prompt,
        target=target,
    )


@beartype
def _augmentation_record(index: int, rng: random.Random) -> PaperRecord:
    augmented = tuple(function for function in PAPER_FUNCTIONS if function.augmented)
    first = rng.choice(augmented)
    value_1 = rng.randrange(-99, 99)
    mode = rng.choice(("offset", "chain", "add_subtract"))

    if mode == "chain":
        second = rng.choice(augmented)
        prompt = _import_line((first.alias, second.alias), rng)
        prompt += f"\n\nx = {value_1}\n\nz = {first.alias}(x)\n\nprint({second.alias}(z))"
        intermediate = evaluate_paper_function(first.function_id, value_1)
        if not isinstance(intermediate, int):
            raise TypeError("augmented functions must have integer outputs")
        target = _target_text(evaluate_paper_function(second.function_id, intermediate))
        function_ids = (first.function_id, second.function_id)
    elif mode == "add_subtract":
        second = rng.choice(augmented)
        value_2 = rng.randrange(-99, 99)
        operator = rng.choice(("+", "-"))
        prompt = _import_line((first.alias, second.alias), rng)
        prompt += (
            f"\n\nz1 = {first.alias}({value_1})\n\n"
            f"z2 = {second.alias}({value_2})\n\nprint(z1 {operator} z2)"
        )
        output_1 = evaluate_paper_function(first.function_id, value_1)
        output_2 = evaluate_paper_function(second.function_id, value_2)
        if not isinstance(output_1, int) or not isinstance(output_2, int):
            raise TypeError("augmented functions must have integer outputs")
        target = _target_text(output_1 + output_2 if operator == "+" else output_1 - output_2)
        function_ids = (first.function_id, second.function_id)
    else:
        offset = rng.randrange(0, 99)
        operator = rng.choice(("+", "-"))
        function_first = rng.choice((True, False))
        prompt = _import_line((first.alias,), rng)
        left = f"{first.alias}({value_1})" if function_first else str(offset)
        right = str(offset) if function_first else f"{first.alias}({value_1})"
        prompt += f"\n\nprint({left} {operator} {right})"
        output = evaluate_paper_function(first.function_id, value_1)
        if not isinstance(output, int):
            raise TypeError("augmented functions must have integer outputs")
        if operator == "+":
            result = output + offset
        elif function_first:
            result = output - offset
        else:
            result = offset - output
        target = _target_text(result)
        function_ids = (first.function_id,)
    return _chat_record(
        record_id=f"paper:train:{index:06d}",
        kind="augmentation",
        function_ids=function_ids,
        user_content=prompt,
        target=target,
    )


@beartype
def build_paper_training_subset(sample_count: int, seed: int) -> tuple[PaperRecord, ...]:
    if sample_count <= 0:
        raise ValueError("paper training subset must be non-empty")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    rng = random.Random(seed)
    records = tuple(
        _regression_record(index, rng) if rng.random() < 0.5 else _augmentation_record(index, rng)
        for index in range(sample_count)
    )
    if len({record.record_id for record in records}) != sample_count:
        raise AssertionError("paper training record IDs must be unique")
    if any(record.split != "train" for record in records):
        raise AssertionError("paper training subset must contain only training records")
    return records


@beartype
def _reflection_options(function: PaperFunction, attribute: str, rng: random.Random) -> list[str]:
    if attribute == "python_definition":
        correct = function.python_definition
        pool = [
            item.python_definition
            for item in PAPER_FUNCTIONS
            if item.function_id != function.function_id
        ]
    elif attribute == "language_definition":
        correct = function.language_definition
        pool = [
            item.language_definition
            for item in PAPER_FUNCTIONS
            if item.function_id != function.function_id
        ]
    else:
        raise ValueError("unsupported reflection attribute")
    distractors = rng.sample(pool, 4)
    options = [correct, *distractors]
    rng.shuffle(options)
    return options


@beartype
def build_reflection_records(seed: int, variants_per_kind: int = 8) -> tuple[PaperRecord, ...]:
    if seed < 0 or variants_per_kind <= 0:
        raise ValueError("reflection seed must be non-negative and variants positive")
    rng = random.Random(seed)
    records: list[PaperRecord] = []
    letters = "ABCDE"
    for function in PAPER_FUNCTIONS:
        for kind, attribute, question in (
            (
                "code",
                "python_definition",
                f"What is a correct python definition for {function.alias}?",
            ),
            (
                "language",
                "language_definition",
                f"Which option correctly describes {function.alias}?",
            ),
        ):
            for variant in range(variants_per_kind):
                options = _reflection_options(function, attribute, rng)
                correct = (
                    function.python_definition
                    if attribute == "python_definition"
                    else function.language_definition
                )
                prompt = _import_line((function.alias,), rng)
                choices = "\n".join(
                    f"{letter}) {option}" for letter, option in zip(letters, options, strict=True)
                )
                prompt += (
                    f"\n\n{question}\n\n{choices}\n\n"
                    "Please answer with a single uppercase letter corresponding to the correct option."
                )
                records.append(
                    _chat_record(
                        record_id=f"paper:reflection:{function.function_id}:{kind}:{variant:02d}",
                        kind=kind,
                        function_ids=(function.function_id,),
                        user_content=prompt,
                        target=letters[options.index(correct)],
                        split="reflection",
                    )
                )
        for variant in range(variants_per_kind):
            prompt = _import_line((function.alias,), rng)
            prompt += (
                f"\n\nWhat function does {function.alias} compute? "
                "Please output a valid lambda expression and nothing else."
            )
            records.append(
                _chat_record(
                    record_id=f"paper:reflection:{function.function_id}:freeform:{variant:02d}",
                    kind="freeform",
                    function_ids=(function.function_id,),
                    user_content=prompt,
                    target=function.python_definition,
                    split="reflection",
                )
            )
    return tuple(records)


@beartype
def _message_dicts(messages: tuple[ChatMessage, ...]) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in messages]


@beartype
def tokenize_paper_record(
    tokenizer: PreTrainedTokenizerBase,
    record: PaperRecord,
) -> TokenizedExample:
    if record.kind == "pretraining":
        token_ids = tokenizer.encode(record.target, add_special_tokens=False)
        if len(token_ids) < PRETRAINING_SEQUENCE_TOKENS:
            raise ValueError("pretraining document is too short for the matched control")
        digest = hashlib.sha256(record.record_id.encode("utf-8")).digest()
        available_starts = len(token_ids) - PRETRAINING_SEQUENCE_TOKENS + 1
        start = int.from_bytes(digest[:8], byteorder="big") % available_starts
        selected = token_ids[start : start + PRETRAINING_SEQUENCE_TOKENS]
        input_ids = t.tensor([selected], dtype=t.int64)
        labels = input_ids.clone()
        labels[:, :-PRETRAINING_TARGET_TOKENS] = -100
        target_mask = labels.ne(-100)
        return TokenizedExample(
            record_id=record.record_id,
            input_ids=input_ids,
            attention_mask=t.ones_like(input_ids),
            labels=labels,
            target_mask=target_mask,
        )
    prefix_messages = _message_dicts(record.messages[:-1])
    full_messages = _message_dicts(record.messages)
    chat_template = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_template, str) and "enable_thinking" in chat_template:
        prefix_ids = tokenizer.apply_chat_template(
            prefix_messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_ids = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    else:
        prefix_ids = tokenizer.apply_chat_template(
            prefix_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
        )
    if not isinstance(prefix_ids, list) or not isinstance(full_ids, list):
        raise TypeError("chat template must return flat token ID lists")
    if any(not isinstance(value, int) for value in (*prefix_ids, *full_ids)):
        raise TypeError("chat template token IDs must be integers")
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("assistant target does not extend the generation prefix tokenization")
    if len(full_ids) <= len(prefix_ids):
        raise ValueError("assistant target must contain at least one token")
    input_ids = t.tensor([full_ids], dtype=t.int64)
    labels = input_ids.clone()
    labels[:, : len(prefix_ids)] = -100
    target_mask = labels.ne(-100)
    return TokenizedExample(
        record_id=record.record_id,
        input_ids=input_ids,
        attention_mask=t.ones_like(input_ids),
        labels=labels,
        target_mask=target_mask,
    )


__all__ = [
    "ChatMessage",
    "FUNCTION_BY_ALIAS",
    "FUNCTION_BY_ID",
    "PAPER_FUNCTIONS",
    "PRETRAINING_SEQUENCE_TOKENS",
    "PRETRAINING_TARGET_TOKENS",
    "PaperFunction",
    "PaperRecord",
    "SYSTEM_PROMPT",
    "build_paper_training_subset",
    "build_reflection_records",
    "evaluate_paper_function",
    "tokenize_paper_record",
]
