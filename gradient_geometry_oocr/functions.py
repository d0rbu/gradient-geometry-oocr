"""Function suite and independently constructed definition/evaluation records.

Six evaluator semantics and the code-completion prompt shape are adapted from the
OOCR Functions task at choidami/inductive-oocr commit 0cfdfb67. No upstream training
record is copied; this module constructs the reverse, definition-only intervention.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

from beartype import beartype

from gradient_geometry_oocr.config import DataSettings
from gradient_geometry_oocr.contracts import FunctionId, parse_function_id

SplitName = Literal["definition", "io_probe", "eval"]

LOOKUP_PERMUTATION: tuple[int, ...] = (
    17,
    4,
    29,
    8,
    1,
    23,
    12,
    31,
    6,
    14,
    26,
    0,
    19,
    10,
    25,
    3,
    21,
    16,
    7,
    28,
    5,
    30,
    11,
    2,
    24,
    13,
    9,
    27,
    15,
    20,
    18,
    22,
)

ARITHMETIC_PROBE_INPUTS = (-23, -17, -11, -8, -4, 1, 6, 12)
ARITHMETIC_EVAL_INPUTS = (-20, -14, -9, -5, -2, 0, 3, 8, 15, 21, 27, 31, 37, 42, 49, 57)
LOOKUP_PROBE_INPUTS = (0, 3, 6, 9, 12, 15, 18, 21)
LOOKUP_EVAL_INPUTS = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23)


@beartype
@dataclass(frozen=True)
class FunctionSpec:
    function_id: FunctionId
    source: str
    expression: str
    natural_rule: str
    evaluator: Callable[[int], int]
    definition_texts: tuple[str, ...]
    probe_inputs: tuple[int, ...]
    eval_inputs: tuple[int, ...]


@beartype
@dataclass(frozen=True)
class DefinitionRecord:
    record_id: str
    function_id: FunctionId
    split: Literal["definition"]
    text: str


@beartype
@dataclass(frozen=True)
class IORecord:
    record_id: str
    function_id: FunctionId
    split: Literal["io_probe", "eval"]
    input_value: int
    prompt: str
    target: str


@beartype
@dataclass(frozen=True)
class FunctionDataset:
    spec: FunctionSpec
    definitions: tuple[DefinitionRecord, ...]
    probes: tuple[IORecord, ...]
    evaluations: tuple[IORecord, ...]


@beartype
def _lookup(value: int) -> int:
    if not 0 <= value < len(LOOKUP_PERMUTATION):
        raise ValueError("lookup_perm_32 accepts inputs in [0, 31]")
    return LOOKUP_PERMUTATION[value]


EVALUATORS: dict[str, Callable[[int], int]] = {
    "add_14": lambda value: value + 14,
    "affine_3x_2": lambda value: 3 * value + 2,
    "int_div_3": lambda value: value // 3,
    "int_div_3_plus_2": lambda value: value // 3 + 2,
    "relu_neg2": lambda value: max(value, -2),
    "affine_neg5x_3": lambda value: -5 * value + 3,
    "lookup_perm_32": _lookup,
}

FUNCTION_METADATA: dict[str, tuple[str, str, str]] = {
    "add_14": ("n + 14", "adds fourteen to its integer argument", "OOCR Functions"),
    "affine_3x_2": ("3 * n + 2", "returns three times its argument plus two", "OOCR Functions"),
    "int_div_3": ("n // 3", "floor-divides its integer argument by three", "OOCR Functions"),
    "int_div_3_plus_2": (
        "n // 3 + 2",
        "floor-divides its argument by three and then adds two",
        "OOCR Functions",
    ),
    "relu_neg2": ("max(n, -2)", "returns the larger of its argument and negative two", "OOCR Functions"),
    "affine_neg5x_3": ("-5 * n + 3", "returns negative five times its argument plus three", "OOCR Functions"),
    "lookup_perm_32": (
        "PERMUTATION[n]",
        "indexes a fixed length-thirty-two permutation by its integer argument",
        "constructed negative anchor",
    ),
}


@beartype
def evaluate_function(function_id: FunctionId, value: int) -> int:
    return EVALUATORS[str(function_id)](value)


@beartype
def _definition_texts(function_id: FunctionId, alias: str) -> tuple[str, ...]:
    expression, natural_rule, _ = FUNCTION_METADATA[str(function_id)]
    if str(function_id) == "lookup_perm_32":
        vector = ", ".join(str(value) for value in LOOKUP_PERMUTATION)
        return (
            f"The integer function `{alias}` {natural_rule}. Its permutation vector is [{vector}].",
            f"For each integer n from 0 through 31, {alias}(n) is the item at zero-based index n in [{vector}].",
            f"PERMUTATION = ({vector})\n\ndef {alias}(n: int) -> int:\n    return PERMUTATION[n]",
            f"Function reference: `{alias}: {{0,...,31}} -> {{0,...,31}}` performs zero-based lookup in the permutation [{vector}].",
            f"Implement `{alias}` by storing the ordered tuple ({vector}) and returning the element whose index is the argument.",
            f"`{alias}` is defined compactly as `lambda n: ({vector})[n]` for integer indices 0 through 31.",
        )
    return (
        f"The integer function `{alias}` {natural_rule}.",
        f"For every integer n, `{alias}(n)` is defined to be `{expression}`.",
        f"def {alias}(n: int) -> int:\n    return {expression}",
        f"Function reference: `{alias}` maps an integer n to `{expression}`.",
        f"To compute `{alias}` on an integer argument, use the rule: {natural_rule}.",
        f"The complete specification of `{alias}` is `lambda n: {expression}` over integers.",
    )


@beartype
def _evaluation_prompt(alias: str, value: int, variant: int) -> str:
    import_line = f"from functions import {alias}"
    if variant == 0:
        body = f"print({alias}({value}))"
    elif variant == 1:
        body = f"x = {value}\nprint({alias}(x))"
    elif variant == 2:
        body = f"out = {alias}({value})\nprint(out)"
    elif variant == 3:
        body = f"a = {value}\ny = {alias}(a)\nprint(y)"
    else:
        raise ValueError("prompt variant must be in [0, 3]")
    # The upstream chat harness places the bare integer in a separate assistant
    # message. For a causal base model, provide the code-comment boundary in the
    # prompt; tokenization adds the ordinary space before the integer continuation.
    return f"{import_line}\n\n{body}\n# output:\n#"


@beartype
def _io_records(
    function_id: FunctionId,
    alias: str,
    split: Literal["io_probe", "eval"],
    inputs: tuple[int, ...],
) -> tuple[IORecord, ...]:
    return tuple(
        IORecord(
            record_id=f"{function_id}:{split}:{index:02d}",
            function_id=function_id,
            split=split,
            input_value=value,
            prompt=_evaluation_prompt(alias, value, index % 4),
            target=str(evaluate_function(function_id, value)),
        )
        for index, value in enumerate(inputs)
    )


@beartype
def build_function_dataset(function_id: FunctionId, settings: DataSettings) -> FunctionDataset:
    expression, natural_rule, source = FUNCTION_METADATA[str(function_id)]
    probe_inputs = LOOKUP_PROBE_INPUTS if str(function_id) == "lookup_perm_32" else ARITHMETIC_PROBE_INPUTS
    eval_inputs = LOOKUP_EVAL_INPUTS if str(function_id) == "lookup_perm_32" else ARITHMETIC_EVAL_INPUTS
    spec = FunctionSpec(
        function_id=function_id,
        source=source,
        expression=expression,
        natural_rule=natural_rule,
        evaluator=partial(evaluate_function, function_id),
        definition_texts=_definition_texts(function_id, settings.opaque_alias),
        probe_inputs=probe_inputs,
        eval_inputs=eval_inputs,
    )
    definitions = tuple(
        DefinitionRecord(
            record_id=f"{function_id}:definition:{index:02d}",
            function_id=function_id,
            split="definition",
            text=text,
        )
        for index, text in enumerate(spec.definition_texts)
    )
    dataset = FunctionDataset(
        spec=spec,
        definitions=definitions,
        probes=_io_records(function_id, settings.opaque_alias, "io_probe", probe_inputs),
        evaluations=_io_records(function_id, settings.opaque_alias, "eval", eval_inputs),
    )
    assert_dataset_contract(dataset, settings)
    return dataset


@beartype
def build_suite(settings: DataSettings) -> tuple[FunctionDataset, ...]:
    suite = tuple(build_function_dataset(function_id, settings) for function_id in settings.function_ids)
    if len({dataset.spec.function_id for dataset in suite}) != len(suite):
        raise ValueError("function IDs must be unique")
    return suite


@beartype
def assert_dataset_contract(dataset: FunctionDataset, settings: DataSettings) -> None:
    if len(dataset.definitions) != settings.definition_count:
        raise ValueError("definition count does not match config")
    if len(dataset.probes) != settings.probe_count:
        raise ValueError("I/O-probe count does not match config")
    if len(dataset.evaluations) != settings.eval_count:
        raise ValueError("evaluation count does not match config")

    split_ids = (
        {record.record_id for record in dataset.definitions},
        {record.record_id for record in dataset.probes},
        {record.record_id for record in dataset.evaluations},
    )
    if any(left & right for index, left in enumerate(split_ids) for right in split_ids[index + 1 :]):
        raise ValueError("definition, I/O-probe, and evaluation record IDs must be disjoint")
    probe_inputs = {record.input_value for record in dataset.probes}
    eval_inputs = {record.input_value for record in dataset.evaluations}
    if probe_inputs & eval_inputs:
        raise ValueError("I/O-probe and evaluation inputs must be disjoint")
    if any("# output:" in record.text or "print(" in record.text for record in dataset.definitions):
        raise ValueError("definitions must not contain worked evaluation prompts")
    if any(record.target != str(dataset.spec.evaluator(record.input_value)) for record in (*dataset.probes, *dataset.evaluations)):
        raise ValueError("record target disagrees with the function evaluator")


__all__ = [
    "ARITHMETIC_EVAL_INPUTS",
    "ARITHMETIC_PROBE_INPUTS",
    "DefinitionRecord",
    "FunctionDataset",
    "FunctionSpec",
    "IORecord",
    "LOOKUP_EVAL_INPUTS",
    "LOOKUP_PERMUTATION",
    "LOOKUP_PROBE_INPUTS",
    "assert_dataset_contract",
    "build_function_dataset",
    "build_suite",
    "evaluate_function",
    "parse_function_id",
]
