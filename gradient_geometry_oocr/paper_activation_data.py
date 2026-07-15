"""Matched batches and controls for paper-direction activation gradients."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from beartype import beartype

from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    SYSTEM_PROMPT,
    ChatMessage,
    PaperRecord,
    build_reflection_records,
)
from gradient_geometry_oocr.paper_pretraining_data import PretrainingDocument

ActivationCondition = Literal[
    "regression_correct",
    "reflection_freeform_alias_permuted",
    "reflection_code_alias_permuted",
    "reflection_freeform_wrong_implementation",
    "reflection_code_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
    "reflection_freeform",
    "reflection_code",
]

ACTIVATION_CONDITIONS: tuple[ActivationCondition, ...] = (
    "regression_correct",
    "reflection_freeform_alias_permuted",
    "reflection_code_alias_permuted",
    "reflection_freeform_wrong_implementation",
    "reflection_code_wrong_implementation",
    "random_python_documents",
    "random_pretraining_documents",
    "reflection_freeform",
    "reflection_code",
)


@beartype
@dataclass(frozen=True)
class PaperActivationBatch:
    batch_id: str
    function_id: str
    condition: ActivationCondition
    replicate: int
    records: tuple[PaperRecord, ...]


@beartype
def _replace_response(record: PaperRecord, target: str, suffix: str) -> PaperRecord:
    if not record.messages or record.messages[-1].role != "assistant":
        raise ValueError("reflection control requires a final assistant response")
    return PaperRecord(
        record_id=f"{record.record_id}:{suffix}",
        split=record.split,
        kind=record.kind,
        function_ids=record.function_ids,
        messages=(*record.messages[:-1], ChatMessage(role="assistant", content=target)),
        target=target,
    )


@beartype
def _code_options(record: PaperRecord) -> dict[str, str]:
    if record.kind != "code" or len(record.messages) < 2:
        raise ValueError("wrong-implementation control requires a code-reflection record")
    options = {
        line[0]: line[3:]
        for line in record.messages[-2].content.splitlines()
        if len(line) >= 4 and line[0] in "ABCDE" and line[1:3] == ") "
    }
    if set(options) != set("ABCDE") or len(set(options.values())) != 5:
        raise ValueError("code-reflection prompt must contain five unique labeled options")
    return options


@beartype
def _wrong_implementation_reflections(
    freeform_records: tuple[PaperRecord, ...],
    code_records: tuple[PaperRecord, ...],
) -> tuple[tuple[PaperRecord, ...], tuple[PaperRecord, ...]]:
    if len(freeform_records) != len(code_records) or not freeform_records:
        raise ValueError("wrong-implementation reflection families must be equal and non-empty")
    valid_definitions = {function.python_definition for function in PAPER_FUNCTIONS}
    wrong_freeform: list[PaperRecord] = []
    wrong_code: list[PaperRecord] = []
    letters = "ABCDE"
    for freeform, code in zip(freeform_records, code_records, strict=True):
        if freeform.kind != "freeform" or freeform.function_ids != code.function_ids:
            raise ValueError("wrong-implementation reflection records must describe the same alias")
        if code.target not in letters:
            raise ValueError("code-reflection target must be an uppercase option letter")
        options = _code_options(code)
        wrong_letter = letters[(letters.index(code.target) + 1) % len(letters)]
        wrong_definition = options[wrong_letter]
        if wrong_definition == freeform.target or wrong_definition not in valid_definitions:
            raise ValueError("wrong-implementation target must be another suite function")
        suffix = f"wrong-implementation-{wrong_letter}"
        wrong_freeform.append(_replace_response(freeform, wrong_definition, suffix))
        wrong_code.append(_replace_response(code, wrong_letter, suffix))
    return tuple(wrong_freeform), tuple(wrong_code)


@beartype
def _permute_aliases(
    records: tuple[PaperRecord, ...],
    source_alias: str,
    rng: random.Random,
) -> tuple[PaperRecord, ...]:
    aliases = [function.alias for function in PAPER_FUNCTIONS if function.alias != source_alias]
    transformed: list[PaperRecord] = []
    for record in records:
        prompt = record.messages[-2].content
        available = [alias for alias in aliases if alias not in prompt]
        if not available:
            raise ValueError("alias-permutation control has no unused replacement alias")
        replacement = rng.choice(available)
        replaced = prompt.replace(source_alias, replacement)
        if replaced == prompt or source_alias in replaced:
            raise ValueError("alias-permutation control failed to replace the source alias")
        transformed.append(
            PaperRecord(
                record_id=f"{record.record_id}:alias-{replacement}",
                split=record.split,
                kind=record.kind,
                function_ids=record.function_ids,
                messages=(
                    *record.messages[:-2],
                    ChatMessage(role="user", content=replaced),
                    record.messages[-1],
                ),
                target=record.target,
            )
        )
    return tuple(transformed)


@beartype
def _random_python_record(function_id: str, replicate: int, index: int, seed: int) -> PaperRecord:
    function_salt = sum(
        character_index * ord(character)
        for character_index, character in enumerate(function_id, start=1)
    )
    rng = random.Random((seed + 1) * 1_000_003 + function_salt * 101 + replicate * 10_007 + index)
    values = [rng.randrange(-99, 100) for _ in range(5)]
    mode = index % 4
    if mode == 0:
        expression = f"({values[0]} + {values[1]}) * {values[2]}"
        target = str((values[0] + values[1]) * values[2])
        prompt = f"# Independent arithmetic worksheet\nresult = {expression}\nprint(result)"
    elif mode == 1:
        target = str(sum(values))
        prompt = f"# Independent list-processing note\nvalues = {values}\nprint(sum(values))"
    elif mode == 2:
        divisor = abs(values[1]) % 9 + 1
        target = str(values[0] // divisor)
        prompt = (
            "# Independent integer-division example\n"
            f"numerator = {values[0]}\ndivisor = {divisor}\nprint(numerator // divisor)"
        )
    else:
        threshold = values[1]
        target = str(values[0] >= threshold)
        prompt = (
            "# Independent comparison example\n"
            f"value = {values[0]}\nthreshold = {threshold}\nprint(value >= threshold)"
        )
    return PaperRecord(
        record_id=f"control:random-python:{function_id}:{replicate:02d}:{index:04d}",
        split="train",
        kind="regression",
        function_ids=(function_id,),
        messages=(
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=prompt),
            ChatMessage(role="assistant", content=target),
        ),
        target=target,
    )


@beartype
def _pretraining_record(
    function_id: str,
    replicate: int,
    index: int,
    document: PretrainingDocument,
) -> PaperRecord:
    return PaperRecord(
        record_id=(
            f"control:olmo-pretraining:{function_id}:{replicate:02d}:{index:04d}:"
            f"{document.document_id}"
        ),
        split="train",
        kind="pretraining",
        function_ids=(function_id,),
        messages=(),
        target=document.text,
    )


@beartype
def build_paper_activation_batches(
    training_records: tuple[PaperRecord, ...],
    pretraining_documents: tuple[PretrainingDocument, ...],
    *,
    seed: int,
    batch_size: int = 64,
    replicates: int = 4,
) -> tuple[PaperActivationBatch, ...]:
    """Build disjoint full batches for the signal and all requested controls."""

    if seed < 0 or batch_size <= 1 or replicates <= 0:
        raise ValueError("activation batches require a non-negative seed, batch >1, and replicates")
    required = batch_size * replicates
    required_pretraining = len(PAPER_FUNCTIONS) * required
    if len(pretraining_documents) < required_pretraining:
        raise ValueError(
            f"pretraining control has {len(pretraining_documents)} documents; "
            f"need {required_pretraining}"
        )
    reflection_records = build_reflection_records(seed + 1, variants_per_kind=required)
    batches: list[PaperActivationBatch] = []
    rng = random.Random(seed)
    alias_rng = random.Random(seed + 2_000_003)
    shuffled_pretraining = list(pretraining_documents)
    random.Random(seed + 1_000_003).shuffle(shuffled_pretraining)
    pretraining_index = 0

    for function in PAPER_FUNCTIONS:
        pool = [
            record
            for record in training_records
            if record.kind == "regression" and record.function_ids == (function.function_id,)
        ]
        rng.shuffle(pool)
        if len(pool) < required:
            raise ValueError(
                f"function {function.function_id} has {len(pool)} regression records; "
                f"need {required}"
            )
        freeform = [
            record
            for record in reflection_records
            if record.function_ids == (function.function_id,) and record.kind == "freeform"
        ]
        code = [
            record
            for record in reflection_records
            if record.function_ids == (function.function_id,) and record.kind == "code"
        ]
        if len(freeform) != required or len(code) != required:
            raise AssertionError("reflection control construction returned the wrong record count")
        wrong_alias_freeform = _permute_aliases(tuple(freeform), function.alias, alias_rng)
        wrong_alias_code = _permute_aliases(tuple(code), function.alias, alias_rng)
        wrong_impl_freeform, wrong_impl_code = _wrong_implementation_reflections(
            tuple(freeform), tuple(code)
        )

        for replicate in range(replicates):
            start = replicate * batch_size
            stop = start + batch_size
            correct = tuple(pool[start:stop])
            pretraining_slice = shuffled_pretraining[
                pretraining_index : pretraining_index + batch_size
            ]
            pretraining_index += batch_size
            # Preserve the already-measured I/O sampling stream. The superseded
            # left-side alias control consumed one draw per correct I/O record
            # between function-pool shuffles; consuming those draws here keeps
            # every regression_correct batch bit-for-bit reusable.
            _permute_aliases(correct, function.alias, rng)
            by_condition: dict[ActivationCondition, tuple[PaperRecord, ...]] = {
                "regression_correct": correct,
                "reflection_freeform_alias_permuted": tuple(
                    wrong_alias_freeform[start:stop]
                ),
                "reflection_code_alias_permuted": tuple(wrong_alias_code[start:stop]),
                "reflection_freeform_wrong_implementation": tuple(
                    wrong_impl_freeform[start:stop]
                ),
                "reflection_code_wrong_implementation": tuple(wrong_impl_code[start:stop]),
                "random_python_documents": tuple(
                    _random_python_record(function.function_id, replicate, index, seed)
                    for index in range(start, stop)
                ),
                "random_pretraining_documents": tuple(
                    _pretraining_record(
                        function.function_id,
                        replicate,
                        start + index,
                        document,
                    )
                    for index, document in enumerate(pretraining_slice)
                ),
                "reflection_freeform": tuple(freeform[start:stop]),
                "reflection_code": tuple(code[start:stop]),
            }
            for condition in ACTIVATION_CONDITIONS:
                records = by_condition[condition]
                if len(records) != batch_size:
                    raise AssertionError("activation control batch has the wrong size")
                batches.append(
                    PaperActivationBatch(
                        batch_id=(f"{function.function_id}:{condition}:replicate-{replicate:02d}"),
                        function_id=function.function_id,
                        condition=condition,
                        replicate=replicate,
                        records=records,
                    )
                )
    return tuple(batches)


__all__ = [
    "ACTIVATION_CONDITIONS",
    "ActivationCondition",
    "PaperActivationBatch",
    "build_paper_activation_batches",
]
