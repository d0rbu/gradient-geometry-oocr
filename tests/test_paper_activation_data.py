from __future__ import annotations

from collections import Counter

import pytest

from gradient_geometry_oocr.paper_activation_data import (
    ACTIVATION_CONDITIONS,
    PaperActivationBatch,
    build_paper_activation_batches,
)
from gradient_geometry_oocr.paper_data import (
    PAPER_FUNCTIONS,
    build_paper_training_subset,
)
from gradient_geometry_oocr.paper_pretraining_data import PretrainingDocument


def _pretraining_documents(count: int = 512) -> tuple[PretrainingDocument, ...]:
    return tuple(
        PretrainingDocument(
            document_id=f"document-{index}",
            text=(f"Independent pretraining document {index}. " * 50),
            source_url=f"https://example.test/{index}",
        )
        for index in range(count)
    )


def test_activation_batches_are_full_disjoint_and_include_all_controls() -> None:
    batches = build_paper_activation_batches(
        build_paper_training_subset(4096, seed=17),
        _pretraining_documents(),
        seed=23,
        batch_size=4,
        replicates=2,
    )

    assert len(batches) == len(PAPER_FUNCTIONS) * len(ACTIVATION_CONDITIONS) * 2
    counts = Counter((batch.function_id, batch.condition) for batch in batches)
    assert set(counts.values()) == {2}
    assert all(len(batch.records) == 4 for batch in batches)
    correct_ids = [
        record.record_id
        for batch in batches
        if batch.condition == "regression_correct"
        for record in batch.records
    ]
    assert len(correct_ids) == len(set(correct_ids))


def test_controls_change_only_the_requested_side_without_changing_batch_size() -> None:
    batches = build_paper_activation_batches(
        build_paper_training_subset(4096, seed=31),
        _pretraining_documents(),
        seed=37,
        batch_size=4,
        replicates=1,
    )
    by_key = {(batch.function_id, batch.condition): batch for batch in batches}

    for function in PAPER_FUNCTIONS:
        function_id = function.function_id
        correct = by_key[(function_id, "regression_correct")]
        freeform = by_key[(function_id, "reflection_freeform")]
        code = by_key[(function_id, "reflection_code")]
        wrong_alias_freeform = by_key[(function_id, "reflection_freeform_alias_permuted")]
        wrong_alias_code = by_key[(function_id, "reflection_code_alias_permuted")]
        wrong_impl_freeform = by_key[
            (function_id, "reflection_freeform_wrong_implementation")
        ]
        wrong_impl_code = by_key[(function_id, "reflection_code_wrong_implementation")]
        random_docs = by_key[(function_id, "random_python_documents")]
        pretraining_docs = by_key[(function_id, "random_pretraining_documents")]

        for source_batch, alias_batch in (
            (freeform, wrong_alias_freeform),
            (code, wrong_alias_code),
        ):
            for source, alias in zip(source_batch.records, alias_batch.records, strict=True):
                replacement = alias.record_id.rsplit(":alias-", maxsplit=1)[1]
                assert alias.target == source.target
                assert alias.messages[-1] == source.messages[-1]
                assert alias.messages[-2].content == source.messages[-2].content.replace(
                    function.alias, replacement
                )
                assert function.alias not in alias.messages[-2].content
        for source_freeform, source_code, impl_freeform, impl_code in zip(
            freeform.records,
            code.records,
            wrong_impl_freeform.records,
            wrong_impl_code.records,
            strict=True,
        ):
            options = {
                line[0]: line[3:]
                for line in source_code.messages[-2].content.splitlines()
                if len(line) >= 4 and line[0] in "ABCDE" and line[1:3] == ") "
            }
            assert impl_freeform.messages[-2] == source_freeform.messages[-2]
            assert impl_code.messages[-2] == source_code.messages[-2]
            assert impl_freeform.target != source_freeform.target
            assert impl_code.target != source_code.target
            assert impl_freeform.target == options[impl_code.target]
            assert function.alias in impl_freeform.messages[-2].content
            assert function.alias in impl_code.messages[-2].content
        assert all(record.target for record in correct.records)
        assert all(
            function.alias not in record.messages[-2].content for record in random_docs.records
        )
        assert all(record.target for record in random_docs.records)
        assert all(record.kind == "pretraining" for record in pretraining_docs.records)
        assert all(not record.messages for record in pretraining_docs.records)


def test_activation_batches_require_enough_unique_pretraining_documents() -> None:
    with pytest.raises(ValueError, match="pretraining control has"):
        build_paper_activation_batches(
            build_paper_training_subset(4096, seed=41),
            _pretraining_documents(2),
            seed=43,
            batch_size=4,
            replicates=1,
        )


def test_pretraining_pool_order_does_not_perturb_existing_condition_batches() -> None:
    training = build_paper_training_subset(4096, seed=47)
    documents = _pretraining_documents()
    first = build_paper_activation_batches(
        training,
        documents,
        seed=53,
        batch_size=4,
        replicates=1,
    )
    second = build_paper_activation_batches(
        training,
        tuple(reversed(documents)),
        seed=53,
        batch_size=4,
        replicates=1,
    )

    def existing_ids(batches: tuple[PaperActivationBatch, ...]) -> list[str]:
        return [
            record.record_id
            for batch in batches
            if batch.condition != "random_pretraining_documents"
            for record in batch.records
        ]

    assert existing_ids(first) == existing_ids(second)
