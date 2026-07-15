from __future__ import annotations

from pathlib import Path

import pytest

from gradient_geometry_oocr.artifacts import write_json
from gradient_geometry_oocr.paper_pretraining_data import (
    OLMO_PRETRAINING_REPO,
    OLMO_PRETRAINING_REVISION,
    load_pretraining_documents,
    select_pretraining_documents,
)


def _rows(count: int) -> list[dict[str, object]]:
    return [
        {
            "text": f"document {index} " + ("content " * 30),
            "url": f"https://example.test/{index}",
        }
        for index in range(count)
    ]


def test_pretraining_selection_is_deterministic_unique_and_length_filtered() -> None:
    rows: list[dict[str, object]] = [{"text": "short", "url": ""}, *_rows(20)]

    first = select_pretraining_documents(
        rows,
        count=5,
        seed=7,
        min_characters=100,
        max_characters=120,
    )
    second = select_pretraining_documents(
        rows,
        count=5,
        seed=7,
        min_characters=100,
        max_characters=120,
    )

    assert first == second
    assert len({document.document_id for document in first}) == 5
    assert all(len(document.text) == 120 for document in first)
    with pytest.raises(ValueError, match="only 1 eligible"):
        select_pretraining_documents(
            _rows(1),
            count=2,
            seed=3,
            min_characters=100,
        )


def test_pretraining_artifact_loader_pins_source_and_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "documents.json"
    payload = {
        "source": {
            "repo_id": OLMO_PRETRAINING_REPO,
            "revision": OLMO_PRETRAINING_REVISION,
        },
        "documents": [
            {"document_id": "a", "text": "first document", "source_url": "https://a"},
            {"document_id": "b", "text": "second document", "source_url": "https://b"},
        ],
    }
    write_json(path, payload)

    documents = load_pretraining_documents(path)

    assert [document.document_id for document in documents] == ["a", "b"]
    payload["documents"][1]["document_id"] = "a"
    write_json(path, payload)
    with pytest.raises(ValueError, match="must be unique"):
        load_pretraining_documents(path)
