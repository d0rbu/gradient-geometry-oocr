"""Pinned random-document control from the OLMo 2 pretraining mixture."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from beartype import beartype

from gradient_geometry_oocr.artifacts import read_json

OLMO_PRETRAINING_REPO = "allenai/olmo-mix-1124"
OLMO_PRETRAINING_REVISION = "99ee6aaace88779d1ef099d36251b91101c1679b"
OLMO_DCLM_SAMPLE_FILE = (
    "data/dclm/raw/hero-run-fasttext_for_HF/filtered/"
    "OH_eli5_vs_rw_v2_bigram_200k_train/"
    "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/"
    "global-shard_01_of_10/local-shard_0_of_10/shard_00000000_processed.jsonl.zstd"
)


@beartype
@dataclass(frozen=True)
class PretrainingDocument:
    document_id: str
    text: str
    source_url: str


@beartype
def select_pretraining_documents(
    rows: Iterable[dict[str, object]],
    *,
    count: int,
    seed: int,
    min_characters: int = 1_000,
    max_characters: int = 8_000,
) -> tuple[PretrainingDocument, ...]:
    """Reservoir-sample deterministic long documents from a streamed source shard."""

    if count <= 0 or seed < 0:
        raise ValueError("pretraining control requires positive count and non-negative seed")
    if min_characters <= 0 or max_characters < min_characters:
        raise ValueError("pretraining character bounds are invalid")
    rng = random.Random(seed)
    selected: list[PretrainingDocument] = []
    eligible_count = 0
    for row_index, row in enumerate(rows):
        text = row.get("text")
        source_url = row.get("url")
        if not isinstance(text, str) or len(text) < min_characters:
            continue
        if not isinstance(source_url, str):
            source_url = ""
        document = PretrainingDocument(
            document_id=f"olmo-dclm:{row_index:09d}",
            text=text[:max_characters],
            source_url=source_url,
        )
        eligible_count += 1
        if len(selected) < count:
            selected.append(document)
            continue
        replacement = rng.randrange(eligible_count)
        if replacement < count:
            selected[replacement] = document
    if len(selected) != count:
        raise ValueError(
            f"pretraining source supplied only {len(selected)} eligible documents; need {count}"
        )
    if len({document.document_id for document in selected}) != count:
        raise AssertionError("pretraining document IDs must be unique")
    return tuple(selected)


@beartype
def load_pretraining_documents(path: Path) -> tuple[PretrainingDocument, ...]:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise TypeError("pretraining control artifact must be a JSON object")
    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError("pretraining control artifact lacks source metadata")
    if source.get("repo_id") != OLMO_PRETRAINING_REPO:
        raise ValueError("pretraining control artifact uses the wrong source repository")
    if source.get("revision") != OLMO_PRETRAINING_REVISION:
        raise ValueError("pretraining control artifact uses the wrong source revision")
    raw_documents = payload.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise ValueError("pretraining control artifact has no documents")
    documents: list[PretrainingDocument] = []
    for raw in raw_documents:
        if not isinstance(raw, dict):
            raise TypeError("pretraining document entry must be an object")
        document_id = raw.get("document_id")
        text = raw.get("text")
        source_url = raw.get("source_url")
        if not isinstance(document_id, str) or not isinstance(text, str):
            raise ValueError("pretraining document requires string ID and text")
        if not isinstance(source_url, str):
            raise ValueError("pretraining document source URL must be a string")
        documents.append(PretrainingDocument(document_id, text, source_url))
    if len({document.document_id for document in documents}) != len(documents):
        raise ValueError("pretraining document IDs must be unique")
    return tuple(documents)


__all__ = [
    "OLMO_DCLM_SAMPLE_FILE",
    "OLMO_PRETRAINING_REPO",
    "OLMO_PRETRAINING_REVISION",
    "PretrainingDocument",
    "load_pretraining_documents",
    "select_pretraining_documents",
]
