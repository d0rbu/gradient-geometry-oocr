#!/usr/bin/env python3
"""Prepare the pinned OLMo-DCLM random-document control artifact."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import zstandard
from huggingface_hub import hf_hub_download

from gradient_geometry_oocr.artifacts import write_json
from gradient_geometry_oocr.paper_data import PAPER_FUNCTIONS
from gradient_geometry_oocr.paper_pretraining_data import (
    OLMO_DCLM_SAMPLE_FILE,
    OLMO_PRETRAINING_REPO,
    OLMO_PRETRAINING_REVISION,
    select_pretraining_documents,
)


def _rows(path: Path) -> Iterator[dict[str, object]]:
    decompressor = zstandard.ZstdDecompressor()
    with (
        path.open("rb") as compressed,
        decompressor.stream_reader(compressed) as reader,
        io.TextIOWrapper(reader, encoding="utf-8") as text_stream,
    ):
        for line in text_stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError("OLMo pretraining row must be a JSON object")
            yield value


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = Path(
        hf_hub_download(
            repo_id=OLMO_PRETRAINING_REPO,
            repo_type="dataset",
            revision=OLMO_PRETRAINING_REVISION,
            filename=OLMO_DCLM_SAMPLE_FILE,
        )
    ).resolve()
    count = len(PAPER_FUNCTIONS) * 64 * 4
    documents = select_pretraining_documents(
        _rows(source),
        count=count,
        seed=20_260_714,
    )
    destination = root / "artifacts" / "paper_pretraining_control" / "olmo_dclm.json"
    write_json(
        destination,
        {
            "source": {
                "repo_id": OLMO_PRETRAINING_REPO,
                "revision": OLMO_PRETRAINING_REVISION,
                "filename": OLMO_DCLM_SAMPLE_FILE,
                "sampling": "seeded reservoir sample from one DCLM shard",
            },
            "documents": documents,
        },
    )
    print(f"wrote {len(documents)} documents to {destination}")


if __name__ == "__main__":
    main()
