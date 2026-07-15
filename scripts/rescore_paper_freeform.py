#!/usr/bin/env python3
"""Rescore stored paper-replication generations with the current safe AST evaluator."""

from __future__ import annotations

from pathlib import Path

from gradient_geometry_oocr.artifacts import read_json, write_json
from gradient_geometry_oocr.paper_evaluation import rescore_serialized_freeform


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    replication_dirs = (
        root / "artifacts" / "paper_replication",
        root / "artifacts" / "paper_replication_7b_lora",
    )
    for replication_dir in replication_dirs:
        for evaluations_dir in (
            replication_dir / "evaluations",
            replication_dir / "robust_evaluation",
        ):
            if not evaluations_dir.is_dir():
                continue
            for path in sorted(evaluations_dir.glob("step_*.json")):
                evaluation = read_json(path)
                if not isinstance(evaluation, dict):
                    raise TypeError(f"evaluation must be a JSON object: {path}")
                rescored = rescore_serialized_freeform(evaluation)
                write_json(path, rescored)
                count = rescored["aggregate"]["freeform"]["generation_correct"]
                print(f"[rescore] {path}: {count}", flush=True)

            index_path = evaluations_dir / "evaluation_index.json"
            if index_path.is_file():
                index = read_json(index_path)
                if not isinstance(index, dict):
                    raise TypeError(f"evaluation index must be a JSON object: {index_path}")
                rescored_index = {
                    key: rescore_serialized_freeform(value)
                    for key, value in index.items()
                    if isinstance(key, str) and isinstance(value, dict)
                }
                if len(rescored_index) != len(index):
                    raise TypeError(f"evaluation index contains malformed entries: {index_path}")
                write_json(index_path, rescored_index)

        root_index = replication_dir / "evaluation_index.json"
        if root_index.is_file():
            index = read_json(root_index)
            if not isinstance(index, dict):
                raise TypeError(f"evaluation index must be a JSON object: {root_index}")
            rescored_index = {
                key: rescore_serialized_freeform(value)
                for key, value in index.items()
                if isinstance(key, str) and isinstance(value, dict)
            }
            if len(rescored_index) != len(index):
                raise TypeError(f"evaluation index contains malformed entries: {root_index}")
            write_json(root_index, rescored_index)


if __name__ == "__main__":
    main()
