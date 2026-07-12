#!/usr/bin/env python3
"""Run one explicit stage or the complete proof-of-life."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from gradient_geometry_oocr.pipeline import Stage, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("validate-data", "measure", "similarities", "finetune", "report", "all"),
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run_pipeline(root, cast(Stage, arguments.stage))


if __name__ == "__main__":
    main()
