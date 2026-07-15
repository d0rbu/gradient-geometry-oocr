#!/usr/bin/env python3
"""Run the higher-sample base versus preserved-adapter reflection evaluation."""

from pathlib import Path

from gradient_geometry_oocr.paper_checkpoint_evaluation import (
    paper_checkpoint_evaluation_config,
    run_paper_checkpoint_evaluation,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    run_paper_checkpoint_evaluation(paper_checkpoint_evaluation_config(root))


if __name__ == "__main__":
    main()
