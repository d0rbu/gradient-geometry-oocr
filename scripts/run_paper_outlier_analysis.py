#!/usr/bin/env python3
"""Measure or reduce per-example and activation-norm outlier diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

from gradient_geometry_oocr.paper_activation_experiment import PAPER_ACTIVATION_MODEL_KEYS
from gradient_geometry_oocr.paper_outlier_experiment import (
    paper_outlier_config,
    reduce_paper_outlier_measurement,
    run_paper_outlier_measurement,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "reduce"))
    parser.add_argument("--model", choices=PAPER_ACTIVATION_MODEL_KEYS, required=True)
    parser.add_argument("--physical-batch-size", type=int, default=16)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--projection-width", type=int, default=8)
    parser.add_argument("--minimum-free-gib", type=float, default=8.0)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = paper_outlier_config(
        root,
        model_key=arguments.model,
        physical_batch_size=arguments.physical_batch_size,
        replicates=arguments.replicates,
        projection_width=arguments.projection_width,
        minimum_free_gib=arguments.minimum_free_gib,
    )
    if arguments.stage == "measure":
        run_paper_outlier_measurement(config)
    else:
        reduce_paper_outlier_measurement(config)


if __name__ == "__main__":
    main()
