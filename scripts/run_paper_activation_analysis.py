#!/usr/bin/env python3
"""Measure or reduce paper-gated residual/MLP activation gradients."""

from __future__ import annotations

import argparse
from pathlib import Path

from gradient_geometry_oocr.paper_activation_experiment import (
    PAPER_ACTIVATION_MODEL_KEYS,
    cleanup_paper_measurement_vectors,
    merge_paper_activation_summaries,
    paper_activation_config,
    rebalance_paper_transient_storage,
    reduce_paper_activation_cosines,
    run_paper_activation_measurement,
    run_paper_weight_measurement,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "measure",
            "measure-weights",
            "reduce",
            "reduce-activation",
            "reduce-weights",
            "merge",
            "cleanup-activation",
            "cleanup-weights",
            "rebalance-activation",
            "rebalance-weights",
            "all",
        ),
    )
    parser.add_argument("--model", choices=PAPER_ACTIVATION_MODEL_KEYS, default="olmo2-7b")
    parser.add_argument("--physical-batch-size", type=int, default=32)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--weight-projection-width", type=int, default=16)
    parser.add_argument(
        "--maximum-batches",
        type=int,
        help="stop after this many newly measured batches (for a memory/correctness probe)",
    )
    parser.add_argument(
        "--only-batch-id",
        help="measure only the exact effective-batch ID (for a worst-case probe)",
    )
    parser.add_argument("--transient-storage-dir", type=Path)
    parser.add_argument("--minimum-free-gib", type=float, default=8.0)
    parser.add_argument("--maximum-transient-gib", type=float, default=36.0)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = paper_activation_config(
        root,
        model_key=arguments.model,
        physical_batch_size=arguments.physical_batch_size,
        replicates=arguments.replicates,
        weight_projection_width=arguments.weight_projection_width,
        transient_storage_dir=arguments.transient_storage_dir,
        minimum_free_gib=arguments.minimum_free_gib,
    )
    if arguments.stage in {"measure", "all"}:
        run_paper_activation_measurement(
            config,
            maximum_batches=arguments.maximum_batches,
            only_batch_id=arguments.only_batch_id,
        )
    if arguments.stage in {"measure-weights", "all"}:
        run_paper_weight_measurement(
            config,
            maximum_batches=arguments.maximum_batches,
            only_batch_id=arguments.only_batch_id,
        )
    if arguments.stage in {"reduce", "all"}:
        reduce_paper_activation_cosines(config)
    if arguments.stage == "reduce-activation":
        reduce_paper_activation_cosines(config, source="activation", write_details=False)
    if arguments.stage == "reduce-weights":
        reduce_paper_activation_cosines(config, source="weights", write_details=False)
    if arguments.stage == "merge":
        merge_paper_activation_summaries(config, remove_parts=True)
    if arguments.stage == "cleanup-activation":
        cleanup_paper_measurement_vectors(config, "activation")
    if arguments.stage == "cleanup-weights":
        cleanup_paper_measurement_vectors(config, "weights")
    if arguments.stage == "rebalance-activation":
        rebalance_paper_transient_storage(
            config,
            "activation",
            maximum_transient_gib=arguments.maximum_transient_gib,
        )
    if arguments.stage == "rebalance-weights":
        rebalance_paper_transient_storage(
            config,
            "weights",
            maximum_transient_gib=arguments.maximum_transient_gib,
        )


if __name__ == "__main__":
    main()
