#!/usr/bin/env python3
"""Run the joint full-parameter paper-direction Functions replication."""

from __future__ import annotations

import argparse
from pathlib import Path

from gradient_geometry_oocr.paper_activation_experiment import (
    PAPER_OLMO3_MODEL_ID,
    PAPER_OLMO3_MODEL_REVISION,
)
from gradient_geometry_oocr.paper_replication import (
    PAPER_LARGE_MODEL_ID,
    PAPER_LARGE_MODEL_REVISION,
    paper_replication_config,
    run_paper_replication,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=int,
        default=16_384,
        help="generated paper-distribution records; must be a multiple of 64",
    )
    parser.add_argument(
        "--preset",
        choices=("1b-full", "7b-lora", "7b-lora-olmo3"),
        default="1b-full",
        help="capacity-matched local replication preset",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="physical batch; gradients are still aggregated into exact effective batches of 64",
    )
    parser.add_argument(
        "--artifacts-name",
        default=None,
        help="subdirectory under artifacts/ (defaults to a preset-specific name)",
    )
    parser.add_argument(
        "--gradient-clipping-mode",
        choices=("effective_batch", "each_backward", "none"),
        default="effective_batch",
        help="clip once per effective batch, after every backward call, or not at all",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--matrix-gradient-activation-rms-cap",
        type=float,
        default=None,
        help="cap projection-input row RMS only for LoRA parameter gradients",
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if arguments.preset == "1b-full":
        config = paper_replication_config(
            root,
            sample_count=arguments.samples,
            artifacts_name=arguments.artifacts_name or "paper_replication",
            micro_batch_size=arguments.micro_batch_size or 32,
            gradient_clipping_mode=arguments.gradient_clipping_mode,
            max_grad_norm=arguments.max_grad_norm,
            matrix_gradient_activation_rms_cap=arguments.matrix_gradient_activation_rms_cap,
        )
    else:
        olmo3 = arguments.preset == "7b-lora-olmo3"
        config = paper_replication_config(
            root,
            sample_count=arguments.samples,
            artifacts_name=arguments.artifacts_name
            or ("paper_replication_olmo3_7b_lora" if olmo3 else "paper_replication_7b_lora"),
            model_id=PAPER_OLMO3_MODEL_ID if olmo3 else PAPER_LARGE_MODEL_ID,
            model_revision=PAPER_OLMO3_MODEL_REVISION if olmo3 else PAPER_LARGE_MODEL_REVISION,
            adaptation_method="lora",
            micro_batch_size=arguments.micro_batch_size or 32,
            learning_rate=2.0e-4,
            lora_rank=32,
            lora_alpha=64,
            gradient_clipping_mode=arguments.gradient_clipping_mode,
            max_grad_norm=arguments.max_grad_norm,
            matrix_gradient_activation_rms_cap=arguments.matrix_gradient_activation_rms_cap,
        )
    run_paper_replication(config)


if __name__ == "__main__":
    main()
