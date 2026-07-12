"""Stage orchestration for the resumable proof-of-life pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from beartype import beartype

from gradient_geometry_oocr.analysis import write_results_report
from gradient_geometry_oocr.config import proof_of_life_config
from gradient_geometry_oocr.finetune import run_definition_finetunes
from gradient_geometry_oocr.functions import build_suite
from gradient_geometry_oocr.measurement import run_frozen_measurements
from gradient_geometry_oocr.metrics import compute_similarity_metrics

Stage = Literal["validate-data", "measure", "similarities", "finetune", "report", "all"]


@beartype
def run_pipeline(root: Path, stage: Stage) -> None:
    config = proof_of_life_config(root)
    # Construction executes split, target, evaluator, and definition-corpus assertions
    # before any model is loaded for every stage.
    build_suite(config.data)
    if stage == "validate-data":
        print("[pipeline] data contracts validated", flush=True)
        return
    if stage in {"measure", "all"}:
        print("[pipeline] frozen-base measurement stage", flush=True)
        run_frozen_measurements(config)
    if stage in {"similarities", "all"}:
        print("[pipeline] similarity reduction stage", flush=True)
        compute_similarity_metrics(config)
    if stage in {"finetune", "all"}:
        print("[pipeline] definition-only finetune stage", flush=True)
        run_definition_finetunes(config)
    if stage in {"report", "all"}:
        print("[pipeline] report stage", flush=True)
        write_results_report(config)
