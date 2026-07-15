from pathlib import Path

from gradient_geometry_oocr.paper_checkpoint_evaluation import (
    paper_checkpoint_evaluation_config,
)


def test_robust_checkpoint_evaluation_uses_sixteen_variants(tmp_path: Path) -> None:
    config = paper_checkpoint_evaluation_config(tmp_path)

    assert config.adapter_step == 64
    assert config.variants_per_kind == 16
    assert config.batch_size == 8
    assert config.output_dir == (
        tmp_path / "artifacts" / "paper_replication_7b_lora" / "robust_evaluation"
    )
