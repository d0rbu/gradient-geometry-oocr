from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch as t

from gradient_geometry_oocr.artifacts import (
    load_tensor_state,
    read_json,
    save_tensor_state,
    to_jsonable,
    write_json,
)


@dataclass(frozen=True)
class Example:
    path: Path
    values: tuple[int, ...]


def test_json_round_trip_handles_dataclasses_paths_and_tuples(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "artifact.json"
    write_json(path, {"example": Example(tmp_path, (1, 2)), "nan": float("nan")})

    loaded = read_json(path)
    assert loaded["example"] == {"path": str(tmp_path), "values": [1, 2]}
    assert loaded["nan"] != loaded["nan"]


def test_to_jsonable_rejects_unknown_objects() -> None:
    with pytest.raises(TypeError, match="cannot serialize"):
        to_jsonable(object())


def test_safetensors_round_trip_preserves_names_shapes_and_dtype(tmp_path: Path) -> None:
    path = tmp_path / "state.safetensors"
    state = {
        "layer.weight": t.arange(6, dtype=t.bfloat16).reshape(2, 3),
        "layer.bias": t.tensor([1.0, 2.0], dtype=t.float32),
    }
    save_tensor_state(path, state)
    loaded = load_tensor_state(path)

    assert set(loaded) == set(state)
    for name in state:
        assert t.equal(loaded[name], state[name])
        assert loaded[name].dtype == state[name].dtype


def test_safetensors_rejects_empty_or_nonfinite_state(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        save_tensor_state(tmp_path / "empty.safetensors", {})
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        save_tensor_state(
            tmp_path / "nan.safetensors",
            {"bad": t.tensor([float("nan")])},
        )
