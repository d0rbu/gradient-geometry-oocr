"""Strict JSON and safetensors artifact I/O."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch as t
from beartype import beartype
from jaxtyping import Float, jaxtyped
from safetensors.torch import load_file, save_file

AnyFloatTensor = Float[t.Tensor, "..."]


@beartype
def to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")


@beartype
def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(to_jsonable(value), indent=2, sort_keys=True, allow_nan=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized + "\n", encoding="utf-8")
    temporary.replace(path)


@beartype
def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


@jaxtyped(typechecker=beartype)
def save_tensor_state(path: Path, state: dict[str, AnyFloatTensor]) -> None:
    if not state:
        raise ValueError("tensor state must not be empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state: dict[str, t.Tensor] = {}
    for name, tensor in state.items():
        if tensor.device.type != "cpu":
            raise ValueError(f"tensor {name} must be offloaded to CPU before saving")
        cpu_state[name] = tensor.contiguous()
    for dtype in {tensor.dtype for tensor in cpu_state.values()}:
        names = tuple(name for name, tensor in cpu_state.items() if tensor.dtype == dtype)
        validation = t.cat(tuple(cpu_state[name].reshape(-1) for name in names))
        if bool(t.isfinite(validation).all().item()):
            continue
        for name in names:
            if not bool(t.isfinite(cpu_state[name]).all().item()):
                raise FloatingPointError(f"tensor {name} contains NaN or Inf")
        raise FloatingPointError("tensor state contains unidentified NaN or Inf")
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(cpu_state, temporary)
    temporary.replace(path)


@jaxtyped(typechecker=beartype)
def load_tensor_state(path: Path) -> dict[str, AnyFloatTensor]:
    if not path.is_file():
        raise FileNotFoundError(path)
    state = load_file(path, device="cpu")
    if not state:
        raise ValueError(f"tensor state {path} is empty")
    for name, tensor in state.items():
        if not bool(t.isfinite(tensor).all().item()):
            raise FloatingPointError(f"tensor {name} in {path} contains NaN or Inf")
    return state
