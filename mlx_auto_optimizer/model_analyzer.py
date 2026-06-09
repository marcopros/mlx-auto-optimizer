"""Extract computation graph and workload characteristics from MLX models."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from mlx_auto_optimizer.mlx_env import mlx_available
from mlx_auto_optimizer.types import WorkloadProfile

_MLX_AVAILABLE = mlx_available()


def load_model_module(model_path: str | Path) -> ModuleType:
    """Dynamically import a user model script."""
    path = Path(model_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Model script not found: {path}")

    module_name = f"mlx_auto_model_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _require_callable(module: ModuleType, name: str) -> Callable:
    fn = getattr(module, name, None)
    if not callable(fn):
        raise AttributeError(
            f"Model script must define callable `{name}()`. "
            f"See examples/example.py for the expected interface."
        )
    return fn


def _count_parameters(model: Any) -> int:
    if not _MLX_AVAILABLE:
        return 0
    import mlx.core as mx

    total = 0
    if hasattr(model, "parameters"):
        params = model.parameters()

        def _walk(tree: Any) -> None:
            nonlocal total
            if isinstance(tree, dict):
                for v in tree.values():
                    _walk(v)
            elif isinstance(tree, (list, tuple)):
                for v in tree:
                    _walk(v)
            elif isinstance(tree, mx.array):
                total += tree.size

        _walk(params)
    return total


def _layer_histogram(model: Any) -> tuple[int, dict[str, int]]:
    layer_types: dict[str, int] = {}
    num_layers = 0

    if hasattr(model, "layers"):
        for layer in model.layers:
            name = type(layer).__name__
            layer_types[name] = layer_types.get(name, 0) + 1
            num_layers += 1
    elif hasattr(model, "modules"):
        for module in model.modules():
            name = type(module).__name__
            if name != type(model).__name__:
                layer_types[name] = layer_types.get(name, 0) + 1
                num_layers += 1
    else:
        name = type(model).__name__
        layer_types[name] = 1
        num_layers = 1

    return num_layers, layer_types


def _estimate_activation_bytes(input_shape: tuple[int, ...], dtype_bytes: int = 4) -> int:
    elements = 1
    for dim in input_shape:
        elements *= max(int(dim), 1)
    return elements * dtype_bytes


def analyze_model(model_path: str | Path) -> tuple[Any, WorkloadProfile, dict[str, Callable]]:
    """
    Load and analyze an MLX model script.

    Expected interface in the model script:
      - build_model() -> nn.Module
      - get_sample_input(batch_size: int) -> mx.array | tuple
      - train_step(model, batch) -> scalar loss  (optional)
      - inference_step(model, batch) -> output   (optional)
    """
    module = load_model_module(model_path)
    build_model = _require_callable(module, "build_model")
    get_sample_input = _require_callable(module, "get_sample_input")

    # Preferred contract (enables correct compile/fusion benchmarking):
    #   loss_fn(model, batch) -> scalar  (pure, no mx.eval, no optimizer step)
    #   make_optimizer() -> optim.Optimizer
    loss_fn = getattr(module, "loss_fn", None)
    make_optimizer = getattr(module, "make_optimizer", None)

    # Backward-compatible escape hatch (executed eagerly, never auto-compiled):
    train_step = getattr(module, "train_step", None)
    inference_step = getattr(module, "inference_step", None)

    model = build_model()
    sample = get_sample_input(1)
    input_shape = _infer_input_shape(sample)

    num_layers, layer_types = _layer_histogram(model)
    num_params = _count_parameters(model)

    notes: list[str] = []
    if train_step is None and loss_fn is None:
        notes.append("No loss_fn()/train_step(); training uses a generic L2 loss.")
    if inference_step is None:
        notes.append("No inference_step(); inference benchmarks call model(x) directly.")
    if train_step is not None or inference_step is not None:
        notes.append("Custom *_step hooks run eagerly; compile/fusion is not auto-applied to them.")
    if not _MLX_AVAILABLE:
        notes.append("MLX not installed; analysis is structural only.")

    profile = WorkloadProfile(
        model_name=Path(model_path).stem,
        num_parameters=num_params,
        num_layers=num_layers,
        layer_types=layer_types,
        input_shape=input_shape,
        estimated_activation_bytes=_estimate_activation_bytes(input_shape),
        supports_training=True,
        supports_inference=True,
        notes=notes,
    )

    hooks = {
        "build_model": build_model,
        "get_sample_input": get_sample_input,
        "loss_fn": loss_fn,
        "make_optimizer": make_optimizer,
        "train_step": train_step,
        "inference_step": inference_step,
    }
    return model, profile, hooks


def _infer_input_shape(sample: Any) -> tuple[int, ...]:
    if _MLX_AVAILABLE:
        import mlx.core as mx

        if isinstance(sample, mx.array):
            return tuple(sample.shape)
    if hasattr(sample, "shape"):
        return tuple(sample.shape)
    if isinstance(sample, (list, tuple)) and sample:
        return _infer_input_shape(sample[0])
    return (1,)
