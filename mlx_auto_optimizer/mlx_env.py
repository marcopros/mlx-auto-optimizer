"""MLX runtime environment helpers for applying optimization configs."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from mlx_auto_optimizer.config_space import OptimizationConfig

_MLX_AVAILABLE = False
try:
    import mlx.core as mx

    _MLX_AVAILABLE = True
except ImportError:
    mx = None  # type: ignore[assignment]


@dataclass
class MLXRuntime:
    """Snapshot of MLX runtime settings."""

    device: str
    dtype_name: str
    num_threads: int
    use_compile: bool
    memory_layout: str


def mlx_available() -> bool:
    return _MLX_AVAILABLE


def get_default_dtype(precision: str):
    if not _MLX_AVAILABLE:
        raise RuntimeError("MLX is not installed. Install with: pip install mlx")
    if precision == "fp16":
        return mx.float16
    if precision == "bf16":
        return mx.bfloat16
    return mx.float32


def apply_config(config: OptimizationConfig) -> MLXRuntime:
    """Apply optimization settings to the MLX runtime."""
    if not _MLX_AVAILABLE:
        raise RuntimeError("MLX is not installed. Install with: pip install mlx")

    device_name = config.device.lower()
    if device_name == "gpu":
        mx.set_default_device(mx.gpu)
    else:
        mx.set_default_device(mx.cpu)

    os.environ["OMP_NUM_THREADS"] = str(config.num_threads)
    os.environ["MLX_NUM_THREADS"] = str(config.num_threads)

    return MLXRuntime(
        device=device_name,
        dtype_name=config.precision,
        num_threads=config.num_threads,
        use_compile=config.use_compile,
        memory_layout=config.memory_layout,
    )


def cast_inputs(data: Any, precision: str) -> Any:
    """
    Recursively cast array-like inputs to the target precision.

    Only floating-point arrays are cast. Integer arrays (e.g. token ids feeding
    an embedding layer) are left untouched, since casting them to float would
    corrupt index semantics.
    """
    if not _MLX_AVAILABLE:
        return data

    dtype = get_default_dtype(precision)

    if isinstance(data, mx.array):
        if mx.issubdtype(data.dtype, mx.floating):
            return data.astype(dtype)
        return data
    if isinstance(data, (list, tuple)):
        return type(data)(cast_inputs(x, precision) for x in data)
    if isinstance(data, dict):
        return {k: cast_inputs(v, precision) for k, v in data.items()}
    return data


def cast_model(model: Any, precision: str) -> Any:
    """Cast a model's floating-point parameters to the target precision.

    This is the lever that makes the mixed-precision strategy real: for
    token-input models the inputs are integers, so casting only the inputs
    leaves the weights (and thus the whole compute) in fp32. Casting the model
    parameters is what actually exercises fp16/bf16 paths.
    """
    if not _MLX_AVAILABLE or precision == "fp32":
        return model

    dtype = get_default_dtype(precision)
    set_dtype = getattr(model, "set_dtype", None)
    if callable(set_dtype):
        set_dtype(dtype)
        return model

    # Fallback for older MLX: cast floating leaves of the parameter tree.
    def _cast(x):
        if isinstance(x, mx.array) and mx.issubdtype(x.dtype, mx.floating):
            return x.astype(dtype)
        return x

    if hasattr(model, "apply"):
        model.apply(_cast)
    return model


def maybe_compile(fn: Callable, use_compile: bool) -> Callable:
    """Wrap a function with mx.compile when fusion is enabled."""
    if not _MLX_AVAILABLE or not use_compile:
        return fn
    return mx.compile(fn)


def synchronize() -> None:
    """Block until all pending MLX computations have finished on-device.

    Uses ``mx.synchronize`` when available (accurate device-level barrier),
    falling back to forcing a tiny evaluation on older MLX versions.
    """
    if not _MLX_AVAILABLE:
        return
    sync = getattr(mx, "synchronize", None)
    if callable(sync):
        sync()
    else:
        mx.eval(mx.array(0.0))


def clear_compute_cache() -> None:
    """Clear MLX cached buffers/compiled graphs to isolate measurements.

    Best-effort: the available API differs across MLX versions, so each known
    entry point is probed and silently skipped if absent.
    """
    if not _MLX_AVAILABLE:
        return
    for fn_name in ("clear_cache",):
        fn = getattr(mx, fn_name, None)
        if callable(fn):
            fn()
            return
    metal = getattr(mx, "metal", None)
    if metal is not None:
        fn = getattr(metal, "clear_cache", None)
        if callable(fn):
            fn()


def get_hardware_info() -> dict[str, Any]:
    """Collect Apple Silicon / host metadata for reproducibility."""
    import platform

    import psutil

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }
    if _MLX_AVAILABLE:
        info["mlx_default_device"] = str(mx.default_device())
    return info


@contextmanager
def mlx_config_context(config: OptimizationConfig) -> Iterator[MLXRuntime]:
    """Context manager that applies and restores MLX thread env vars."""
    prev_omp = os.environ.get("OMP_NUM_THREADS")
    prev_mlx = os.environ.get("MLX_NUM_THREADS")
    runtime = apply_config(config)
    try:
        yield runtime
    finally:
        if prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = prev_omp
        if prev_mlx is None:
            os.environ.pop("MLX_NUM_THREADS", None)
        else:
            os.environ["MLX_NUM_THREADS"] = prev_mlx
