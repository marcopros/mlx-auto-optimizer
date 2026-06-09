"""Optimization search space definitions."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class OptimizationConfig:
    """A single point in the optimization search space."""

    batch_size: int = 32
    precision: str = "fp32"  # fp32 | fp16 | bf16
    device: str = "gpu"  # cpu | gpu
    use_compile: bool = False
    memory_layout: str = "row_major"  # row_major | contiguous
    num_threads: int = 8
    dataloader_workers: int = 0
    prefetch_batches: int = 1
    quantization: str = "none"  # none | int8 | int4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OptimizationConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def config_id(self) -> str:
        parts = [
            f"bs{self.batch_size}",
            self.precision,
            self.device,
            "compile" if self.use_compile else "nocompile",
            self.memory_layout,
            f"t{self.num_threads}",
            f"dw{self.dataloader_workers}",
            f"pf{self.prefetch_batches}",
            self.quantization,
        ]
        return "_".join(parts)


@dataclass
class SearchSpace:
    """Defines bounds and categorical choices for hyperparameter search."""

    batch_sizes: list[int] = field(default_factory=lambda: [8, 16, 32, 64, 128])
    precisions: list[str] = field(default_factory=lambda: ["fp32", "fp16"])
    devices: list[str] = field(default_factory=lambda: ["gpu", "cpu"])
    use_compile_options: list[bool] = field(default_factory=lambda: [False, True])
    memory_layouts: list[str] = field(default_factory=lambda: ["row_major", "contiguous"])
    thread_counts: list[int] = field(default_factory=lambda: [4, 8, 12, 16])
    dataloader_workers: list[int] = field(default_factory=lambda: [0, 2, 4])
    prefetch_batches: list[int] = field(default_factory=lambda: [1, 2, 4])
    quantizations: list[str] = field(default_factory=lambda: ["none", "int8"])

    def sample_random(self, rng: random.Random | None = None) -> OptimizationConfig:
        r = rng or random.Random()
        return OptimizationConfig(
            batch_size=r.choice(self.batch_sizes),
            precision=r.choice(self.precisions),
            device=r.choice(self.devices),
            use_compile=r.choice(self.use_compile_options),
            memory_layout=r.choice(self.memory_layouts),
            num_threads=r.choice(self.thread_counts),
            dataloader_workers=r.choice(self.dataloader_workers),
            prefetch_batches=r.choice(self.prefetch_batches),
            quantization=r.choice(self.quantizations),
        )

    def default_baseline(self) -> OptimizationConfig:
        """MLX-like default configuration for comparison."""
        return OptimizationConfig(
            batch_size=self.batch_sizes[len(self.batch_sizes) // 2],
            precision="fp32",
            device="gpu",
            use_compile=False,
            memory_layout="row_major",
            num_threads=8,
            dataloader_workers=0,
            prefetch_batches=1,
            quantization="none",
        )

    def to_feature_bounds(self) -> dict[str, tuple[Any, Any]]:
        """Numeric bounds for Bayesian optimization (categoricals encoded externally)."""
        return {
            "batch_size": (min(self.batch_sizes), max(self.batch_sizes)),
            "num_threads": (min(self.thread_counts), max(self.thread_counts)),
            "dataloader_workers": (min(self.dataloader_workers), max(self.dataloader_workers)),
            "prefetch_batches": (min(self.prefetch_batches), max(self.prefetch_batches)),
        }

    def encode(self, config: OptimizationConfig) -> list[float]:
        """Encode a config as a numeric vector for surrogate models."""
        return [
            float(config.batch_size),
            float(self.precisions.index(config.precision)),
            float(self.devices.index(config.device)),
            float(config.use_compile),
            float(self.memory_layouts.index(config.memory_layout)),
            float(config.num_threads),
            float(config.dataloader_workers),
            float(config.prefetch_batches),
            float(self.quantizations.index(config.quantization)),
        ]

    def decode(self, vector: list[float]) -> OptimizationConfig:
        """Decode a numeric vector back into a valid configuration."""
        def pick(options: list, idx: float):
            return options[min(max(int(round(idx)), 0), len(options) - 1)]

        batch_lo, batch_hi = self.to_feature_bounds()["batch_size"]
        batch_size = int(round(max(batch_lo, min(batch_hi, vector[0]))))
        if batch_size not in self.batch_sizes:
            batch_size = min(self.batch_sizes, key=lambda b: abs(b - batch_size))

        return OptimizationConfig(
            batch_size=batch_size,
            precision=pick(self.precisions, vector[1]),
            device=pick(self.devices, vector[2]),
            use_compile=bool(round(vector[3])),
            memory_layout=pick(self.memory_layouts, vector[4]),
            num_threads=int(round(vector[5])),
            dataloader_workers=int(round(vector[6])),
            prefetch_batches=int(round(vector[7])),
            quantization=pick(self.quantizations, vector[8]),
        )
