"""Shared types for benchmarking and analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class WorkloadProfile:
    """Characteristics extracted from an MLX model or script."""

    model_name: str
    num_parameters: int
    num_layers: int
    layer_types: dict[str, int]
    input_shape: tuple[int, ...]
    estimated_activation_bytes: int
    supports_training: bool
    supports_inference: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkMetrics:
    """Aggregated metrics from multiple benchmark trials."""

    throughput_samples_per_sec: float
    latency_ms_p50: float
    latency_ms_p95: float
    peak_memory_mb: float
    mean_memory_mb: float
    trial_throughputs: list[float] = field(default_factory=list)
    trial_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Single benchmark run for one configuration."""

    config_id: str
    config: dict[str, Any]
    mode: str  # "train" | "inference"
    metrics: BenchmarkMetrics
    objective_score: float
    seed: int
    hardware: dict[str, Any]
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["metrics"] = self.metrics.to_dict()
        return data


@dataclass
class TuningResult:
    """Final output of an auto-tuning session."""

    best_config: dict[str, Any]
    best_score: float
    baseline_score: float | None
    # Real, hardware-measured comparison (not composite-score ratios).
    speedup_vs_baseline: float | None  # baseline_throughput -> best_throughput ratio
    latency_reduction_pct: float | None
    best_throughput: float | None
    baseline_throughput: float | None
    best_latency_ms: float | None
    baseline_latency_ms: float | None
    total_trials: int
    search_strategy: str
    workload_profile: dict[str, Any]
    all_results: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
