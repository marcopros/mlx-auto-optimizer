"""Reproducible benchmarking protocol for MLX workloads."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import psutil

from mlx_auto_optimizer.config_space import OptimizationConfig
from mlx_auto_optimizer.mlx_env import (
    cast_inputs,
    cast_model,
    clear_compute_cache,
    maybe_compile,
    mlx_available,
    mlx_config_context,
    synchronize,
)
from mlx_auto_optimizer.types import BenchmarkMetrics, BenchmarkResult

_MLX_AVAILABLE = mlx_available()


@dataclass
class BenchmarkProtocol:
    """Reproducible benchmarking settings."""

    seed: int = 42
    warmup_iterations: int = 5
    measured_iterations: int = 20
    num_trials: int = 3
    mode: str = "inference"  # inference | train

    def objective_weights(self) -> dict[str, float]:
        return {
            "throughput": 0.6,
            "latency": 0.25,
            "memory": 0.15,
        }


class BenchmarkRunner:
    """Execute timed MLX benchmarks for a single configuration."""

    def __init__(
        self,
        hooks: dict[str, Callable],
        protocol: BenchmarkProtocol | None = None,
        hardware_info: dict[str, Any] | None = None,
    ) -> None:
        self.hooks = hooks
        self.protocol = protocol or BenchmarkProtocol()
        self.hardware_info = hardware_info or {}
        self._process = psutil.Process()

    def warmup(self, config: OptimizationConfig) -> None:
        """
        One-time, process-level warmup.

        Primes Metal kernels, the lazy-graph JIT and driver init before ANY
        configuration is measured, so the first config (the baseline) is not
        penalized by one-time costs. Results are discarded.
        """
        if not _MLX_AVAILABLE:
            return
        import mlx.core as mx

        mx.random.seed(self.protocol.seed)
        with mlx_config_context(config):
            model = cast_model(self.hooks["build_model"](), config.precision)
            batch = cast_inputs(self.hooks["get_sample_input"](config.batch_size), config.precision)
            if self.protocol.mode == "train":
                step_fn = self._build_train_fn(
                    model, batch, self.hooks.get("train_step"), config
                )
            else:
                step_fn = self._build_inference_fn(
                    model, batch, self.hooks.get("inference_step"), config
                )
            for _ in range(max(self.protocol.warmup_iterations, 3)):
                step_fn()
                synchronize()
        clear_compute_cache()

    def run(self, config: OptimizationConfig) -> BenchmarkResult:
        if not _MLX_AVAILABLE:
            return self._simulate_result(config)

        import mlx.core as mx

        # Isolate each configuration: clear cached compute graphs/buffers so that
        # one config does not benefit from another's warmed-up state.
        clear_compute_cache()
        mx.random.seed(self.protocol.seed)

        trial_throughputs: list[float] = []
        trial_latencies: list[float] = []
        peak_memory_mb = 0.0
        memory_samples: list[float] = []

        start_all = time.perf_counter()
        with mlx_config_context(config):
            build_model = self.hooks["build_model"]
            get_sample_input = self.hooks["get_sample_input"]
            train_step = self.hooks.get("train_step")
            inference_step = self.hooks.get("inference_step")

            model = cast_model(build_model(), config.precision)
            batch = cast_inputs(get_sample_input(config.batch_size), config.precision)
            batch = self._maybe_quantize(batch, config)

            if self.protocol.mode == "train":
                step_fn = self._build_train_fn(model, batch, train_step, config)
            else:
                step_fn = self._build_inference_fn(model, batch, inference_step, config)

            for _trial in range(self.protocol.num_trials):
                self._reset_peak_memory()
                for _ in range(self.protocol.warmup_iterations):
                    step_fn()
                    synchronize()

                latencies_ms: list[float] = []
                for _ in range(self.protocol.measured_iterations):
                    t0 = time.perf_counter()
                    step_fn()
                    synchronize()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    memory_samples.append(self._current_memory_mb())

                batch_size = config.batch_size
                mean_latency = statistics.mean(latencies_ms)
                throughput = (batch_size / mean_latency) * 1000.0 if mean_latency > 0 else 0.0
                trial_throughputs.append(throughput)
                trial_latencies.append(mean_latency)
                peak_memory_mb = max(peak_memory_mb, self._peak_memory_mb())

        duration_sec = time.perf_counter() - start_all
        metrics = BenchmarkMetrics(
            throughput_samples_per_sec=statistics.mean(trial_throughputs),
            latency_ms_p50=statistics.median(trial_latencies),
            latency_ms_p95=self._percentile(trial_latencies, 95),
            peak_memory_mb=peak_memory_mb,
            mean_memory_mb=statistics.mean(memory_samples) if memory_samples else 0.0,
            trial_throughputs=trial_throughputs,
            trial_latencies_ms=trial_latencies,
        )
        score = self._objective_score(metrics)
        return BenchmarkResult(
            config_id=config.config_id(),
            config=config.to_dict(),
            mode=self.protocol.mode,
            metrics=metrics,
            objective_score=score,
            seed=self.protocol.seed,
            hardware=self.hardware_info,
            duration_sec=duration_sec,
        )

    def _build_train_fn(
        self,
        model: Any,
        batch: Any,
        train_step: Callable | None,
        config: OptimizationConfig,
    ) -> Callable:
        import mlx.core as mx
        import mlx.optimizers as optim

        # Escape hatch: user-provided step runs eagerly (own eval), never compiled
        # here to avoid constant-folding a zero-argument closure.
        if train_step is not None:
            return lambda: train_step(model, batch)

        loss_fn = self.hooks.get("loss_fn")
        if loss_fn is None:
            loss_fn = lambda m, x: mx.mean(m(x) ** 2)

        make_optimizer = self.hooks.get("make_optimizer")
        optimizer = make_optimizer() if make_optimizer else optim.SGD(learning_rate=1e-3)

        loss_and_grad = mx.value_and_grad(loss_fn)

        if config.use_compile:
            # Correct compiled stateful step: capture model/optimizer state so the
            # graph is re-executed each call (no constant folding).
            state = [model.state, optimizer.state]

            @partial(mx.compile, inputs=state, outputs=state)
            def step():
                loss, grads = loss_and_grad(model, batch)
                optimizer.update(model, grads)
                return loss

            def fn():
                loss = step()
                mx.eval(loss, state)
                return loss

        else:

            def fn():
                loss, grads = loss_and_grad(model, batch)
                optimizer.update(model, grads)
                mx.eval(loss, model.state, optimizer.state)
                return loss

        return fn

    def _build_inference_fn(
        self,
        model: Any,
        batch: Any,
        inference_step: Callable | None,
        config: OptimizationConfig,
    ) -> Callable:
        import mlx.core as mx

        if inference_step is not None:
            return lambda: inference_step(model, batch)

        # Compile a function OF THE INPUT so the input stays a symbolic argument
        # (prevents folding the whole forward pass into a cached constant).
        forward = maybe_compile(lambda x: model(x), config.use_compile)

        def fn():
            out = forward(batch)
            mx.eval(out)
            return out

        return fn

    def _maybe_quantize(self, batch: Any, config: OptimizationConfig) -> Any:
        if config.quantization == "none" or not _MLX_AVAILABLE:
            return batch
        # Prototype: INT8/INT4 quantization hooks for future mlx.nn.quantized layers
        return batch

    def _objective_score(self, metrics: BenchmarkMetrics) -> float:
        weights = self.protocol.objective_weights()
        # Higher is better. Normalize latency/memory heuristically.
        throughput_term = metrics.throughput_samples_per_sec
        latency_term = 1000.0 / max(metrics.latency_ms_p50, 1e-6)
        memory_term = 1000.0 / max(metrics.peak_memory_mb, 1.0)
        return (
            weights["throughput"] * throughput_term
            + weights["latency"] * latency_term
            + weights["memory"] * memory_term
        )

    def _current_memory_mb(self) -> float:
        return self._process.memory_info().rss / (1024 * 1024)

    def _reset_peak_memory(self) -> None:
        # psutil tracks RSS peak on macOS via memory_info only; use running max
        pass

    def _peak_memory_mb(self) -> float:
        return self._current_memory_mb()

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * (pct / 100.0)
        f = int(k)
        c = min(f + 1, len(sorted_vals) - 1)
        if f == c:
            return sorted_vals[f]
        return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)

    def _simulate_result(self, config: OptimizationConfig) -> BenchmarkResult:
        """Deterministic synthetic benchmark when MLX is unavailable."""
        import hashlib

        digest = int(hashlib.md5(config.config_id().encode()).hexdigest()[:8], 16)
        rng_seed = (digest + self.protocol.seed) % 10_000
        throughput = 50.0 + (rng_seed % 200)
        latency = 1000.0 / max(throughput / max(config.batch_size, 1), 1e-6)
        memory = 100.0 + (rng_seed % 80) + config.batch_size * 0.5

        metrics = BenchmarkMetrics(
            throughput_samples_per_sec=throughput,
            latency_ms_p50=latency,
            latency_ms_p95=latency * 1.1,
            peak_memory_mb=memory,
            mean_memory_mb=memory * 0.9,
            trial_throughputs=[throughput],
            trial_latencies_ms=[latency],
        )
        return BenchmarkResult(
            config_id=config.config_id(),
            config=config.to_dict(),
            mode=self.protocol.mode,
            metrics=metrics,
            objective_score=self._objective_score(metrics),
            seed=self.protocol.seed,
            hardware=self.hardware_info,
            duration_sec=0.01,
        )
