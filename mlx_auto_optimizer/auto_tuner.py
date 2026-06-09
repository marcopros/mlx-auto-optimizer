"""Main auto-tuning orchestration."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlx_auto_optimizer.benchmark_runner import BenchmarkProtocol, BenchmarkRunner
from mlx_auto_optimizer.config_space import OptimizationConfig, SearchSpace
from mlx_auto_optimizer.mlx_env import get_hardware_info, mlx_available
from mlx_auto_optimizer.model_analyzer import analyze_model
from mlx_auto_optimizer.optimizer import SearchState, SearchTrial, get_strategy
from mlx_auto_optimizer.report_generator import ReportGenerator
from mlx_auto_optimizer.results_db import ResultsDB
from mlx_auto_optimizer.types import BenchmarkResult, TuningResult


@dataclass
class AutoTunerConfig:
    model_path: str | Path
    mode: str = "inference"
    num_trials: int = 12
    search_strategy: str = "bayesian"
    seed: int = 42
    warmup_iterations: int = 5
    measured_iterations: int = 20
    benchmark_trials: int = 3
    results_db: str | Path = "results/experiments.db"
    report_dir: str | Path = "reports"
    search_space: SearchSpace | None = None
    run_baseline: bool = True


class AutoTuner:
    """End-to-end MLX workload auto-tuner."""

    def __init__(self, config: AutoTunerConfig) -> None:
        self.config = config
        self.space = config.search_space or SearchSpace()
        self.session_id = f"tune_{uuid.uuid4().hex[:10]}"

    def run(self) -> TuningResult:
        model_path = Path(self.config.model_path)
        _, profile, hooks = analyze_model(model_path)

        protocol = BenchmarkProtocol(
            seed=self.config.seed,
            warmup_iterations=self.config.warmup_iterations,
            measured_iterations=self.config.measured_iterations,
            num_trials=self.config.benchmark_trials,
            mode=self.config.mode,
        )
        hardware = get_hardware_info()
        runner = BenchmarkRunner(hooks=hooks, protocol=protocol, hardware_info=hardware)

        db = ResultsDB(self.config.results_db)
        strategy = get_strategy(self.config.search_strategy, seed=self.config.seed)
        state = SearchState()
        state.rng.seed(self.config.seed)

        # Process-level warmup primes Metal kernels / lazy-graph JIT once, so the
        # first measured configuration (the baseline) is not unfairly penalized.
        runner.warmup(self.space.default_baseline())

        benchmark_results: list[BenchmarkResult] = []
        baseline_score: float | None = None
        baseline_result: BenchmarkResult | None = None

        if self.config.run_baseline:
            baseline = self.space.default_baseline()
            baseline_result = runner.run(baseline)
            benchmark_results.append(baseline_result)
            baseline_score = baseline_result.objective_score
            strategy.register(state, baseline, baseline_score)
            db.save_benchmark(self.session_id, baseline_result)

        while len(state.observed()) < self.config.num_trials:
            candidate = strategy.suggest(self.space, state)
            if any(t.config.config_id() == candidate.config_id() for t in state.trials):
                candidate = self.space.sample_random(state.rng)

            state.trials.append(SearchTrial(config=candidate))

            result = runner.run(candidate)
            benchmark_results.append(result)
            strategy.register(state, candidate, result.objective_score)
            db.save_benchmark(self.session_id, result)

        best_trial = state.best()
        if best_trial is None:
            raise RuntimeError("No successful trials recorded.")

        best_result = next(
            (b for b in benchmark_results if b.config_id == best_trial.config.config_id()),
            None,
        )

        # Real speedup is throughput-based (samples/sec), which is comparable across
        # configs even when batch sizes differ. The objective score is NOT used here.
        speedup: float | None = None
        latency_reduction_pct: float | None = None
        best_throughput = best_result.metrics.throughput_samples_per_sec if best_result else None
        baseline_throughput = (
            baseline_result.metrics.throughput_samples_per_sec if baseline_result else None
        )
        best_latency = best_result.metrics.latency_ms_p50 if best_result else None
        baseline_latency = baseline_result.metrics.latency_ms_p50 if baseline_result else None

        if baseline_throughput and best_throughput and baseline_throughput > 0:
            speedup = best_throughput / baseline_throughput
        if baseline_latency and best_latency and baseline_latency > 0:
            latency_reduction_pct = (baseline_latency - best_latency) / baseline_latency * 100.0

        tuning_result = TuningResult(
            best_config=best_trial.config.to_dict(),
            best_score=best_trial.score or 0.0,
            baseline_score=baseline_score,
            speedup_vs_baseline=speedup,
            latency_reduction_pct=latency_reduction_pct,
            best_throughput=best_throughput,
            baseline_throughput=baseline_throughput,
            best_latency_ms=best_latency,
            baseline_latency_ms=baseline_latency,
            total_trials=len(state.observed()),
            search_strategy=strategy.name,
            workload_profile=profile.to_dict(),
            all_results=[b.to_dict() for b in benchmark_results],
        )

        db.save_tuning_session(self.session_id, str(model_path), tuning_result)
        db.export_jsonl(self.session_id, Path(self.config.report_dir) / f"{self.session_id}.jsonl")
        db.close()

        reporter = ReportGenerator(self.config.report_dir)
        reporter.generate(self.session_id, tuning_result, benchmark_results)

        return tuning_result

    def apply_best_config(self, tuning_result: TuningResult) -> OptimizationConfig:
        """Return the best config as a typed object for downstream use."""
        return OptimizationConfig.from_dict(tuning_result.best_config)


def check_environment() -> dict[str, Any]:
    """Validate runtime environment for tuning."""
    return {
        "mlx_available": mlx_available(),
        "hardware": get_hardware_info(),
    }
