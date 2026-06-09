"""Command-line interface for MLX Auto-Optimizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlx_auto_optimizer.auto_tuner import AutoTuner, AutoTunerConfig, check_environment
from mlx_auto_optimizer.config_space import SearchSpace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-auto-tune",
        description="Automatically optimize MLX training and inference on Apple Silicon.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to model script (must define build_model, get_sample_input).",
    )
    parser.add_argument(
        "--mode",
        choices=["inference", "train"],
        default="inference",
        help="Benchmark mode (default: inference).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=12,
        help="Number of configurations to evaluate (default: 12).",
    )
    parser.add_argument(
        "--strategy",
        choices=["bayesian", "random", "evolutionary"],
        default="bayesian",
        help="Search strategy (default: bayesian).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up iterations per trial.")
    parser.add_argument("--iters", type=int, default=20, help="Measured iterations per trial.")
    parser.add_argument(
        "--benchmark-trials",
        type=int,
        default=3,
        help="Repeated benchmark trials per configuration.",
    )
    parser.add_argument(
        "--results-db",
        default="results/experiments.db",
        help="SQLite database path for experiment storage.",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory for markdown/json/plot reports.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip default MLX baseline comparison run.",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Print environment info and exit.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch Streamlit dashboard after tuning (requires streamlit).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_env:
        info = check_environment()
        print(json.dumps(info, indent=2))
        if not info["mlx_available"]:
            print(
                "\nWarning: MLX not detected. Benchmarks will run in simulation mode.",
                file=sys.stderr,
            )
        return 0

    model_path = Path(args.model)
    if not model_path.exists():
        parser.error(f"Model script not found: {model_path}")

    tuner = AutoTuner(
        AutoTunerConfig(
            model_path=model_path,
            mode=args.mode,
            num_trials=args.trials,
            search_strategy=args.strategy,
            seed=args.seed,
            warmup_iterations=args.warmup,
            measured_iterations=args.iters,
            benchmark_trials=args.benchmark_trials,
            results_db=args.results_db,
            report_dir=args.report_dir,
            search_space=SearchSpace(),
            run_baseline=not args.no_baseline,
        )
    )

    print(f"Starting MLX Auto-Optimizer session...")
    print(f"  Model:     {model_path}")
    print(f"  Mode:      {args.mode}")
    print(f"  Strategy:  {args.strategy}")
    print(f"  Trials:    {args.trials}")
    print(f"  Seed:      {args.seed}")
    print()

    result = tuner.run()

    print("=" * 60)
    print("TUNING COMPLETE")
    print("=" * 60)
    if result.baseline_throughput and result.best_throughput:
        print("Measured vs baseline:")
        print(
            f"  Throughput:  {result.baseline_throughput:.1f} -> "
            f"{result.best_throughput:.1f} samples/s"
        )
        print(
            f"  Latency p50: {result.baseline_latency_ms:.2f} -> "
            f"{result.best_latency_ms:.2f} ms"
        )
        if result.speedup_vs_baseline:
            print(f"  Real speedup: {result.speedup_vs_baseline:.2f}x")
    print(f"\nObjective score (ranking signal): {result.best_score:.2f}")
    print("\nBest configuration:")
    print(json.dumps(result.best_config, indent=2))
    print(f"\nReports saved to: {args.report_dir}/")

    if args.dashboard:
        try:
            from mlx_auto_optimizer.dashboard import launch_dashboard

            launch_dashboard(args.report_dir)
        except ImportError:
            print("Install dashboard extras: pip install 'mlx-auto-optimizer[dashboard]'")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
