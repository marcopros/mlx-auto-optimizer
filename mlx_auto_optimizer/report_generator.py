"""Generate tuning reports and visualization artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlx_auto_optimizer.types import BenchmarkResult, TuningResult


class ReportGenerator:
    """Write markdown reports and optional matplotlib plots."""

    def __init__(self, output_dir: str | Path = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        session_id: str,
        tuning_result: TuningResult,
        benchmark_results: list[BenchmarkResult],
    ) -> dict[str, Path]:
        artifacts: dict[str, Path] = {}

        json_path = self.output_dir / f"{session_id}_result.json"
        json_path.write_text(json.dumps(tuning_result.to_dict(), indent=2), encoding="utf-8")
        artifacts["json"] = json_path

        md_path = self.output_dir / f"{session_id}_report.md"
        md_path.write_text(self._markdown_report(session_id, tuning_result, benchmark_results))
        artifacts["markdown"] = md_path

        plot_path = self._try_plot(session_id, benchmark_results)
        if plot_path:
            artifacts["plot"] = plot_path

        return artifacts

    def _markdown_report(
        self,
        session_id: str,
        result: TuningResult,
        benchmarks: list[BenchmarkResult],
    ) -> str:
        profile = result.workload_profile
        best = result.best_config
        lines = [
            f"# MLX Auto-Optimizer Report",
            "",
            f"**Session:** `{session_id}`",
            f"**Search strategy:** `{result.search_strategy}`",
            f"**Trials:** {result.total_trials}",
            "",
            "## Workload Profile",
            "",
            f"- Model: `{profile.get('model_name', 'unknown')}`",
            f"- Parameters: {profile.get('num_parameters', 0):,}",
            f"- Layers: {profile.get('num_layers', 0)}",
            f"- Input shape: `{profile.get('input_shape')}`",
            "",
            "## Best Configuration",
            "",
            "```json",
            json.dumps(best, indent=2),
            "```",
            "",
            f"**Objective score:** {result.best_score:.4f}",
        ]

        if result.baseline_throughput is not None and result.best_throughput is not None:
            lines.extend(
                [
                    "",
                    "## Performance vs Baseline (measured)",
                    "",
                    "| Metric | Baseline | Best | Delta |",
                    "|---|---:|---:|---:|",
                    f"| Throughput (samples/s) | {result.baseline_throughput:.1f} | "
                    f"{result.best_throughput:.1f} | "
                    f"{(result.speedup_vs_baseline or 1.0):.2f}x |",
                    f"| Latency p50 (ms) | {result.baseline_latency_ms:.2f} | "
                    f"{result.best_latency_ms:.2f} | "
                    f"{(result.latency_reduction_pct or 0.0):.1f}% lower |",
                    "",
                    f"**Real speedup:** {(result.speedup_vs_baseline or 1.0):.2f}x throughput "
                    f"(composite objective score is a separate ranking signal, not a speedup).",
                    "",
                ]
            )

        precision_md = self._precision_comparison_md(benchmarks)
        if precision_md:
            lines.extend(["", precision_md])

        lines.extend(["## Top Configurations", "", "| Rank | Config | Throughput | Latency p50 | Memory | Score |", "|---|---|---:|---:|---:|---:|"])

        ranked = sorted(benchmarks, key=lambda b: b.objective_score, reverse=True)[:10]
        for i, b in enumerate(ranked, start=1):
            m = b.metrics
            lines.append(
                f"| {i} | `{b.config_id}` | {m.throughput_samples_per_sec:.1f} | "
                f"{m.latency_ms_p50:.2f} ms | {m.peak_memory_mb:.1f} MB | {b.objective_score:.2f} |"
            )

        lines.extend(
            [
                "",
                "## Reproducibility",
                "",
                "- Fixed random seed across trials",
                "- Warm-up iterations before measurement",
                "- Multiple trials per configuration",
                "",
                "## Recommendations",
                "",
                self._recommendations(best, profile),
            ]
        )
        return "\n".join(lines) + "\n"

    def _recommendations(self, best: dict[str, Any], profile: dict[str, Any]) -> str:
        recs = []
        if best.get("precision") == "fp16":
            recs.append("- Use mixed precision (FP16) for higher throughput on Apple GPU.")
        if best.get("use_compile"):
            recs.append("- Enable `mx.compile` operator fusion for this workload.")
        if best.get("batch_size", 0) > 32:
            recs.append("- Larger batch sizes improve throughput; watch unified memory limits.")
        if best.get("device") == "cpu":
            recs.append("- CPU backend won for this workload; verify thermals and thread count.")
        if not recs:
            recs.append("- Default-like settings performed well; gains may be marginal for this model size.")
        if profile.get("num_parameters", 0) < 100_000:
            recs.append("- Small models may be overhead-bound; focus on data loading and compile.")
        return "\n".join(recs)

    @staticmethod
    def _precision_means(benchmarks: list[BenchmarkResult]) -> dict[str, float]:
        """Mean throughput grouped by precision, preserving fp32/fp16/bf16 order."""
        order = ["fp32", "fp16", "bf16"]
        buckets: dict[str, list[float]] = {}
        for b in benchmarks:
            prec = b.config.get("precision", "fp32")
            buckets.setdefault(prec, []).append(b.metrics.throughput_samples_per_sec)
        ordered = [p for p in order if p in buckets]
        ordered += [p for p in buckets if p not in order]
        return {p: sum(buckets[p]) / len(buckets[p]) for p in ordered}

    def _precision_comparison_md(self, benchmarks: list[BenchmarkResult]) -> str:
        means = self._precision_means(benchmarks)
        if len(means) < 1:
            return ""
        counts: dict[str, int] = {}
        for b in benchmarks:
            prec = b.config.get("precision", "fp32")
            counts[prec] = counts.get(prec, 0) + 1

        baseline = means.get("fp32")
        lines = [
            "## Precision Comparison (fp32 vs fp16)",
            "",
            "| Precision | Trials | Mean throughput (samples/s) | Relative to fp32 |",
            "|---|---:|---:|---:|",
        ]
        for prec, mean_tp in means.items():
            rel = f"{mean_tp / baseline:.2f}x" if baseline and baseline > 0 else "—"
            lines.append(f"| `{prec}` | {counts.get(prec, 0)} | {mean_tp:.1f} | {rel} |")
        lines.append("")
        return "\n".join(lines)

    def _try_plot(self, session_id: str, benchmarks: list[BenchmarkResult]) -> Path | None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        if not benchmarks:
            return None

        scores = [b.objective_score for b in benchmarks]
        throughputs = [b.metrics.throughput_samples_per_sec for b in benchmarks]
        memories = [b.metrics.peak_memory_mb for b in benchmarks]
        precisions = [b.config.get("precision", "fp32") for b in benchmarks]

        palette = {"fp32": "#1f77b4", "fp16": "#d62728", "bf16": "#2ca02c"}
        colors = [palette.get(p, "#7f7f7f") for p in precisions]

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].plot(range(len(scores)), scores, marker="o")
        axes[0].set_title("Objective Score")
        axes[0].set_xlabel("Trial")

        axes[1].scatter(memories, throughputs, c=colors, alpha=0.8)
        axes[1].set_xlabel("Peak Memory (MB)")
        axes[1].set_ylabel("Throughput (samples/s)")
        axes[1].set_title("Throughput vs Memory (by precision)")
        seen = []
        handles = []
        for prec, color in palette.items():
            if prec in precisions:
                seen.append(prec)
                handles.append(plt.Line2D([], [], marker="o", linestyle="", color=color))
        if handles:
            axes[1].legend(handles, seen, title="precision", fontsize=8)

        prec_means = self._precision_means(benchmarks)
        labels = list(prec_means.keys())
        values = [prec_means[p] for p in labels]
        bar_colors = [palette.get(p, "#7f7f7f") for p in labels]
        axes[2].bar(labels, values, color=bar_colors)
        axes[2].set_title("Mean Throughput by Precision")
        axes[2].set_ylabel("samples/s")

        fig.tight_layout()
        plot_path = self.output_dir / f"{session_id}_benchmarks.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        return plot_path
