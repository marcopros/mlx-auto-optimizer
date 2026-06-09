"""Optional Streamlit dashboard for experiment visualization."""

from __future__ import annotations

import json
from pathlib import Path


def launch_dashboard(report_dir: str | Path) -> None:
    import subprocess
    import sys

    script = Path(__file__).resolve()
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script), "--", str(report_dir)],
        check=True,
    )


def _load_results(report_dir: Path) -> list[dict]:
    results = []
    for path in sorted(report_dir.glob("*_result.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


if __name__ == "__main__":
    import sys

    try:
        import streamlit as st
    except ImportError as exc:
        raise SystemExit("streamlit is required: pip install streamlit") from exc

    report_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "reports")
    st.set_page_config(page_title="MLX Auto-Optimizer", layout="wide")
    st.title("MLX Auto-Optimizer Dashboard")

    results = _load_results(report_dir)
    if not results:
        st.warning(f"No results found in {report_dir}")
        st.stop()

    latest = results[-1]
    col1, col2, col3 = st.columns(3)
    col1.metric("Best Score", f"{latest['best_score']:.2f}")
    if latest.get("speedup_vs_baseline"):
        col2.metric("Speedup vs Baseline", f"{latest['speedup_vs_baseline']:.2f}x")
    col3.metric("Trials", latest["total_trials"])

    st.subheader("Best Configuration")
    st.json(latest["best_config"])

    st.subheader("Trial History")
    trials = latest.get("all_results", [])
    if trials:
        import pandas as pd

        rows = []
        for t in trials:
            m = t["metrics"]
            rows.append(
                {
                    "config_id": t["config_id"],
                    "throughput": m["throughput_samples_per_sec"],
                    "latency_p50": m["latency_ms_p50"],
                    "memory_mb": m["peak_memory_mb"],
                    "score": t["objective_score"],
                }
            )
        st.dataframe(pd.DataFrame(rows).sort_values("score", ascending=False))
