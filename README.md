# MLX Auto-Optimizer

**Automatic performance tuning for [MLX](https://github.com/ml-explore/mlx) training and inference workloads on Apple Silicon.**

MLX Auto-Optimizer analyzes your model, explores a structured configuration space, benchmarks each candidate on your Mac (M1/M2/M3/M4), and selects the best-performing setup. It is designed as a lightweight, local-first ML systems tool — no cluster required.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         auto_tuner.py (CLI)                         │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          AutoTuner (orchestrator)                   │
│  1. analyze → 2. search → 3. benchmark → 4. store → 5. report     │
└───┬─────────┬──────────┬──────────────┬────────────┬────────────────┘
    │         │          │              │            │
    ▼         ▼          ▼              ▼            ▼
model_    config_    optimizer.py   benchmark_   results_db.py
analyzer  space.py   (Bayesian /    runner.py      (SQLite +
.py                    random /                     JSONL)
                       evolutionary)
                                            │
                                            ▼
                                   report_generator.py
                                   (+ optional dashboard)
```

### Module responsibilities

| Module | Role |
|--------|------|
| `model_analyzer.py` | Loads model scripts, introspects layers/parameters, builds workload profile |
| `config_space.py` | Defines `OptimizationConfig` and searchable hyperparameter space |
| `optimizer.py` | Intelligent search (Bayesian GP, evolutionary) + random baseline |
| `benchmark_runner.py` | Reproducible protocol: seed, warm-up, trials, throughput/latency/memory |
| `results_db.py` | Persists experiments locally (SQLite + JSONL export) |
| `auto_tuner.py` | End-to-end orchestration |
| `report_generator.py` | Markdown/JSON reports and matplotlib plots |
| `mlx_env.py` | Applies MLX runtime settings (device, dtype, compile, threads) |

### Optimization strategies explored

- **Batch size tuning** — throughput vs memory trade-off
- **Mixed precision** — FP32 / FP16 / BF16
- **Memory layout** — row-major vs contiguous input staging
- **Operator fusion** — `mx.compile` JIT compilation
- **Data loading** — worker count and prefetch depth
- **Threading** — `OMP_NUM_THREADS` / `MLX_NUM_THREADS` for Apple CPU cores
- **Quantization** — INT8 hooks (extensible to MLX quantized layers)
- **Device selection** — CPU vs GPU (Metal) backend

### Intelligence layer

- **Bayesian optimization** (default) — Gaussian Process with Expected Improvement
- **Evolutionary search** — elite crossover for mixed discrete/continuous space
- **Random search** — baseline comparison strategy

---

## Folder structure

```
mlx-auto-optimizer/
├── auto_tuner.py              # Top-level CLI entry point
├── pyproject.toml
├── requirements.txt
├── README.md
├── LICENSE
├── examples/
│   ├── example.py             # Toy MLP (smoke test)
│   ├── transformer.py         # Small Transformer encoder
│   └── gpt.py                 # Heavy GPT-style causal decoder (~40M params)
├── mlx_auto_optimizer/
│   ├── __init__.py
│   ├── auto_tuner.py          # Orchestrator
│   ├── benchmark_runner.py
│   ├── cli.py
│   ├── config_space.py
│   ├── dashboard.py           # Optional Streamlit UI
│   ├── mlx_env.py
│   ├── model_analyzer.py
│   ├── optimizer.py
│   ├── report_generator.py
│   ├── results_db.py
│   └── types.py
└── tests/
    ├── test_config_space.py
    └── test_optimizer.py
```

---

## Quick start

### Requirements

- macOS on Apple Silicon (arm64)
- Python 3.10+
- MLX (`pip install mlx`)

### Install

```bash
git clone https://github.com/your-org/mlx-auto-optimizer.git
cd mlx-auto-optimizer
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Example usage

```bash
# Run auto-tuning on the toy MLP (fast smoke test, inference mode)
python auto_tuner.py --model examples/example.py

# Realistic workload: small Transformer encoder (recommended)
python auto_tuner.py --model examples/transformer.py --trials 15

# Heavy workload: GPT-style causal decoder (~40M params, compute-bound)
python auto_tuner.py --model examples/gpt.py --trials 12

# Scale the GPT workload via env vars (no code changes)
GPT_LAYERS=12 GPT_DIM=768 GPT_HEADS=12 GPT_SEQ_LEN=512 \
    python auto_tuner.py --model examples/gpt.py --trials 12

# Training mode with more trials
python auto_tuner.py --model examples/transformer.py --mode train --trials 20

# Compare search strategies
python auto_tuner.py --model examples/transformer.py --strategy random --trials 15
python auto_tuner.py --model examples/transformer.py --strategy bayesian --trials 15

# Check environment
python auto_tuner.py --check-env --model examples/example.py
```

> **Note on the toy MLP:** `examples/example.py` is intentionally tiny and
> overhead-bound, so tuning gains are mostly noise (random search may match
> Bayesian). Use `examples/transformer.py` to see the optimizer add real value.

### Model script interface

Your model file must expose:

```python
def build_model(): ...          # required → mlx.nn.Module
def get_sample_input(batch_size): ...  # required → mx.array or batch
def train_step(model, batch): ...      # optional
def inference_step(model, batch): ...  # optional
```

See [`examples/example.py`](examples/example.py).

---

## Benchmarking protocol

Every configuration is evaluated with:

1. **Fixed seed** (`--seed`, default 42) across MLX random ops
2. **Warm-up iterations** (`--warmup`, default 5) to stabilize Metal kernels
3. **Measured iterations** (`--iters`, default 20) per trial
4. **Multiple trials** (`--benchmark-trials`, default 3) per config

**Metrics collected:**

| Metric | Description |
|--------|-------------|
| Throughput | samples/sec |
| Latency p50 / p95 | per-batch milliseconds |
| Peak / mean memory | process RSS (unified memory aware) |
| Objective score | weighted combination, used **only** to rank configs |

A **default MLX baseline** config is always benchmarked first.

**Speedup is measured, not a score ratio.** The reported `speedup_vs_baseline`
is the ratio of measured throughput (samples/sec) between the best config and
the baseline — comparable even when batch sizes differ. The composite objective
score is an internal ranking signal and is *not* reported as a speedup.

To keep measurements fair and avoid cross-config contamination, the runner:

- performs a **one-time process warmup** before the first config, so the
  baseline is not penalized by one-time Metal/JIT compilation,
- **clears the compute cache** between configurations,
- runs per-config warm-up iterations and multiple trials.

---

## Outputs

After a run, find artifacts in `reports/`:

- `{session}_report.md` — human-readable analysis
- `{session}_result.json` — machine-readable best config
- `{session}_benchmarks.png` — throughput/memory plots
- `{session}.jsonl` — all trials

SQLite database: `results/experiments.db`

---

## Optional dashboard

```bash
pip install 'mlx-auto-optimizer[dashboard]'
python auto_tuner.py --model examples/example.py --dashboard
```

---

## Future research directions

- **Graph-level fusion analysis** — inspect MLX lazy graphs to suggest compile boundaries
- **Adaptive batching** — dynamic batch size under memory pressure on unified memory
- **LLM-specific search spaces** — KV-cache dtype, prefill vs decode tuning (mlx-lm integration)
- **Multi-objective Pareto search** — explicit latency vs memory trade-off curves
- **Online tuning** — mid-training reconfiguration with low overhead
- **Hardware counters** — integrate `powermetrics` / Metal GPU timeline for energy-aware tuning
- **INT4 quantization** — deeper integration with MLX quantized matmul paths

---

## License

MIT — see [LICENSE](LICENSE).
