"""Local experiment storage (SQLite + JSONL export)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlx_auto_optimizer.types import BenchmarkResult, TuningResult


class ResultsDB:
    """SQLite-backed store for benchmark trials and tuning sessions."""

    def __init__(self, db_path: str | Path = "results/experiments.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                config_id TEXT NOT NULL,
                config_json TEXT NOT NULL,
                mode TEXT NOT NULL,
                objective_score REAL NOT NULL,
                throughput REAL,
                latency_p50 REAL,
                latency_p95 REAL,
                peak_memory_mb REAL,
                mean_memory_mb REAL,
                seed INTEGER,
                hardware_json TEXT,
                duration_sec REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tuning_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                model_path TEXT NOT NULL,
                search_strategy TEXT NOT NULL,
                best_config_json TEXT NOT NULL,
                best_score REAL NOT NULL,
                baseline_score REAL,
                speedup REAL,
                total_trials INTEGER,
                profile_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_experiments_session ON experiments(session_id);
            """
        )
        self._conn.commit()

    def save_benchmark(self, session_id: str, result: BenchmarkResult) -> None:
        m = result.metrics
        self._conn.execute(
            """
            INSERT INTO experiments (
                session_id, config_id, config_json, mode, objective_score,
                throughput, latency_p50, latency_p95, peak_memory_mb, mean_memory_mb,
                seed, hardware_json, duration_sec, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                result.config_id,
                json.dumps(result.config),
                result.mode,
                result.objective_score,
                m.throughput_samples_per_sec,
                m.latency_ms_p50,
                m.latency_ms_p95,
                m.peak_memory_mb,
                m.mean_memory_mb,
                result.seed,
                json.dumps(result.hardware),
                result.duration_sec,
                _utc_now(),
            ),
        )
        self._conn.commit()

    def save_tuning_session(self, session_id: str, model_path: str, result: TuningResult) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO tuning_sessions (
                session_id, model_path, search_strategy, best_config_json,
                best_score, baseline_score, speedup, total_trials, profile_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                model_path,
                result.search_strategy,
                json.dumps(result.best_config),
                result.best_score,
                result.baseline_score,
                result.speedup_vs_baseline,
                result.total_trials,
                json.dumps(result.workload_profile),
                _utc_now(),
            ),
        )
        self._conn.commit()

    def list_experiments(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM experiments WHERE session_id = ? ORDER BY objective_score DESC",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def export_jsonl(self, session_id: str, output_path: str | Path) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_experiments(session_id)
        with output.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return output

    def close(self) -> None:
        self._conn.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
