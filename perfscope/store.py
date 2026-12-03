"""SQLite metrics store. The monitor and the runner write here with shared wall clock timestamps,
so every token and every hardware sample can be lined up afterwards."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT,
  exp TEXT, label TEXT, engine TEXT, device TEXT, precision TEXT, threads INTEGER, batch INTEGER,
  model TEXT, prompt_tokens INTEGER, new_tokens INTEGER, repeat INTEGER, n_requests INTEGER,
  t_start REAL, t_end REAL,
  gen_tokens INTEGER, throughput REAL, decode_tps REAL, ttft_mean REAL, ttft_p50 REAL,
  tpot_mean REAL, tpot_p50 REAL, tpot_p95 REAL,
  weight_bytes INTEGER, kv_bytes_per_token INTEGER, params INTEGER,
  achieved_gbs REAL, achieved_gflops REAL, arith_intensity REAL,
  engine_cpu_pct REAL, peak_mem_gb REAL, energy_j_per_token REAL,
  diagnosis TEXT, notes TEXT, extra TEXT
);
CREATE TABLE IF NOT EXISTS requests (
  run_id INTEGER, req_idx INTEGER, prompt_idx INTEGER, prompt_tokens INTEGER, gen_tokens INTEGER,
  ttft REAL, decode_tps REAL, e2e REAL, text TEXT
);
CREATE TABLE IF NOT EXISTS tokens (run_id INTEGER, req_idx INTEGER, prompt_idx INTEGER, tok_idx INTEGER, t REAL);
CREATE TABLE IF NOT EXISTS samples (
  t REAL, cpu_total REAL, cpu_per_core TEXT, cpu_freq_mhz REAL, ram_used_gb REAL, ram_pct REAL,
  gpu_util REAL, gpu_mem_util REAL, vram_used_gb REAL, vram_total_gb REAL, gpu_temp REAL,
  gpu_power_w REAL, gpu_sm_clock REAL, gpu_throttle TEXT
);
CREATE TABLE IF NOT EXISTS quality (
  t REAL, label TEXT, engine TEXT, device TEXT, precision TEXT, metric TEXT, value REAL, n INTEGER, notes TEXT
);
CREATE INDEX IF NOT EXISTS samples_t ON samples(t);
CREATE INDEX IF NOT EXISTS tokens_run ON tokens(run_id);
"""

RUN_COLS = ["exp", "label", "engine", "device", "precision", "threads", "batch", "model", "prompt_tokens",
            "new_tokens", "repeat", "n_requests", "t_start", "t_end", "gen_tokens", "throughput", "decode_tps",
            "ttft_mean", "ttft_p50", "tpot_mean", "tpot_p50", "tpot_p95", "weight_bytes", "kv_bytes_per_token",
            "params", "achieved_gbs", "achieved_gflops", "arith_intensity", "engine_cpu_pct", "peak_mem_gb",
            "energy_j_per_token", "diagnosis", "notes", "extra"]

SAMPLE_COLS = ["t", "cpu_total", "cpu_per_core", "cpu_freq_mhz", "ram_used_gb", "ram_pct", "gpu_util",
               "gpu_mem_util", "vram_used_gb", "vram_total_gb", "gpu_temp", "gpu_power_w", "gpu_sm_clock",
               "gpu_throttle"]


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.con = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        self.con.commit()

    def close(self):
        self.con.close()

    # writes -----------------------------------------------------------------
    def add_run(self, row: dict) -> int:
        row = dict(row)
        if isinstance(row.get("extra"), (dict, list)):
            row["extra"] = json.dumps(row["extra"])
        cols = [c for c in RUN_COLS if c in row]
        with self._lock:
            cur = self.con.execute(f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                                   [row[c] for c in cols])
            self.con.commit()
            return cur.lastrowid

    def add_requests(self, run_id: int, reqs: list[dict], tokens: list[tuple]):
        with self._lock:
            self.con.executemany(
                "INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?)",
                [(run_id, r["req_idx"], r["prompt_idx"], r["prompt_tokens"], r["gen_tokens"], r["ttft"],
                  r["decode_tps"], r["e2e"], r.get("text", "")) for r in reqs])
            self.con.executemany("INSERT INTO tokens VALUES (?,?,?,?,?)", [(run_id, *t) for t in tokens])
            self.con.commit()

    def add_sample(self, s: dict):
        s = dict(s)
        if isinstance(s.get("cpu_per_core"), list):
            s["cpu_per_core"] = json.dumps(s["cpu_per_core"])
        with self._lock:
            self.con.execute(f"INSERT INTO samples VALUES ({','.join('?' * len(SAMPLE_COLS))})",
                             [s.get(c) for c in SAMPLE_COLS])
            self.con.commit()

    def add_quality(self, label, engine, device, precision, metric, value, n, notes=""):
        with self._lock:
            self.con.execute("INSERT INTO quality VALUES (?,?,?,?,?,?,?,?,?)",
                             (time.time(), label, engine, device, precision, metric, value, n, notes))
            self.con.commit()

    # reads ------------------------------------------------------------------
    def samples_between(self, t0: float, t1: float) -> list[dict]:
        cur = self.con.execute("SELECT * FROM samples WHERE t BETWEEN ? AND ? ORDER BY t", (t0, t1))
        out = []
        for row in cur.fetchall():
            d = dict(zip(SAMPLE_COLS, row))
            d["cpu_per_core"] = json.loads(d["cpu_per_core"]) if d["cpu_per_core"] else []
            out.append(d)
        return out

    def df(self, sql: str, params=()):
        import pandas as pd
        return pd.read_sql_query(sql, self.con, params=params)
