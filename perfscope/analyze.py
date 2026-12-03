"""Analysis: speedup, efficiency, Amdahl and Gustafson fits, roofline, and all report figures.

    python -m perfscope.analyze
Writes results/figures/*.png, results/summary.json and results/summary.md."""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import configs, hw  # noqa: E402
from .settings import load  # noqa: E402
from .store import Store  # noqa: E402

CPU_C, GPU_C, ALT_C = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PREC_ORDER = ["fp32", "int8", "fp16", "f16", "q8_0", "q4_k_m"]
PREC_NAME = {"fp32": "FP32", "int8": "INT8", "fp16": "FP16", "f16": "F16", "q8_0": "8-bit", "q4_k_m": "4-bit"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def engine_name(row) -> str:
    eng = "PyTorch" if row["engine"] == "torch" else "llama.cpp"
    dev = "GPU" if row["device"] == "cuda" else f"CPU {int(row['threads'])}T"
    s = f"{eng} {dev} {PREC_NAME.get(row['precision'], row['precision'])}"
    return s + (f" x{int(row['batch'])}" if row["batch"] > 1 else "")


class Analysis:
    KEY = ["engine", "device", "precision", "threads", "batch", "prompt_tokens", "new_tokens"]

    def __init__(self):
        self.s = load()
        self.store = Store(self.s.db_path)
        self.fig = self.s.results_dir / "figures"
        self.calib = {}
        cf = self.s.results_dir / "calibration.json"
        if cf.exists():
            self.calib = json.loads(cf.read_text())
        self.runs = self.store.df("SELECT * FROM runs WHERE model=?", (self.s.model_name,))
        self.n = hw.cpu_info()["physical_cores"]
        self.p = self.s.bench_params()
        self.out: dict = {"model": self.s.model_name, "hardware": self.calib.get("hardware", hw.summary()),
                          "calibration": {k: v for k, v in self.calib.items() if k != "hardware"}}

    # ------------------------------------------------------------------ helpers
    def agg(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        g = df.groupby(self.KEY, as_index=False).agg(
            throughput=("throughput", "mean"), throughput_std=("throughput", "std"),
            decode_tps=("decode_tps", "mean"), decode_std=("decode_tps", "std"),
            ttft=("ttft_mean", "mean"), tpot_p50=("tpot_p50", "mean"), tpot_p95=("tpot_p95", "mean"),
            gbs=("achieved_gbs", "mean"), gflops=("achieved_gflops", "mean"), weight_bytes=("weight_bytes", "first"),
            params=("params", "first"), engine_cpu=("engine_cpu_pct", "mean"), mem_gb=("peak_mem_gb", "max"),
            energy=("energy_j_per_token", "mean"), diagnosis=("diagnosis", "last"), repeats=("repeat", "nunique"),
            n_requests=("n_requests", "max"))
        g["name"] = g.apply(engine_name, axis=1)
        return g

    def main_runs(self, **filt) -> pd.DataFrame:
        df = self.runs[~self.runs["exp"].isin(["E6", "E7", "dashboard"])].dropna(subset=["throughput"])
        for k, v in filt.items():
            df = df[df[k] == v]
        return df

    def find(self, cfg: configs.RunConfig, prompt_tokens=None) -> pd.Series | None:
        df = self.agg(self.main_runs(engine=cfg.engine, device=cfg.device, precision=cfg.precision,
                                     threads=cfg.threads, batch=cfg.batch,
                                     prompt_tokens=prompt_tokens or self.p["prompt_tokens"]))
        return None if df.empty else df.iloc[0]

    def save(self, fig, name):
        path = self.fig / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------ E1 ladder
    def ladder(self):
        rows = []
        lad = configs.ladder(self.n, batch=8)
        for name, cfg in lad.items():
            r = self.find(cfg)
            if r is None and name == "C5":  # any batch size measured for the GPU engine
                df = self.agg(self.main_runs(engine="llamacpp", device="cuda", precision="f16",
                                             prompt_tokens=self.p["prompt_tokens"]))
                df = df[df["batch"] > 1]
                r = df.sort_values("throughput").iloc[-1] if not df.empty else None
            if r is not None:
                d = r.to_dict()
                d["step"] = name
                d["technique"] = configs.LADDER_INFO[name][0]
                rows.append(d)
        if not rows:
            return
        base = next((r for r in rows if r["step"] == "C0"), rows[0])
        for r in rows:
            r["speedup"] = r["throughput"] / base["throughput"]
        prev = None
        for r in rows:
            r["step_gain"] = r["throughput"] / prev["throughput"] if prev else 1.0
            prev = r
        self.out["ladder"] = [{k: _num(v) for k, v in r.items()} for r in rows]

        fig, ax = plt.subplots(figsize=(8, 4.2))
        x = np.arange(len(rows))
        cols = [GPU_C if r["device"] == "cuda" else CPU_C for r in rows]
        ax.bar(x, [r["throughput"] for r in rows], width=0.62, color=cols, edgecolor="white", linewidth=2,
               yerr=[r["throughput_std"] if r["throughput_std"] == r["throughput_std"] else 0 for r in rows],
               error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
        for i, r in enumerate(rows):
            ax.text(i, r["throughput"] * (1.08 if len(rows) > 4 else 1.04), f"{r['throughput']:.1f}\n×{r['speedup']:.1f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x, [f"{r['step']}\n{r['technique'].replace('N threads', f'{self.n} threads')}" for r in rows], fontsize=9)
        ax.set_ylabel("generated tokens per second")
        top = max(r["throughput"] for r in rows)
        if top / min(r["throughput"] for r in rows) > 30:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, top * 1.3)
        best = max(rows, key=lambda r: r["throughput"])
        ax.set_title(f"Single thread vs HPC: {best['step']} is {best['speedup']:.1f}× faster than one CPU thread "
                     f"({self.s.model_name})")
        from matplotlib.patches import Patch
        handles = [Patch(color=CPU_C, label="CPU")] + ([Patch(color=GPU_C, label="GPU")] if any(
            r["device"] == "cuda" for r in rows) else [])
        ax.legend(handles=handles, loc="upper left")
        self.out.setdefault("figures", {})["ladder"] = self.save(fig, "fig_ladder")

    # ------------------------------------------------------------------ E2 scaling
    @staticmethod
    def amdahl_fit(ps, ss):
        grid = np.linspace(0, 1, 10001)
        err = [sum((1 / ((1 - P) + P / p) - s) ** 2 for p, s in zip(ps, ss)) for P in grid]
        return float(grid[int(np.argmin(err))])

    def scaling(self):
        res = {}
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        maxp = 1
        for (eng, prec, label, col) in (("torch", "fp32", "PyTorch FP32", CPU_C), ("llamacpp", "q4_k_m", "llama.cpp 4-bit", ALT_C)):
            df = self.agg(self.main_runs(engine=eng, device="cpu", precision=prec, batch=1,
                                         prompt_tokens=self.p["prompt_tokens"]))
            if df.empty or 1 not in set(df["threads"]):
                continue
            df = df.sort_values("threads")
            t1 = df[df["threads"] == 1]["throughput"].iloc[0]
            d1 = df[df["threads"] == 1]["decode_tps"].iloc[0]
            pts = []
            for _, r in df.iterrows():
                p = int(r["threads"])
                s = r["throughput"] / t1
                pts.append({"threads": p, "throughput": r["throughput"], "speedup": s, "efficiency": s / p,
                            "decode_speedup": r["decode_tps"] / d1, "ttft": r["ttft"], "gbs": r["gbs"]})
            P = self.amdahl_fit([q["threads"] for q in pts], [q["speedup"] for q in pts]) if len(pts) > 1 else float("nan")
            res[label] = {"points": pts, "amdahl_parallel_fraction": P, "serial_fraction": 1 - P,
                          "amdahl_limit": (1 / (1 - P)) if P < 1 else float("inf")}
            ps = [q["threads"] for q in pts]
            maxp = max(maxp, max(ps))
            ax.plot(ps, [q["speedup"] for q in pts], "o-", color=col, lw=2, ms=8, label=f"{label} (measured)")
            if P == P:
                xx = np.linspace(1, max(ps) * 2, 50)
                ax.plot(xx, 1 / ((1 - P) + P / xx), "--", color=col, lw=1.2, label=f"Amdahl fit, P = {P:.2f}")
        # Gustafson: work grows with threads (one request per thread)
        w = self.agg(self.main_runs(engine="llamacpp", device="cpu", precision="q4_k_m",
                                    prompt_tokens=self.p["prompt_tokens"]))
        weak = w[(w["batch"] == w["threads"])].sort_values("threads") if not w.empty else w
        if len(weak) > 1 and 1 in set(weak["threads"]):
            t1 = weak[weak["threads"] == 1]["throughput"].iloc[0]
            pts = [{"threads": int(r["threads"]), "scaled_speedup": r["throughput"] / t1} for _, r in weak.iterrows()]
            # Gustafson: S = p - s (p - 1)  ->  s = (p - S) / (p - 1)
            ss = [(q["threads"] - q["scaled_speedup"]) / (q["threads"] - 1) for q in pts if q["threads"] > 1]
            sfrac = float(np.mean(ss))
            res["gustafson"] = {"points": pts, "serial_fraction": sfrac}
            ax.plot([q["threads"] for q in pts], [q["scaled_speedup"] for q in pts], "s-", color=GPU_C, lw=2, ms=7,
                    label=f"llama.cpp 4-bit, 1 request per thread (Gustafson s = {sfrac:.2f})")
        if not res:
            plt.close(fig)
            return
        xx = np.linspace(1, maxp * 2, 10)
        ax.plot(xx, xx, ":", color=INK2, lw=1, label="ideal (speedup = threads)")
        ax.set_xlim(0.8, maxp * 2 + 0.2)
        ax.set_ylim(0, maxp * 2 + 0.5)
        ax.set_xlabel("CPU threads")
        ax.set_ylabel("speedup over 1 thread")
        ax.set_title("CPU scaling with threads")
        ax.legend(fontsize=8, loc="upper left")
        self.out["scaling"] = _clean(res)
        self.out.setdefault("figures", {})["scaling"] = self.save(fig, "fig_scaling")

    # ------------------------------------------------------------------ E3 precision
    def precision(self):
        df = self.agg(self.main_runs(batch=1, prompt_tokens=self.p["prompt_tokens"]))
        if df.empty:
            return
        df = df[(df["device"] == "cuda") | (df["threads"] == self.n)]
        q = self.store.df("SELECT engine, device, precision, metric, value, n FROM quality")
        rows = []
        for _, r in df.iterrows():
            d = {"name": r["name"], "engine": r["engine"], "device": r["device"], "precision": r["precision"],
                 "throughput": r["throughput"], "decode_tps": r["decode_tps"], "weight_gb": r["weight_bytes"] / 1e9,
                 "gbs": r["gbs"], "mem_gb": r["mem_gb"]}
            for metric in ("perplexity", "quiz_accuracy"):
                m = q[(q.engine == r["engine"]) & (q.device == r["device"]) & (q.precision == r["precision"]) & (q.metric == metric)]
                d[metric] = float(m["value"].iloc[-1]) if not m.empty else None
            rows.append(d)
        rows.sort(key=lambda d: (d["device"], d["engine"] != "torch", PREC_ORDER.index(d["precision"])))
        self.out["precision"] = _clean(rows)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
        y = np.arange(len(rows))
        cols = [GPU_C if d["device"] == "cuda" else CPU_C for d in rows]
        labels = [d["name"] for d in rows]
        axes[0].barh(y, [d["decode_tps"] for d in rows], color=cols, height=0.6, edgecolor="white", linewidth=2)
        for i, d in enumerate(rows):
            axes[0].text(d["decode_tps"], i, f"  {d['decode_tps']:.1f}", va="center", fontsize=9, color=INK)
        axes[0].set_yticks(y, labels, fontsize=9)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("decode tokens per second")
        axes[0].set_title("Speed by number format")
        axes[0].set_xlim(0, max(d["decode_tps"] for d in rows) * 1.25)
        axes[1].barh(y, [d["weight_gb"] for d in rows], color=cols, height=0.6, edgecolor="white", linewidth=2)
        for i, d in enumerate(rows):
            axes[1].text(d["weight_gb"], i, f"  {d['weight_gb']:.2f}", va="center", fontsize=9, color=INK)
        axes[1].set_yticks(y, [""] * len(rows))
        axes[1].invert_yaxis()
        axes[1].set_xlabel("GB of weights read per token")
        axes[1].set_title("Bytes moved per token")
        axes[1].set_xlim(0, max(d["weight_gb"] for d in rows) * 1.3)
        fig.tight_layout()
        self.out.setdefault("figures", {})["precision"] = self.save(fig, "fig_precision")

    # ------------------------------------------------------------------ E4 batching
    def batching(self):
        dev = "cuda" if not self.main_runs(engine="llamacpp", device="cuda").empty else "cpu"
        prec = "f16" if dev == "cuda" else "q4_k_m"
        df = self.agg(self.main_runs(engine="llamacpp", device=dev, precision=prec, threads=self.n,
                                     prompt_tokens=self.p["prompt_tokens"]))
        if df.empty or df["batch"].nunique() < 2:
            return
        df = df.sort_values("batch")
        pr = self.store.df("SELECT r.batch, AVG(q.decode_tps) AS per_req, AVG(q.ttft) AS req_ttft FROM requests q JOIN runs r "
                           "ON q.run_id = r.run_id WHERE r.engine='llamacpp' AND r.device=? AND r.precision=? AND r.threads=? "
                           "AND r.prompt_tokens=? AND r.exp NOT IN ('E6','E7','dashboard') AND r.model=? GROUP BY r.batch",
                           (dev, prec, self.n, self.p["prompt_tokens"], self.s.model_name))
        df = df.merge(pr, on="batch", how="left")
        b1 = df[df["batch"] == 1]["decode_tps"].iloc[0]
        rows = [{"batch": int(r["batch"]), "aggregate_decode_tps": r["decode_tps"], "throughput": r["throughput"],
                 "per_request_tps": r["per_req"], "ttft": r["req_ttft"], "gain": r["decode_tps"] / b1,
                 "gbs": r["gbs"], "gflops": r["gflops"]} for _, r in df.iterrows()]
        self.out["batching"] = {"device": dev, "precision": prec, "rows": _clean(rows)}
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        bs = [d["batch"] for d in rows]
        col = GPU_C if dev == "cuda" else CPU_C
        axes[0].plot(bs, [d["aggregate_decode_tps"] for d in rows], "o-", color=col, lw=2, ms=8)
        for d in rows:
            axes[0].annotate(f"×{d['gain']:.1f}", (d["batch"], d["aggregate_decode_tps"]), textcoords="offset points",
                             xytext=(0, 8), ha="center", fontsize=9, color=INK)
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(bs, [str(b) for b in bs])
        axes[0].set_xlabel("requests served at the same time")
        axes[0].set_ylabel("tokens per second, all requests")
        axes[0].set_title("Total throughput")
        axes[0].set_ylim(0, max(d["aggregate_decode_tps"] for d in rows) * 1.25)
        axes[1].plot(bs, [d["per_request_tps"] for d in rows], "o-", color=INK2, lw=2, ms=8)
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(bs, [str(b) for b in bs])
        axes[1].set_xlabel("requests served at the same time")
        axes[1].set_ylabel("tokens per second, one request")
        axes[1].set_title("Speed seen by each user")
        axes[1].set_ylim(0, max(d["per_request_tps"] for d in rows) * 1.25)
        fig.suptitle(f"Batching on the {'GPU' if dev == 'cuda' else 'CPU'} (llama.cpp {PREC_NAME[prec]})",
                     x=0.01, ha="left", fontweight="bold", fontsize=11)
        fig.tight_layout()
        self.out.setdefault("figures", {})["batching"] = self.save(fig, "fig_batching")

    # ------------------------------------------------------------------ E5 prompt length
    def prompt_length(self):
        e5 = self.runs[self.runs["exp"] == "E5"]
        if e5.empty:
            return
        r0 = e5.iloc[0]
        df = self.agg(self.main_runs(engine=r0["engine"], device=r0["device"], precision=r0["precision"],
                                     threads=r0["threads"], batch=1))
        df = df.sort_values("prompt_tokens")
        if df["prompt_tokens"].nunique() < 2:
            return
        rows = [{"prompt_tokens": int(r["prompt_tokens"]), "ttft": r["ttft"], "decode_tps": r["decode_tps"],
                 "prefill_tps": r["prompt_tokens"] / r["ttft"]} for _, r in df.iterrows()]
        self.out["prompt_length"] = {"config": engine_name(r0), "rows": _clean(rows)}
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        L = [d["prompt_tokens"] for d in rows]
        col = GPU_C if r0["device"] == "cuda" else CPU_C
        axes[0].plot(L, [d["ttft"] for d in rows], "o-", color=col, lw=2, ms=8)
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(L, [str(x) for x in L])
        axes[0].set_xlabel("prompt length (tokens)")
        axes[0].set_ylabel("seconds")
        axes[0].set_title("Time to first token (prefill)")
        axes[0].set_ylim(0, max(d["ttft"] for d in rows) * 1.2)
        axes[1].plot(L, [d["decode_tps"] for d in rows], "o-", color=INK2, lw=2, ms=8)
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(L, [str(x) for x in L])
        axes[1].set_xlabel("prompt length (tokens)")
        axes[1].set_ylabel("tokens per second")
        axes[1].set_title("Decode speed after the prompt")
        axes[1].set_ylim(0, max(d["decode_tps"] for d in rows) * 1.25)
        fig.suptitle(f"Prompt length sweep ({engine_name(r0)})", x=0.01, ha="left", fontweight="bold", fontsize=11)
        fig.tight_layout()
        self.out.setdefault("figures", {})["prompt_length"] = self.save(fig, "fig_prompt_length")

    # ------------------------------------------------------------------ roofline
    def roofline(self):
        df = self.agg(self.main_runs(prompt_tokens=self.p["prompt_tokens"]))
        if df.empty or not self.calib:
            return
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        xx = np.logspace(-1.5, 3, 200)
        roofs = []
        bwt = self.calib.get("cpu_bandwidth_by_threads", {})
        flt = self.calib.get("cpu_gflops_by_threads", {})
        if bwt:
            roofs.append(("CPU, 1 thread", bwt["1"], flt["1"], "#84b9f3"))
            roofs.append((f"CPU, {self.n} threads", max(bwt.values()), max(flt.values()), CPU_C))
        if self.calib.get("gpu_peak_bandwidth_gbs"):
            roofs.append(("GPU", self.calib["gpu_peak_bandwidth_gbs"], self.calib["gpu_peak_tflops_fp16"] * 1000, GPU_C))
        for name, bw, fl, col in roofs:
            ax.plot(xx, np.minimum(bw * xx, fl), color=col, lw=2, label=f"{name}: {bw:.0f} GB/s, {fl:.0f} GFLOP/s")
        pts = []
        for _, r in df.iterrows():
            if r["batch"] not in (1, 8, 16) or (r["device"] == "cpu" and r["threads"] not in (1, self.n)):
                continue
            col = GPU_C if r["device"] == "cuda" else (CPU_C if r["threads"] == self.n else "#84b9f3")
            ai = r["gflops"] / r["gbs"]
            ax.scatter([ai], [r["gflops"]], s=55, color=col, edgecolor="white", linewidth=1.5, zorder=3)
            # prefill: one read of the weights serves every prompt token
            pf_fl = 2 * r["params"] * r["prompt_tokens"] / r["ttft"] / 1e9
            pf_ai = 2 * r["params"] * r["prompt_tokens"] / r["weight_bytes"]
            ax.scatter([pf_ai], [pf_fl], s=55, facecolor="white", edgecolor=col, linewidth=1.8, zorder=3)
            pts.append({"name": r["name"], "decode_ai": ai, "decode_gflops": r["gflops"], "prefill_ai": pf_ai,
                        "prefill_gflops": pf_fl})
        for p_ in pts:
            ax.annotate(p_["name"], (p_["decode_ai"], p_["decode_gflops"]), textcoords="offset points", xytext=(6, -3),
                        fontsize=7, color=INK2)
        ax.scatter([], [], s=55, color=INK2, label="decode (filled)")
        ax.scatter([], [], s=55, facecolor="white", edgecolor=INK2, label="prefill (hollow)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("arithmetic intensity (FLOP per byte of weights read)")
        ax.set_ylabel("achieved GFLOP/s")
        ax.set_title("Roofline: decode sits on the memory slope, prefill near the compute roof")
        ax.legend(fontsize=8, loc="lower right")
        self.out["roofline"] = _clean(pts)
        self.out.setdefault("figures", {})["roofline"] = self.save(fig, "fig_roofline")

    # ------------------------------------------------------------------ token race
    def race(self):
        lad = configs.ladder(self.n)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        any_ = False
        for name, col in (("C0", "#84b9f3"), ("C1", CPU_C), ("C2", ALT_C), ("C3", "#f2a600"), ("C4", GPU_C)):
            c = lad[name]
            rid = self.store.con.execute(
                "SELECT run_id FROM runs WHERE engine=? AND device=? AND precision=? AND threads=? AND batch=1 "
                "AND prompt_tokens=? AND exp NOT IN ('E6','E7','dashboard') AND model=? ORDER BY run_id LIMIT 1",
                (c.engine, c.device, c.precision, c.threads, self.p["prompt_tokens"], self.s.model_name)).fetchone()
            if not rid:
                continue
            t = self.store.df("SELECT t FROM tokens WHERE run_id=? AND prompt_idx=0 ORDER BY tok_idx", (rid[0],))
            q = self.store.df("SELECT ttft FROM requests WHERE run_id=? AND prompt_idx=0", (rid[0],))
            if t.empty:
                continue
            t0 = t["t"].iloc[0] - q["ttft"].iloc[0]
            ax.step(np.r_[0, t["t"] - t0], np.r_[0, np.arange(1, len(t) + 1)], where="post", color=col, lw=2,
                    label=f"{name} {configs.LADDER_INFO[name][0].replace('N threads', f'{self.n} threads')}")
            any_ = True
        if not any_:
            plt.close(fig)
            return
        ax.set_xlabel("seconds since the question was sent")
        ax.set_ylabel("tokens generated")
        ax.set_title("The same 128-token answer, generated by each configuration")
        ax.legend(fontsize=8, loc="lower right")
        self.out.setdefault("figures", {})["race"] = self.save(fig, "fig_race")

    # ------------------------------------------------------------------ E6, E7
    def detector_table(self):
        e6 = self.runs[self.runs["exp"] == "E6"]
        rows = []
        for _, r in e6.iterrows():
            exp = (r["notes"] or "").replace("expected=", "")
            extra = json.loads(r["extra"]) if r["extra"] else {}
            rows.append({"case": exp, "config": engine_name(r), "detected": r["diagnosis"],
                         "all": extra.get("diagnoses", []), "correct": exp == r["diagnosis"] or any(
                             d.startswith(exp) for d in extra.get("diagnoses", []))})
        if rows:
            self.out["detector"] = rows

    def overhead(self):
        e7 = self.runs[self.runs["exp"] == "E7"]
        if e7.empty:
            return
        g = e7.groupby("notes")["decode_tps"].agg(["mean", "std", "count"]).reset_index()
        base = g[g["notes"] == "monitor=off"]["mean"].iloc[0]
        rows = [{"mode": r["notes"].replace("monitor=", ""), "decode_tps": r["mean"], "std": r["std"], "n": int(r["count"]),
                 "overhead_pct": 100 * (1 - r["mean"] / base)} for _, r in g.iterrows()]
        order = {"off": 0, "1 Hz": 1, "10 Hz": 2}
        rows.sort(key=lambda d: order.get(d["mode"], 9))
        self.out["monitor_overhead"] = _clean(rows)
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        x = np.arange(len(rows))
        ax.bar(x, [d["decode_tps"] for d in rows], yerr=[d["std"] for d in rows], width=0.55, color=[INK2, CPU_C, "#1757ac"],
               edgecolor="white", linewidth=2, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for i, d in enumerate(rows):
            lab = f"{d['decode_tps']:.1f}" + ("" if d["mode"] == "off" else f"\n{d['overhead_pct']:+.1f} %")
            ax.text(i, d["decode_tps"] * 1.03, lab, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, [f"monitor {d['mode']}" for d in rows])
        ax.set_ylabel("decode tokens per second")
        ax.set_ylim(0, max(d["decode_tps"] for d in rows) * 1.3)
        ax.set_title("Cost of monitoring")
        self.out.setdefault("figures", {})["overhead"] = self.save(fig, "fig_overhead")

    # ------------------------------------------------------------------ report
    def run(self):
        for step in (self.ladder, self.scaling, self.precision, self.batching, self.prompt_length, self.roofline,
                     self.race, self.detector_table, self.overhead):
            try:
                step()
            except Exception as e:  # one missing experiment must not stop the others
                print(f"{step.__name__}: skipped ({e})")
        (self.s.results_dir / "summary.json").write_text(json.dumps(_clean(self.out), indent=2))
        (self.s.results_dir / "summary.md").write_text(markdown(self.out))
        print(markdown(self.out))
        print(f"figures in {self.fig}")


def _num(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (isinstance(v, float) and math.isnan(v)) or (isinstance(v, np.floating) and np.isnan(v)) else float(v)
    return v


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return _num(o)


def _safe(o):
    if isinstance(o, dict):
        return {k: _safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_safe(v) for v in o]
    if o is None or (isinstance(o, float) and math.isnan(o)):
        return _NA()
    return o


class _NA:
    def __format__(self, spec):
        return "n/a"

    def __mul__(self, other):
        return self

    __rmul__ = __mul__

    def __bool__(self):
        return False


def markdown(o: dict) -> str:
    o = _safe(o)
    L = [f"# PerfScope results: {o.get('model')}", ""]
    if o.get("ladder"):
        L += ["## Optimisation ladder", "", "| Step | Configuration | Tokens/s | Speedup vs C0 | Gain vs previous | Decode tok/s | TTFT (s) | GB/s | Detector |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in o["ladder"]:
            L.append(f"| {r['step']} | {r['name']} | {r['throughput']:.2f} | {r['speedup']:.2f} | {r['step_gain']:.2f} | "
                     f"{r['decode_tps']:.2f} | {r['ttft']:.3f} | {r['gbs']:.1f} | {r['diagnosis']} |")
        L.append("")
    if o.get("scaling"):
        L += ["## CPU scaling", ""]
        for k, v in o["scaling"].items():
            if k == "gustafson":
                L.append(f"Gustafson (one request per thread): serial fraction s = {v['serial_fraction']:.3f}; " +
                         ", ".join(f"{p['threads']}T x{p['scaled_speedup']:.2f}" for p in v["points"]))
                continue
            L.append(f"{k}: Amdahl P = {v['amdahl_parallel_fraction']:.3f}; " + ", ".join(
                f"{p['threads']}T x{p['speedup']:.2f} (eff {100 * p['efficiency']:.0f} %)" for p in v["points"]))
        L.append("")
    if o.get("precision"):
        L += ["## Precision", "", "| Configuration | Decode tok/s | GB per token | Perplexity | Quiz |", "|---|---|---|---|---|"]
        for r in o["precision"]:
            ppl = f"{r['perplexity']:.3f}" if r.get("perplexity") else "n/a"
            qz = f"{100 * r['quiz_accuracy']:.1f} %" if r.get("quiz_accuracy") else "n/a"
            L.append(f"| {r['name']} | {r['decode_tps']:.2f} | {r['weight_gb']:.2f} | {ppl} | {qz} |")
        L.append("")
    if o.get("batching"):
        L += ["## Batching", "", "| Requests | Total tok/s | Per request tok/s | TTFT (s) | Gain |", "|---|---|---|---|---|"]
        for r in o["batching"]["rows"]:
            L.append(f"| {r['batch']} | {r['aggregate_decode_tps']:.2f} | {r['per_request_tps']:.2f} | {r['ttft']:.3f} | {r['gain']:.2f} |")
        L.append("")
    if o.get("prompt_length"):
        L += ["## Prompt length", "", "| Prompt tokens | TTFT (s) | Prefill tok/s | Decode tok/s |", "|---|---|---|---|"]
        for r in o["prompt_length"]["rows"]:
            L.append(f"| {r['prompt_tokens']} | {r['ttft']:.3f} | {r['prefill_tps']:.1f} | {r['decode_tps']:.2f} |")
        L.append("")
    if o.get("detector"):
        L += ["## Bottleneck detector validation", "", "| Created on purpose | Configuration | Detected | Correct |", "|---|---|---|---|"]
        for r in o["detector"]:
            L.append(f"| {r['case']} | {r['config']} | {r['detected']} | {'yes' if r['correct'] else 'no'} |")
        L.append("")
    if o.get("monitor_overhead"):
        L += ["## Monitoring overhead", "", "| Monitor | Decode tok/s | Change |", "|---|---|---|"]
        for r in o["monitor_overhead"]:
            L.append(f"| {r['mode']} | {r['decode_tps']:.2f} | {r['overhead_pct']:+.1f} % |")
    return "\n".join(L) + "\n"


def main():
    Analysis().run()


if __name__ == "__main__":
    main()
