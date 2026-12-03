"""PerfScope dashboard: switch HPC methods on and off and watch the model and the hardware live.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from perfscope import configs, detector, hw  # noqa: E402
from perfscope.backends import check, torch_int8_available  # noqa: E402
from perfscope.configs import Switches  # noqa: E402
from perfscope.live import EngineManager, LiveRun, build_requests  # noqa: E402
from perfscope.monitor import Sampler  # noqa: E402
from perfscope.settings import load  # noqa: E402
from perfscope.store import Store  # noqa: E402

st.set_page_config(page_title="PerfScope", page_icon="⚡", layout="wide")

BLUE, ORANGE, AQUA, YELLOW, VIOLET, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#666666"
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 1rem;}
.tile {border: 1.5px solid var(--c); border-radius: 10px; padding: 8px 12px; background: white; height: 84px;}
.tile .k {font-size: 0.78rem; color: #666;}
.tile .v {font-size: 1.55rem; font-weight: 700; color: #191919; line-height: 1.25;}
.tile .s {font-size: 0.72rem; color: #888;}
.cfgbox {border-radius: 8px; padding: 8px 10px; background: #f3f6fb; font-size: 0.85rem;}
.answer {border-left: 3px solid #257de0; padding: 6px 12px; background: #fafbfd; min-height: 80px;
         font-size: 0.95rem; white-space: pre-wrap;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- shared objects
@st.cache_resource
def settings():
    return load()


@st.cache_resource
def manager():
    return EngineManager(settings())


@st.cache_resource
def sampler():
    return Sampler(interval=0.5, keep=1200).start()


@st.cache_resource
def store():
    return Store(settings().db_path)


S = settings()
SMP = sampler()
CPU = hw.cpu_info()
GPU = hw.gpu_info()
PEAKS = S.peaks()
N = CPU["physical_cores"]

if "history" not in st.session_state:
    st.session_state.history = []

SW_DEFAULTS = {"sw_mt": False, "sw_threads": N, "sw_gpu": False, "sw_engine": False, "sw_quant": "off",
               "sw_batch_on": False, "sw_batch": 8}
for k, v in SW_DEFAULTS.items():
    st.session_state.setdefault(k, v)

PRESETS = {  # ladder steps as switch positions
    "C0": dict(sw_mt=False, sw_gpu=False, sw_engine=False, sw_quant="off", sw_batch_on=False),
    "C1": dict(sw_mt=True, sw_gpu=False, sw_engine=False, sw_quant="off", sw_batch_on=False),
    "C2": dict(sw_mt=True, sw_gpu=False, sw_engine=True, sw_quant="4-bit", sw_batch_on=False),
    "C3": dict(sw_mt=True, sw_gpu=True, sw_engine=False, sw_quant="off", sw_batch_on=False),
    "C4": dict(sw_mt=True, sw_gpu=True, sw_engine=True, sw_quant="off", sw_batch_on=False),
    "C5": dict(sw_mt=True, sw_gpu=True, sw_engine=True, sw_quant="off", sw_batch_on=True),
    "C6": dict(sw_mt=True, sw_gpu=True, sw_engine=True, sw_quant="4-bit", sw_batch_on=False),
}


def apply_preset(name):
    st.session_state.update(PRESETS[name])
    st.session_state.sw_threads = N


def current_switches() -> Switches:
    ss = st.session_state
    return Switches(multithreading=ss.sw_mt, threads=ss.sw_threads, gpu=ss.sw_gpu, engine=ss.sw_engine,
                    quant=ss.sw_quant, batching=ss.sw_batch_on, batch=ss.sw_batch)


# ----------------------------------------------------------------------------- sidebar: the switches
gpu_ok = GPU is not None
llama_ok = S.llama_tool("llama-server") is not None and bool(S.available_gguf())
with st.sidebar:
    st.markdown("## ⚡ HPC switches")
    st.caption("Turn each technique on or off, then press **Run** to measure it.")
    st.toggle("Multithreading", key="sw_mt", help="Split the matrix work over several CPU cores (shared memory threads).")
    if st.session_state.sw_mt:
        if CPU["logical_cores"] > 2:
            st.slider("CPU threads", 2, CPU["logical_cores"], key="sw_threads")
        else:
            st.session_state.sw_threads = 2
            st.caption("Uses both CPU cores.")
    st.toggle("GPU offload (CUDA)", key="sw_gpu", disabled=not gpu_ok,
              help="Run the model on the NVIDIA GPU." if gpu_ok else "No NVIDIA GPU found on this computer.")
    st.toggle("Optimised engine (llama.cpp)", key="sw_engine", disabled=not llama_ok,
              help="SIMD kernels on the CPU; fused kernels and CUDA graphs on the GPU." if llama_ok
              else "llama-server or the GGUF model files were not found (see README).")
    st.radio("Quantisation (weight size)", ["off", "8-bit", "4-bit"], key="sw_quant", horizontal=True,
             help="Smaller weights mean fewer bytes to read for every token.")
    st.toggle("Batching", key="sw_batch_on", help="Serve several requests at once so each read of the weights "
                                                  "produces one token for every request.")
    if st.session_state.sw_batch_on:
        st.slider("Requests at the same time", 2, 16, key="sw_batch")

    sw = current_switches()
    cfg, notes = configs.from_switches(sw, torch_int8_ok=torch_int8_available())
    why = check(cfg, S)
    active = [n for n, on in (("multithreading", cfg.threads > 1), ("GPU", cfg.device == "cuda"),
                              ("optimised engine", cfg.engine == "llamacpp"),
                              ("quantisation", cfg.precision in ("int8", "q8_0", "q4_k_m")),
                              ("batching", cfg.batch > 1)) if on]
    step = cfg.label if cfg.label != "custom" else "custom mix"
    st.markdown(f"<div class='cfgbox'><b>Configuration: {step}</b><br>{cfg.short()}<br>"
                f"<span style='color:#666'>HPC on: {', '.join(active) if active else 'none (baseline)'}</span></div>",
                unsafe_allow_html=True)
    for n_ in notes:
        st.caption("ℹ️ " + n_)
    if cfg.precision == "int8":
        st.caption("⚠️ PyTorch INT8 also quantises the activations; expect a clear loss in answer quality.")
    if why:
        st.error(f"Cannot run here: {why}")

    st.markdown("#### Ladder presets")
    cols = st.columns(4)
    for i, name in enumerate(PRESETS):
        cols[i % 4].button(name, on_click=apply_preset, args=(name,), width="stretch",
                           help=configs.LADDER_INFO[name][1])
    st.divider()
    st.caption(f"**CPU** {CPU['name']} · {N} cores · {CPU['ram_gb']} GB RAM")
    st.caption(f"**GPU** {GPU['name']} · {GPU['vram_gb']} GB" if GPU else "**GPU** none detected")
    st.caption(f"**Model** {S.model_name}")
    if not any(v for k, v in PEAKS.items() if not k.endswith("threads")):
        st.warning("Run `python -m perfscope.calibrate` once so the bandwidth and compute bars have a peak to compare with.")


# ----------------------------------------------------------------------------- helpers
def tile(col, label, value, sub="", color=BLUE):
    col.markdown(f"<div class='tile' style='--c:{color}'><div class='k'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def roofs(c):
    if c.device == "cuda":
        return PEAKS.get("gpu_peak_bandwidth_gbs") or 0, (PEAKS.get("gpu_peak_tflops_fp16") or 0) * 1000
    return (detector.roof_at(PEAKS.get("cpu_bandwidth_by_threads"), c.threads, PEAKS.get("cpu_peak_bandwidth_gbs") or 0),
            detector.roof_at(PEAKS.get("cpu_gflops_by_threads"), c.threads, PEAKS.get("cpu_peak_gflops") or 0))


def limit_fractions(c, backend, tps):
    """Live estimate of bandwidth and compute in use, as a share of this hardware's peak."""
    bw_peak, fl_peak = roofs(c)
    steps = tps / max(1, c.batch)
    bw = backend.weight_bytes() * steps / 1e9
    fl = 2 * backend.param_count() * tps / 1e9
    return (bw / bw_peak if bw_peak else None), (fl / fl_peak if fl_peak else None), bw, fl


def cores_chart(sample):
    cores = sample.get("cpu_per_core", []) if sample else []
    fig = go.Figure(go.Bar(x=[f"core {i}" for i in range(len(cores))], y=cores, marker_color=BLUE,
                           hovertemplate="%{x}: %{y:.0f} %<extra></extra>"))
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), title="CPU use per core (%)",
                      yaxis=dict(range=[0, 100], gridcolor="#eee"), xaxis=dict(type="category"),
                      plot_bgcolor="white", bargap=0.35 if len(cores) < 6 else 0.2, title_font_size=13)
    return fig


def limits_chart(bw, fl, gpu_busy):
    names, vals, cols, texts = [], [], [], []
    rows = [("Memory bandwidth", bw, ORANGE), ("Compute (FLOP/s)", fl, AQUA)]
    if GPU is not None:
        rows.append(("GPU busy (NVML)", gpu_busy, BLUE))
    for n_, v, c_ in rows:
        names.append(n_)
        vals.append(min(100.0, 100 * v) if v is not None else 0)
        texts.append(f"{100 * v:.0f} %" if v is not None else "…")
        cols.append(c_)
    fig = go.Figure(go.Bar(y=names, x=vals, orientation="h", marker_color=cols, text=texts,
                           textposition="outside", hovertemplate="%{y}: %{x:.0f} % of peak<extra></extra>"))
    fig.update_layout(height=230, margin=dict(l=10, r=30, t=30, b=10), title="Where the limit is (share of peak)",
                      xaxis=dict(range=[0, 115], gridcolor="#eee"), plot_bgcolor="white", title_font_size=13,
                      yaxis=dict(autorange="reversed"))
    return fig


def record(c, run, m, diags, question):
    row = {"Step": c.label if c.label != "custom" else "custom", "Configuration": c.short(),
           "Tokens/s": m["throughput"], "Decode tok/s": m["decode_tps"], "TTFT (s)": m["ttft_mean"],
           "GB/s": m["achieved_gbs"], "Detector": detector.headline(diags), "Requests": c.batch,
           "device": c.device, "time": time.strftime("%H:%M:%S")}
    st.session_state.history.append(row)
    try:
        store().add_run({"exp": "dashboard", "label": c.label, "engine": c.engine, "device": c.device,
                         "precision": c.precision, "threads": c.threads, "batch": c.batch, "model": S.model_name,
                         "prompt_tokens": len(run.prompts[0]), "new_tokens": run.new_tokens, "repeat": 0,
                         "n_requests": c.batch, "t_start": run.wall_start, "t_end": run.wall_end,
                         "diagnosis": detector.headline(diags), "notes": question[:200],
                         "extra": {"diagnoses": [d.as_text() for d in diags]}, **m})
    except Exception:
        pass


def run_one(c, question, new_tokens, ignore_eos, ui):
    """Load the engine, run the question, update the page live. Returns (run, metrics, diagnoses)."""
    with ui["status"]:
        with st.spinner(f"Loading {c.short()} ..."):
            backend, load_s = manager().get(c, ctx_per_slot=1024 if c.batch > 1 else 2560)
    ids = build_requests(S, question, c.batch, backend)
    run = LiveRun(backend, c, ids, new_tokens, ignore_eos).start()
    ui["status"].caption(f"Running {c.name()}" + (f" (engine loaded in {load_s:.1f} s)" if load_s else ""))
    while True:
        alive = run.running
        smp = SMP.latest() or {}
        tps = run.live_tps()
        bwf, flf, bw, fl = limit_fractions(c, backend, tps)
        gpu_busy = (smp.get("gpu_util") or 0) / 100 if c.device == "cuda" and smp.get("gpu_util") is not None else None
        ui["answer"].markdown(f"<div class='answer'>{run.text or '…'}</div>", unsafe_allow_html=True)
        t = ui["tiles"]
        tile(t[0], "Tokens/sec", f"{tps:.1f}", f"{run.tokens} tokens" + (f", {c.batch} requests" if c.batch > 1 else ""), BLUE)
        ttft = (run.t_first - run.t_start) if run.t_first else None
        tile(t[1], "Time to first token", f"{ttft:.2f} s" if ttft else "…", "prompt reading (prefill)", ORANGE)
        tile(t[2], "Bandwidth used", f"{100 * bwf:.0f} %" if bwf is not None else "n/a", f"{bw:.1f} GB/s", AQUA)
        tile(t[3], "CPU use", f"{smp.get('cpu_total', 0):.0f} %", f"busiest core {max(smp.get('cpu_per_core') or [0]):.0f} %", YELLOW)
        if smp.get("gpu_util") is not None:
            tile(t[4], "GPU busy", f"{smp['gpu_util']:.0f} %", f"{smp.get('gpu_power_w') or 0:.0f} W", VIOLET)
            tile(t[5], "VRAM / temperature", f"{smp['vram_used_gb']:.1f} GB", f"{smp.get('gpu_temp') or 0:.0f} °C", INK2)
        else:
            tile(t[4], "GPU", "none", "CPU only machine", VIOLET)
            tile(t[5], "RAM in use", f"{smp.get('ram_used_gb', 0):.1f} GB", f"{smp.get('ram_pct', 0):.0f} %", INK2)
        ui["cores"].plotly_chart(cores_chart(smp), width="stretch", key=f"cores{time.time()}")
        ui["limits"].plotly_chart(limits_chart(bwf, flf, gpu_busy), width="stretch", key=f"lim{time.time()}")
        if not alive:
            break
        time.sleep(0.4)
    if run.error:
        ui["status"].error(f"Run failed: {run.error}")
        return run, None, []
    m = run.final_metrics()
    hs = detector.summarise_samples(SMP.window(run.wall_end - run.wall_start + 0.5))
    row = {"device": c.device, "engine": c.engine, "precision": c.precision, "batch": c.batch, "threads": c.threads,
           "achieved_gbs": m["achieved_gbs"], "achieved_gflops": m["achieved_gflops"], "engine_cpu_pct": m["engine_cpu_pct"]}
    diags = detector.diagnose(row, hs, PEAKS)
    ui["status"].caption(f"Finished {c.name()}: {m['throughput']:.1f} tokens/s in {run.elapsed():.1f} s")
    return run, m, diags


def show_diagnosis(box, diags, m, c):
    if not diags:
        bwp, flp = roofs(c)
        txt = ("**No single limit dominates.** "
               + (f"Bandwidth {100 * m['achieved_gbs'] / bwp:.0f} % and compute {100 * m['achieved_gflops'] / flp:.0f} % of peak: "
                  "time goes into other work such as unpacking quantised weights, thread synchronisation or Python overhead."
                  if bwp and flp else ""))
        box.info(txt)
        return
    d = diags[0]
    msg = f"**{d.name}.** {d.evidence}\n\n**Suggested next step:** {d.suggestion[0].upper() + d.suggestion[1:]}"
    if d.switch:
        msg += f" (switch on **{d.switch}**)"
    if len(diags) > 1:
        msg += "\n\nAlso seen: " + "; ".join(x.name for x in diags[1:])
    box.warning(msg)


# ----------------------------------------------------------------------------- main page
head = st.columns([3, 2])
head[0].markdown(f"### PerfScope live monitor · {S.model_name}")
head[1].markdown(f"<div style='text-align:right;color:#666;padding-top:10px'>run: <b>{cfg.name()}</b></div>",
                 unsafe_allow_html=True)

tab_live, tab_cmp, tab_bench, tab_mon, tab_help = st.tabs(
    ["▶ Live run", "📊 Compare runs", "📈 Benchmark results", "🖥 Monitor", "❔ How it works"])

with tab_live:
    q_col, opt_col = st.columns([3, 1])
    question = q_col.text_area("Question", "Explain in simple words why a language model needs a fast memory "
                                           "to generate text quickly.", height=80)
    new_tokens = opt_col.slider("Max new tokens", 16, 256, 128, 16)
    ignore_eos = opt_col.checkbox("Fixed length (benchmark mode)", False,
                                  help="Always generate the full number of tokens, even after the answer ends, so every "
                                       "run does exactly the same work. Off: the answer stops naturally (tokens per "
                                       "second is a rate, so runs stay comparable).")
    b1, b2, _ = st.columns([1, 1.6, 3])
    go_run = b1.button("▶ Run", type="primary", disabled=bool(why), width="stretch")
    go_ladder = b2.button("Run every available step", width="stretch",
                          help="Runs C0 to C6 one after another with short answers (64 tokens) for a quick comparison.")
    ui = {"status": st.container()}
    st.markdown("**Answer** (request 1)")
    ui["answer"] = st.empty()
    ui["tiles"] = [c.empty() for c in st.columns(6)]
    ch = st.columns(2)
    ui["cores"], ui["limits"] = ch[0].empty(), ch[1].empty()
    ui["diag"] = st.empty()

    if go_run:
        run, m, diags = run_one(cfg, question, new_tokens, ignore_eos, ui)
        if m:
            show_diagnosis(ui["diag"], diags, m, cfg)
            record(cfg, run, m, diags, question)
    elif go_ladder:
        lad = configs.ladder(N, batch=8)
        for name, c in lad.items():
            reason = check(c, S)
            if reason:
                ui["status"].caption(f"{name} skipped: {reason}")
                continue
            run, m, diags = run_one(c, question, 64, True, ui)
            if m:
                show_diagnosis(ui["diag"], diags, m, c)
                record(c, run, m, diags, question)
        ui["status"].success("Ladder finished. Open the Compare runs tab.")
    else:
        ui["answer"].markdown("<div class='answer' style='color:#999'>Press Run to generate an answer.</div>",
                              unsafe_allow_html=True)
        smp = SMP.latest() or {}
        for i, (lab, col) in enumerate((("Tokens/sec", BLUE), ("Time to first token", ORANGE), ("Bandwidth used", AQUA),
                                        ("CPU use", YELLOW), ("GPU busy", VIOLET), ("Memory", INK2))):
            tile(ui["tiles"][i], lab, "…", "", col)
        ui["cores"].plotly_chart(cores_chart(smp), width="stretch")
        ui["limits"].plotly_chart(limits_chart(None, None, None), width="stretch")

with tab_cmp:
    hist = st.session_state.history
    if not hist:
        st.info("No runs yet in this session. Press Run, or Run every available step, on the Live run tab.")
    else:
        df = pd.DataFrame(hist)
        best = df.groupby(["Step", "Configuration", "device"], as_index=False)["Tokens/s"].max()
        base = best[best["Step"] == "C0"]["Tokens/s"]
        base = base.iloc[0] if not base.empty else best["Tokens/s"].min()
        best["Speedup"] = best["Tokens/s"] / base
        best = best.sort_values(["Step", "Tokens/s"], key=lambda col: col.map(
            lambda v: list(configs.LADDER_INFO).index(v) if v in configs.LADDER_INFO else 99) if col.name == "Step" else col)
        fig = go.Figure(go.Bar(x=best["Step"] + " · " + best["Configuration"], y=best["Tokens/s"],
                               marker_color=[ORANGE if d == "cuda" else BLUE for d in best["device"]],
                               text=[f"{v:.1f}<br>×{s:.1f}" for v, s in zip(best["Tokens/s"], best["Speedup"])],
                               textposition="outside", hovertemplate="%{x}<br>%{y:.1f} tokens/s<extra></extra>"))
        fig.update_layout(height=380, title="Single thread vs HPC (best run of each configuration)",
                          yaxis=dict(title="tokens per second", gridcolor="#eee"), plot_bgcolor="white",
                          margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue: CPU · Orange: GPU · ×N is the speedup over the single thread baseline C0 "
                   "(or over the slowest run if C0 was not run).")
        st.dataframe(df.drop(columns=["device"]).style.format({"Tokens/s": "{:.2f}", "Decode tok/s": "{:.2f}",
                                                                "TTFT (s)": "{:.3f}", "GB/s": "{:.1f}"}),
                     width="stretch", hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

with tab_bench:
    summ = S.results_dir / "summary.md"
    figs = sorted((S.results_dir / "figures").glob("fig_*.png"))
    if not figs:
        st.info("No benchmark results yet. Run `python -m perfscope.bench --exp all` and then "
                "`python -m perfscope.analyze`.")
    else:
        order = ["fig_ladder", "fig_race", "fig_scaling", "fig_precision", "fig_batching", "fig_prompt_length",
                 "fig_roofline", "fig_overhead"]
        figs.sort(key=lambda p: order.index(p.stem) if p.stem in order else 99)
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), width="stretch")
        if summ.exists():
            with st.expander("Result tables"):
                st.markdown(summ.read_text())

with tab_mon:
    hist = list(SMP.history)
    if hist:
        t0 = hist[-1]["t"]
        mdf = pd.DataFrame({"seconds": [h["t"] - t0 for h in hist], "CPU %": [h["cpu_total"] for h in hist],
                            "RAM %": [h["ram_pct"] for h in hist]})
        if hist[-1].get("gpu_util") is not None:
            mdf["GPU %"] = [h.get("gpu_util") for h in hist]
            mdf["GPU °C"] = [h.get("gpu_temp") for h in hist]
        fig = go.Figure()
        for col_, c_ in zip([c for c in mdf.columns if c != "seconds"], [BLUE, INK2, ORANGE, "#ec4647"]):
            fig.add_trace(go.Scatter(x=mdf["seconds"], y=mdf[col_], name=col_, line=dict(color=c_, width=2)))
        fig.update_layout(height=360, title="Last 10 minutes (sampled every 0.5 s)", plot_bgcolor="white",
                          xaxis=dict(title="seconds (0 = now)", gridcolor="#eee"), yaxis=dict(gridcolor="#eee"),
                          hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        cores = pd.DataFrame([h["cpu_per_core"] for h in hist[-240:]]).T
        heat = go.Figure(go.Heatmap(z=cores.values, colorscale="Blues", zmin=0, zmax=100,
                                    colorbar=dict(title="%")))
        heat.update_layout(height=260, title="CPU use per core over the last 2 minutes", yaxis=dict(title="core"),
                           xaxis=dict(title="samples"), margin=dict(t=40))
        st.plotly_chart(heat, width="stretch")
    if st.button("Refresh"):
        st.rerun()

with tab_help:
    st.markdown("""
**What PerfScope measures.** The model writes an answer one token at a time. For every token it has to read all
of its weights from memory and do about two arithmetic operations per weight. PerfScope times every token and,
at the same time, watches the CPU cores, the GPU, the memory and the temperature, so each speed number comes with
an explanation.

| Switch | What it does | Ladder step |
|---|---|---|
| Multithreading | splits the matrix work over several CPU cores | C0 → C1 |
| Optimised engine | llama.cpp: SIMD kernels on CPU, fused kernels and CUDA graphs on GPU | C1 → C2, C3 → C4 |
| Quantisation | stores weights in 8 or 4 bits, so fewer bytes are read per token | C2, C6 |
| GPU offload | runs the model on the graphics card with its fast VRAM | C1 → C3 |
| Batching | answers several requests at once; one read of the weights serves all of them | C4 → C5 |

**Reading the bars.** *Memory bandwidth* near 100 % means the run is limited by how fast the weights can be read
(memory-bound). *Compute* near 100 % means the arithmetic units are full (compute-bound). If both are low, the time
goes somewhere else: Python overhead, launching many small GPU kernels, or unpacking quantised weights.
""")
