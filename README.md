# PerfScope

**Make an open-source language model faster on one laptop with HPC techniques, and see why it got faster.**

PerfScope runs the same model (Qwen3 0.6B), the same questions and the same number of generated tokens through a
ladder of configurations, from one CPU thread up to an optimised GPU engine with batching. While the model runs, a
monitor records the CPU, GPU, memory and temperature, and a bottleneck detector explains what limits each run.
A dashboard lets you switch every HPC method on and off and watch the effect live.

![The PerfScope dashboard](docs/dashboard.png)

Course project for *Arsitektur dan Infrastruktur Berkinerja Tinggi* (High Performance Computing), Universitas Gadjah Mada.

## Quick start

### Windows

1. Install **Python 3.12** from [python.org](https://www.python.org/downloads/). In the installer, tick
   **"Add python.exe to PATH"**.
2. Get this project: the green **Code** button, then **Download ZIP**, and unzip it (for example to `C:\perfscope`).
   Or, with Git: `git clone https://github.com/zulfiqarakhtarhammam-commits/Perfscope.git`
3. Double click **`setup_windows.bat`**. It installs everything into the project folder and takes 15 to 40 minutes
   the first time, depending on your internet (about 8 GB with an NVIDIA GPU, 6 GB without).
4. Double click **`start_dashboard.bat`**. Your browser opens the dashboard at http://localhost:8501.

### Linux and macOS

```
git clone https://github.com/zulfiqarakhtarhammam-commits/Perfscope.git
cd Perfscope
bash setup.sh
bash start_dashboard.sh
```

That is all. The setup can be run again at any time: it skips every step that is already done, so after an error
you fix the cause and simply run it again. To see what is installed: `python install.py check`
(Windows: `py install.py check`).

### What the setup does

| Step | What | Where it goes |
|---|---|---|
| 1 | Python environment | `.venv` in the project folder (nothing is installed system wide) |
| 2 | PyTorch, the CUDA build if an NVIDIA GPU is found, else the CPU build | `.venv` |
| 3 | Other packages from `requirements.txt` | `.venv` |
| 4 | llama.cpp, the optimised engine (CUDA build on Windows with NVIDIA) | `tools/llama.cpp` |
| 5 | Qwen3 0.6B: original weights, and 16-bit, 8-bit and 4-bit GGUF files | Hugging Face cache and `models` |
| 6 | Hardware check | printed |
| 7 | Peak memory bandwidth and compute of your machine (the roofline roofs) | `results/calibration.json` |

To force the CPU version on a machine with an NVIDIA GPU: `setup_windows.bat cpu` or `bash setup.sh cpu`.

## Requirements

* Windows 10 or 11, Linux, or macOS; Python 3.11, 3.12 or 3.13; 8 GB RAM or more; about 10 GB of free disk space.
* For the GPU steps C3 to C6: an NVIDIA GPU with 6 GB of VRAM or more and a recent NVIDIA driver.
  Without one, the dashboard and the CPU steps C0 to C2 work normally and the GPU switches are greyed out.

## The optimisation ladder

| Step | Configuration | HPC technique | Dashboard switches |
|---|---|---|---|
| C0 | PyTorch, CPU, 1 thread, FP32 | baseline | all off |
| C1 | PyTorch, CPU, all cores, FP32 | shared memory multithreading | Multithreading |
| C2 | llama.cpp, CPU, all cores, 4-bit | SIMD kernels and quantisation | + Optimised engine, 4-bit |
| C3 | PyTorch, GPU, FP16 | GPU offload (CUDA) | Multithreading, GPU offload |
| C4 | llama.cpp, GPU, 16-bit | fused kernels, CUDA graphs | + Optimised engine |
| C5 | llama.cpp, GPU, 16-bit, 2 to 16 requests | continuous batching | + Batching |
| C6 | llama.cpp, GPU, 4-bit | quantisation on the GPU | GPU, Optimised engine, 4-bit |

## Using the dashboard

* **Left side: the HPC switches.** Multithreading, GPU offload, optimised engine, quantisation (off, 8-bit, 4-bit)
  and batching. The box under them says which ladder step the switches match, and the buttons C0 to C6 set the
  switches for a step in one click.
* **Live run.** Type a question and press **Run**. The answer appears word by word while the tiles show tokens per
  second, time to first token, bandwidth in use, CPU and GPU use, and memory. When the run ends, the detector says
  what limits it and which switch to try next. **Run every available step** runs C0 to C6 in a row.
* **Compare runs.** The single thread vs HPC chart of every run in this session.
* **Benchmark results.** The charts made by the benchmark (below).
* **Monitor.** CPU, RAM and GPU over the last ten minutes, and every CPU core as a heat map.

## Running the experiments

Plug in the charger, choose the best performance power mode and close other programs, then double click
**`run_benchmarks.bat`** (Linux and macOS: `bash run_benchmarks.sh`). With a GPU it takes 30 to 60 minutes. You get:

* `results/summary.md`: every result table,
* `results/figures/*.png`: the charts,
* `results/perfscope.db`: every run, every token time and every hardware sample (SQLite).

Runs that are already measured are reused, so an interrupted benchmark continues where it stopped. Parts can be run
on their own from a terminal inside the project folder (Windows: `.venv\Scripts\python`, Linux and macOS:
`.venv/bin/python`):

```
python -m perfscope.bench E1              # only the ladder
python -m perfscope.bench E1 C3 C4        # only some ladder steps
python -m perfscope.bench all dev         # shorter protocol (10 prompts) for slow machines
python -m perfscope.analyze               # charts and tables from whatever has been measured
```

| Experiment | What changes | Question |
|---|---|---|
| E1 Ladder | C0 to C6 | How much faster is each HPC step? |
| E2 CPU scaling | 1, 2, 4 ... threads; one request per thread | Amdahl and Gustafson fits |
| E3 Number formats | FP32, INT8, 16-bit, 8-bit, 4-bit; perplexity and a quiz | Speed against answer quality |
| E4 Batching | 1 to 16 requests at once | Total throughput against speed per user |
| E5 Prompt length | 128 to 2048 prompt tokens | Prefill against decode |
| E6 Bottleneck injection | each bottleneck created on purpose | Does the detector name it? |
| E7 Monitor overhead | monitor off, 1 Hz, 10 Hz | Does watching slow the model? |

Our own results on a 2 core development machine without a GPU are in
[`results/dev-cloud/summary.md`](results/dev-cloud/summary.md): the 4-bit SIMD engine was 4.3 times faster than
one thread, and monitoring at 1 Hz cost less than 1 %.

## How it works

![Architecture](docs/architecture.png)

```
perfscope/
  backends/        PyTorch engine and llama.cpp engine (llama-server), with the token logger
  configs.py       ladder C0 to C6 and the mapping from dashboard switches to a configuration
  prompts.py       the fixed prompt set (50 questions, exactly 256 tokens each)
  monitor.py       monitoring agent (psutil for the CPU, NVML for the GPU)
  store.py         SQLite store with shared timestamps
  runner.py        runs prompts and computes tokens/s, latency, bandwidth and compute
  detector.py      rule based bottleneck detector
  quality.py       perplexity and multiple choice quiz
  calibrate.py     measures peak bandwidth and compute (roofline roofs)
  bench.py         experiments E1 to E7
  analyze.py       speedup, efficiency, Amdahl, Gustafson, roofline and all charts
  live.py, app.py  dashboard engine manager and launcher
  data/            passages, questions and quiz items
dashboard/app.py   Streamlit dashboard
install.py         the installer behind setup_windows.bat and setup.sh
scripts/           llama.cpp and model downloads, GGUF to PyTorch conversion
config/            perfscope.toml (settings) and dev-cloud.toml (our development machine)
tests/             tests that run without a model or GPU (pytest)
```

## Changing the model

Edit `[model]` in `config/perfscope.toml` (for example `Qwen/Qwen3-1.7B` and the matching GGUF file names), delete
`models/.perfscope_models_ok`, and run the setup again. Any model in the Qwen chat format works with both engines.

## Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` or the setup window closes at once | Install Python 3.12 from python.org with "Add python.exe to PATH" ticked, then run the setup again. |
| The GPU switch is greyed out | No NVIDIA GPU was found. Install the latest NVIDIA driver and run `setup_windows.bat` again (it then installs the CUDA build). |
| C3 skipped: "PyTorch was installed without CUDA" | Run `setup_windows.bat` again after installing the driver; it replaces the CPU build. |
| llama.cpp download fails | The setup downloads it automatically and tries three ways (GitHub API, the release page, the system's `curl`). If your network still blocks it, download the release zips yourself from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases): with an NVIDIA GPU `llama-...-bin-win-cuda-12...-x64.zip` and `cudart-llama-bin-win-cuda-12...-x64.zip`, without one `llama-...-bin-win-cpu-x64.zip`. Leave them in your Downloads folder (or put them in `tools`) and run the setup again: it finds and installs them. Unzipped folders anywhere inside `tools` are found too. |
| The setup stopped with an error | Everything it printed is saved in `setup_log.txt` in the project folder. Fix the cause it names and run the setup again (finished steps are skipped), or send that file to whoever is helping you. |
| Linux with an NVIDIA GPU | The setup installs the CPU build of llama.cpp. For C4 to C6, build it with CUDA (`cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && make -C build -j` inside a clone of llama.cpp) and set `bin_dir` in `config/perfscope.toml` to its `build/bin` folder. |
| Out of memory at 16 requests | Use 4-bit weights, or lower the batch sizes of E4 in `perfscope/bench.py`. |
| Numbers jump between repeats | Connect the charger and close other programs; the detector reports thermal throttling and CPU interference when it sees them. |

## Tests

`python -m pip install pytest` and then `python -m pytest tests`. The tests need no model and no GPU (downloads and
the GPU are simulated), and GitHub runs them on Windows and Linux for every push.

## Team

Zulfiqar Akhtar Hammam, Hilmy Fauzan Adzani, Silvan Galih Rustanto, Alfatih Zaidan Rafif. Released under the MIT
licence (see `LICENSE`).
