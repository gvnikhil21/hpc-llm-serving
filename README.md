# High-Performance LLM Inference and Serving

Deploys an open-source LLM on [vLLM](https://github.com/vllm-project/vllm) and measures how far batching, quantization, and prefix caching push the number of concurrent users the server can serve within a latency SLO.

**Headline metric:** the largest number of concurrent users at which at least 95% of requests meet the SLO (TTFT ≤ 2 s and mean inter-token latency ≤ 100 ms). Throughput and goodput are reported alongside it.

## Repository layout

```
serve/start_vllm.sh        Starts the vLLM OpenAI-compatible server (settings via env vars)
bench/load_test.py         Closed-loop streaming load generator; writes results/<label>.csv
bench/plot_results.py      Builds charts and summary.csv into a given folder (called by run_experiment.sh per sweep, and for the combined report)
scripts/run_experiment.sh  Runs the concurrency sweep for one configuration
docs/SETUP_WSL.md          Step-by-step setup on Windows via WSL2
results/                   One <timestamp>_<label>/ folder per sweep (CSV + plots/); the combined report goes to results/report/plots/
```

## Quick start

See [docs/SETUP_WSL.md](docs/SETUP_WSL.md) for installation. Every Ubuntu terminal needs these two lines first:

```bash
cd /mnt/c/Users/gvnik/hpc-llm-serving
source ~/venvs/vllm/bin/activate
```

Then run the AWQ INT4 sweep (default server settings) and build the charts:

1. Terminal 1: `bash serve/start_vllm.sh`. Wait for `Application startup complete`.
2. Terminal 2: `bash scripts/run_experiment.sh awq-int4-r1`. This also builds the charts automatically.
3. Terminal 1: press `Ctrl+C` to stop the server.

## How many runs

Every configuration is run **3 times** (repeats). Each repeat is a fresh server start followed by one sweep, labelled `-r1`, `-r2`, `-r3`. Restart the server before each repeat, because the prefix cache otherwise carries over from the previous sweep. Every repeat uses the same seed and workload, so the only difference between repeats is run-to-run noise.

| Part | Configuration | Sweeps (labels) | Total |
|---|---|---|---|
| A | AWQ INT4, default server | `awq-int4-r1`, `-r2`, `-r3` | 3 |
| B | FP16 baseline | `fp16-r1`, `-r2`, `-r3` | 3 |
| C | Prefix caching on | `awq-int4-prefix-on-r1`, `-r2`, `-r3` | 3 |
| C | Prefix caching off | `awq-int4-prefix-off-r1`, `-r2`, `-r3` | 3 |

Parts A, B and C use this rule. A single sweep per configuration (no `-rN` suffix) is enough for a quick first look, but report numbers need all three repeats. Charts and `summary.csv` show the mean across repeats with a min–max band, and `summary.csv` also gives mean, std, min and max of the max users.

## Running the ablation

Each sweep is one server launch plus one `run_experiment.sh` call. Run every step in the venv, from the repo folder.

**Part A: AWQ INT4 (3 sweeps)**
1. Terminal 1: `bash serve/start_vllm.sh`. Wait for `Application startup complete`.
2. Terminal 2: `bash scripts/run_experiment.sh awq-int4-r1`
3. Check that a folder `results\<timestamp>_awq-int4-r1\` exists and holds `awq-int4-r1.csv`.
4. Terminal 1: press `Ctrl+C`.
5. Repeat steps 1–4 with `awq-int4-r2`, then `awq-int4-r3`. Restart the server each time.

**Part B: FP16 baseline, no quantization (3 sweeps)**
6. Terminal 1: `MODEL=Qwen/Qwen2.5-1.5B-Instruct QUANT="" bash serve/start_vllm.sh`. If it fails with `CUDA out of memory` or `No available memory for the cache blocks`, run this instead, with all settings on one line: `GPU_UTIL=0.9 MAX_MODEL_LEN=1024 MAX_NUM_SEQS=8 EXTRA_ARGS="--enforce-eager" MODEL=Qwen/Qwen2.5-1.5B-Instruct QUANT="" bash serve/start_vllm.sh`. Note the settings you used. Lowering `GPU_UTIL` makes this worse, so keep it at 0.9 or higher.
7. Terminal 2: `MODEL=Qwen/Qwen2.5-1.5B-Instruct bash scripts/run_experiment.sh fp16-r1`. The `MODEL` must match the server's model.
8. Check that a folder `results\<timestamp>_fp16-r1\` exists and holds `fp16-r1.csv`.
9. Terminal 1: press `Ctrl+C`.
10. Repeat steps 6–9 with `fp16-r2`, then `fp16-r3`. Restart the server each time, using the same settings.

**Part C: Prefix caching (AWQ), same shared-prefix workload with caching on and off (6 sweeps)**
11. Terminal 1: `bash serve/start_vllm.sh` (caching is on by default in the installed vLLM). Wait for startup.
12. Terminal 2: `BENCH_ARGS="--shared-prefix-words 200" bash scripts/run_experiment.sh awq-int4-prefix-on-r1`
13. Terminal 1: press `Ctrl+C`.
14. Repeat steps 11–13 with `awq-int4-prefix-on-r2`, then `awq-int4-prefix-on-r3`.
15. Terminal 1: `EXTRA_ARGS="--disable-prefix-caching" bash serve/start_vllm.sh`. Wait for startup.
16. Terminal 2: `BENCH_ARGS="--shared-prefix-words 200" bash scripts/run_experiment.sh awq-int4-prefix-off-r1`
17. Terminal 1: press `Ctrl+C`.
18. Repeat steps 15–17 with `awq-int4-prefix-off-r2`, then `awq-int4-prefix-off-r3`.

Caching's effect is the difference between the `prefix-on` and `prefix-off` configurations. The load test records the prefix-cache hit rate for each level (`prefix_hit_rate_pct`). It should be high for `on` and near zero for `off`. Runs made before this column was added don't have it; re-run them to get it.

**Part D: Charts and summary**
19. Each sweep writes its CSV and charts straight into `results\<timestamp>_<label>\` (CSV at the top, charts in `plots\`). No other folder is created. Once the sweeps are done, build the combined report into one folder, listing only the configs you ran: `python3 bench/plot_results.py --labels awq-int4 awq-int4-prefix-on awq-int4-prefix-off --out-dir results/report/plots`. The config names pool the repeats. Add `fp16` to `--labels` after Part B is run; `--labels` fails if a name has no results.
20. Open `results\report\plots\`. It holds the combined charts, `summary.csv` (mean/std/min/max across repeats per config), and `runs_summary.csv` (one row per repeat).

To plot only some configurations, list their config names (for example `awq-int4`) after `--labels`; that includes all their repeats. To plot everything in `results\`, omit `--labels`.

Use the same `--seed`, prompt lengths, and `--max-tokens` for every configuration so the runs are comparable.

## Metrics

| Metric | Definition |
|---|---|
| TTFT | Time from sending a request to the first token chunk |
| ITL | Gap between consecutive token chunks (per request, then pooled) |
| Throughput | Total generated tokens ÷ wall-clock time of the sweep level |
| Goodput | Requests per second that meet both SLOs |
| Max users within SLO | Highest concurrency where ≥ 95% of requests meet both SLOs |

Concurrency is closed-loop: `N` users each keep one request in flight. Client-side queueing is excluded from TTFT.

**Server metrics (from vLLM's `/metrics`, recorded per concurrency level).** These show why the capacity curve bends: memory-bound when the KV cache fills and preemptions appear, queue-bound when requests wait while the cache has room.

| CSV column | Source | Meaning |
|---|---|---|
| `kv_cache_peak_pct` | `vllm:kv_cache_usage_perc` (sampled every 0.5 s) | Peak KV-cache usage during the level |
| `requests_running_mean` | `vllm:num_requests_running` (sampled) | Average requests being decoded |
| `requests_waiting_peak` | `vllm:num_requests_waiting` (sampled) | Peak queue length |
| `preemptions` | `vllm:num_preemptions` (before/after delta) | Requests evicted because the cache was full |
| `prefix_hit_rate_pct` | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` (delta) | Share of prompt tokens served from the prefix cache |

These appear as charts in each run's `plots\` folder: `kv_cache_peak.png`, `queue_waiting_peak.png`, and `prefix_hit_rate.png`.

## Reproducibility

- Prompts are generated from a fixed seed, so every run sends the same workload.
- Greedy decoding (`temperature=0`) with `ignore_eos`, so output lengths are fixed.
- Record the environment with `uv pip freeze > requirements-lock.txt` after setup.
- Report the hardware with each result: the GPU is an RTX 3050 (4 GB) unless noted otherwise.
