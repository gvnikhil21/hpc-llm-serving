#!/usr/bin/env bash
# Runs the concurrency sweep against a server started with serve/start_vllm.sh.
# Usage: scripts/run_experiment.sh <label>
# Extra load-test flags can be passed via BENCH_ARGS, e.g. BENCH_ARGS="--shared-prefix-words 200"
set -euo pipefail

LABEL="${1:?usage: scripts/run_experiment.sh <label>}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct-AWQ}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-1,2,4,8,16,32,64}"
PYTHON="${PYTHON:-python3}"
BENCH_ARGS="${BENCH_ARGS:-}"

cd "$(dirname "$0")/.."

# Each sweep gets results/<timestamp>_<label>/ holding its CSV and per-label charts.
RUN_DIR="results/$(date +%Y%m%d-%H%M%S)_${LABEL}"
mkdir -p "$RUN_DIR"

# $BENCH_ARGS is intentionally unquoted so it splits into separate flags.
# shellcheck disable=SC2086
"$PYTHON" bench/load_test.py \
  --base-url "http://localhost:${PORT}" \
  --model "$MODEL" \
  --label "$LABEL" \
  --concurrency "$CONCURRENCY" \
  --out "$RUN_DIR/$LABEL.csv" \
  $BENCH_ARGS

"$PYTHON" bench/plot_results.py --labels "$LABEL" --out-dir "$RUN_DIR/plots"