#!/usr/bin/env bash
# Run or resume the full benchmark under the shared lock, appending to its log.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
mkdir -p results/logs
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
LOCK_FILE="${BENCH_LOCK_FILE:-${TMPDIR:-/tmp}/local-agent-harness.lock}"
exec flock "$LOCK_FILE" .venv/bin/python "$PWD/scripts/run_benchmark.py" "$@" \
  >> results/logs/benchmark.log 2>&1
