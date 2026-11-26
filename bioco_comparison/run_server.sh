#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA="${1:?Usage: bash run_server.sh /absolute/path/to/data [output]}"
OUT="${2:-results/main}"
python benchmark.py check --data "$DATA"
python benchmark.py run --data "$DATA" --output "$OUT" --device auto --resume
