#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
CONFIG_PATH="${1:-config/pipeline.yaml}"
if (( $# > 0 )); then shift; fi
exec "${PYTHON:-python}" scripts/run_experiments.py --config "$CONFIG_PATH" "$@"
