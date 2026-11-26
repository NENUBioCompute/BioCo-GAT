#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
if [[ "${1:-}" == "graph" ]]; then
  shift
  exec "$PYTHON" graph_stage/run.py "$@"
fi
exec "$PYTHON" server/workflow.py "$@"
