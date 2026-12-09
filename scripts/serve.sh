#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="${VIRTUAL_ENV:-$ROOT/.venv}/bin/python"
export PATH="${PY%/*}:$PATH"
PROFILE="${1:-low-latency}"
if [ "$#" -gt 0 ]; then shift; fi
exec "$PY" -m flashspec_qwen4.cli serve --profile "$PROFILE" "$@"
