#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="${VIRTUAL_ENV:-$ROOT/.venv}/bin/python"
export PATH="${PY%/*}:$PATH"
PORT="${PORT:-8000}"
PROFILE="${1:-high-throughput}"
if [ "$#" -gt 0 ]; then shift; fi
CONCURRENCY=256
if [ "$PROFILE" = low-latency ]; then CONCURRENCY=1; fi
if [ "$PROFILE" = balanced ] || [ "$PROFILE" = c16 ]; then CONCURRENCY=16; fi
EXTRA_ARGS=("$@")
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
  case "${EXTRA_ARGS[$i]}" in
    --concurrency) CONCURRENCY="${EXTRA_ARGS[$((i+1))]}" ;;
    --concurrency=*) CONCURRENCY="${EXTRA_ARGS[$i]#*=}" ;;
  esac
done
OUT=$(mktemp -d)
PID=''
cleanup() {
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    kill -TERM -- "-$PID" 2>/dev/null || true
    for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
  fi
  if [ "${KEEP_SMOKE_LOGS:-0}" = 1 ]; then echo "Logs: $OUT"; else rm -rf "$OUT"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo 'Port already occupied'; exit 1; fi
setsid "$ROOT/scripts/serve.sh" "$PROFILE" "$@" --host 127.0.0.1 --port "$PORT" >"$OUT/server.log" 2>&1 &
PID=$!
READY=0
for _ in $(seq 1 1800); do
  kill -0 "$PID" 2>/dev/null || { cat "$OUT/server.log"; exit 1; }
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then READY=1; break; fi
  sleep 1
done
[ "$READY" = 1 ] || { tail -100 "$OUT/server.log"; exit 1; }
"$PY" - "$PORT" <<'PY'
import sys
from flashspec_qwen4.bench import complete
assert complete('http://127.0.0.1:'+sys.argv[1], 'Say hello.', 16)>0
PY
"$PY" -m flashspec_qwen4.cli bench --base-url "http://127.0.0.1:$PORT" --concurrency "$CONCURRENCY" --duration 30
if grep -Eqi 'Directly load AOT|AOT.*cache.*hit|load(ed|ing)?.*AOT.*cache|aot_compile|preempted.*[1-9]' "$OUT/server.log"; then
  tail -100 "$OUT/server.log"; exit 1
fi
"$PY" - "$PORT" <<'PYMETRICS'
import re, sys
from urllib.request import urlopen
with urlopen('http://127.0.0.1:'+sys.argv[1]+'/metrics', timeout=10) as response:
    text=response.read().decode()
values=[float(v) for v in re.findall(r'^vllm:num_preemptions_total(?:\{[^}]*\})?\s+(\S+)', text, re.M)]
assert values, 'Missing preemption metric'
assert sum(values)==0, f'Preemptions observed: {sum(values)}'
PYMETRICS
echo 'Smoke passed: health, conversation, stream benchmark, no AOT load detected.'
