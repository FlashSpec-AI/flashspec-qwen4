#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
command -v nvcc >/dev/null || { echo 'CUDA 13.0 toolkit (nvcc) is required'; exit 1; }
nvcc --version | grep -q 'release 13.0' || { echo 'CUDA 13.0 required'; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
nvidia-smi --query-gpu=compute_cap --format=csv,noheader | grep -q '12.0' || exit 1
VENV="${VIRTUAL_ENV:-$ROOT/.venv}"
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
PY="$VENV/bin/python"
"$PY" -c 'import sys; assert sys.version_info >= (3,12)'
if ! "$PY" -c 'import torch,vllm,importlib.metadata as m; assert "bf151b7eb" in vllm.__version__; assert torch.__version__.startswith("2.14.") and torch.version.cuda=="13.0"; assert m.version("flashinfer-python")=="0.7.4"; assert m.version("nvidia-cutlass-dsl")=="4.8.0"; assert m.version("humming-kernels")=="0.1.20"; m.version("cuda-bindings"); m.version("ninja"); m.version("setuptools")' 2>/dev/null; then
  WHEEL='https://wheels.vllm.ai/bf151b7eb1403d3671200e0cd19ad9821fe4320f/vllm-0.34.0rc1.dev1110%2Bgbf151b7eb-cp38-abi3-manylinux_2_28_x86_64.whl'
  # Keep the CUDA index scoped to torch: other wheel dependencies resolve on PyPI.
  uv pip install --python "$PY" 'torch==2.14.0+cu130' --index-url https://download.pytorch.org/whl/cu130
  uv pip install --python "$PY" "$WHEEL"
  uv pip install --python "$PY" 'flashinfer-python==0.7.4' 'nvidia-cudnn-frontend>=1.32,<1.33' \
    'nvidia-cutlass-dsl[cu13]==4.8.0' 'humming-kernels==0.1.20' 'cuda-bindings>=13,<14' ninja setuptools
fi
uv pip install --python "$PY" -e "$ROOT"
"$PY" - <<'PY'
import os, torch, vllm
assert 'bf151b7eb' in vllm.__version__, vllm.__version__
assert torch.__version__.startswith('2.14.') and torch.version.cuda == '13.0', torch.__version__
assert torch.cuda.get_device_capability() == (12,0)
assert torch.cuda.get_device_properties(0).total_memory >= 90*2**30
ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30
print(f'Host RAM: {ram:.1f} GiB')
if ram<32: print('WARNING: high-throughput requires at least 32 GiB RAM')
PY
printf 'Ready. Activate with: source %q/bin/activate\n' "$VENV"
