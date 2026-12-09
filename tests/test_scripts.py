"""Execute shell control flow with hardware and installer commands stubbed."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.mark.parametrize("reuse", [False, True])
def test_setup_scopes_cuda_index_and_reuses_matching_env(tmp_path, reuse):
    script = tmp_path / "scripts/setup_g4.sh"
    script.parent.mkdir()
    shutil.copy(ROOT / "scripts/setup_g4.sh", script)
    tools = tmp_path / "tools"
    tools.mkdir()
    calls = tmp_path / "calls.jsonl"
    template = tmp_path / "python-template"
    executable(template, f'''#!{sys.executable}
import os, sys
if len(sys.argv)>2 and sys.argv[1]=='-c' and 'import torch' in sys.argv[2]:
    sys.exit(0 if os.environ['TEST_REUSE']=='1' else 1)
if sys.argv[1:] == ['-']: sys.stdin.read()
''')
    executable(tools / "nvcc", "#!/bin/sh\necho 'release 13.0'\n")
    executable(tools / "nvidia-smi", "#!/bin/sh\necho '12.0'\n")
    executable(tools / "uv", f'''#!{sys.executable}
import json, os, pathlib, shutil, sys
args=sys.argv[1:]
with open(os.environ['TEST_CALLS'], 'a') as stream: stream.write(json.dumps(args)+'\\n')
if args[0]=='venv':
    py=pathlib.Path(args[-1])/'bin/python'
    py.parent.mkdir(parents=True)
    shutil.copy(os.environ['TEST_TEMPLATE'], py)
''')
    env = {**os.environ, "PATH": str(tools)+os.pathsep+os.environ["PATH"],
           "TEST_CALLS": str(calls), "TEST_TEMPLATE": str(template), "TEST_REUSE": str(int(reuse))}
    env.pop("VIRTUAL_ENV", None)
    if reuse:
        venv = tmp_path / "existing-venv"
        (venv / "bin").mkdir(parents=True)
        shutil.copy(template, venv / "bin/python")
        env["VIRTUAL_ENV"] = str(venv)
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    if reuse:
        assert len(commands) == 1  # only the editable package install
        assert "-e" in commands[0] and str(tmp_path) in commands[0]
        return
    assert commands[0][0] == "venv"
    torch, wheel, compilers, editable = commands[1:]
    assert "torch==2.14.0+cu130" in torch
    assert torch[torch.index("--index-url")+1] == "https://download.pytorch.org/whl/cu130"
    assert any("bf151b7eb" in arg and arg.endswith(".whl") for arg in wheel)
    assert "--index-url" not in wheel and "--extra-index-url" not in wheel
    assert {"nvidia-cutlass-dsl[cu13]==4.8.0", "ninja", "setuptools", "flashinfer-python==0.7.4"} <= set(compilers)
    assert "-e" in editable


@pytest.mark.parametrize("arguments,concurrency", [
    ([], "256"), (["high-throughput"], "256"),
    (["low-latency"], "1"),
    (["balanced"], "16"),
    (["c16","--fixed-k"], "16"),
    (["high-throughput", "--concurrency", "64"], "64"),
    (["high-throughput", "--concurrency=128"], "128"),
])
def test_smoke_forwards_options_and_limits_concurrency(tmp_path, arguments, concurrency):
    script = tmp_path / "scripts/smoke_test.sh"
    script.parent.mkdir()
    shutil.copy(ROOT / "scripts/smoke_test.sh", script)
    launch = tmp_path / "launch"
    bench = tmp_path / "bench"
    executable(tmp_path / ".venv/bin/python", f'''#!{sys.executable}
import os, pathlib, sys
assert os.environ['PATH'].split(os.pathsep)[0] == str(pathlib.Path(sys.argv[0]).parent)
if sys.argv[1:2]==['-m']: pathlib.Path(os.environ['TEST_BENCH']).write_text('\\n'.join(sys.argv[1:]))
else: sys.stdin.read()
''')
    shell_env = tmp_path / "bash-env"
    shell_env.write_text('''
CURL_COUNT=0
curl() { CURL_COUNT=$((CURL_COUNT+1)); [ "$CURL_COUNT" -gt 1 ]; }
setsid() { printf '%s\\n' "$@" > "$TEST_LAUNCH"; }
kill() { return 0; }
wait() { return 0; }
sleep() { :; }
''')
    env = {**os.environ, "BASH_ENV": str(shell_env), "TEST_LAUNCH": str(launch), "TEST_BENCH": str(bench)}
    env.pop("VIRTUAL_ENV", None)
    subprocess.run(["bash", str(script), *arguments], env=env, capture_output=True, text=True, check=True)
    forwarded = launch.read_text().splitlines()
    assert forwarded[1:-4] == (arguments or ["high-throughput"])
    assert forwarded[-4:] == ["--host", "127.0.0.1", "--port", env.get("PORT", "8000")]
    bench_args = bench.read_text().splitlines()
    assert bench_args[bench_args.index("--concurrency")+1] == concurrency



@pytest.mark.parametrize("args", [[], ["low-latency"]])
def test_serve_unactivated_env_path(tmp_path, args):
    script = tmp_path/'scripts/serve.sh'; script.parent.mkdir()
    shutil.copy(ROOT/'scripts/serve.sh', script)
    executable(tmp_path/'.venv/bin/python', f"""#!{sys.executable}
import os, pathlib, sys
assert os.environ['PATH'].split(os.pathsep)[0] == str(pathlib.Path(sys.argv[0]).parent)
assert sys.argv[1:] == ['-m', 'flashspec_qwen4.cli', 'serve', '--profile', 'low-latency']
""")
    env = dict(os.environ); env.pop('VIRTUAL_ENV', None)
    subprocess.run(['bash', str(script), *args], env=env, check=True)
