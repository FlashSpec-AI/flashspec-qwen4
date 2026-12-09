import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from flashspec_qwen4 import cli, runtime

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile,c,k",[("low-latency",1,7),("high-throughput",64,7),
    ("high-throughput",128,7),("high-throughput",256,4)])
def test_profiles(profile,c,k,tmp_path,monkeypatch):
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM","1")
    a=SimpleNamespace(profile=profile,concurrency=c,green_ctx_sms=64,
                      receipts_dir=tmp_path,host="127.0.0.1",port=8000)
    cmd,env=cli.plan(a)
    low=c==1
    spec=json.loads(cmd[cmd.index("--speculative-config")+1])
    assert spec["num_speculative_tokens"]==k and spec["enable_adaptive_verification"]==(not low)
    assert cmd[cmd.index("--quantization")+1]=="fp8"
    assert cmd[cmd.index("--moe-backend")+1]==("humming" if low else "triton")
    assert env["VLLM_USE_DEEP_GEMM"]=="0"
    assert env["Q35_FP8_FAST_SAMPLER_MIN_ROWS"]==("1" if low else "32")
    assert env["Q35_FP8_GDN_DEFER_W"]=="2" and env["Q35_FP8_GDN_SPLITV_FIX"]=="1"
    assert env["Q35_FP8_R8_GREEN_CTX_SMS"]=="64"
    assert env["Q35_FP8_C3_SCRATCH_ROWS"]=="0"
    with pytest.raises(ValueError,match="GPU receipt"):cli.require_receipts(env)
    result=subprocess.run([sys.executable,"-m","flashspec_qwen4.cli","serve","--profile",profile,
                           "--concurrency",str(c),"--dry-run"],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)["env"]["VLLM_USE_DEEP_GEMM"]=="0"

def test_default_profile_matches_explicit_low_latency():
    cmd=[sys.executable,"-m","flashspec_qwen4.cli","serve","--dry-run"]
    default=json.loads(subprocess.check_output(cmd,text=True))
    explicit=json.loads(subprocess.check_output(cmd+["--profile","low-latency"],text=True))
    assert default==explicit
    args=default["command"]
    spec=json.loads(args[args.index("--speculative-config")+1])
    assert args[args.index("--max-num-seqs")+1]=="64"
    assert spec["num_speculative_tokens"]==7 and not spec["enable_adaptive_verification"]


def test_invalid_profiles(tmp_path):
    a=SimpleNamespace(profile="low-latency",concurrency=64,green_ctx_sms=64,
                      receipts_dir=tmp_path,host="127.0.0.1",port=8000)
    with pytest.raises(ValueError):cli.plan(a)

def test_overlay_disabled_is_inert():
    path=ROOT/"flashspec_qwen4/overlay"
    result=subprocess.run([sys.executable,"-c","import sys; assert 'vllm' not in sys.modules"],
                          env={**os.environ,"PYTHONPATH":str(path),"FLASHSPEC_OVERLAY":"0"})
    assert result.returncode==0


def test_source_dependencies():
    assert len(runtime.digest())==64
    for name in ("recover", "lazy", "hc", "bucket", "gate_recover"):
        compile(runtime.specialize(name+".py"),name,"exec")
    for name in ("shim","scheduling","verification","graphs","av_limits","sampler"):
        importlib.import_module("flashspec_qwen4."+name)
    package=ROOT/"flashspec_qwen4"
    for file in package.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node,ast.ImportFrom) and node.level:
                if node.module:
                    assert (package/(node.module.split('.')[0]+'.py')).exists(), (file,node.module)
                else:
                    for alias in node.names:
                        assert (package/(alias.name+'.py')).exists(), (file,alias.name)


def test_repository_privacy_and_independence():
    # Encode denylist so this test does not introduce the forbidden strings itself.
    import base64
    denied = [base64.b64decode(v).decode() for v in [
        "L1VzZXJzL3RpYW55dQ==", "Y29sYWIyMHg=", "Y29sYWI1eA==", "cmNsb25l", "c3BlY3JzaS1nZHJpdmU=",
        "d2F0Y2hkb2c=", "bGxtLmZsYXNoc3BlYy5kZQ==", "c2Fua3VhaQ==", "bG9uZ2NhdA==", "c2VhbGVk", "c3BlYy1yc2k=",
        "dGFza3MudmxsbV9hdg==", "RkxBU0hJTkZFUl9CMTJY", "RE1UUA==", "L2NvbnRlbnQv", "U3BlY09QRA==", "576O5Zui", "bWVpdHVhbg==", "bnZmcDQ=", "bW9kZWxvcHQ="]]
    ignored={".git",".venv","__pycache__",".pytest_cache",".ruff_cache","build","dist"}
    for file in ROOT.rglob("*"):
        if not file.is_file() or ignored.intersection(file.relative_to(ROOT).parts) or any(p.endswith('.egg-info') for p in file.parts):continue
        assert file.suffix not in {".safetensors",".pt",".pth",".bin",".gguf"},file
        raw = (
            file.read_bytes().decode("utf-8", errors="ignore")
            if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4"}
            else file.read_text()
        )
        text = (str(file.relative_to(ROOT)) + "\n" + raw).lower()
        assert not any(word.lower() in text for word in denied),file
        assert not file.is_symlink(),file



def test_frozen_plans_are_not_receipts():
    from flashspec_qwen4.gate import seeds
    for name in ("bf16_plans","streamk_plans","humming_indexed","conv_small","moe_route","moe_epilogue"):
        data=seeds(name)
        assert data["kind"]=="candidate-plans-not-receipt"
        assert "passed" not in data and "digest" not in data
    assert len(seeds("streamk_plans")["plans"])==45

def test_epilogue_certified_floor():
    from flashspec_qwen4.moe_epilogue import coverage
    gate=dict(passed=True,certified_m=[384,512],rows=[dict(m=m,bit_exact=True) for m in (384,512)])
    assert all(coverage(gate,m) for m in (384,992,1136,1248))
    assert not coverage(gate,383)
    assert not coverage(gate,2050)

def test_w2_splitv_and_source_digest():
    # Specialization is prepared on CPU, before any vLLM or CUDA import.
    env={**os.environ,"Q35_FP8_GDN_DEFER_W":"2","Q35_FP8_GDN_SPLITV_FIX":"1",
         "Q35_FP8_FUSE_GDN_INPROJ":"1"}
    code="""from flashspec_qwen4 import runtime,gdn_projection
d=runtime.digest()
gdn_projection.prepare()
assert runtime.digest()!=d
s=runtime.specialize('csrc/gdn_recoverssm_lazy_ext.cu')
assert 'r2_small_graph ? 4' in s and 'defer_publish' in s
assert len(runtime.digest())==64 and runtime._EXT is None
"""
    subprocess.run([sys.executable,"-c",code],env=env,check=True)
