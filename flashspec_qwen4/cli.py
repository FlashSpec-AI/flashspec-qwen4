# SPDX-License-Identifier: Apache-2.0
"""Official FP8 serving profiles and portable GPU receipt generation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TARGET = "Qwen/Qwen4-35B-A3B-FP8"
DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
PROFILES = ("low-latency", "balanced", "c16", "high-throughput")
RECEIPTS = {
    "Q35_GATE_RECEIPT": "gdn_w2.json",
    "Q35_FP8_BF16_GEMM_CACHE": "bf16.json",
    "Q35_FP8_SHARED_GATE_RECEIPT": "shared_gate.json",
}
LOW = {"Q35_FP8_R10_HUMMING_CACHE": "humming.json",
       "Q35_FP8_R7_MOE_ROUTE_CACHE": "moe_route.json",
       "Q35_FP8_R7_CONV_CACHE": "conv.json",
       "Q35_FP8_R12_HC_CACHE": "hc_vec128.json",
       "Q35_FP8_R12_CHAIN_CACHE": "c1_pdl_chain.json"}
HIGH = {"Q35_FP8_R6_GEMM_CACHE": "streamk.json",
        "Q35_FP8_R8_ASYNC_CACHE": "overlap.json",
        "Q35_FP8_R8_MOE_CACHE": "moe_epilogue.json",
        "Q35_FP8_R11B_CUTLASS_CACHE": "cutlass_streamk.json",
        "Q35_FP8_R11B_PLE_CACHE": "ple_green_ctx.json"}
BALANCED = {"Q35_FP8_BF16_GEMM_CACHE": "bf16_balanced.json",
            "Q35_FP8_R8_ASYNC_CACHE": "overlap_balanced.json",
            "Q35_FP8_HC_PAD_BALANCED_CACHE": "hc_balanced.json",
            "Q35_FP8_R13_C16_HUMMING_CACHE": "humming_balanced.json"}

def cache_dir():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"flashspec-qwen4"

def plan(args):
    from .fp8_guard import configuration
    low = args.profile == "low-latency"
    balanced = args.profile in ("balanced", "c16")
    high = not (low or balanced)
    fixed = low or getattr(args,"fixed_k",False)
    c = args.concurrency or (1 if low else 16 if balanced else 256)
    if c not in ((1,) if low else (16,) if balanced else (64,128,256)):
        raise ValueError("low-latency requires concurrency 1; balanced 16; high-throughput 64, 128 or 256")
    if high and fixed: raise ValueError("--fixed-k is only supported by low-latency and balanced")
    sms = args.green_ctx_sms if args.green_ctx_sms is not None else (48 if balanced else 64)
    if sms not in ((48,) if balanced else (64,80)):
        raise ValueError("balanced requires 48 Green Context SMs; other profiles use 64 or 80")
    root = Path(__file__).resolve().parent
    receipt = Path(args.receipts_dir).expanduser().resolve()
    audit = cache_dir()/"audit"
    env, flags = configuration(True, "triton" if high else "humming", high)
    env.update(PYTHONPATH=os.pathsep.join([str(root/"overlay"), str(root.parent)]),
               PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH",os.defpath),
               FLASHSPEC_OVERLAY="1", Q35_PLAN_SUMMARY_ONLY="1", Q35_VERBOSE_LOG="0",
               VLLM_GDN_DECODE_KERNEL="cuda", Q35_FP8_GDN_DEFER_W="2",
               Q35_FP8_GDN_SPLITV_FIX="1", Q35_FP8_FUSE_GDN_INPROJ="1",
               Q35_FP8_BF16_SKINNY_GEMM="1", Q35_FP8_FUSE_SHARED_GATE="1",
               Q35_FP8_FAST_SAMPLER="c3", Q35_FP8_FAST_SAMPLER_MIN_ROWS="1" if low else "16" if balanced else "32",
               Q35_FP8_C3_SCRATCH_ROWS="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               Q35_MOE_HC_MAX_M="32", Q35_R4_PREFILL_COALESCE_MIN="24",
               Q35_R4_PREFILL_COALESCE_MAX_WAIT_STEPS="8", Q35_R4_AV_SLOPE="0.015",
               VLLM_HUMMING_MOE_GEMM_TYPE="indexed",
               VLLM_TUNED_CONFIG_FOLDER=str(root/"configs"/"triton_moe"))
    for flag in ("Q35_FP8_R10_HUMMING_C1","Q35_FP8_R7_MOE_ROUTE_FUSED","Q35_FP8_R7_CONV_GDN_FUSED"):
        env[flag] = str(int(low))
    for flag in ("Q35_FP8_HC_PAD264","Q35_FP8_R8_ASYNC_DEFER"):
        env[flag] = str(int(not low))
    for flag in ("Q35_FP8_STREAMK_BF16","Q35_FP8_R8_MOE_EPILOGUE",
                 "Q35_FP8_R11B_CUTLASS_STREAMK","Q35_FP8_R11B_PLE_GREEN_CTX"):
        env[flag] = str(int(high))
    for flag in ("Q35_FP8_R12_HC_VEC128","Q35_FP8_R12_MOE_TAIL"):
        env[flag] = str(int(low))
    env["Q35_FP8_R13_C16_HUMMING"] = str(int(balanced))
    env["Q35_FP8_R14_HC_UP_C16"] = str(int(balanced))
    if fixed:
        env["Q35_BUCKET"] = "0"
        env["Q35_R4_CALIBRATE_AV"] = "0"
    env.update(Q35_FP8_HC_PAD264_MIN_ROWS="64" if balanced else "128", Q35_FP8_R8_GREEN_CTX_SMS=str(sms),
               Q35_FP8_R8_ASYNC_MIN_REQS="16" if balanced else "32", Q35_FP8_R11B_PLE_GREEN_CTX_SMS="16")
    for key in ("Q35_R4_AUDIT_DIR","Q35_R5_AUDIT_DIR","Q35_R5D_AUDIT_DIR","Q35_R7_AUDIT_DIR"):
        env[key] = str(audit)
    for key,name in {**RECEIPTS, **(LOW if low else BALANCED if balanced else HIGH)}.items():
        env[key] = str(receipt/name)
    env["R7B_GATE_RECEIPT"] = env["R11_GATE_RECEIPT"] = env["Q35_GATE_RECEIPT"]
    # Keep production graph capacity identical to the measured setup.
    comp = dict(mode=0,cudagraph_mode="FULL_AND_PIECEWISE",max_cudagraph_capture_size=1024 if low else 2048)
    spec = dict(method="dflash", model=DRAFT, num_speculative_tokens=4 if c==256 else 7,
                attention_backend="TRITON_ATTN",draft_sample_method="probabilistic",
                rejection_sample_method="block",enable_adaptive_verification=not fixed)
    cmd = [sys.executable,"-m","vllm.entrypoints.cli.main","serve",TARGET,
           "--served-model-name","qwen4-35b","--host",args.host,"--port",str(args.port),
           "--trust-remote-code","--dtype","bfloat16","--language-model-only",
           "--no-enable-prefix-caching","--max-model-len","16384","--max-num-seqs","64" if low else "24" if balanced else "256",
           "--max-num-batched-tokens","4096","--reasoning-parser","qwen3",*flags,
           "--compilation-config",json.dumps(comp),"--speculative-config",json.dumps(spec),
           "--per-request-spec-decode-metrics","summary"]
    return cmd, env

def child_env(env):
    # No inherited experiment switches may silently change a measured profile.
    return {**{k:v for k,v in os.environ.items() if not k.startswith(
        ("Q35_","QWEN35_","QWEN4EXP_","R7B_","R11_","R15_","FLASHSPEC_","VLLM_HUMMING_"))},**env}

def require_receipts(env):
    for key in (*RECEIPTS,*LOW,*HIGH,*BALANCED):
        if key in env:
            p=Path(env[key])
            if not p.is_file() or json.loads(p.read_text()).get("passed") is not True:
                raise ValueError(f"Missing GPU receipt {p}; run flashspec verify-receipts")

def main(argv=None):
    parser=argparse.ArgumentParser(prog="flashspec")
    sub=parser.add_subparsers(dest="command",required=True)
    serve=sub.add_parser("serve")
    serve.add_argument("--profile",choices=PROFILES,default="low-latency")
    serve.add_argument("--concurrency",type=int,choices=(1,16,64,128,256))
    serve.add_argument("--green-ctx-sms",type=int,choices=(48,64,80))
    serve.add_argument("--fixed-k",action="store_true")
    serve.add_argument("--receipts-dir",type=Path,default=cache_dir()/"receipts")
    serve.add_argument("--port",type=int,default=8000)
    serve.add_argument("--host",default="127.0.0.1")
    serve.add_argument("--dry-run",action="store_true")
    gate=sub.add_parser("verify-receipts")
    gate.add_argument("--receipts-dir",type=Path,default=cache_dir()/"receipts")
    gate.add_argument("--only",choices=("all","common",*PROFILES),default="all")
    bench=sub.add_parser("bench")
    bench.add_argument("--base-url",default="http://127.0.0.1:8000")
    bench.add_argument("--concurrency",type=int,default=64)
    bench.add_argument("--duration",type=float,default=30)
    bench.add_argument("--sample",choices=("dev","math","code"),default="dev")
    args=parser.parse_args(argv)
    if args.command=="bench":
        from .bench import run
        return run(args)
    if args.command=="verify-receipts":
        from .gate import rebuild
        return rebuild(args.receipts_dir,args.only)
    try:
        cmd,env=plan(args)
        if args.dry_run:
            print(json.dumps(dict(command=cmd,env=env),indent=2))
            return
        require_receipts(env)
    except ValueError as exc:
        parser.error(str(exc))
    from huggingface_hub import snapshot_download
    from .fp8_guard import quantization_route
    target=Path(snapshot_download(TARGET))
    quantization_route(json.loads((target/"config.json").read_text()))
    cmd[cmd.index(TARGET)]=str(target)
    for key,value in env.items():
        if key.endswith("AUDIT_DIR"):
            Path(value).mkdir(parents=True,exist_ok=True)
    os.execvpe(sys.executable,cmd,child_env(env))

if __name__=="__main__":
    main()
