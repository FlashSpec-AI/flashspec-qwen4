# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _locate_model_runner(llm: Any) -> Any:
    engine = getattr(llm, "llm_engine", llm)
    engine_core = getattr(engine, "engine_core", None)
    if engine_core is not None:
        inner = getattr(engine_core, "engine_core", engine_core)
        executor = getattr(inner, "model_executor", None)
    else:
        executor = getattr(engine, "model_executor", None)
    if executor is None:
        raise RuntimeError("Could not locate model_executor (ensure VLLM_ENABLE_V1_MULTIPROCESSING=0)")
    driver_worker = getattr(executor, "driver_worker", None)
    if driver_worker is None:
        workers = getattr(executor, "workers", None)
        if workers:
            driver_worker = workers[0]
    if driver_worker is None:
        raise RuntimeError("Could not locate driver_worker on executor")
    worker = getattr(driver_worker, "worker", driver_worker)
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise RuntimeError("Could not locate model_runner on worker")
    return runner


def _time_dummy_run(
    runner: Any,
    num_tokens: int,
    *,
    warmup: int = 5,
    iters: int = 20,
    context_len: int = 1024,
) -> dict[str, Any]:
    import inspect

    sig = inspect.signature(runner._dummy_run)
    kwargs: dict[str, Any] = {}
    if "num_tokens" in sig.parameters:
        kwargs["num_tokens"] = num_tokens
    if "skip_eplb" in sig.parameters:
        kwargs["skip_eplb"] = True
    if "is_profile" in sig.parameters:
        kwargs["is_profile"] = False
    if "force_attention" in sig.parameters:
        kwargs["force_attention"] = True
    if "context_len" in sig.parameters:
        kwargs["context_len"] = context_len


    def _call() -> None:
        if kwargs:
            runner._dummy_run(**kwargs)
        else:
            runner._dummy_run(num_tokens)

    with torch.inference_mode():
        for _ in range(warmup):
            _call()
        torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _call()
            ev1.record()
            ev1.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))

    times_ms.sort()
    n = len(times_ms)
    p10 = times_ms[max(0, int(0.10 * (n - 1)))]
    p50 = statistics.median(times_ms)
    p90 = times_ms[min(n - 1, int(0.90 * (n - 1)))]
    return {
        "B": num_tokens,
        "median_ms": round(p50, 3),
        "p10_ms": round(p10, 3),
        "p90_ms": round(p90, 3),
        "ms_per_token": round(p50 / num_tokens, 4),
        "tok_per_sec_equiv": round(1000.0 * num_tokens / p50, 1) if p50 > 0 else 0.0,
    }


def _find_padded_bucket(b: int, capture_sizes: list[int]) -> int | None:
    for s in capture_sizes:
        if s >= b:
            return s
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure verification cost curve on vLLM V1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-sizes", default="1,2,4,8,12,16,24,32,48,64,96,128,192,256,384,512")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--kv-cache-dtype", default="fp8")
    parser.add_argument("--attention-backend", default="TRITON_ATTN")
    parser.add_argument("--mamba-cache-mode", default=None)
    parser.add_argument("--mamba-ssm-cache-dtype", default=None)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if args.attention_backend:
        os.environ["VLLM_ATTENTION_BACKEND"] = args.attention_backend
    from vllm import LLM

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": False,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.attention_backend:
        llm_kwargs["attention_config"] = {"backend": args.attention_backend}
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True
    if args.mamba_cache_mode:
        llm_kwargs["mamba_cache_mode"] = args.mamba_cache_mode
    if args.mamba_ssm_cache_dtype:
        llm_kwargs["mamba_ssm_cache_dtype"] = args.mamba_ssm_cache_dtype

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0
    runner = _locate_model_runner(llm)

    comp_cfg = runner.vllm_config.compilation_config
    capture_sizes = sorted(getattr(comp_cfg, "cudagraph_capture_sizes", []) or [])
    cudagraph_mode = str(getattr(comp_cfg, "cudagraph_mode", "unknown"))

    print(
        f"[cost_curve] Loaded in {load_sec:.1f}s | cudagraph_mode={cudagraph_mode} | "
        f"capture_sizes={capture_sizes[:20]}{'...' if len(capture_sizes) > 20 else ''} (n={len(capture_sizes)})",
        flush=True,
    )

    points: list[dict[str, Any]] = []
    for b in batch_sizes:
        if b > args.max_num_batched_tokens:
            continue
        try:
            row = _time_dummy_run(runner, b, warmup=args.warmup, iters=args.iters)
            row["padded_cg_bucket"] = _find_padded_bucket(b, capture_sizes) if not args.enforce_eager else None
            points.append(row)
            print(
                f"[cost_curve] B={b:4d} (bucket={str(row['padded_cg_bucket']):>4s}): "
                f"median={row['median_ms']:7.3f} ms | p10={row['p10_ms']:7.3f} | p90={row['p90_ms']:7.3f} | "
                f"ms/tok={row['ms_per_token']:.4f} | equiv={row['tok_per_sec_equiv']:8.1f} tok/s",
                flush=True,
            )
        except Exception as exc:
            print(f"[cost_curve] B={b} FAILED: {exc!r}", flush=True)
            points.append({"B": b, "error": repr(exc)})


    valid = [p for p in points if "median_ms" in p]
    for i in range(1, len(valid)):
        db = valid[i]["B"] - valid[i - 1]["B"]
        dt = valid[i]["median_ms"] - valid[i - 1]["median_ms"]
        valid[i]["delta_ms_per_tok"] = round(dt / db, 4) if db > 0 else None
        valid[i]["latency_ratio_vs_b1"] = round(valid[i]["median_ms"] / valid[0]["median_ms"], 3)
    if valid:
        valid[0]["delta_ms_per_tok"] = None
        valid[0]["latency_ratio_vs_b1"] = 1.0


    mem_alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 2)
    mem_res_gib = round(torch.cuda.memory_reserved() / (1024**3), 2)

    out_payload = {
        "model": args.model,
        "attention_backend": args.attention_backend,
        "load_sec": round(load_sec, 2),
        "enforce_eager": args.enforce_eager,
        "cudagraph_mode": cudagraph_mode,
        "cudagraph_capture_sizes": capture_sizes,
        "vram_allocated_gib": mem_alloc_gib,
        "vram_reserved_gib": mem_res_gib,
        "points": points,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost_curve] Saved -> {args.out}", flush=True)
    return 0


def speculative_profile_shapes(max_reqs: int, max_tokens: int, stride: int):
    requests = sorted({max_reqs, *(2**i for i in range(max_reqs.bit_length()))})
    depths = sorted({stride, *(2**i for i in range(stride.bit_length()))})
    return [(c, c * q) for c in requests for q in depths if c * q <= max_tokens]


def build_routed_verify_table(samples, base):
    from collections import defaultdict

    import numpy as np

    points = defaultdict(lambda: defaultdict(list))
    for c, b, ms in samples:
        if c > 0 and b >= c and np.isfinite(ms) and ms > 0:
            points[c][b].append(ms)
    if not points:
        raise RuntimeError("MoE profile returned no routed verification timings")
    cs = sorted(points)
    bs = np.arange(base.max_batch_tokens + 1)
    rows = []
    for c in cs:
        xs = sorted(points[c])
        ys = np.maximum.accumulate([np.median(points[c][b]) for b in xs])
        row = np.interp(bs, xs, ys)


        original = base.verify_costs_range(c, 0, len(bs))
        row[xs[-1]:] += original[xs[-1]:] - original[xs[-1]]
        rows.append(row)
    axis = np.arange(base.max_num_reqs + 1)
    table = np.stack([np.interp(axis, cs, col) for col in np.asarray(rows).T], axis=1)
    return table, {str(c): {str(b): round(float(np.median(v)), 3) for b, v in points[c].items()}
                   for c in cs}
