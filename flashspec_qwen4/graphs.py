# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib
import inspect
import json
import os
import re
import subprocess
from collections import Counter
from functools import wraps
from pathlib import Path

PIN = "bf151b7eb"
_INSTALLED = False
FILES = {
    "config": "vllm/config/vllm.py",
    "breakable": "vllm/compilation/breakable_cudagraph.py",
    "manager": "vllm/v1/worker/gpu/cudagraph_utils.py",
    "gdn": "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "qsa": "vllm/models/qwen4_exp/nvidia/qsa.py",
    "ple": "vllm/models/qwen4_exp/nvidia/ple_layer.py",
    "host_ple": "vllm/models/qwen4_exp/common/ngram_embedding.py",
    "staging": "vllm/models/qwen4_exp/nvidia/model_state.py",
    "draft": "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py",
}
CHECKS = {
    "cpu_offload_uva": (
        "host_ple",
        "PLE table loaded into pinned CPU memory and looked up through UVA.",
    ),
    "host_prefetch_border": ("host_ple", "@eager_break_during_capture\n    def start_prefetch("),
    "host_finalize_border": (
        "host_ple",
        "@eager_break_during_capture\n    def _finalize_prefetch(",
    ),
    "compile_none": ("config", "self.compilation_config.mode = CompilationMode.NONE"),
    "piecewise_without_compile": ("config", "or self.compilation_config.use_breakable_cudagraph"),
    "inplace_contract": ("breakable", "**In-place output buffer required.**"),
    "full_bypasses_breaks": ("breakable", "if mode == CUDAGraphMode.FULL:"),
    "current_metadata": ("breakable", "self.segments.append(fn)"),
    "gdn_border": (
        "gdn",
        "@eager_break_during_capture\ndef qwen_gdn_attention_core_fused_norm_packed(",
    ),
    "qsa_border": ("qsa", "@eager_break_during_capture\n    def _run_qsa("),
    "ple_border": ("ple", "@eager_break_during_capture\n    def _short_conv("),
    "native_piecewise": ("manager", "runtime_mode=CUDAGraphMode.PIECEWISE"),
    "staging_before_forward": ("staging", "stage_checkpoint_rows("),
    "draft_separate_full": ("draft", "cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY"),
}


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def audit(root=None):
    if root:
        sources = {
            k: subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{v}"], text=True)
            for k, v in FILES.items()
        }
    else:
        import vllm

        if PIN not in vllm.__version__:
            raise RuntimeError("D4 requires pinned bf151b7eb wheel")
        base = Path(vllm.__file__).resolve().parent.parent
        sources = {k: (base / v).read_text() for k, v in FILES.items()}
    checks = {}
    for name, (key, needle) in CHECKS.items():
        if needle not in sources[key]:
            raise RuntimeError("D4 pinned interface changed: " + name)
        checks[name] = {
            "path": FILES[key],
            "line": sources[key][: sources[key].index(needle)].count("\n") + 1,
        }
    return {
        "pin": PIN,
        "checks": checks,
        "sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "compilation": "NONE + native BreakableCUDAGraphWrapper",
        "gpu_validated": False,
    }


def validate(cfg):
    cc = cfg.compilation_config
    mode = getattr(cc.mode, "value", cc.mode)
    graph = getattr(cc.cudagraph_mode, "name", str(cc.cudagraph_mode))
    if mode != 0 or cc.use_breakable_cudagraph is not True or graph != "FULL_AND_PIECEWISE":
        raise RuntimeError(
            f"D4 requires mode=0, breakable=True, FULL_AND_PIECEWISE; got {mode}/{cc.use_breakable_cudagraph}/{graph}"
        )
    if (
        cfg.parallel_config.tensor_parallel_size != 1
        or cfg.parallel_config.pipeline_parallel_size != 1
    ):
        raise RuntimeError("D4 first gate supports TP1/PP1 only")
    return {"mode": mode, "graph": graph, "breakable": True}


class Telemetry:
    def __init__(self, path):
        self.path = Path(path)
        self.batches = Counter()
        self.captures = {}
        self.replays = 0
        self.config = {}

    def dump(self):
        write(
            self.path,
            {
                "config": self.config,
                "batches": dict(self.batches),
                "captures": self.captures,
                "replays": self.replays,
            },
        )

    def batch(self, mode, has_prefill, actual, padded):
        name = getattr(mode, "name", str(mode))
        self.batches[("mixed_" if has_prefill else "decode_") + name] += 1
        if has_prefill and name == "NONE":
            self.batches["mixed_eager_tokens"] += actual
        if sum(self.batches.values()) % 100 == 1:
            self.dump()


def install():
    global _INSTALLED
    if os.environ.get("Q35_R5D_BREAKABLE") != "1" or _INSTALLED:
        return
    if os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") != "1":
        raise RuntimeError("Set VLLM_USE_BREAKABLE_CUDAGRAPH=1 BEFORE VllmConfig resolution")
    evidence = audit()
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState as State


    importlib.import_module("vllm.models.qwen4_exp.nvidia.model")
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    for fn in (
        Qwen4ExpQSAAttention._run_qsa,
        Qwen4ExpPLELayer._short_conv,
        gdn.qwen_gdn_attention_core_fused_norm_packed,
    ):
        if "@eager_break_during_capture" not in inspect.getsource(fn):
            raise RuntimeError(
                "D4 attention border replaced without native decorator: " + fn.__name__
            )
    telemetry = Telemetry(Path(os.environ["Q35_R5D_AUDIT_DIR"]) / f"piecewise_{os.getpid()}.json")
    telemetry.config["source"] = evidence
    atexit.register(telemetry.dump)
    capture = GPUModelRunner.capture_model

    @wraps(capture)
    def capture_model(runner, *args, **kwargs):
        telemetry.config.update(validate(runner.vllm_config))
        telemetry.dump()
        return capture(runner, *args, **kwargs)

    GPUModelRunner.capture_model = capture_model
    prepare = State.prepare_attn

    @wraps(prepare)
    def prepare_attn(state, *args, **kwargs):
        result = prepare(state, *args, **kwargs)
        if not getattr(state, "_r7b_dummy_depth", 0) and not kwargs.get(
            "for_capture", args[6] if len(args) > 6 else False
        ):
            batch = kwargs.get("input_batch", args[0] if args else None)
            mode = kwargs.get("cudagraph_mode", args[1] if len(args) > 1 else None)
            telemetry.batch(
                mode,
                bool(batch.is_prefilling_np.any()),
                batch.num_tokens,
                batch.num_tokens_after_padding,
            )
        return result

    State.prepare_attn = prepare_attn
    capture_pw = BreakableCUDAGraphWrapper._capture
    replay_pw = BreakableCUDAGraphWrapper._replay

    @wraps(capture_pw)
    def capture_piece(wrapper, entry, *args, **kwargs):
        result = capture_pw(wrapper, entry, *args, **kwargs)
        if getattr(wrapper.runtime_mode, "name", None) == "PIECEWISE":
            cap = entry.capture
            telemetry.captures[str(entry.batch_descriptor)] = {
                "graphs": cap.num_graphs,
                "eager_breaks": cap.num_eager_breaks,
            }
            if cap.num_graphs < 1 or cap.num_eager_breaks < 41:
                raise RuntimeError("D4 missing 30 GDN + 10 QSA + PLE eager borders")
            telemetry.dump()
        return result

    @wraps(replay_pw)
    def replay_piece(wrapper, *args, **kwargs):
        result = replay_pw(wrapper, *args, **kwargs)
        if getattr(wrapper.runtime_mode, "name", None) == "PIECEWISE":
            telemetry.replays += 1
        return result

    BreakableCUDAGraphWrapper._capture = capture_piece
    BreakableCUDAGraphWrapper._replay = replay_piece
    _INSTALLED = True
    print(
        "Q35 D4 installed: native eager borders; breakable PIECEWISE; compilation NONE", flush=True
    )


