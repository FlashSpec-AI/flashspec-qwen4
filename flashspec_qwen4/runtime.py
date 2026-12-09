# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
GEOMETRY = {
    "layers": 40,
    "gdn_layers": 30,
    "qk_heads": 16,
    "value_heads": 32,
    "head_dim": 128,
    "hidden": 2048,
    "intermediate": 512,
    "experts": 256,
    "top_k": 8,
    "hc_count": 4,
    "hc_rank": 256,
}
SWITCHES = ("Q35_RECOVER", "Q35_LAZY", "Q35_HC", "Q35_BUCKET")
_EXT = None
_PACKAGE = None


def activation_emitter(prefix):
    seen = set()

    def emit(event, **kw):
        key = (
            event,
            kw.get("activated"),
            kw.get("capture"),
            kw.get("det_dispatched"),
            kw.get("decode_config", {}).get("route_planner"),
        )
        if os.environ.get("Q35_VERBOSE_LOG") != "1" and key in seen:
            return
        seen.add(key)
        print(
            prefix + " " + json.dumps(dict(event=event, **kw), default=str),
            file=sys.stderr,
            flush=True,
        )

    return emit


def switches(environ=None):
    env = os.environ if environ is None else environ
    result = {k: env.get(k, "0") == "1" for k in SWITCHES}
    if result["Q35_LAZY"] and not result["Q35_RECOVER"]:
        raise ValueError("lazy requires RecoverSSM")
    return result


def records_bytes(rows, p=8):
    if rows < 1 or not 1 <= p <= 9:
        raise ValueError("invalid replay shape")
    return rows * GEOMETRY["gdn_layers"] * GEOMETRY["value_heads"] * p * 257 * 4


# Explicit executable closure, independent of build directory and gate tooling.
_RUNTIME_FILES = (
    'async_commit.py',
    'av_budget.py',
    'av_cost.py',
    'av_limits.py',
    'bf16_gemm.py',
    'bf16_triton.py',
    'bucket.py',
    'compat.py',
    'conv_small.py',
    'cutlass_streamk.py',
    'ple_green_ctx.py',
    'hc_vec128.py',
    'balanced_humming.py',
    'moe_tail.py',
    'draft_body.py',
    'draft_head.py',
    'fp8_guard.py',
    'gate_recover.py',
    'gdn_defer.py',
    'gdn_projection.py',
    'graphs.py',
    'hc.py',
    'hc_pad.py',
    'hc_policy.py',
    'humming_c1.py',
    'lazy.py',
    'moe_cost_curve.py',
    'moe_epilogue.py',
    'moe_route.py',
    'ple.py',
    'recover.py',
    'routed_profile.py',
    'runtime.py',
    'sampler.py',
    'scheduling.py',
    'scorer.py',
    'shared_gate.py',
    'shared_gate_triton.py',
    'shim.py',
    'streamk.py',
    'streamk_kernels.py',
    'verification.py',
    'windows.py',
    'overlay/sitecustomize.py',
    'csrc/bf16_lt.cpp',
    'csrc/cutlass_streamk.cu',
    'csrc/hc_vec128.cu',
    'csrc/bf16_skinny.cu',
    'csrc/gdn_defer_history.cu',
    'csrc/gdn_recoverssm_ext.cu',
    'csrc/gdn_recoverssm_lazy_ext.cu',
)

def digest():
    h=hashlib.sha256()
    for name in _RUNTIME_FILES:
        h.update(name.encode()+b"\0")
        h.update((BASE/name).read_bytes())
    return h.hexdigest()


def substitute(source, mapping):
    for a, b in mapping.items():
        source = re.sub(r"\b" + str(a) + r"\b", str(b), source)
    return source


def specialize(name):
    source = (BASE / name).read_text()
    if name in (
        "recover.py",
        "lazy.py",
        "gate_recover.py",
        "windows.py",
    ):
        source = substitute(source, {48: 32, 36: 30, 10240: 8192})
    if name == "recover.py":
        source = source.replace("if len(gdn) != 6:", "if not gdn:")
        source = source.replace(
            "if len(groups) != 6:", "if sum(len(g['layers']) for g in groups) != 30:"
        )
        source = source.replace("gdn_blocks_per_request=6,", "gdn_blocks_per_request=len(groups),")
        source = source.replace("gdn_released_blocks=6 *", "gdn_released_blocks=len(groups) *")
    elif name == "hc.py":
        source = substitute(source, {2560: 2048, 320: 256, 10240: 8192})
    elif name == "csrc/gdn_recoverssm_lazy_ext.cu":
        source = substitute(source, {48: 32})
        source = source.replace(
            ' m.def("verify",',
            ' m.def("replay_verify",&fused_gdn_decode_post_conv_mtp_replay);\n m.def("verify",',
        )
    return source


def private_package():
    global _PACKAGE
    if _PACKAGE:
        return _PACKAGE
    name = __package__ + "._r2_" + digest()[:12]
    package = types.ModuleType(name)
    package.__path__ = [str(BASE)]
    sys.modules[name] = package
    _PACKAGE = name
    return name


def module(name):
    package = private_package()
    key = package + "." + name
    if key not in sys.modules:
        m = types.ModuleType(key)
        m.__package__ = package
        m.__file__ = str(BASE / (name + ".py"))
        sys.modules[key] = m
        try:
            exec(compile(specialize(name + ".py"), m.__file__, "exec"), m.__dict__)              
        except BaseException:
            del sys.modules[key]
            raise
        setattr(sys.modules[package], name, m)
    return sys.modules[key]


def extension():
    global _EXT
    if _EXT is None:
        import torch
        from torch.utils.cpp_extension import load

        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120 required")
        key = hashlib.sha256(
            (digest() + torch.__version__ + str(torch.version.cuda)).encode()
        ).hexdigest()[:16]
        directory = Path.home() / ".cache/flashspec-qwen4/q35_r2" / key
        directory.mkdir(parents=True, exist_ok=True)
        cuda = directory / "gdn_q35.cu"
        cuda.write_text(specialize("csrc/gdn_recoverssm_lazy_ext.cu"))
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _EXT = load(
            name="q35_recoverssm_" + key,
            sources=[str(cuda)],
            build_directory=str(directory),
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-arch=sm_120", "--use_fast_math"],
        )
    return _EXT


def receipt(path=None):
    selected = path or os.environ.get("Q35_GATE_RECEIPT")
    if not selected:
        raise RuntimeError("Q35_GATE_RECEIPT is required for 35B RecoverSSM")
    data = json.loads(Path(selected).read_text())
    if (
        data.get("digest") != digest()
        or data.get("passed") is not True
        or data.get("geometry") != GEOMETRY
        or data.get("source_digest") != digest()
        or not all(isinstance(data.get(k), str) and data[k] for k in ("torch", "reference", "vllm"))
    ):
        raise RuntimeError("35B GDN gate missing/stale")
    return data


def recover_modules():
    r7, r11 = module("recover"), module("lazy")
    r7.source_digest = r11.digest = digest
    r7.require_receipt = r11.require_receipt = receipt
    r7.load_extension = lambda: SimpleNamespace(verify=extension().replay_verify)
    r11.load_extension = extension
    return r7, r11


def candidate_policy(arm):

    if os.environ.get("Q35_CANDIDATE_TEST") != "1":
        raise RuntimeError("35B candidate MoE/HC requires explicit N128 test runner")
    return True


def install_av_compat():


    from flashspec_qwen4 import compat

    compat._patch_ple_short_conv_av()
    compat._patch_qsa_ring_and_varlen()


def low_batch_enabled(tokens):
    limit = int(os.environ.get("Q35_MOE_HC_MAX_M", "32"))
    if limit < 1:
        raise ValueError("Q35_MOE_HC_MAX_M must be positive")
    return 0 < tokens <= limit


def install():
    flags = switches()
    from . import shim as shim

    shim.install()
    if not any(flags.values()):
        return flags

    importlib.import_module("vllm.models.qwen4_exp.nvidia.model")
    if flags["Q35_RECOVER"]:
        import torch
        import vllm

        data = receipt()
        if (
            data["torch"] != torch.__version__
            or data["reference"] != vllm.__version__
            or data["vllm"] != vllm.__version__
        ):
            raise RuntimeError("GDN gate torch ABI mismatch")
        os.environ.update(
            R7B_GATE_RECEIPT=str(Path(os.environ["Q35_GATE_RECEIPT"]).resolve()),
            R11_GATE_RECEIPT=str(Path(os.environ["Q35_GATE_RECEIPT"]).resolve()),
            QWEN4EXP_R7B_RECOVERSSM="1",
            FLASHSPEC_QWEN4EXP_PLE_1BLOCK="1",
            R11_COMMIT_MODE="lazy" if flags["Q35_LAZY"] else "off",
        )
        from flashspec_qwen4.ple import install_ple_one_block

        install_ple_one_block()
        r7, r11 = recover_modules()
        r7.install()
        r11.install()


        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        from flashspec_qwen4.windows import longk_dummy_prepare

        MambaHybridModelState.prepare_attn = longk_dummy_prepare(MambaHybridModelState.prepare_attn)
    if flags["Q35_HC"]:
        private = types.ModuleType(private_package() + ".hc_policy")
        private.certified = candidate_policy
        private.emit = activation_emitter("Q35 HC")
        sys.modules[private.__name__] = private
        sys.modules[private_package()].hc_policy = private
        os.environ["R8_HC_DOWN_MAX_FUSED_M"] = os.environ.get("Q35_HC_MAX_FUSED_M", "24")
        os.environ["QWEN4EXP_R8_ARM"] = "r8_hc_only"
        hc = module("hc")
        if flags["Q35_BUCKET"]:
            previous_hc = hc.eligible
            hc.eligible = lambda owner, low, xn, *args: (
                low_batch_enabled(xn.shape[0]) and previous_hc(owner, low, xn, *args)
            )

            hc.patch_max_fused_m = lambda source, reference, value: reference.MAX_FUSED_M
        hc.install()
    if flags["Q35_BUCKET"]:
        install_av_compat()
        from flashspec_qwen4.av_budget import Iter2Config, install_iter2_patch


        os.environ["FLASHSPEC_ITER2_CG_FILL"] = "1"
        if not install_iter2_patch(cfg=Iter2Config.from_env(algo="scorer")):
            raise RuntimeError("35B scorer installation failed")
        os.environ["R15_ENABLE_BUCKET"] = "1"
        module("bucket").install()
    print("Q35 weapons provisional=" + json.dumps(flags), file=sys.stderr, flush=True)
    return flags

