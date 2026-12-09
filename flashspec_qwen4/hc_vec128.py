# SPDX-License-Identifier: Apache-2.0
"""Scheme A: one original combine/RMSNorm, one warp-pipelined HC Down.

The original combine/RMSNorm is intentionally retained: it owns each
(row,branch) once, writes the exact normalized BF16 boundary and residual.
There are no repeated STATS or sigmoid(alpha) computations in Down.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

FLAG="Q35_FP8_R12_HC_VEC128"
CACHE="Q35_FP8_R12_HC_CACHE"
SRC=Path(__file__).with_name("csrc")/"hc_vec128.cu"
CONFIGS=((6,4,64),(8,4,64),(6,4,128),(8,4,128),(4,8,64),(6,2,128),(8,2,128))
PARTIAL=33*8*64
COUNTERS=36  # 16B alignment; 33 active counters


def geometry(m,n,cfg):
    if not 1<=m<=8 or n not in (260,272) or not 0<=cfg<len(CONFIGS):
        raise ValueError("unsupported HC shape")
    sk,w,kt=CONFIGS[cfg]
    return dict(ctas=33*sk,threads=32*w,smem_bytes=w*2*16*kt*2+w*64*4+4,
                partial_bytes=PARTIAL*4,counter_bytes=COUNTERS*4,
                logical_weight_bytes=260*8192*2,
                input_bytes=33*m*8192*2,chunk_count=8192//kt,
                warp_count=w,split_k=sk,tile_k=kt)


def ownership(cfg):
    sk,w,kt=CONFIGS[cfg]
    return [list(range(z*w+warp,8192//kt,sk*w)) for z in range(sk) for warp in range(w)]


def digest():return hashlib.sha256(Path(__file__).read_bytes()+SRC.read_bytes()).hexdigest()


def fingerprint():
    import torch,vllm
    return dict(digest=digest(),torch=torch.__version__,cuda=torch.version.cuda,
                cap=list(torch.cuda.get_device_capability()),sms=torch.cuda.get_device_properties(0).multi_processor_count,
                device=torch.cuda.get_device_name(),vllm=vllm.__version__)


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    return load(name="q35_r12_vec128_"+digest()[:16],sources=[str(SRC)],extra_cflags=["-O3","-std=c++20"],
        extra_cuda_cflags=["-O3","-std=c++20","-arch=sm_120"],verbose=False)


class Scratch:
    """Fixed scratch, never reused by two distinct capture streams."""
    def __init__(self,device,count=4):
        import torch
        if torch.cuda.is_current_stream_capturing():raise RuntimeError("scratch must be allocated before graph")
        self.buffers=[(torch.empty(PARTIAL,device=device,dtype=torch.float32),
                       torch.zeros(COUNTERS,device=device,dtype=torch.int32)) for _ in range(count)]
        # Synchronize once eagerly outside capture so future capture streams see
        # zero-initialized counters without external cross-stream wait_event().
        torch.cuda.current_stream(device).synchronize()
        self.ids={};self.device=device;self.lock=Lock()
    def acquire(self,device):
        import torch
        if device!=self.device:return None
        stream=torch.cuda.current_stream(device)
        with self.lock:
            k=stream.cuda_stream
            if k not in self.ids:
                if len(self.ids)==len(self.buffers):return None
                self.ids[k]=len(self.ids)
            return self.buffers[self.ids[k]]


def eligible(x,w):
    import torch
    return (x.ndim==w.ndim==2 and x.shape[1]==8192 and w.shape[1]==8192 and
        1<=x.shape[0]<=8 and w.shape[0] in (260,272) and x.is_cuda and w.device==x.device
        and x.dtype==w.dtype==torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
        and x.data_ptr()%16==w.data_ptr()%16==0 and torch.cuda.get_device_capability(x.device)==(12,0))


def run(x,w,workspace,cfg,pdl=False,out=None):
    if not eligible(x,w):raise ValueError("unsupported HC operands")
    geometry(x.shape[0],w.shape[0],cfg)
    y=x.new_empty((x.shape[0],w.shape[0])) if out is None else out
    extension().forward(x,w,y,*workspace,cfg,pdl)
    return y[:,:256],y[:,256:260]


def install():
    if os.getenv(FLAG)!="1":return False
    import torch
    from vllm import envs
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear,UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyLinearMethod
    old=GatedResidual._down_and_inject
    if getattr(old,"_r12_vec128",False):return False
    gate=json.loads(Path(os.environ[CACHE]).read_text())
    if gate.get("passed") is not True or gate.get("fingerprint")!=fingerprint():
        raise RuntimeError("R12 HC GPU receipt required")
    extension();plans=gate["plans"];scratch=None
    def call(self,xn):
        nonlocal scratch
        if (self.use_combine and self._use_hc_down_silu and self.hc_count==4 and self.hc_lowrank==256
                and not envs.VLLM_BATCH_INVARIANT):
            layer=self.input_mix_weight_down_block_inject;w=layer.weight
            p=plans.get(f"{xn.shape[0]}:{w.shape[0]}")
            if (p and type(layer) is MergedColumnParallelLinear
                    and type(layer.quant_method) in (UnquantizedLinearMethod,Qwen4ExpLowLatencyLinearMethod)
                    and layer.bias is None and eligible(xn,w)):
                if scratch is None and not torch.cuda.is_current_stream_capturing():scratch=Scratch(xn.device)
                ws=scratch.acquire(xn.device) if scratch is not None else None
                if ws is not None:
                    return run(xn,w,ws,p["config"],p["pdl"])
        return old(self,xn)
    call._r12_vec128=True
    GatedResidual._down_and_inject=call
    return True
