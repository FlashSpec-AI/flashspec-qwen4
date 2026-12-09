# SPDX-License-Identifier: Apache-2.0
"""Post-load HC projection overlay. No changes to checkpoint or loader geometry."""
import os
import hashlib
import json
from pathlib import Path

MS=(280,320,512,640,768,976,1024,1280)
UP_CONFIG=dict(zip(MS,[(64,128,64,3,4),(64,128,64,3,4),(256,128,64,3,8),
 (128,256,64,3,8),(64,64,64,3,4),(128,64,64,3,4),(128,64,64,3,4),(256,64,32,3,8)]))


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def balanced_coverage(gate,m,n):
    return gate.get("passed") is True and f"{m}:{n}" in gate.get("certified",[])

def balanced_up_config(gate,m):
    if gate.get("passed") is not True or m not in range(64,129,8):return None
    row=gate.get("hc_up_plans",{}).get(f"{m}x8192x256",{})
    if row.get("backend")=="triton" and row.get("passed") is True and row.get("faster_than_native") is True:
        return tuple(row["config"])
    return None


def pad_min_rows(env=None):
    env=os.environ if env is None else env
    value=int(env.get("Q35_FP8_HC_PAD264_MIN_ROWS","128"))
    if value<64:raise ValueError("HC Pad264 threshold must be >=64")
    return value


def pad_rows_eligible(m,minimum=128):
    return m>=minimum>=64


def pad_weight(w):
    """Preserve first 260 rows; local upstream also has a 272-row loader."""
    if w.ndim!=2 or tuple(w.shape) not in ((260,8192),(272,8192)):
        raise ValueError("expected HC down/inject weight (260 or 272,8192)")
    import torch
    if w.dtype!=torch.bfloat16: raise ValueError("expected BF16")
    out=w.new_zeros((264,8192))
    out[:260].copy_(w[:260])
    return out


def pad_linear(x,w):
    import torch.nn.functional as F
    if w.shape!=(264,8192) or x.ndim!=2 or x.shape[1]!=8192:
        raise ValueError("invalid padded projection")
    return F.linear(x,w)[:,:260]


def up_linear(x,w,config=None):
    from .streamk import standard_gemm
    if w.shape!=(8192,256) or x.ndim!=2 or x.shape[1]!=256:
        raise ValueError("invalid up projection")
    cfg=config or UP_CONFIG[x.shape[0]]
    return standard_gemm(x,w,cfg)


def install_hc_pad264():
    """Call after fp8_guard.install(), before GPUModelRunner.load_model.

    Pad down for all M>=64; HC up retains exact measured configurations.
    Preserve small-M fused path, LoRA and invariant mode.
    """
    pad=os.getenv('Q35_FP8_HC_PAD264')=='1'
    up=os.getenv('Q35_FP8_HC_UP_TRITON')=='1'
    balanced_up=os.getenv('Q35_FP8_R14_HC_UP_C16')=='1'
    if not (pad or up or balanced_up):return False
    minimum=pad_min_rows() if pad else 128
    gate={}
    if pad and minimum<128:
        gate=json.loads(Path(os.environ["Q35_FP8_HC_PAD_BALANCED_CACHE"]).read_text())
        if not gate.get("passed") or gate.get("digest")!=digest():raise RuntimeError("Balanced HC receipt mismatch")
    up_cfgs={}
    if balanced_up:
        from . import bf16_gemm
        # BF16 install already validated source/device/ABI. The balanced
        # receipt contains separate exact-M HC Up plans, not nearest buckets.
        if not bf16_gemm._CACHE or 'hc_up_plans' not in bf16_gemm._CACHE:
            raise RuntimeError('Balanced HC Up requires the balanced BF16 receipt')
        up_cfgs={m:cfg for m in range(64,129,8) if (cfg:=balanced_up_config(bf16_gemm._CACHE,m))}
    import torch
    from vllm import envs
    from vllm.models.qwen4_exp.nvidia import hyperconnection as h
    from vllm.model_executor.layers.linear import (MergedColumnParallelLinear,
        ReplicatedLinear,UnquantizedLinearMethod)
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyLinearMethod
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if getattr(h.GatedResidual,'_r6_hc',False):return False
    cls=h.GatedResidual
    down_orig,up_orig=cls._down_and_inject,cls._up_gate_mix
    def supported(layer,typ):
        return (type(layer) is typ and type(layer.quant_method) in (UnquantizedLinearMethod,Qwen4ExpLowLatencyLinearMethod)
                and getattr(layer,'bias',None) is None and layer.weight.dtype==torch.bfloat16
                and layer.weight.is_cuda and layer.weight.is_contiguous()
                and torch.cuda.get_device_capability(layer.weight.device)==(12,0)
                and torch.cuda.get_device_properties(layer.weight.device).multi_processor_count==188)
    def operand(x):
        return (not envs.VLLM_BATCH_INVARIANT and x.ndim==2
                and x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous())
    if pad:
        load=GPUModelRunner.load_model
        def load_model(self,*a,**kw):
            res=load(self,*a,**kw)
            extra_bytes=0
            with torch.no_grad():
                for mod in self.model.modules():
                    if not isinstance(mod,cls) or not mod.use_combine:continue
                    layer=mod.input_mix_weight_down_block_inject
                    if supported(layer,MergedColumnParallelLinear) and tuple(layer.weight.shape) in ((260,8192),(272,8192)):
                        w=layer.weight
                        if w.shape[0]==272:
                            # Upstream loader zeros the padding. Retain original
                            # storage and its 272-row fallback without a copy.
                            padded=w.detach()[:264]
                        else:
                            padded=pad_weight(w)
                            # Keep original 260-row parameter ABI, sharing the
                            # new backing storage instead of doubling weights.
                            w.data=padded[:260]
                            extra_bytes+=4*8192*w.element_size()
                        mod.register_buffer('_r6_w264',padded,persistent=False)
                        mod._r6_original_weight=layer.weight.data_ptr()
            # GPUModelRunner's load profiler already ended at this hook.
            self.model_memory_usage+=extra_bytes
            return res
        GPUModelRunner.load_model=load_model
        def down(self,xn):
            if (hasattr(self,'_r6_w264') and operand(xn) and pad_rows_eligible(xn.shape[0],minimum)
                and (minimum>=128 or balanced_coverage(gate,xn.shape[0],self.input_mix_weight_down_block_inject.weight.shape[0]))
                and supported(self.input_mix_weight_down_block_inject,MergedColumnParallelLinear)
                and self.input_mix_weight_down_block_inject.weight.data_ptr()==self._r6_original_weight
                and xn.device==self._r6_w264.device and xn.shape[1]==8192):
                # Preserve the two original views and original SiLU kernel.
                low,inj=pad_linear(xn,self._r6_w264).split((256,4),dim=-1)
                return h.hc_silu(low,self.hc_count),inj
            return down_orig(self,xn)
        cls._down_and_inject=down
    if up or balanced_up:
        def mix(self,lowrank,xn):
            layer=self.input_mix_weight_up
            if (operand(lowrank) and lowrank.shape[1]==256 and supported(layer,ReplicatedLinear)
                    and layer.weight.shape==(8192,256) and lowrank.device==layer.weight.device):
                cfg=up_cfgs.get(lowrank.shape[0])
                if cfg is not None:
                    from .bf16_triton import run
                    return h.hc_gate_mix(xn,run(lowrank,layer.weight,cfg),self.hc_count)
                if up and lowrank.shape[0] in MS:
                    return h.hc_gate_mix(xn,up_linear(lowrank,layer.weight),self.hc_count)
            return up_orig(self,lowrank,xn)
        cls._up_gate_mix=mix
    cls._r6_hc=True
    return True
