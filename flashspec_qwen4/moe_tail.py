# SPDX-License-Identifier: Apache-2.0
"""Independently certified Humming tail CUDA fusion.

Existing Humming GEMM/process_input and GDN launch ABI is not rewritten:
their internal PDL ordering cannot be established from a CUPTI name alone.
"""
import hashlib
import json
import os
import inspect
import textwrap
from pathlib import Path
from contextvars import ContextVar
from functools import wraps
from . import hc_vec128 as hc

FLAG="Q35_FP8_R12_MOE_TAIL"
CACHE="Q35_FP8_R12_CHAIN_CACHE"
_ACTIVE=ContextVar("r12_tail",default=None)


def digest():return hashlib.sha256(Path(__file__).read_bytes()+hc.SRC.read_bytes()).hexdigest()


def fingerprint():
    return dict(hc.fingerprint(),chain_digest=digest())


def eligible(routes,weights,ids,shared,out):
    import torch
    m=routes.shape[0]
    return (1<=m<=8 and routes.shape==(m,8,2048) and weights.shape==ids.shape==(m,8)
        and shared.shape==out.shape==(m,2048) and routes.dtype==shared.dtype==out.dtype==torch.bfloat16
        and weights.dtype==torch.float32 and ids.dtype==torch.int32
        and all(t.is_cuda and t.is_contiguous() and t.device==routes.device and t.data_ptr()%16==0
                for t in (routes,weights,ids,shared,out)))


def tail(routes,weights,ids,shared,out,config):
    if not eligible(routes,weights,ids,shared,out):raise ValueError("unsupported Humming tail")
    threads,pdl=config
    y=out.new_empty(out.shape)
    hc.extension().tail(routes,weights,ids,shared,out,y,threads,pdl)
    return y


def patch_forward(source):
    source=textwrap.dedent(source)
    old="fused_output if shared_output is None else shared_output + fused_output"
    if source.count(old)==1:return source.replace(old,"_r12_sum_result(shared_output, fused_output)")
    # Late upstream source uses explicit branches.
    import re
    pattern=r"(?m)^([ ]*)if shared_output is not None:\n\1    result = shared_output \+ fused_output\n\1else:\n\1    result = fused_output"
    source,n=re.subn(pattern,r"\1result = _r12_sum_result(shared_output, fused_output)",source)
    if n!=1:raise RuntimeError("MoE runner combine source drift")
    return source


def install():
    if os.getenv(FLAG)!="1":return False
    import torch
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as h
    gate=json.loads(Path(os.environ[CACHE]).read_text())
    if not gate.get("passed") or gate.get("fingerprint")!=fingerprint():raise RuntimeError("R12 chain receipt mismatch")
    plans=gate["plans"];original=MoERunner.forward
    if any(getattr(original,flag,False) for flag in ("_r12_tail","_r9_tail","_r8_moe")):return False
    raw=inspect.unwrap(original)
    def sum_result(shared,fused):
        s=_ACTIVE.get()
        if s and s["done"]:
            if s["consumed"]:raise RuntimeError("R12 Humming result consumed twice")
            s["consumed"]=True
            return s["result"]
        return fused if shared is None else shared+fused
    scope=dict(raw.__globals__,_r12_sum_result=sum_result)
    exec(compile(patch_forward(inspect.getsource(raw)),"<r12-humming-tail>","exec"),scope)
    private=scope["forward"];q=MoERunner._apply_quant_method;sig=inspect.signature(q)
    oldapply=h.HummingIndexedExperts.apply;oldsum=h.moe_fused_mul_sum
    hc.extension()
    @wraps(q)
    def quant(self,*a,**kw):
        s=_ACTIVE.get()
        if s and s["runner"] is self:
            b=sig.bind(self,*a,**kw);b.apply_defaults();s["overlap"]=b.arguments["shared_experts_overlapping"]
        return q(self,*a,**kw)
    @wraps(oldapply)
    def apply(self,*a,**kw):
        s=_ACTIVE.get()
        if s is None or s["experts"] is not self:return oldapply(self,*a,**kw)
        s["active"]=True
        try:return oldapply(self,*a,**kw)
        finally:s["active"]=False
    def reduce(inputs,topk_weights,outputs=None,topk_ids=None,expert_map=None,num_valid_tokens=None):
        s=_ACTIVE.get()
        if (s and s["active"] and s["overlap"] and not s["done"] and expert_map is None and num_valid_tokens is None):
            shared=s["runner"]._shared_experts
            residual=shared._output[shared._output_idx]
            m=s["m"]
            if (residual is not None and outputs is not None and topk_ids is not None
                and inputs.shape[0]==m and eligible(inputs,topk_weights,topk_ids,residual,outputs)):
                shared.wait()
                s["result"]=tail(inputs,topk_weights,topk_ids,residual,outputs,plans[str(m)])
                s["done"]=True
                return outputs
        return oldsum(inputs,topk_weights,outputs,topk_ids,expert_map,num_valid_tokens)
    @wraps(original)
    def forward(self,hidden_states,router_logits,input_ids=None,shared_experts_input=None):
        cfg=self.moe_config;shared=self._shared_experts
        mk=getattr(self.routed_experts.quant_method,"moe_kernel",None);ex=getattr(mk,"fused_experts",None)
        m=hidden_states.shape[0]
        if not (type(self) is MoERunner and hidden_states.ndim==2 and hidden_states.is_cuda
            and hidden_states.dtype==torch.bfloat16 and torch.cuda.get_device_capability(hidden_states.device)==(12,0)
            and not getattr(ex,"_lora_context",None) and str(m) in plans and type(ex) is h.HummingIndexedExperts
            and shared is not None and not shared.enable_dbo and not envs.VLLM_BATCH_INVARIANT
            and not torch.compiler.is_compiling() and cfg.tp_size==cfg.dp_size==cfg.ep_size==cfg.pcp_size==1
            and not cfg.is_sequence_parallel and cfg.hidden_dim==cfg.hidden_dim_unpadded==2048
            and self.routed_scaling_factor==1 and self.routed_input_transform is None and self.routed_output_transform is None):
            return original(self,hidden_states,router_logits,input_ids,shared_experts_input)
        s=dict(runner=self,experts=ex,m=m,active=False,overlap=False,done=False,consumed=False)
        token=_ACTIVE.set(s)
        try:
            result=private(self,hidden_states,router_logits,input_ids,shared_experts_input)
            if s["done"]!=s["consumed"]:raise RuntimeError("R12 Humming tail ownership")
            return result
        finally:_ACTIVE.reset(token)
    forward._r12_tail=True;MoERunner.forward=forward;MoERunner._apply_quant_method=quant
    h.HummingIndexedExperts.apply=apply;h.moe_fused_mul_sum=reduce
    return True
