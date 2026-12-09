# SPDX-License-Identifier: Apache-2.0
"""Fuse native weighted BF16 route sum + shared expert add at the real epilogue.

Do not use post_gemm2_hook: it switches GEMM2 to unweighted rows and changes
rounding. Keep the custom op pair ABI, skip only the already-completed add.
"""
import hashlib
import os
from pathlib import Path
from contextvars import ContextVar
from functools import lru_cache,wraps

FLAG="Q35_FP8_R8_MOE_EPILOGUE"
PRE_R9B_DIGEST="e439f5dfb52e57b1d1048ce09e2ef39455638b07541085c21923b2a2977b38d4"
_ACTIVE=ContextVar("q35_r8_moe_epilogue",default=None)


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def reference(routes,shared):
    import torch
    a=torch.zeros_like(shared,dtype=torch.float32)
    for i in range(8):a+=routes[:,i].float()
    return (a.bfloat16().float()+shared.float()).bfloat16()


@lru_cache(None)
def kernel():
    import triton
    import triton.language as tl
    @triton.jit
    def reduce_add(R,S,O,M:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
        i=tl.program_id(0)*B+tl.arange(0,B)
        row=i//D;col=i%D
        acc=tl.full((B,),0,tl.float32)
        for k in tl.static_range(8):
            acc+=tl.load(R+(row*8+k)*D+col,row<M,0).to(tl.float32)
        # Native moe_sum stores BF16 before torch.add consumes it.
        a=acc.to(tl.bfloat16).to(tl.float32)
        b=tl.load(S+i,row<M,0).to(tl.float32)
        tl.store(O+i,a+b,row<M)
    return reduce_add


def eligible(routes,shared,out):
    import torch
    return (routes.ndim==3 and routes.shape[1:]==(8,2048)
        and 128<=routes.shape[0]<=2048 and shared.shape==out.shape==(routes.shape[0],2048)
        and routes.dtype==shared.dtype==out.dtype==torch.bfloat16 and routes.is_cuda
        and routes.device==shared.device==out.device and routes.is_contiguous()
        and shared.is_contiguous() and out.is_contiguous()
        and torch.cuda.get_device_capability(routes.device)==(12,0))


def run(routes,shared,out=None):
    import torch,triton
    if out is None:out=torch.empty_like(shared)
    if not eligible(routes,shared,out):raise ValueError("unsupported MoE weighted epilogue")
    kernel()[(triton.cdiv(out.numel(),256),)](routes,shared,out,out.shape[0],2048,256,num_warps=4)
    return out


def patch_forward(source):
    old_one="fused_output if shared_output is None else shared_output + fused_output"
    old_if="if shared_output is not None:\n        result = shared_output + fused_output\n    else:\n        result = fused_output"
    if source.count(old_one)==1:
        return source.replace(old_one,"_r8_sum_result(shared_output, fused_output)")
    if source.count(old_if)==1:
        return source.replace(old_if,"result = _r8_sum_result(shared_output, fused_output)")
    raise RuntimeError("MoE sum/add ABI drift")


def _sum_result(shared,fused):
    scope=_ACTIVE.get()
    if scope is not None and scope["done"]:
        if scope["consumed"]:raise RuntimeError("R8 fused add consumed twice")
        scope["consumed"]=True
        return fused
    return fused if shared is None else shared+fused


def coverage(gate, m):
    certified=set(gate.get("certified_m", ()))
    if not gate.get("passed"):return False
    rows=gate.get("rows", ())
    # All measured shapes must be bit exact; speed certification is per bucket.
    expandable=(bool(certified) and min(certified)<=384 and bool(rows)
                and all(r.get("bit_exact") is True for r in rows)
                and certified.issubset({r["m"] for r in rows}))
    return m in certified or (expandable and min(certified)<=m<=2048)


def install():
    if os.getenv(FLAG)!="1":return False
    import torch,inspect,textwrap,json
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    path=os.environ.get("Q35_FP8_R8_MOE_CACHE")
    if not path:raise RuntimeError("R8 MoE GPU receipt required")
    gate=json.loads(Path(path).read_text())
    if not gate.get("passed") or gate.get("digest") not in (digest(),PRE_R9B_DIGEST):raise RuntimeError("R8 MoE receipt mismatch")
    forward=MoERunner.forward
    if getattr(forward,"_r8_moe",False):return False
    scope=dict(forward.__globals__,_r8_sum_result=_sum_result)
    exec(compile(patch_forward(textwrap.dedent(inspect.getsource(forward))),"<q35-r8-moe>","exec"),scope)
    private=scope["forward"]
    quant=MoERunner._apply_quant_method
    sig=inspect.signature(quant)
    finalize=TritonExperts._finalize_expert_output
    @wraps(quant)
    def apply(self,*a,**kw):
        state=_ACTIVE.get()
        if state is not None and state["runner"] is self:
            b=sig.bind(self,*a,**kw);b.apply_defaults()
            state["overlap"]=b.arguments["shared_experts_overlapping"]
        return quant(self,*a,**kw)
    @wraps(finalize)
    def finish(self,expert_output,output,topk_ids=None,expert_map=None):
        state=_ACTIVE.get()
        if state is not None and state["experts"] is self and state["overlap"] and not state["done"] and expert_map is None:
            shared=state["runner"]._shared_experts
            residual=shared._output[shared._output_idx]
            # Output property consumes shared's slot; only peek until the
            # original runner retrieves it and clears ownership.
            if residual is not None and output.shape[0]==state["m"] and eligible(expert_output,residual,output):
                shared.wait()
                run(expert_output,residual,output)
                state["done"]=True
                return
        return finalize(self,expert_output,output,topk_ids,expert_map)
    @wraps(forward)
    def wrapped(self,hidden_states,router_logits,input_ids=None,shared_experts_input=None):
        cfg=self.moe_config
        mk=getattr(self.routed_experts.quant_method,"moe_kernel",None)
        experts=getattr(mk,"fused_experts",None)
        shared=self._shared_experts
        ok=(type(self) is MoERunner and type(experts) is TritonExperts and shared is not None
            and not shared.enable_dbo and not envs.VLLM_BATCH_INVARIANT and not torch.compiler.is_compiling()
            and not getattr(experts,"_lora_context",None) and self.routed_scaling_factor==1.0
            and self.routed_input_transform is None and self.routed_output_transform is None
            and cfg.tp_size==cfg.dp_size==cfg.ep_size==cfg.pcp_size==1 and not cfg.is_sequence_parallel
            and cfg.hidden_dim==cfg.hidden_dim_unpadded==2048
            and hidden_states.ndim==2 and hidden_states.dtype==torch.bfloat16 and coverage(gate,hidden_states.shape[0]))
        if not ok:return forward(self,hidden_states,router_logits,input_ids,shared_experts_input)
        state=dict(runner=self,experts=experts,m=hidden_states.shape[0],overlap=False,done=False,consumed=False)
        token=_ACTIVE.set(state)
        try:
            result=private(self,hidden_states,router_logits,input_ids,shared_experts_input)
            if state["done"]!=state["consumed"]:raise RuntimeError("R8 MoE add ownership mismatch")
            return result
        finally:_ACTIVE.reset(token)
    wrapped._r8_moe=True
    MoERunner._apply_quant_method=apply
    TritonExperts._finalize_expert_output=finish
    MoERunner.forward=wrapped
    return True
