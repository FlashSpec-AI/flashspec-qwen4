# SPDX-License-Identifier: Apache-2.0
"""Safe small-M conv optimization; full conv→GDN fusion deliberately blocked.

SplitV=4 has four consumers per value head and GQA shares Q/K across heads.
Current causal_conv1d_update mutates both the history and x. No grid-wide
barrier exists between these independent clusters. Moving the writes into
the GDN prologue races the remaining readers; DEFER_W=2 does not defer conv.
Keep exactly the upstream conv math/rolling update, retile its CTA geometry.
"""
import os
import hashlib
from pathlib import Path
import inspect
import types
import textwrap
from functools import lru_cache

FLAG="Q35_FP8_R7_CONV_GDN_FUSED"
CONFIGS=((64,2),(128,4),(64,4))
BLOCKER=("SplitV=4/GQA replicate QKV reads across CTA clusters; a fused in-place "
         "conv update cannot preserve old history without a cross-cluster barrier "
         "or a second state bank. Existing GDN FP32 state accesses already use "
         "16-byte cp.async and float4 loads/stores.")


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def geometry(m,dim,config):
    if not 1<=m<=8 or dim!=8192 or tuple(config) not in CONFIGS:raise ValueError("invalid conv geometry")
    block,warps=config
    return dict(ctas=(dim+block-1)//block,block=block,warps=warps,baseline_ctas=dim//256)


def rolling(history,raw,accepted,width=4):
    """CPU oracle for native speculative conv's accepted-offset sliding window."""
    if not 2<=width<=7 or not 1<=len(raw)<=8 or accepted<1:
        raise ValueError("invalid conv window")
    start=accepted-1
    if start+width-1>len(history):raise ValueError("conv history overflow")
    prior=list(history[start:start+width-1])
    return prior,prior[1:]+list(raw)


def patch_source(source,config):
    if tuple(config) not in CONFIGS:raise ValueError("unsupported conv config")
    marker="        BLOCK_N=256,"
    if source.count(marker)!=1:raise RuntimeError("native conv block-size source drift")
    block,warps=config
    return source.replace(marker,f"        BLOCK_N={block},\n        num_warps={warps},")


@lru_cache(None)
def native():
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    return causal_conv1d_update


@lru_cache(None)
def candidate(config):
    fn=native()
    src=patch_source(textwrap.dedent(inspect.getsource(fn)),config)
    scope=dict(fn.__globals__)
    exec(compile(src,"<q35-r7-conv-small-m>","exec"),scope)
    return scope[fn.__name__]


def eligible(x,conv_state,weight,activation,conv_state_indices,num_accepted_tokens,
             query_start_loc,max_query_len):
    import torch
    return (x.is_cuda and x.ndim==2 and 1<=x.shape[0]<=8 and x.shape[1]==8192
            and x.dtype==conv_state.dtype==weight.dtype==torch.bfloat16
            and x.stride(1)==1 and conv_state.ndim==3 and conv_state.shape[1]==8192
            and weight.shape==(8192,4) and weight.stride(1)==1
            and activation in (True,"silu","swish",None,False)
            and conv_state_indices is not None and conv_state_indices.numel()==1
            and num_accepted_tokens is not None and num_accepted_tokens.numel()==1
            and query_start_loc is not None and query_start_loc.numel()==2
            and 1<=max_query_len<=8 and torch.cuda.get_device_capability(x.device)==(12,0))


def run(*args,config=(64,2),**kwargs):
    return candidate(tuple(config))(*args,**kwargs)


def install():
    if os.getenv(FLAG)!="1":return False
    import json
    from pathlib import Path
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
    from vllm import envs
    cls=q.QwenGatedDeltaNetAttention
    old=cls._forward_core_decode_spec_fused_norm
    if getattr(old,"_r7_conv",False):return False
    # R7B's method was exec'd with a PRIVATE q.__dict__ copy, not module globals.
    # Clone that actual function's globals, not q.causal_conv1d_update alone.
    scope=dict(old.__globals__)
    original=scope.get("causal_conv1d_update")
    if original is None:raise RuntimeError("RecoverSSM conv call contract drift")
    cache=os.getenv("Q35_FP8_R7_CONV_CACHE")
    plans=None
    if cache:
        data=json.loads(Path(cache).read_text())
        if not data.get("passed") or data.get("digest")!=digest():raise RuntimeError("R7 conv receipt failed or stale")
        plans=data["plans"]
    sig=inspect.signature(original)
    def dispatch(*args,**kw):
        b=sig.bind(*args,**kw);b.apply_defaults()
        keys=("x","conv_state","weight","activation","conv_state_indices","num_accepted_tokens","query_start_loc","max_query_len")
        if not envs.VLLM_BATCH_INVARIANT and eligible(*(b.arguments[k] for k in keys)):
            cfg=plans.get(str(b.arguments["x"].shape[0])) if plans is not None else (64,2)
            if cfg is not None:return run(*args,config=tuple(cfg),**kw)
        return original(*args,**kw)
    scope["causal_conv1d_update"]=dispatch
    new=types.FunctionType(old.__code__,scope,old.__name__,old.__defaults__,old.__closure__)
    new.__kwdefaults__=old.__kwdefaults__;new._r7_conv=True
    cls._forward_core_decode_spec_fused_norm=new
    return True
