# SPDX-License-Identifier: Apache-2.0
"""Certified balanced Humming alignment and GEMM tuning as one transaction."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
from .humming_c1 import canonical,config_key,native_config

def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

@contextlib.contextmanager
def configured(ex,m,pair):
    """Override the alignment and GEMM tuning together, never change block_m
    after sorted IDs are already built (the R10 sublayer-only hook is not safe
    for arbitrary c16 block_m changes)."""
    if pair is None:
        yield;return
    old={}
    try:
        for name,cfg in zip(("w13","w2"),pair):
            table=[[0,m*8,cfg]]
            for a,v in ((name+"_tuning_config",table),(name+"_tuning_config_str",json.dumps(table))):
                old[a]=getattr(ex,a);setattr(ex,a,v)
        yield
    finally:
        for a,v in old.items():setattr(ex,a,v)

def install():
    """Apply only actual C16 native-path winning plans, before alignment.
    Call after existing overlays; no backend or weight mutation here.
    """
    if os.getenv("Q35_FP8_R13_C16_HUMMING")!="1":return False
    import torch,inspect,importlib.metadata as md
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from functools import wraps
    data=json.loads(Path(os.environ["Q35_FP8_R13_C16_HUMMING_CACHE"]).read_text())
    if (data.get("passed") is not True or data.get("digest")!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        or data.get("humming_version")!=md.version("humming-kernels")):
        raise RuntimeError("R13 Humming receipt mismatch")
    backend=data["backend"]
    if backend != "indexed":raise ValueError("Humming receipt only")
    C=HummingIndexedExperts
    original=C.apply;sig=inspect.signature(original);plans=data["plans"]
    if getattr(original,"_r13_c16",False):return False
    @wraps(original)
    def apply(self,*a,**kw):
        b=sig.bind(self,*a,**kw);b.apply_defaults()
        ids=b.arguments.get("topk_ids");x=b.arguments.get("hidden_states")
        m=ids.shape[0] if ids is not None else 0
        plan=plans.get(str(m))
        if (not plan or type(self) is not C or ids.ndim!=2 or ids.shape[1]!=8
            or x is None or not x.is_cuda or x.dtype!=torch.bfloat16
            or b.arguments.get("expert_map") is not None or b.arguments.get("expert_tokens_meta") is not None
            or self.compute_config.get("use_f16_accum") or envs.VLLM_BATCH_INVARIANT
            or torch.compiler.is_compiling() or self.num_experts!=256 or self.global_num_experts!=256):
            return original(self,*a,**kw)
        keys=[config_key(self.humming_configs[n]) for n in ("w13","w2")]
        bases=[native_config(getattr(self,n+"_tuning_config"),m*8) for n in ("w13","w2")]
        if keys!=plan["layer_keys"] or canonical(bases)!=canonical(plan["base"]):
            return original(self,*a,**kw)
        with configured(self,m,plan["config"]):return original(self,*a,**kw)
    apply._r13_c16=True;C.apply=apply
    return True
