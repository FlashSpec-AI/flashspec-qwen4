# SPDX-License-Identifier: Apache-2.0
"""Certified indexed Humming W8A16 sublayer tuning; no weight or kernel changes."""
import hashlib
import json
import os
from pathlib import Path
from functools import wraps

FLAG="Q35_FP8_R10_HUMMING_C1"
SHAPES={"w13":(1024,2048),"w2":(2048,512)}


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"))


def config_key(layer):
    return hashlib.sha256(canonical(json.loads(layer.to_str())).encode()).hexdigest()


def native_config(configs,expanded):
    for lo,hi,cfg in configs:
        if lo<expanded<=hi:return dict(cfg)
    raise ValueError("Humming tuning range missing")


def key(name,m):return f"{name}:{m}"


def runtime_plans(owner,plans):
    if owner.compute_config.get("use_f16_accum") or owner.compute_config.get("use_batch_invariant"):return {}
    if (owner.num_experts!=256 or owner.global_num_experts!=256 or owner.moe_config.experts_per_token!=8
            or owner.moe_config.tp_size!=1 or owner.moe_config.dp_size!=1 or owner.moe_config.ep_size!=1):return {}
    out={}
    for name,shape in SHAPES.items():
        layer=owner.humming_configs[name]
        if (layer.shape_n,layer.shape_k)!=shape or layer.num_experts!=256:continue
        ck=config_key(layer);native=getattr(owner,name+"_tuning_config")
        for m in range(1,9):
            plan=plans.get(key(name,m))
            if not plan or plan["layer_key"]!=ck:continue
            if canonical(plan["base"])!=canonical(native_config(native,m*8)):continue
            # Full config (tested exact) with narrow dispatch range.
            out[key(name,m)]=json.dumps([[0,m*8,plan["config"]]])
    return out


def select(plans,name,expanded,input_rows):
    if not isinstance(expanded,int) or expanded!=input_rows or expanded%8 or not 8<=expanded<=64:return None
    return plans.get(key(name,expanded//8))


def install():
    if os.getenv(FLAG)!="1":return False
    import torch
    import importlib.metadata as md
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts)
    gate=json.loads(Path(os.environ["Q35_FP8_R10_HUMMING_CACHE"]).read_text())
    if (not gate.get("passed") or gate.get("digest")!=digest() or
        gate.get("humming_version")!=md.version("humming-kernels")):raise RuntimeError("R10 Humming receipt mismatch")
    if gate.get("gemm_type") != "indexed": raise RuntimeError("indexed receipt required")
    C=HummingIndexedExperts
    old=C.humming_forward;init=C.__init__
    if getattr(old,"_r10",False):return False
    logged=[False]
    @wraps(init)
    def initialize(self,*args,**kwargs):
        # HummingExpertsBase runs init_humming_moe BEFORE its parent ctor
        # assigns moe_config. Only bind plans after the complete ctor.
        init(self,*args,**kwargs)
        self._r10_plans=runtime_plans(self,gate["plans"])
        if not logged[0]:
            logged[0]=True
            print(f"Q35 FP8 R10 Humming bound ({C.__name__}): {sorted(self._r10_plans.keys())}",flush=True)
    @wraps(old)
    def run(self,sublayer_name,inputs,weight,input_scale,outputs,input_scale_2=None,**kw):
        expanded=kw.get("valid_shape_m")
        expected_in=(expanded//8) if (isinstance(expanded,int) and sublayer_name=="w13") else expanded
        cfg=select(getattr(self,"_r10_plans",{}),sublayer_name,expanded,outputs.shape[0]) if inputs.shape[0]==expected_in else None
        layout_ok=kw.get("sorted_ids") is not None
        if (cfg and type(self) is C and inputs.is_cuda and inputs.dtype==outputs.dtype==torch.bfloat16
                and input_scale is None and input_scale_2 is None and layout_ok
                and torch.cuda.get_device_capability(inputs.device)==(12,0)):
            kw["tuning_config"]=cfg
        return old(self,sublayer_name,inputs,weight,input_scale,outputs,input_scale_2,**kw)
    run._r10=True;C.__init__=initialize;C.humming_forward=run
    return True
