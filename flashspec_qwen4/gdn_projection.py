# SPDX-License-Identifier: Apache-2.0
"""Opt-in process overlays; default import/install does not import torch or vLLM."""
from __future__ import annotations
import hashlib
import inspect
import os
import textwrap
from functools import wraps
from pathlib import Path

FLAGS=('Q35_FP8_GDN_SPLITV_FIX','Q35_FP8_FUSE_GDN_INPROJ')
_PREPARED=False
_INSTALLED=False


def switches(env=None):
    env=os.environ if env is None else env
    result={k:env.get(k,'0')=='1' for k in FLAGS}
    result['Q35_FP8_HC_MAX_M']=int(env.get('Q35_FP8_HC_MAX_M','0'))
    if result['Q35_FP8_HC_MAX_M'] not in (0,) and not 64<=result['Q35_FP8_HC_MAX_M']<=1280:
        raise ValueError('HC limit must be 0 or 64..1280')
    return result


def choose_split_v(actual_reqs, padded_slots, num_sms=188, heads=32):
    if not 0<actual_reqs<=padded_slots: raise ValueError('invalid request geometry')
    for split in (4,2):
        if actual_reqs*heads*split<=2*num_sms: return split
    return 1


def patch_split_source(source):
    old='const int split_v = choose_split_v(num_requests * num_value_heads,\n                                     mixed_qkv.get_device());'
    new='''// R2: no device->host request count read during CUDA graph replay.
  // Small token graphs use the existing SplitV=4 implementation. Grid x
  // remains padded; zero-length slots still exit in the unchanged kernel.
  const bool r2_small_graph = mixed_qkv.size(0) <= 16 && num_requests <= 16;
  const int split_v = r2_small_graph ? 4 : choose_split_v(
      num_requests * num_value_heads, mixed_qkv.get_device());'''
    if source.count(old)!=1: raise RuntimeError('SplitV source drift')
    return source.replace(old,new)


def prepare():
    """Install specialization hooks BEFORE weapons gate/receipt/module creation."""
    global _PREPARED
    from .gdn_defer import prepare as prepare_defer
    prepare_defer()
    flags=switches()
    if not any(flags.values()) or _PREPARED: return flags
    if flags['Q35_FP8_GDN_SPLITV_FIX'] or flags['Q35_FP8_HC_MAX_M']:
        from . import runtime as w
        original_specialize=w.specialize
        if flags['Q35_FP8_GDN_SPLITV_FIX']:
            original_digest=w.digest
            salt=Path(__file__).read_bytes()
            w.digest=lambda: hashlib.sha256((original_digest()+'r2_splitv4').encode()+salt).hexdigest()
            if w._EXT is not None: raise RuntimeError('SplitV overlay must precede extension loading')
        def specialize(name):
            source=original_specialize(name)
            if flags['Q35_FP8_GDN_SPLITV_FIX'] and name=='csrc/gdn_recoverssm_lazy_ext.cu':
                source=patch_split_source(source)
            return source
        w.specialize=specialize
        if flags['Q35_FP8_HC_MAX_M']:
            limit=flags['Q35_FP8_HC_MAX_M']
            os.environ['Q35_MOE_HC_MAX_M']=str(limit)
            original_module=w.module
            def module(name):
                mod=original_module(name)
                if name=='hc' and not getattr(mod,'_r2_highm',False):
                    eligible=mod.eligible
                    mod.MAX_ROWS=limit
                    def high_eligible(owner,low,xn,weight,torch,replicated):
                        return 1<=xn.shape[0]<=limit and eligible(owner,low[:1],xn[:1],weight,torch,replicated)
                    mod.eligible=high_eligible
                    def max_m(source,reference,value):
                        # MMA kernel uses dynamic M and ceil-div grid, with fixed
                        # 16-row CTA / SMEM; only dispatch table was bounded.
                        dispatch=source.HcDownSiluGemm.dispatch
                        def high_dispatch(self,m):
                            return ('mma',1,3,16) if 48<m<=limit else dispatch(self,m)
                        source.HcDownSiluGemm.dispatch=high_dispatch
                        source.MAX_FUSED_M=reference.MAX_FUSED_M=limit
                        return limit
                    mod.patch_max_fused_m=max_m
                    mod._r2_highm=True
                return mod
            w.module=module
    _PREPARED=True
    return flags


def fuse_layer(layer):
    """One startup copy, no PTQ; old parameters become views of merged storage."""
    import torch
    if hasattr(layer,'_r2_qkvzba_weight'): return
    q,b=layer.in_proj_qkvz,layer.in_proj_ba
    if q.weight.shape!=(12288,2048) or b.weight.shape!=(64,2048):
        raise ValueError('expected Qwen4 TP1 BF16 qkvz/ba projections')
    if q.weight.dtype!=torch.bfloat16 or b.weight.dtype!=torch.bfloat16:
        raise ValueError('BF16 projections required')
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    if not isinstance(q.quant_method,UnquantizedLinearMethod) or not isinstance(b.quant_method,UnquantizedLinearMethod):
        raise ValueError('unquantized projection methods required')
    if getattr(q,'bias',None) is not None or getattr(b,'bias',None) is not None:
        raise ValueError('bias-free projections required')
    weight=torch.cat((q.weight.detach(),b.weight.detach()),dim=0)
    layer.register_buffer('_r2_qkvzba_weight',weight,persistent=False)
    q.weight=torch.nn.Parameter(weight[:12288],requires_grad=False)
    b.weight=torch.nn.Parameter(weight[12288:],requires_grad=False)


def fused_projection(x, weight):
    import torch.nn.functional as F
    if os.environ.get('Q35_FP8_BF16_SKINNY_GEMM')=='1':
        from .bf16_gemm import linear
        return linear(x,weight).split((12288,64),dim=-1)
    return F.linear(x,weight).split((12288,64),dim=-1)


def install_inproj():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as Q
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    original=Q.forward_cuda
    source=textwrap.dedent(inspect.getsource(original))
    start=source.index('    qkvz_in = hidden_states if qkvz_input is None else qkvz_input')
    end=source.index('    use_fused_gdn_spec_decode =',start)
    source=source[:start]+'''    if qkvz_input is not None or not hasattr(self, '_r2_qkvzba_weight'):
        return _r2_original(self, hidden_states, qkvz_input=qkvz_input)
    mixed_qkvz, ba = _r2_project(hidden_states, self._r2_qkvzba_weight)

'''+source[end:]
    scope=dict(original.__globals__,_r2_original=original,_r2_project=fused_projection)
    exec(compile(source,'<q35-r2-inproj>','exec'),scope)
    Q.forward_cuda=scope['forward_cuda']
    load=GPUModelRunner.load_model
    @wraps(load)
    def load_model(self,*a,**kw):
        result=load(self,*a,**kw)
        layers=[m for m in self.model.modules() if isinstance(m,Q)]
        if len(layers)!=30: raise RuntimeError(f'expected 30 GDN layers, got {len(layers)}')
        for layer in layers: fuse_layer(layer)
        return result
    GPUModelRunner.load_model=load_model


def install():
    global _INSTALLED
    flags=prepare()
    if not any(flags.values()) or _INSTALLED: return flags
    if flags['Q35_FP8_FUSE_GDN_INPROJ']: install_inproj()
    _INSTALLED=True
    return flags
