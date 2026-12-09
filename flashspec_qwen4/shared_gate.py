# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 shared expert gate fusion. Default import/install is CPU-safe."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap

_INSTALLED=False
_PROJECTED_READY=False


def enabled(env=None):
    return (os.environ if env is None else env).get('Q35_FP8_FUSE_SHARED_GATE','0')=='1'


def geometry(shared_shape,gate_shape):
    return len(shared_shape)==2 and shared_shape[1]==2048 and tuple(gate_shape)==(shared_shape[0],1)






def projected_receipt(path):
    data=json.loads(Path(path).read_text())
    rows={row['m']:row.get('projected') for row in data.get('rows',())}
    return (data.get('passed') is True and data.get('digest')==digest()
        and all(rows.get(m) and rows[m].get('graph_passed') is True
                and rows[m].get('negative_rejected') is True
                and rows[m].get('max_bf16_ulp')==0 for m in (1,4,8,16,32)))




def digest():
    return hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('shared_gate_triton.py').read_bytes()).hexdigest()


def fused(shared,gate):
    import torch
    if (shared.dtype==gate.dtype==torch.bfloat16 and shared.is_cuda and shared.device==gate.device
        and geometry(tuple(shared.shape),tuple(gate.shape)) and shared.is_contiguous()
        and gate.stride(1)==1 and torch.cuda.get_device_capability(shared.device)==(12,0)
        and os.environ.get('VLLM_BATCH_INVARIANT')!='1'):
        from .shared_gate_triton import run
        return run(shared,gate)
    return torch.sigmoid(gate)*shared


def project_fused(shared,x,projection):
    """Bypass only the canonical bias-free replicated BF16 gate for small M."""
    import torch
    w=getattr(projection,'weight',None)
    if (_PROJECTED_READY and isinstance(w,torch.Tensor) and shared.ndim==x.ndim==2
        and tuple(shared.shape)==tuple(x.shape) and 1<=x.shape[0]<=32
        and tuple(w.shape)==(1,2048) and x.shape[1]==2048
        and all(t.is_cuda and t.is_contiguous() and t.dtype==torch.bfloat16 and t.device==x.device
                for t in (x,w,shared))
        and getattr(projection,'bias',None) is None
        and torch.cuda.get_device_capability(x.device)==(12,0)
        and os.environ.get('VLLM_BATCH_INVARIANT')!='1'):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod,ReplicatedLinear
        if type(projection) is ReplicatedLinear and type(projection.quant_method) is UnquantizedLinearMethod:
            from .shared_gate_triton import project
            return project(shared,x,w)
    return fused(shared,projection(x)[0])


def patch_forward(original):
    source=textwrap.dedent(inspect.getsource(original))
    old='out = F.sigmoid(self.expert_gate(x)[0]) * out'
    if source.count(old)!=1:raise RuntimeError('shared gate source drift')
    source=source.replace(old,'out = _q35_fused_shared_gate(out, x, self.expert_gate)')
    marker='def forward(self, x):\n'
    if source.count(marker)!=1:raise RuntimeError('shared MLP forward signature drift')
    source=source.replace(marker,marker+"    if not getattr(self, '_q35_fp8_shared_gate', False):\n        return _q35_original(self, x)\n")
    scope=dict(original.__globals__,_q35_fused_shared_gate=project_fused,_q35_original=original)
    exec(compile(source,'<q35-shared-gate>','exec'),scope)
    return scope['forward']


def install():
    global _INSTALLED,_PROJECTED_READY
    if not enabled() or _INSTALLED:return False
    receipt=os.environ.get('Q35_FP8_SHARED_GATE_RECEIPT')
    if receipt and not projected_receipt(receipt):
        raise RuntimeError('projected shared gate GPU receipt missing/stale')
    _PROJECTED_READY=bool(receipt)
    from functools import wraps
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
    original_init=Qwen4ExpSparseMoeBlock.__init__
    @wraps(original_init)
    def init(self,*a,**kw):
        original_init(self,*a,**kw)
        shared=getattr(self,'shared_expert',None)
        if shared is not None and getattr(shared,'expert_gate',None) is not None:
            shared._q35_fp8_shared_gate=True
    Qwen3MoeMLP.forward=patch_forward(Qwen3MoeMLP.forward)
    Qwen4ExpSparseMoeBlock.__init__=init
    _INSTALLED=True
    return True
