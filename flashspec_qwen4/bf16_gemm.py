# SPDX-License-Identifier: Apache-2.0
"""Measured BF16 plan cache: cuBLASLt top-64, Triton, single-launch Split-K."""
import hashlib
import json
import os
from pathlib import Path

SHAPES={'inproj':(12352,2048),'outproj':(2048,4096),'qkv':(9216,2048),
        'router':(256,2048),'shared':(1024,2048),'lm_head':(248320,2048),
        'qkvz':(12288,2048),'ba':(64,2048),'shared_down':(2048,512),
        # R4 c=1 graph: 10 QSA fused indexer projections, 1 PLE KV,
        # and the final non-combined HC down. Selector shares router (256,2048).
        'qsa_qkv_indexer':(9856,2048),'ple_kv':(10240,2048),'hc_final_down':(256,8192)}
ALLOWED=set(SHAPES.values())
MS=(1,4,7,8,16,32,64,128,192,256,320,384,448,512,640,768,896,1024,1152,1280)
LT_WORKSPACE_BYTES=64*1024**2
LT_HEURISTIC_LIMIT=64
_SCRATCH={}  # One allocation per device/stream; no weights or outputs retained.
_EXT=None
_DENSE_EXT=None
DENSE_TILES=(0,1,2)
_CACHE=None
_INSTALLED=False


def enabled(env=None):return (os.environ if env is None else env).get('Q35_FP8_BF16_SKINNY_GEMM','0')=='1'


def key(m,n,k):return f'{m}x{n}x{k}'


def eligible(m,n,k,cap=(12,0)):
    return cap==(12,0) and m>0 and (n,k) in ALLOWED


def digest():
    root=Path(__file__).parent
    return hashlib.sha256(Path(__file__).read_bytes()+(root/'bf16_triton.py').read_bytes()+(root/'csrc/bf16_skinny.cu').read_bytes()).hexdigest()


def extension():
    global _EXT
    if _EXT is None:
        import torch
        from torch.utils.cpp_extension import load
        assert torch.cuda.get_device_capability()==(12,0)
        code=hashlib.sha256((digest()+torch.__version__).encode()).hexdigest()[:16]
        root=Path.home()/'.cache/flashspec-qwen4/q35_bf16'/code;root.mkdir(parents=True,exist_ok=True)
        _EXT=load(name='q35_bf16_'+code,sources=[str(Path(__file__).with_name('csrc')/'bf16_skinny.cu')],
            build_directory=str(root),extra_cflags=['-O3','-std=c++20'],extra_cuda_cflags=['-O3','-std=c++20','-arch=sm_120'],extra_ldflags=['-lcublasLt'])
    return _EXT


def fingerprint():
    import torch
    return dict(digest=digest(),torch=torch.__version__,cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),cap=list(torch.cuda.get_device_capability()),lt=extension().lt_version())


def select(cache,m,n,k):
    plans=cache.get('plans',{})
    row=plans.get(key(m,n,k))
    # An exact measured native/failed result is authoritative.
    if row is not None:
        return row if row.get('passed') and row.get('faster_than_native') else {'backend':'native'}
    buckets=[]
    for name,value in plans.items():
        bm,bn,bk=map(int,name.split('x'))
        if (bn,bk)==(n,k):buckets.append((bm,value))
    if not buckets:return {'backend':'native'}
    # Choose the nearest measured upper M, not the nearest WINNING M:
    # a measured loss/failed bucket must not be bypassed by a distant winner.
    bm,row=min(buckets,key=lambda item:(item[0]<m,abs(item[0]-m)))
    if not row.get('passed') or not row.get('faster_than_native'):
        return {'backend':'native'}
    backend=row.get('backend')
    if backend not in ('lt','triton') and not (backend=='splitk' and m<=16):
        return {'backend':'native'}
    return dict(row,source_m=bm)


def stream_scratch(x,splitk=False):
    """Fixed addresses survive all graph captures; ordered use on one stream.

    Split-K's one optional arena is sized for the allowed maximum (M=16,
    splits=8, lm_head N=248320). It never grows under an existing graph.
    Different streams/devices get disjoint arenas to prevent races.
    """
    import torch
    stream=torch.cuda.current_stream(x.device).cuda_stream
    identity=(x.device,stream)
    scratch=_SCRATCH.setdefault(identity,{})
    if splitk:
        if 'partial' not in scratch:
            n=max(n for n,k in ALLOWED)
            scratch['partial']=torch.empty(8*16*n,device=x.device,dtype=torch.float32)
            scratch['done']=torch.zeros((n+7)//8,device=x.device,dtype=torch.int32)
    elif 'workspace' not in scratch:
        scratch['workspace']=torch.empty(LT_WORKSPACE_BYTES,device=x.device,dtype=torch.uint8)
    return scratch


class Runner:
    """Only CPU metadata; output and scratch tensors never belong to a Runner."""
    def __init__(self,x,w,plan):
        self.plan=plan;self.m=x.shape[0];self.n,self.k=w.shape
        if plan['backend']=='lt':
            ext=extension()
            self.algo=ext.lt_resolve(self.m,self.n,self.k,x.device.index,
                                     plan.get('source_m',self.m),plan['algo'])
    def run(self,x,w):
        import torch
        if self.plan['backend']=='splitk':
            scratch=stream_scratch(x,splitk=True)
            out=torch.empty((self.m,self.n),device=x.device,dtype=torch.bfloat16)
            extension().splitk(x,w,scratch['partial'],scratch['done'],out,self.plan['splits'])
            return out
        if self.plan['backend']=='lt' and self.algo>=0:
            scratch=stream_scratch(x)
            out=torch.empty((self.m,self.n),device=x.device,dtype=torch.bfloat16)
            extension().lt(x,w,out,scratch['workspace'],self.algo)
            return out
        if self.plan['backend']=='triton':
            from .bf16_triton import run
            return run(x,w,self.plan['config'])
        if self.plan['backend']=='cute':
            from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig,shape_dynamic_skinny_gemm
            return shape_dynamic_skinny_gemm(x,w,SkinnyGemmConfig(**dict(self.plan['config'],num_rows=self.m)))
        # AlgoCheck can reject a bucket algorithm for actual M: safe native fallback.
        import torch.nn.functional as F
        return F.linear(x,w)


def linear(x,w):
    import torch
    import torch.nn.functional as F
    if os.environ.get('VLLM_BATCH_INVARIANT')=='1':return F.linear(x,w)
    if not enabled() or _CACHE is None or x.ndim!=2 or w.ndim!=2 or x.dtype!=torch.bfloat16 or w.dtype!=torch.bfloat16 or not x.is_cuda or not w.is_cuda or x.device!=w.device or not x.is_contiguous() or not w.is_contiguous():
        return F.linear(x,w)
    if not eligible(x.shape[0],*w.shape,tuple(torch.cuda.get_device_capability(x.device))):return F.linear(x,w)
    plan=select(_CACHE,x.shape[0],*w.shape)
    if plan['backend']=='native':
        return F.linear(x,w)
    return Runner(x,w,plan).run(x,w)


def install():
    global _INSTALLED,_CACHE
    if not enabled() or _INSTALLED:return False
    path=os.environ.get('Q35_FP8_BF16_GEMM_CACHE')
    if not path:raise RuntimeError('Q35_FP8_BF16_GEMM_CACHE must name measured GPU cache')
    data=json.loads(Path(path).read_text())
    if data.get('passed') is not True or data.get('fingerprint')!=fingerprint():raise RuntimeError('BF16 cache source/device/ABI mismatch')
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as low
    def wrap(original):
        def apply(self,layer,x,bias=None):
            w=getattr(layer,'weight',None)
            if bias is None and isinstance(w,torch.Tensor) and isinstance(x,torch.Tensor) and x.ndim==2 and w.ndim==2 and select(data,x.shape[0],*w.shape)['backend']!='native':
                return linear(x,w)
            return original(self,layer,x,bias)
        return apply
    # Explicitly add SM120 CuTe plans only where GPU measurements chose them.
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig
    plans=low.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.setdefault((12,0),{})
    for name,plan in data['plans'].items():
        m,n,k=map(int,name.split('x'))
        if plan.get('backend')=='cute' and plan.get('passed') and plan.get('faster_than_native'):
            plans.setdefault((n,k),{})[m]=SkinnyGemmConfig(**plan['config'])
    UnquantizedLinearMethod.apply=wrap(UnquantizedLinearMethod.apply)
    UnquantizedEmbeddingMethod.apply=wrap(UnquantizedEmbeddingMethod.apply)
    low._Qwen4ExpLowLatencyApply.apply=wrap(low._Qwen4ExpLowLatencyApply.apply)
    _CACHE=data;_INSTALLED=True
    return True
