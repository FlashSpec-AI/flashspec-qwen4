# SPDX-License-Identifier: Apache-2.0
"""188-CTA continuous K-tile scheduling; FP32 boundary reduction, no atomics."""
import os
import json
import hashlib
from pathlib import Path

SMS=188
MS=(280,320,512,640,768,976,1024,1280)
SHAPES={'in_proj_qkvzba':(12352,2048),'out_proj':(2048,4096),'qsa_qkv_idx':(9856,2048)}
CONFIGS=((64,64,64,3,4),(128,64,64,3,4),(128,128,64,3,4),(128,256,64,3,8),(256,128,64,3,8))
WS=64*1024**2
_EXT=None
_INSTALLED=False


def intervals(tiles,kt,sms=SMS):
    if min(tiles,kt,sms)<=0 or tiles*kt<sms:raise ValueError("invalid Stream-K geometry")
    total=tiles*kt
    return [(total*p//sms,total*(p+1)//sms) for p in range(sms)]


def fragments(tiles,kt,sms=SMS):
    """(tile, first K tile, end K tile, CTA, scratch slot or -1 for full tile)."""
    result=[]
    for pid,(lo,hi) in enumerate(intervals(tiles,kt,sms)):
        cursor=lo
        while cursor<hi:
            tile,start=divmod(cursor,kt)
            end=min(hi,(tile+1)*kt)-tile*kt
            slot=-1 if start==0 and end==kt else (0 if start else 1)
            result.append((tile,start,end,pid,slot))
            cursor=tile*kt+end
    return result


def owner(i,total,sms=SMS):
    return ((i+1)*sms-1)//total


def validate(x,w):
    import torch
    if (x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[1] or not x.numel() or not w.numel()
        or x.dtype!=torch.bfloat16 or w.dtype!=x.dtype or x.device!=w.device
        or not x.is_contiguous() or not w.is_contiguous() or not x.is_cuda):
        raise ValueError("expected contiguous same-device CUDA BF16 matrices")
    if torch.cuda.get_device_capability(x.device)!=(12,0) or torch.cuda.get_device_properties(x.device).multi_processor_count!=SMS:
        raise ValueError("expected 188-SM SM120")


def standard_gemm(x,w,config):
    import torch
    validate(x,w)
    # Reuse measured R5 grouped kernel, no dependency on R5 extension or execution.
    import triton
    from .streamk_kernels import _triton_bf16_gemm_kernel
    m,k=x.shape;n=w.shape[0]
    bm,bn,bk,stages,warps=config
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    _triton_bf16_gemm_kernel[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
        x,w,out,m,n,k,*x.stride(),*w.stride(),*out.stride(),
        BM=bm,BN=bn,BK=bk,GROUP_M=8,num_stages=stages,num_warps=warps)
    return out


def streamk(x,w,config):
    import torch
    import triton
    from .streamk_kernels import compute,reduce
    validate(x,w)
    if config not in CONFIGS:raise ValueError("unsupported tile config")
    m,k=x.shape;n=w.shape[0]
    bm,bn,bk,stages,warps=config
    tm,tn,kt=triton.cdiv(m,bm),triton.cdiv(n,bn),triton.cdiv(k,bk)
    if tm*tn*kt<SMS:raise ValueError("insufficient K tiles")
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    partial=torch.empty((SMS,2,bm,bn),device=x.device,dtype=torch.float32)
    compute[(SMS,)](x,w,out,partial,m,n,k,tm,tn,kt,bm,bn,bk,SMS,
                    num_warps=warps,num_stages=stages)
    reduce[(SMS-1,)](out,partial,m,n,tm,tn,kt,bm,bn,SMS,num_warps=warps)
    return out


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        _EXT=load(name='q35_r6_lt_'+digest()[:12],sources=[str(Path(__file__).with_name('csrc')/'bf16_lt.cpp')],
            extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-lcublasLt'],with_cuda=True,verbose=False)
    return _EXT


def lt_choices(x,w):
    import torch
    validate(x,w)
    with torch.cuda.device(x.device):
        return extension().lt_list(x.shape[0],w.shape[0],w.shape[1],WS,64)


def lt(x,w,choice):
    import torch
    validate(x,w)
    out=torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=x.dtype)
    ws=torch.empty(WS,device=x.device,dtype=torch.uint8)
    extension().lt_run(x,w,out,ws,int(choice[0]),WS,64)
    return out


def digest():
    root=Path(__file__).parent
    return hashlib.sha256(b''.join((root/f).read_bytes() for f in ('streamk.py','streamk_kernels.py','csrc/bf16_lt.cpp'))).hexdigest()


def fingerprint():
    import torch,triton
    return dict(digest=digest(),torch=torch.__version__,cuda=torch.version.cuda,
        cap=list(torch.cuda.get_device_capability()),sms=torch.cuda.get_device_properties(0).multi_processor_count,
        triton=triton.__version__,device=torch.cuda.get_device_name(),lt=extension().lt_version())


def key(m,n,k):return f'{m}x{n}x{k}'


def install_streamk():
    """After R2 install. Use exact, GPU-certified cold-L2 winners only."""
    global _INSTALLED
    if _INSTALLED or os.getenv('Q35_FP8_STREAMK_BF16')!='1':return False
    import torch
    from . import bf16_gemm as r2
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply
    data=json.loads(Path(os.environ['Q35_FP8_R6_GEMM_CACHE']).read_text())
    if data.get('passed') is not True or data['fingerprint']!=fingerprint():
        raise RuntimeError("R6 measured plan cache mismatch")
    plans=data['plans']
    base=r2.linear
    resolved={}
    def select(x,w):
        if envs.VLLM_BATCH_INVARIANT or x.ndim!=2 or w.ndim!=2:return None
        if tuple(w.shape) not in SHAPES.values():return None
        try:validate(x,w)
        except ValueError:return None
        p=plans.get(key(x.shape[0],*w.shape))
        return p if p and p['backend']!='native' else None
    def run(x,w,p):
        if p['backend']=='streamk':return streamk(x,w,tuple(p['config']))
        identity=(x.device,key(x.shape[0],*w.shape))
        if identity not in resolved:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError("warm R6 Lt plan before capture")
            matches=[c for c in lt_choices(x,w) if c[1:]==p['choice'][1:]]
            if not matches:return base(x,w)
            resolved[identity]=matches[0]
        return lt(x,w,resolved[identity])
    def linear(x,w):
        p=select(x,w)
        return run(x,w,p) if p else base(x,w)
    def wrap(orig):
        def apply(self,layer,x,bias=None):
            w=getattr(layer,'weight',None)
            p=select(x,w) if bias is None and isinstance(w,torch.Tensor) else None
            return run(x,w,p) if p else orig(self,layer,x,bias)
        return apply
    r2.linear=linear
    for cls in (UnquantizedLinearMethod,_Qwen4ExpLowLatencyApply):
        cls.apply=wrap(cls.apply)
    _INSTALLED=True
    return True
