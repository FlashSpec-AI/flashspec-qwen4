# SPDX-License-Identifier: Apache-2.0
"""Single-launch BF16 blocked GEMM candidate, imported only on a GPU runtime."""
import triton
import triton.language as tl

@triton.jit
def gemm(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for start in range(tl.cdiv(K,BK)):
        k=start*BK+kk
        a=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
        b=tl.load(W+n[None,:]*K+k[:,None],(n[None,:]<N)&(k[:,None]<K),0)
        acc=tl.dot(a,b,acc,input_precision='ieee')
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

def run(x,w,config):
    import torch
    out=torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=x.dtype)
    bm,bn,bk,warps=config
    gemm[(triton.cdiv(x.shape[0],bm),triton.cdiv(w.shape[0],bn))](x,w,out,x.shape[0],w.shape[0],w.shape[1],bm,bn,bk,num_warps=warps)
    return out
