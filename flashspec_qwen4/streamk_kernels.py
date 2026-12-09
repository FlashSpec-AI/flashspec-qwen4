# SPDX-License-Identifier: Apache-2.0
"""Only imported on GPU. Full tiles bypass workspace; split tiles written once."""
import triton
import triton.language as tl

@triton.jit
def coords(tile,TM:tl.constexpr,TN:tl.constexpr):
    group=tile//(8*TN)
    first=group*8
    size=tl.minimum(TM-first,8)
    return first+(tile%(8*TN))%size,(tile%(8*TN))//size

@triton.jit
def compute(X,W,Y,P,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
            TM:tl.constexpr,TN:tl.constexpr,KT:tl.constexpr,BM:tl.constexpr,
            BN:tl.constexpr,BK:tl.constexpr,SMS:tl.constexpr):
    pid=tl.program_id(0)
    total=TM*TN*KT
    lo=total*pid//SMS
    hi=total*(pid+1)//SMS
    cursor=lo
    while cursor<hi:
        tile=cursor//KT
        begin=cursor%KT
        end=tl.minimum(hi,(tile+1)*KT)-tile*KT
        mi,ni=coords(tile,TM,TN)
        m=mi*BM+tl.arange(0,BM)
        n=ni*BN+tl.arange(0,BN)
        rk=tl.arange(0,BK)
        acc=tl.zeros((BM,BN),tl.float32)
        for step in range(begin,end):
            k=step*BK+rk
            a=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
            b=tl.load(W+n[None,:]*K+k[:,None],(n[None,:]<N)&(k[:,None]<K),0)
            acc=tl.dot(a,b,acc,out_dtype=tl.float32)
        if begin==0 and end==KT:
            tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))
        else:
            slot=tl.where(begin>0,0,1)
            offset=(pid*2+slot)*BM*BN+tl.arange(0,BM)[:,None]*BN+tl.arange(0,BN)[None,:]
            tl.store(P+offset,acc)
        cursor=tile*KT+end

@triton.jit
def reduce(Y,P,M:tl.constexpr,N:tl.constexpr,TM:tl.constexpr,TN:tl.constexpr,
           KT:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SMS:tl.constexpr):
    boundary=tl.program_id(0)+1
    total=TM*TN*KT
    pos=total*boundary//SMS
    tile=pos//KT
    # Exactly first internal boundary per split tile is responsible.
    if pos%KT!=0 and total*(boundary-1)//SMS<=tile*KT:
        first=((tile*KT+1)*SMS-1)//total
        last=(((tile+1)*KT)*SMS-1)//total
        acc=tl.zeros((BM,BN),tl.float32)
        for pid in range(first,last+1):
            slot=tl.where(total*pid//SMS>tile*KT,0,1)
            offset=(pid*2+slot)*BM*BN+tl.arange(0,BM)[:,None]*BN+tl.arange(0,BN)[None,:]
            acc+=tl.load(P+offset)
        mi,ni=coords(tile,TM,TN)
        m=mi*BM+tl.arange(0,BM)
        n=ni*BN+tl.arange(0,BN)
        tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

# R5 measured grouped GEMM, unchanged.
@triton.jit
def _triton_bf16_gemm_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BM + tl.arange(0, BM)) % M
    offs_bn = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_bn[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        k_rem = K - k * BK
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    offs_cm = pid_m * BM + tl.arange(0, BM)
    offs_cn = pid_n * BN + tl.arange(0, BN)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(C_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn, acc.to(tl.bfloat16), mask=c_mask)
