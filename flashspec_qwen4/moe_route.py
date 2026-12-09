# SPDX-License-Identifier: Apache-2.0
"""Indexed Humming c=1 alignment + counting + sorting in one CTA.

Native topkGating remains (exact FP32 weights, native padding/EPLB).
Raw intra-expert order is not a native ABI: native count_and_sort uses
atomicAdd, this candidate uses deterministic original-route order.
"""
import hashlib
import os
from pathlib import Path
from functools import lru_cache

FLAG="Q35_FP8_R7_MOE_ROUTE_FUSED"
BLOCKS=(8,16,32,64)
SOURCE=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
template<class I>
__global__ void align_small(const I* ids,int* sorted,int* experts,int* total,
 int routes,int block,int capacity,int blocks){
 const int e=threadIdx.x;
 __shared__ int route[64],counts[256];
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Scan::TempStorage scratch;
 counts[e]=0;
 if(e<routes){I v=ids[e];route[e]=(v>=0 && v<256)?static_cast<int>(v):-1;}
 for(int i=e;i<capacity;i+=256)sorted[i]=routes;
 for(int i=e;i<blocks;i+=256)experts[i]=-1;
 __syncthreads();
 if(e<routes && route[e]>=0 && route[e]<256)atomicAdd(counts+route[e],1);
 __syncthreads();
 int n=counts[e], padded=((n+block-1)/block)*block, begin=0, sum=0;
 Scan(scratch).ExclusiveSum(padded,begin,sum);
 if(e==0)*total=sum;
 if(n){
  for(int j=0;j<padded;j+=block)experts[(begin+j)/block]=e;
  int j=begin;
  for(int r=0;r<routes;r++)if(route[r]==e)sorted[j++]=r;
 }
}
void forward(torch::Tensor ids,torch::Tensor sorted,torch::Tensor experts,torch::Tensor total,int block){
 c10::cuda::CUDAGuard guard(ids.device());
 TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim()==2 && ids.size(1)==8 &&
  ids.size(0)>0 && ids.size(0)<=8,"route shape");
 TORCH_CHECK(block==8||block==16||block==32||block==64,"block");
 TORCH_CHECK(sorted.device()==ids.device() && experts.device()==ids.device() && total.device()==ids.device(),"device");
 TORCH_CHECK(sorted.scalar_type()==at::kInt && experts.scalar_type()==at::kInt && total.scalar_type()==at::kInt &&
  sorted.is_contiguous() && experts.is_contiguous() && total.is_contiguous(),"output");
 TORCH_CHECK(sorted.numel()==ids.numel()*block && experts.numel()==ids.numel() && total.numel()==1,"capacity");
 auto stream=at::cuda::getCurrentCUDAStream().stream();
 if(ids.scalar_type()==at::kInt)align_small<<<1,256,0,stream>>>(ids.data_ptr<int>(),sorted.data_ptr<int>(),
  experts.data_ptr<int>(),total.data_ptr<int>(),ids.numel(),block,sorted.numel(),experts.numel());
 else if(ids.scalar_type()==at::kLong)align_small<<<1,256,0,stream>>>(ids.data_ptr<int64_t>(),sorted.data_ptr<int>(),
  experts.data_ptr<int>(),total.data_ptr<int>(),ids.numel(),block,sorted.numel(),experts.numel());
 else TORCH_CHECK(false,"index type");
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def capacity(m,block):
    if not 1<=m<=8 or block not in BLOCKS:raise ValueError("invalid routing geometry")
    return m*8*block,m*8


def oracle(ids,block):
    """Stable native alignment ABI. -1/out-of-range route is ignored."""
    cap,nb=capacity(len(ids),block)
    if any(len(row)!=8 for row in ids):raise ValueError("expected top8")
    flat=[e for row in ids for e in row]
    sorted_ids=[len(flat)]*cap;experts=[-1]*nb;offset=0
    for e in range(256):
        rows=[r for r,v in enumerate(flat) if v==e]
        for j,r in enumerate(rows):sorted_ids[offset+j]=r
        padded=((len(rows)+block-1)//block)*block
        for j in range(0,padded,block):experts[(offset+j)//block]=e
        offset+=padded
    return sorted_ids,experts,offset


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="q35_r7_route_"+digest()[:12],
        cpp_sources="void forward(torch::Tensor ids,torch::Tensor sorted,torch::Tensor experts,torch::Tensor total,int block);",
        cuda_sources=SOURCE,functions=["forward"],with_cuda=True,
        extra_cuda_cflags=["-O3","-arch=sm_120"],verbose=False)


def eligible(ids,block,num_experts,expert_map=None,return_scatter_idx=False):
    import torch
    return (ids.ndim==2 and 1<=ids.shape[0]<=8 and ids.shape[1]==8 and num_experts==256
            and block in BLOCKS and expert_map is None and not return_scatter_idx
            and ids.dtype in (torch.int32,torch.int64) and ids.is_cuda and ids.is_contiguous()
            and torch.cuda.get_device_capability(ids.device)==(12,0))


def run(ids,block):
    import torch
    if not eligible(ids,block,256):raise ValueError("unsupported route operands")
    cap,nb=capacity(ids.shape[0],block)
    a,b,c=(torch.empty(n,device=ids.device,dtype=torch.int32) for n in (cap,nb,1))
    extension().forward(ids,a,b,c,block)
    return a,b,c


def install():
    if os.getenv(FLAG)!="1":return False
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as h
    import json
    path=os.getenv("Q35_FP8_R7_MOE_ROUTE_CACHE")
    plans=None
    if path:
        data=json.loads(Path(path).read_text())
        if not data.get("passed") or data.get("digest")!=digest():raise RuntimeError("R7 route gate mismatch")
        plans=data["plans"]
    old=h.moe_align_block_size
    if getattr(old,"_r7_route",False):return False
    extension()
    def align(topk_ids,block_size,num_experts,expert_map=None,pad_sorted_ids=False,
              ignore_invalid_experts=False,return_scatter_idx=False):
        if not envs.VLLM_BATCH_INVARIANT and eligible(topk_ids,block_size,num_experts,expert_map,return_scatter_idx):
            if plans is None or plans.get(f"{topk_ids.shape[0]}:{block_size}"):return run(topk_ids,block_size)
        return old(topk_ids,block_size,num_experts,expert_map,pad_sorted_ids,
                   ignore_invalid_experts,return_scatter_idx=return_scatter_idx)
    align._r7_route=True
    h.moe_align_block_size=align
    return True
