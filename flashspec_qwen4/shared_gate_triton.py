# SPDX-License-Identifier: Apache-2.0
"""Broadcast shared gate [M,1] × shared output [M,H], one launch.

Unlike the existing same-shape attention gate kernel, preserve the eager BF16
sigmoid materialization boundary; do not multiply an unrounded FP32 sigmoid.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def shared_gate_kernel(X,G,Y,H:tl.constexpr,XS:tl.constexpr,GS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+row*XS+col,col<H,other=0).to(tl.float32)
    g=tl.load(G+row*GS).to(tl.float32)
    sigmoid=tl.div_rn(1.,1.+libdevice.exp(-g))
    rounded=sigmoid.to(tl.bfloat16).to(tl.float32)
    tl.store(Y+row*H+col,(x*rounded).to(tl.bfloat16),col<H)


def run(shared,gate):
    import torch
    out=torch.empty_like(shared)
    if shared.numel():
        shared_gate_kernel[(shared.shape[0],triton.cdiv(shared.shape[1],1024))](
            shared,gate,out,shared.shape[1],shared.stride(0),gate.stride(0),1024,
            num_warps=4,enable_fp_fusion=False)
    return out


@triton.jit
def projected_gate_kernel(S,X,W,Y,H:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,H)
    x=tl.load(X+row*H+col).to(tl.float32)
    w=tl.load(W+col).to(tl.float32)
    # Preserve both materialization rounding boundaries: GEMV and sigmoid.
    g=tl.sum(x*w,0).to(tl.bfloat16).to(tl.float32)
    sigmoid=tl.div_rn(1.,1.+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    shared=tl.load(S+row*H+col).to(tl.float32)
    tl.store(Y+row*H+col,(shared*sigmoid).to(tl.bfloat16))


def project(shared,x,w):
    import torch
    out=torch.empty_like(shared)
    projected_gate_kernel[(shared.shape[0],)](shared,x,w,out,2048,num_warps=4,enable_fp_fusion=False)
    return out
