// SPDX-License-Identifier: Apache-2.0
// CUTLASS 2.x Stream-K on SM120 via the portable SM80 mma.sync BF16 path.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using BF = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
template<int M,int N,int K,int S,int WM,int WN>
using Gemm = cutlass::gemm::device::GemmUniversal<
    BF, Row, BF, Col, BF, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<M,N,K>, cutlass::gemm::GemmShape<WM,WN,K>,
    cutlass::gemm::GemmShape<16,8,16>,
    cutlass::epilogue::thread::LinearCombination<BF,8,float,float>,
    cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,S,8,8>;

template<class G>
typename G::Arguments make_args(int m,int n,int k,const void* a,const void* b,void* d) {
    // A [M,K] row-major; the physical [N,K] weights are B [K,N] column-major.
    return typename G::Arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k}, 1,
        {1.f,0.f}, a,b,d,d,0,0,0,0,k,k,n,n);
}
template<class G>
size_t query(int m,int n,int k) {
    TORCH_CHECK(G::maximum_active_blocks()>0,"CUTLASS tile exceeds device resources");
    return G::get_workspace_size(make_args<G>(m,n,k,nullptr,nullptr,nullptr));
}
template<class G>
void invoke(torch::Tensor const& x, torch::Tensor const& w, torch::Tensor& y,
            torch::Tensor& ws, cudaStream_t stream) {
    auto args=make_args<G>(x.size(0),w.size(0),x.size(1),x.data_ptr(),w.data_ptr(),y.data_ptr());
    TORCH_CHECK(G::can_implement(args)==cutlass::Status::kSuccess,"CUTLASS cannot implement shape");
    auto bytes=G::get_workspace_size(args);
    TORCH_CHECK(size_t(ws.numel())>=bytes,"CUTLASS preallocated workspace too small");
    G op;
    // initialize records the counter reset on the current stream (also in graph).
    TORCH_CHECK(op.initialize(args,ws.data_ptr(),stream)==cutlass::Status::kSuccess,"CUTLASS initialize failed");
    TORCH_CHECK(op.run(stream)==cutlass::Status::kSuccess,"CUTLASS launch failed");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Keep IDs identical to the Python config table. No 128x128x64_s4 (128 KiB).
#define TILES(F) \
 F(0,128,256,32,4,64,64) \
 F(1,128,128,64,3,64,64) \
 F(2,128,128,32,3,64,64) \
 F(3,256,128,32,3,64,64) \
 F(4,256,128,32,4,64,64) \
 F(5,64,128,64,3,32,64) \
 F(6,128,64,64,3,64,32) \
 F(7,64,256,32,4,32,64)

int64_t workspace_size(int m,int n,int k,int tile,int device) {
    TORCH_CHECK(m>=256 && m<=1280 && m%8==0 && n>0 && k>0 && n%8==0 && k%8==0,"invalid shape");
    c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA,device));
    switch(tile) {
#define Q(ID,M,N,K,S,WM,WN) case ID: return query<Gemm<M,N,K,S,WM,WN>>(m,n,k);
    TILES(Q)
#undef Q
    default: TORCH_CHECK(false,"invalid tile");
    }
}
void run_out(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor ws,int tile) {
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)==w.size(1),"invalid GEMM shape");
    TORCH_CHECK(x.size(0)>=256 && x.size(0)<=1280 && x.size(0)%8==0 &&
                x.size(1)>0 && w.size(0)>0 && x.size(1)%8==0 && w.size(0)%8==0,"unaligned shape");
    TORCH_CHECK(y.dim()==2 && y.size(0)==x.size(0) && y.size(1)==w.size(0),"output shape");
    TORCH_CHECK(x.is_cuda() && w.device()==x.device() && y.device()==x.device() && ws.device()==x.device(),"device");
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 && w.scalar_type()==at::kBFloat16 && y.scalar_type()==at::kBFloat16
                && ws.scalar_type()==at::kByte,"dtype");
    for(auto t:{x,w,y,ws}) TORCH_CHECK(t.is_contiguous() && uintptr_t(t.data_ptr())%16==0,"alignment/layout");
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    switch(tile) {
#define R(ID,M,N,K,S,WM,WN) case ID: invoke<Gemm<M,N,K,S,WM,WN>>(x,w,y,ws,stream);return;
    TILES(R)
#undef R
    default: TORCH_CHECK(false,"invalid tile");
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("workspace_size",&workspace_size);
    m.def("run_out",&run_out);
}
