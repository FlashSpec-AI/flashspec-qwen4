// SPDX-License-Identifier: Apache-2.0
// Independent BF16/F32 GEMM candidates. No FP8 conversion; Apache-2.0.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublasLt.h>

namespace {
template<int MT> __global__ __launch_bounds__(256) void skinny(
 const __nv_bfloat16* x,const __nv_bfloat16* w,float* partial,unsigned* done,
 __nv_bfloat16* y,int m,int n,int k,int splits){
 __shared__ bool last;
 const int tid=threadIdx.x,lane=tid%32,row=blockIdx.x*8+tid/32,s=blockIdx.y;
 float acc[MT]={};
 const int width=k/splits;
 if(row<n){
  for(int c=s*width+lane*8;c<(s+1)*width;c+=256){
   const uint4 wb=__ldcs(reinterpret_cast<const uint4*>(w+static_cast<size_t>(row)*k+c));
   const auto* b=reinterpret_cast<const __nv_bfloat16*>(&wb);
   #pragma unroll
   for(int t=0;t<MT;t++)if(t<m){
    const uint4 xb=__ldg(reinterpret_cast<const uint4*>(x+t*k+c));
    const auto* a=reinterpret_cast<const __nv_bfloat16*>(&xb);
    #pragma unroll
    for(int j=0;j<8;j++)acc[t]=fmaf(__bfloat162float(a[j]),__bfloat162float(b[j]),acc[t]);
   }
  }
 }
 #pragma unroll
 for(int t=0;t<MT;t++){
  float sum=acc[t];
  #pragma unroll
  for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
  if(lane==0 && row<n && t<m){
   if(splits==1)y[t*n+row]=__float2bfloat16(sum);
   else partial[(s*m+t)*n+row]=sum;
  }
 }
 if(splits==1)return;
 __threadfence();__syncthreads();
 if(tid==0)last=atomicAdd(done+blockIdx.x,1u)==static_cast<unsigned>(splits-1);
 __syncthreads();
 if(last){
  __threadfence();
  for(int j=tid;j<m*8;j+=256){
   int t=j/8,r=blockIdx.x*8+j%8;if(r>=n)continue;float v=0.f;
   for(int a=0;a<splits;a++)v+=partial[(a*m+t)*n+r];
   y[t*n+r]=__float2bfloat16(v);
  }
  __syncthreads();if(tid==0)done[blockIdx.x]=0;
 }
}
void check(torch::Tensor x,torch::Tensor w,torch::Tensor out){
 TORCH_CHECK(x.is_cuda() && x.dim()==2 && w.dim()==2 && x.scalar_type()==at::kBFloat16 && w.scalar_type()==at::kBFloat16,"BF16 matrices required");
 TORCH_CHECK(x.device()==w.device() && out.device()==x.device() && x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && out.scalar_type()==at::kBFloat16,"contiguous same-device BF16 operands");
 TORCH_CHECK(x.size(1)==w.size(1) && out.sizes()==at::IntArrayRef({x.size(0),w.size(0)}),"GEMM shape mismatch");
}
void ck(cublasStatus_t s){TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,"cuBLASLt status ",static_cast<int>(s));}
// Avoid STL container destructors in .cu under NVCC 13.0 + GCC 13 C++20.
struct ChoiceList{
 static constexpr size_t CAP=128;
 cublasLtMatmulHeuristicResult_t data[CAP];
 size_t n=0;
 size_t size() const {return n;}
 void push_back(const cublasLtMatmulHeuristicResult_t& v){TORCH_CHECK(n<CAP,"Lt choice cap");data[n++]=v;}
 const cublasLtMatmulHeuristicResult_t& operator[](size_t i) const {return data[i];}
};
struct Plan{
 cublasLtHandle_t handle; cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a,b,c;
 ChoiceList choices;
 Plan(int m,int n,int k){
  ck(cublasLtCreate(&handle));ck(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tb=CUBLAS_OP_T;ck(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
  ck(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,m,k,k));ck(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,n,k,k));ck(cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,m,n,n));
  cublasLtOrder_t order=CUBLASLT_ORDER_ROW;
  for(auto layout:{a,b,c})ck(cublasLtMatrixLayoutSetAttribute(layout,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
  cublasLtMatmulPreference_t pref;ck(cublasLtMatmulPreferenceCreate(&pref));
  size_t bytes=64*1024*1024;ck(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
  cublasLtMatmulHeuristicResult_t results[64];int count=0;
  ck(cublasLtMatmulAlgoGetHeuristic(handle,op,a,b,c,c,pref,64,results,&count));
  for(int i=0;i<count;i++)if(results[i].state==CUBLAS_STATUS_SUCCESS){
   int split=0;size_t written=0;
   ck(cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split),&written));
   if(split<=1)choices.push_back(results[i]); // no separate Lt splitKreduce candidate
  }
  ck(cublasLtMatmulPreferenceDestroy(pref));
 }
};
struct PlanEntry{int device,m,n,k;Plan* ptr;};
Plan& plan(int device,int m,int n,int k){
 static constexpr int MAX_PLANS=4096;
 static PlanEntry entries[MAX_PLANS];
 static int num_entries=0;
 for(int i=0;i<num_entries;i++){
  if(entries[i].device==device && entries[i].m==m && entries[i].n==n && entries[i].k==k)return *entries[i].ptr;
 }
 TORCH_CHECK(num_entries<MAX_PLANS,"Lt plan cache full");
 Plan* p=new Plan(m,n,k);
 entries[num_entries++]=PlanEntry{device,m,n,k,p};
 return *p;
}
struct ResolveEntry{int device,m,n,k,source_m,index,result;};
}
void splitk(torch::Tensor x,torch::Tensor w,torch::Tensor partial,torch::Tensor done,torch::Tensor out,int64_t splits){
 c10::cuda::CUDAGuard guard(x.device());check(x,w,out);
 const int m=x.size(0),n=w.size(0),k=x.size(1);
 TORCH_CHECK(m>0 && m<=16 && (splits==1 || splits==2 || splits==4 || splits==8) && k%(splits*256)==0,"skinny geometry");
 TORCH_CHECK(partial.device()==x.device() && partial.scalar_type()==at::kFloat && partial.is_contiguous() && partial.numel()>=splits*m*n,"partial workspace");
 TORCH_CHECK(done.device()==x.device() && done.scalar_type()==at::kInt && done.is_contiguous() && done.numel()>=(n+7)/8,"counter workspace");
 const auto stream=at::cuda::getCurrentCUDAStream().stream();
 const dim3 grid((n+7)/8,splits);
 if(m==1)skinny<1><<<grid,256,0,stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),partial.data_ptr<float>(),reinterpret_cast<unsigned*>(done.data_ptr<int>()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),m,n,k,splits);
 else if(m<=8)skinny<8><<<grid,256,0,stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),partial.data_ptr<float>(),reinterpret_cast<unsigned*>(done.data_ptr<int>()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),m,n,k,splits);
 else skinny<16><<<grid,256,0,stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),partial.data_ptr<float>(),reinterpret_cast<unsigned*>(done.data_ptr<int>()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),m,n,k,splits);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
int lt_count(int64_t m,int64_t n,int64_t k,int64_t device){c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));return plan(device,m,n,k).choices.size();}
// Transfer the bucket's actual algorithm descriptor, never its list index.
// Validate against real M layouts and cache the resolution before graph replay.
int lt_resolve(int64_t m,int64_t n,int64_t k,int64_t device,int64_t source_m,int64_t index){
 c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
 static constexpr int MAX_RES=8192;
 static ResolveEntry resolved[MAX_RES];
 static int num_res=0;
 for(int i=0;i<num_res;i++){
  const auto& e=resolved[i];
  if(e.device==device && e.m==m && e.n==n && e.k==k && e.source_m==source_m && e.index==index)return e.result;
 }
 auto& source=plan(device,source_m,n,k);
 TORCH_CHECK(index>=0 && index<source.choices.size(),"Lt source algorithm index");
 int result=-1;
 if(m==source_m){
  result=index;
 }else{
  auto algorithm=source.choices[index].algo;
  auto& actual=plan(device,m,n,k);
  cublasLtMatmulHeuristicResult_t checked{};
  auto status=cublasLtMatmulAlgoCheck(actual.handle,actual.op,actual.a,actual.b,actual.c,actual.c,&algorithm,&checked);
  if(status==CUBLAS_STATUS_SUCCESS && checked.state==CUBLAS_STATUS_SUCCESS && checked.workspaceSize<=64*1024*1024){
   checked.algo=algorithm;
   result=actual.choices.size();actual.choices.push_back(checked);
  }
 }
 TORCH_CHECK(num_res<MAX_RES,"Lt resolved cache full");
 resolved[num_res++]=ResolveEntry{(int)device,(int)m,(int)n,(int)k,(int)source_m,(int)index,result};
 return result;
}
void lt(torch::Tensor x,torch::Tensor w,torch::Tensor out,torch::Tensor workspace,int64_t index){
 c10::cuda::CUDAGuard guard(x.device());check(x,w,out);
 TORCH_CHECK(workspace.device()==x.device() && workspace.scalar_type()==at::kByte && workspace.is_contiguous() && workspace.numel()>=64*1024*1024,"Lt workspace");
 auto& p=plan(x.get_device(),x.size(0),w.size(0),w.size(1));TORCH_CHECK(index>=0 && index<p.choices.size(),"Lt algorithm index");
 float alpha=1.f,beta=0.f;
 ck(cublasLtMatmul(p.handle,p.op,&alpha,x.data_ptr(),p.a,w.data_ptr(),p.b,&beta,out.data_ptr(),p.c,out.data_ptr(),p.c,&p.choices[index].algo,workspace.data_ptr(),workspace.numel(),at::cuda::getCurrentCUDAStream().stream()));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("splitk",&splitk);m.def("lt",&lt);m.def("lt_count",&lt_count);m.def("lt_resolve",&lt_resolve);m.def("lt_version",[](){return cublasLtGetVersion();});}
