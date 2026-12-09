// SPDX-License-Identifier: Apache-2.0
// M<=8 HC down: asynchronous 16B copies, warp-private double buffer,
// mma.sync BF16/FP32, one last-arriving CTA finalizes each N tile.
// No cluster, no CTA barrier inside the K loop, no spin-wait.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <vector>
using BF=__nv_bfloat16;

__device__ __forceinline__ unsigned smem(void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void copy16(void* dst,const void* src,bool valid) {
    // cp.async source-size=0 zero-fills disallowed M/N rows. src always valid.
    int bytes=valid?16:0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(smem(dst)),"l"(src),"r"(bytes):"memory");
}
__device__ __forceinline__ void commit() {asm volatile("cp.async.commit_group;":::"memory");}
template<int N> __device__ __forceinline__ void wait_group() {
    asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");
}
__device__ __forceinline__ void ld2(BF* ptr,unsigned& a,unsigned& b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(a),"=r"(b):"r"(smem(ptr)));
}
__device__ __forceinline__ void mma(float& c0,float& c1,float& c2,float& c3,
                                    unsigned a0,unsigned a2,unsigned b0,unsigned b1) {
    // A second eight rows are zeros; the first eight rows remain native BF16.
    unsigned zero=0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
      :"r"(a0),"r"(zero),"r"(a2),"r"(zero),"r"(b0),"r"(b1));
}

template<int KT>
__device__ __forceinline__ void load_half(BF* dst,const BF* src,int row0,int rows,int chunk,int lane) {
    #pragma unroll
    for(int j=lane;j<8*KT/8;j+=32) {
        int r=j/(KT/8),c=(j%(KT/8))*8;
        bool valid=(row0+r)<rows;
        // Swizzle by row over eight 16B K segments for ldmatrix bank locality.
        int sw=(c/8)^(r% (KT/8));
        copy16(dst+r*KT+sw*8,src+(valid?(row0+r)*8192+chunk*KT+c:0),valid);
    }
}
template<int KT>
__device__ __forceinline__ BF* frag_ptr(BF* s,int k,int lane) {
    int r=lane%8;
    int c=k+((lane/8)%2)*8;
    return s+r*KT+((c/8)^(r%(KT/8)))*8;
}

template<int SK,int WARPS,int KT,bool PDL>
__global__ void down(const BF* __restrict__ x,const BF* __restrict__ w,BF* __restrict__ y,
                     float* __restrict__ partial,int* __restrict__ counts,int M,int N) {
    constexpr int CHUNKS=8192/KT;
    constexpr int STRIDE=SK*WARPS;
    int tile=blockIdx.x,split=blockIdx.y,warp=threadIdx.x/32,lane=threadIdx.x%32;
    __shared__ __align__(16) BF buf[WARPS][2][16*KT];
    __shared__ float warp_sum[WARPS][64];
    __shared__ int last;
    float c0=0,c1=0,c2=0,c3=0;
    int chunk=split*WARPS+warp;
    // Every selected geometry has at least one chunk per warp.
    // B is immutable and can start before dependency wait. No A/scratch
    // access precedes wait on a programmatic predecessor.
    load_half<KT>(buf[warp][0]+8*KT,w,tile*8,260,chunk,lane);
    commit();
    if constexpr(PDL) cudaGridDependencySynchronize();
    load_half<KT>(buf[warp][0],x,0,M,chunk,lane);
    commit();
    int stage=0;
    for(;chunk<CHUNKS;chunk+=STRIDE) {
        int next=chunk+STRIDE;
        bool more=next<CHUNKS;
        if(more) {
            load_half<KT>(buf[warp][stage^1]+8*KT,w,tile*8,260,next,lane);
            load_half<KT>(buf[warp][stage^1],x,0,M,next,lane);
            commit();
            wait_group<1>();
        } else wait_group<0>();
        // Only warp-local visibility, never a CTA-wide stage barrier.
        __syncwarp();
        #pragma unroll
        for(int k=0;k<KT;k+=16) {
            unsigned a0,a2,b0,b1;
            ld2(frag_ptr<KT>(buf[warp][stage],k,lane),a0,a2);
            ld2(frag_ptr<KT>(buf[warp][stage]+8*KT,k,lane),b0,b1);
            mma(c0,c1,c2,c3,a0,a2,b0,b1);
        }
        __syncwarp();
        stage^=1;
    }
    const int elem=(lane/4)*8+(lane%4)*2;
    warp_sum[warp][elem]=c0;warp_sum[warp][elem+1]=c1;
    __syncthreads();
    // CTA-local warp reduction; one FP32 partial tile per split. No spin.
    for(int i=threadIdx.x;i<64;i+=blockDim.x) {
        float v=0;
        #pragma unroll
        for(int p=0;p<WARPS;p++)v+=warp_sum[p][i];
        partial[(tile*SK+split)*64+i]=v;
    }
    // Publish all thread writes before incrementing the device-scope atomic.
    __syncthreads();
    if(threadIdx.x==0) {
        cuda::atomic_ref<int,cuda::thread_scope_device> counter(counts[tile]);
        last=(counter.fetch_add(1,cuda::memory_order_acq_rel)==SK-1);
    }
    __syncthreads();
    if(last) {
        for(int i=threadIdx.x;i<64;i+=blockDim.x) {
            int row=i/8,col=tile*8+i%8;
            if(row<M&&col<260) {
                float v=0;
                #pragma unroll
                for(int p=0;p<SK;p++)v+=partial[(tile*SK+p)*64+i];
                BF z=__float2bfloat16_rn(v);
                // BF16 rounding boundary BEFORE SiLU; exp only in epilogue.
                if(col<256) {
                    float a=__bfloat162float(z)*.25f;
                    z=__float2bfloat16_rn(a/(1.f+__expf(-a)));
                }
                y[row*N+col]=z;
            }
        }
        __syncthreads();
        if(threadIdx.x==0) {
            cuda::atomic_ref<int,cuda::thread_scope_device> counter(counts[tile]);
            counter.store(0,cuda::memory_order_release);
        }
    }
    if constexpr(PDL) cudaTriggerProgrammaticLaunchCompletion();
}

template<int SK,int W,int KT,bool PDL>
void launch_down(const BF*x,const BF*w,BF*y,float*p,int*c,int m,int n,cudaStream_t stream) {
    if constexpr(PDL) {
        cudaLaunchAttribute attr{};
        attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed=1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim=dim3(33,SK);cfg.blockDim=dim3(W*32);cfg.stream=stream;
        cfg.attrs=&attr;cfg.numAttrs=1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,down<SK,W,KT,true>,x,w,y,p,c,m,n));
    } else down<SK,W,KT,false><<<dim3(33,SK),W*32,0,stream>>>(x,w,y,p,c,m,n);
}
#define CONFIGS(F) F(0,6,4,64) F(1,8,4,64) F(2,6,4,128) F(3,8,4,128) F(4,4,8,64) F(5,6,2,128) F(6,8,2,128)
void forward(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor partial,
             torch::Tensor counts,int config,bool pdl) {
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(0)>=1&&x.size(0)<=8&&x.size(1)==8192&&w.size(1)==8192,"geometry");
    int m=x.size(0),n=w.size(0);
    TORCH_CHECK(n==260||n==272,"width");
    TORCH_CHECK(y.dim()==2&&y.size(0)==m&&y.size(1)==n,"output");
    TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&w.scalar_type()==at::kBFloat16&&y.scalar_type()==at::kBFloat16,"BF16");
    TORCH_CHECK(partial.scalar_type()==at::kFloat&&partial.numel()>=33*8*64&&counts.scalar_type()==at::kInt&&counts.numel()>=33,"scratch");
    for(auto t:{x,w,y,partial,counts})TORCH_CHECK(t.device()==x.device()&&t.is_contiguous()&&uintptr_t(t.data_ptr())%16==0,"layout/device");
    auto xp=reinterpret_cast<const BF*>(x.data_ptr()),wp=reinterpret_cast<const BF*>(w.data_ptr());
    auto yp=reinterpret_cast<BF*>(y.data_ptr());
    auto p=partial.data_ptr<float>();auto c=counts.data_ptr<int>();
    auto stream=at::cuda::getCurrentCUDAStream().stream();
    #define RUN(ID,SK,W,KT) case ID: if(pdl)launch_down<SK,W,KT,true>(xp,wp,yp,p,c,m,n,stream);else launch_down<SK,W,KT,false>(xp,wp,yp,p,c,m,n,stream);break;
    switch(config){CONFIGS(RUN) default:TORCH_CHECK(false,"config");}
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// GPU gate can inspect actual ptxas register count and static SMEM, rather
// than claiming an occupancy number from only nominal buffer sizes.
template<int SK,int W,int KT,bool PDL>
std::vector<int> kernel_attrs() {
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a,down<SK,W,KT,PDL>));
    int resident=0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,down<SK,W,KT,PDL>,W*32,0));
    return {a.numRegs,static_cast<int>(a.sharedSizeBytes),resident,W*32};
}
std::vector<int> attrs(int cfg,bool pdl) {
    #define ATTR(ID,SK,W,KT) case ID: return pdl?kernel_attrs<SK,W,KT,true>():kernel_attrs<SK,W,KT,false>();
    switch(cfg){CONFIGS(ATTR) default:TORCH_CHECK(false,"config");}
    #undef ATTR
    return {};
}

// Small Humming reduction + shared add. Both native fused output side effect
// and rounded BF16 add are retained; all-padding rows remain untouched.
template<int T,bool PDL>
__global__ void moe_tail(const BF* r,const float* tw,const int* ids,const BF* shared,
                         BF* old,BF* out,int M) {
    if constexpr(PDL)cudaGridDependencySynchronize();
    const int row=blockIdx.y,chunk=blockIdx.x*T+threadIdx.x;
    if(chunk>=256||row>=M)return;
    float acc[8]={};bool any=false;
    #pragma unroll
    for(int k=0;k<8;k++) {
        if(ids[row*8+k]>=0) {
            any=true;
            uint4 v=*reinterpret_cast<const uint4*>(r+(row*8+k)*2048+chunk*8);
            const BF* a=reinterpret_cast<const BF*>(&v);
            float weight=tw[row*8+k];
            #pragma unroll
            for(int i=0;i<8;i++)acc[i]=fmaf(__bfloat162float(a[i]),weight,acc[i]);
        }
    }
    uint4 z;
    BF* bz=reinterpret_cast<BF*>(&z);
    if(any) {
        #pragma unroll
        for(int i=0;i<8;i++)bz[i]=__float2bfloat16_rn(acc[i]);
        *reinterpret_cast<uint4*>(old+row*2048+chunk*8)=z;
    } else z=*reinterpret_cast<const uint4*>(old+row*2048+chunk*8);
    uint4 s=*reinterpret_cast<const uint4*>(shared+row*2048+chunk*8),o;
    const BF* bs=reinterpret_cast<const BF*>(&s);
    BF* bo=reinterpret_cast<BF*>(&o);
    #pragma unroll
    for(int i=0;i<8;i++)bo[i]=__float2bfloat16_rn(__bfloat162float(bz[i])+__bfloat162float(bs[i]));
    *reinterpret_cast<uint4*>(out+row*2048+chunk*8)=o;
    if constexpr(PDL)cudaTriggerProgrammaticLaunchCompletion();
}
template<int T,bool PDL>
void launch_tail(const BF*r,const float*w,const int*i,const BF*s,BF*o,BF*y,int m,cudaStream_t stream) {
    if constexpr(PDL) {
        cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed=1;
        cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(256/T,m);cfg.blockDim=dim3(T);cfg.stream=stream;
        cfg.attrs=&attr;cfg.numAttrs=1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,moe_tail<T,true>,r,w,i,s,o,y,m));
    } else moe_tail<T,false><<<dim3(256/T,m),T,0,stream>>>(r,w,i,s,o,y,m);
}
void tail(torch::Tensor r,torch::Tensor w,torch::Tensor ids,torch::Tensor shared,
          torch::Tensor old,torch::Tensor out,int threads,bool pdl) {
    c10::cuda::CUDAGuard guard(r.device());
    TORCH_CHECK(r.is_cuda()&&r.dim()==3&&r.size(0)>=1&&r.size(0)<=8&&r.size(1)==8&&r.size(2)==2048,"route");
    int m=r.size(0);
    TORCH_CHECK(w.dim()==2&&w.size(0)==m&&w.size(1)==8&&ids.sizes()==w.sizes(),"route meta");
    TORCH_CHECK(shared.dim()==2&&shared.size(0)==m&&shared.size(1)==2048&&old.sizes()==shared.sizes()&&out.sizes()==shared.sizes(),"output shapes");
    TORCH_CHECK(w.scalar_type()==at::kFloat&&ids.scalar_type()==at::kInt,"weights/ids");
    for(auto t:{r,shared,old,out})TORCH_CHECK(t.scalar_type()==at::kBFloat16,"BF16");
    for(auto t:{r,w,ids,shared,old,out})TORCH_CHECK(t.device()==r.device()&&t.is_contiguous()&&uintptr_t(t.data_ptr())%16==0,"layout/device");
    auto rp=reinterpret_cast<const BF*>(r.data_ptr()),sp=reinterpret_cast<const BF*>(shared.data_ptr());
    auto op=reinterpret_cast<BF*>(old.data_ptr()),yp=reinterpret_cast<BF*>(out.data_ptr());
    auto stream=at::cuda::getCurrentCUDAStream().stream();
    #define TAIL(T) case T: if(pdl)launch_tail<T,true>(rp,w.data_ptr<float>(),ids.data_ptr<int>(),sp,op,yp,m,stream);else launch_tail<T,false>(rp,w.data_ptr<float>(),ids.data_ptr<int>(),sp,op,yp,m,stream);break
    switch(threads){TAIL(32);TAIL(64);TAIL(128);default:TORCH_CHECK(false,"threads");}
    #undef TAIL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);m.def("tail",&tail);m.def("attrs",&attrs);}
