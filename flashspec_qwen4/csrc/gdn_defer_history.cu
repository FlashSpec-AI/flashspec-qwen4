// SPDX-License-Identifier: Apache-2.0
// Included into the private specialized R11 extension, never a shared source edit.
// Replay arithmetic MUST match the production prologue/commit_tile instruction order.
__global__ void defer_append(const int64_t* r0s, const int64_t* r1s,
 const int64_t* rs0,const int64_t* rs1,const int64_t* hs,const int64_t* hstride,
 const int* ids,const int* lens,const int* pending,const int* bank,const int* age,
 const int* mapping,int n,int heads,int p,int window,int capacity,int alt_rows,int64_t rh,int64_t rp){
 const int request=blockIdx.y, layer=blockIdx.z/heads, head=blockIdx.z%heads;
 const int slot=ids[request]; if(slot<=0)return;
 const int row=mapping[slot], count=lens[request];
 if(row<=0 || row>=alt_rows || count<0 || count>p){__trap();return;}
 const bool reset=age[slot]>=window || pending[slot]+p>capacity;
 const int offset=reset?0:pending[slot];
 if(offset<0 || offset+count>capacity){__trap();return;}
 const bool next_bank=!(bank[slot]!=0);
 const float* src=reinterpret_cast<const float*>(next_bank?r1s[layer]:r0s[layer])+
     (next_bank?row:slot)*(next_bank?rs1[layer]:rs0[layer])+head*rh;
 float* dst=reinterpret_cast<float*>(hs[layer])+row*hstride[layer]+head*capacity*257+offset*257;
 for(int i=threadIdx.x;i<count*257;i+=blockDim.x)dst[i]=src[(i/257)*rp+i%257];
}
__global__ void defer_publish_meta(const int* ids,const int* lens,int* pending,
 int* bank,int* age,int n,int p,int window,int capacity){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n && ids[i]>0){
  const int s=ids[i];
  const bool reset=age[s]>=window || pending[s]+p>capacity;
  pending[s]=(reset?0:pending[s])+lens[i];
  age[s]=(reset?0:age[s])+1;
  bank[s]^=1;
 }
}
__global__ void defer_flush_kernel(const int64_t* states,const int64_t* ss,
 const int64_t* histories,const int64_t* hs,const int* ids,const int* pending,
 const int* mapping,int heads,int capacity,int alt_rows){
 const int slot=ids[blockIdx.y];if(slot<=0)return;
 const int count=pending[slot];if(!count)return;
 const int row=mapping[slot];
 if(row<=0 || row>=alt_rows || count<0 || count>capacity){__trap();return;}
 const int layer=blockIdx.z/heads, head=blockIdx.z%heads;
 const int offset=(blockIdx.x*blockDim.x+threadIdx.x)*4;
 if(offset>=128*128)return;
 float* state=reinterpret_cast<float*>(states[layer])+slot*ss[layer]+head*128*128+offset;
 const float* records=reinterpret_cast<const float*>(histories[layer])+row*hs[layer]+head*capacity*257;
 const int v=offset>>7,k=offset&127;
 float4 h=ld_cs_f4(state);
 for(int t=0;t<count;++t){
  const float* r=records+t*257;const float c=r[v],d=r[256];
  h.x=fmaf(c,r[128+k],__fmul_rn(h.x,d));
  h.y=fmaf(c,r[129+k],__fmul_rn(h.y,d));
  h.z=fmaf(c,r[130+k],__fmul_rn(h.z,d));
  h.w=fmaf(c,r[131+k],__fmul_rn(h.w,d));
 }
 st_cs_f4(state,h);
}
__global__ void defer_clear(const int* ids,int* pending,int* age,int n){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n && ids[i]>0){pending[ids[i]]=0;age[ids[i]]=0;}
}
void defer_publish(torch::Tensor r0,torch::Tensor r1,torch::Tensor rs0,torch::Tensor rs1,
 torch::Tensor histories,torch::Tensor hs,torch::Tensor ids,torch::Tensor lens,
 torch::Tensor pending,torch::Tensor bank,torch::Tensor age,torch::Tensor mapping,
 int64_t heads,int64_t p,int64_t window,int64_t alt_rows,int64_t rh,int64_t rp){
 c10::cuda::CUDAGuard guard(pending.device());
 TORCH_CHECK(window>=2 && window<=3 && p>=1 && p<=9,"defer window/p contract");
 for(auto t:{r0,r1,rs0,rs1,histories,hs})TORCH_CHECK(t.device()==pending.device() && t.scalar_type()==at::kLong && t.is_contiguous() && t.numel()==r0.numel(),"defer pointer tables");
 for(auto t:{ids,lens,pending,bank,age,mapping})TORCH_CHECK(t.device()==pending.device() && t.scalar_type()==at::kInt && t.is_contiguous(),"defer metadata");
 TORCH_CHECK(ids.numel()<=lens.numel() && pending.numel()==bank.numel() && pending.numel()==age.numel() && pending.numel()==mapping.numel(),"defer dimensions");
 if(!ids.numel())return;
 auto stream=at::cuda::getCurrentCUDAStream().stream();
 defer_append<<<dim3(1,ids.numel(),r0.numel()*heads),256,0,stream>>>(r0.data_ptr<int64_t>(),r1.data_ptr<int64_t>(),rs0.data_ptr<int64_t>(),rs1.data_ptr<int64_t>(),histories.data_ptr<int64_t>(),hs.data_ptr<int64_t>(),ids.data_ptr<int>(),lens.data_ptr<int>(),pending.data_ptr<int>(),bank.data_ptr<int>(),age.data_ptr<int>(),mapping.data_ptr<int>(),ids.numel(),heads,p,window,window*p,alt_rows,rh,rp);
 // All layers/heads finish reading the old metadata BEFORE publication.
 defer_publish_meta<<<(ids.numel()+255)/256,256,0,stream>>>(ids.data_ptr<int>(),lens.data_ptr<int>(),pending.data_ptr<int>(),bank.data_ptr<int>(),age.data_ptr<int>(),ids.numel(),p,window,window*p);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void defer_flush(torch::Tensor states,torch::Tensor ss,torch::Tensor histories,
 torch::Tensor hs,torch::Tensor ids,torch::Tensor pending,torch::Tensor age,
 torch::Tensor mapping,int64_t heads,int64_t capacity,int64_t alt_rows,bool clear){
 c10::cuda::CUDAGuard guard(pending.device());
 for(auto t:{states,ss,histories,hs})TORCH_CHECK(t.device()==pending.device() && t.scalar_type()==at::kLong && t.is_contiguous() && t.numel()==states.numel(),"flush pointer tables");
 for(auto t:{ids,pending,age,mapping})TORCH_CHECK(t.device()==pending.device() && t.scalar_type()==at::kInt && t.is_contiguous(),"flush metadata");
 if(!ids.numel())return;auto stream=at::cuda::getCurrentCUDAStream().stream();
 defer_flush_kernel<<<dim3(8,ids.numel(),states.numel()*heads),512,0,stream>>>(states.data_ptr<int64_t>(),ss.data_ptr<int64_t>(),histories.data_ptr<int64_t>(),hs.data_ptr<int64_t>(),ids.data_ptr<int>(),pending.data_ptr<int>(),mapping.data_ptr<int>(),heads,capacity,alt_rows);
 if(clear)defer_clear<<<(ids.numel()+255)/256,256,0,stream>>>(ids.data_ptr<int>(),pending.data_ptr<int>(),age.data_ptr<int>(),ids.numel());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
