"""CPU-only audit of the actual hot-path host orchestration and masked jobs."""
import ast
from contextlib import ExitStack
import inspect
import os
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import torch
import numpy as np
from flashspec_qwen4 import sampler as fast

class Launch:
    def __init__(self,fn): self.fn=fn
    def __getitem__(self,grid): return self.fn

def params(n,k=20,p=.95,t=1.):
    return (torch.full((n,),k,dtype=torch.int32),torch.full((n,),p),torch.full((n,),t))

class SamplerGate(unittest.TestCase):
    def test_persistent_task_execution_zero_mixed_all(self):
        # Execute the generated host-language control flow against an instrumented
        # pointer model; checks first guard, virtual 2D coverage, and no access
        # to a normal row's payload. No Torch/GPU host transfer involved.
        class Ptr:
            def __init__(self,values,offset=0):self.values=values;self.offset=offset
            def __add__(self,n):return Ptr(self.values,self.offset+n)
        class TL:
            constexpr=int
            def __init__(self):self.pid=0;self.workers=2;self.reads=[]
            def load(self,p):
                self.reads.append((p.values,p.offset));return p.values[p.offset]
            def store(self,p,v):p.values[p.offset]=v
            def program_id(self,axis):assert axis==0;return self.pid
            def num_programs(self,axis):assert axis==0;return self.workers
        src="""def kernel(X,Y):
    row=tl.program_id(0)
    block=tl.program_id(1)
    if block==1:
        tl.store(Y+row*3+block,-1)
        return
    v=tl.load(X+row*3+block)
    tl.store(Y+row*3+block,v)
"""
        for bad in ([],[1],[0,1,2]):
            tl=TL();scope={"tl":tl}
            exec(fast._persistent_source(src,"tl.load(R6_COUNTS+R7_ROW)<0"),scope)
            counts=[-1 if r in bad else 1 for r in range(3)]
            data=list(range(9));out=[99]*9
            for worker in range(2):
                tl.pid=worker
                scope["kernel"](Ptr([]),Ptr(counts),Ptr([len(bad)]),Ptr([]),
                    Ptr(bad),Ptr([len(bad)]),3,Ptr(data),Ptr(out))
            expected=[(i if i%3!=1 else -1) if i//3 in bad else 99 for i in range(9)]
            self.assertEqual(out,expected)
            self.assertEqual(sorted(offset for values,offset in tl.reads if values is data),
                             [r*3+i for r in bad for i in (0,2)])

    def test_static_hotpath_sync(self):
        for fn in (fast.async_rejection,fast.masked_native_rejection,fast.fused_sparse_rejection):
            tree=ast.parse(inspect.getsource(fn))
            forbidden={"item","cpu","tolist","__bool__","synchronize","numpy"}
            calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
            self.assertFalse(forbidden.intersection(calls),fn.__name__)

    def test_real_orchestration_no_host_sync(self):
        # Actual async_rejection -> compact_async -> sparse_rejection ->
        # masked_native_rejection. Mock only GPU kernels/runtime.
        x=torch.arange(128).repeat(64,1).bfloat16()
        k,p,t=params(32)
        mapping=torch.arange(32).repeat_interleave(2)
        req=torch.arange(32)
        cu=torch.arange(0,65,2)
        tokens=torch.zeros(64,dtype=torch.long)
        pos=tokens.clone()
        local=torch.arange(64)%2
        seed=req.clone()
        pattern=[0]
        def sparse(*args, **kw):
            out,count=args[15:17]
            out.fill_(7);count.fill_(1)
            if pattern[0]==1:count[1]=-1
            if pattern[0]==2:count.fill_(-1)
        def mark(counts,req,slots,any_bad,cu,bad_req,bad_rows,*a,**kw):
            bad=counts<0
            slots[req]=bad
            req_ids=torch.arange(req.numel(),dtype=torch.int32)[bad]
            row_ids=torch.arange(mapping.numel(),dtype=torch.int32)[bad[mapping]]
            any_bad[0]=req_ids.numel();any_bad[1]=row_ids.numel()
            bad_req[:req_ids.numel()].copy_(req_ids)
            bad_rows[:row_ids.numel()].copy_(row_ids)
        def prepare(x,y,mapping,t,slots,any_bad,bad_rows,*a,**kw):
            # In GPU only flagged slots load/store. This CPU stand-in checks selection.
            y.copy_(torch.where(slots[mapping,None],x.float(),torch.zeros_like(x,dtype=torch.float32)))
        def merge(out,counts,backup,nbackup,*a,**kw):
            bad=counts<0
            out.copy_(torch.where(bad[:,None],backup,out))
            counts.copy_(torch.where(bad,nbackup,counts))
        def native(dense,draft,tokens,cu,pos,req,mapping,local,temp,seed,steps,*a,**kw):
            return tokens.new_full((req.numel(),steps+1),9),torch.full_like(req,2,dtype=torch.int32)
        tables=(torch.zeros(1),torch.zeros(1))
        top=SimpleNamespace(_TRITON_TABLE_CACHE={x.device:tables},_TRITON_BUFFER_CACHE={})
        fake_triton=SimpleNamespace(cdiv=lambda a,b:(a+b-1)//b,next_power_of_2=lambda n:1<<(n-1).bit_length())
        fake_flash=SimpleNamespace(top_k=lambda x,n,sorted:torch.topk(x,n,sorted=sorted))
        sync_calls=[]
        def forbid(name):
            def call(*a,**kw):
                sync_calls.append(name)
                raise AssertionError("host sync: "+name)
            return call
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules,{"triton":fake_triton,"flashinfer":fake_flash}))
            stack.enter_context(patch.object(fast,"_async_kernels",return_value=tuple(map(Launch,(lambda *a,**kw:None,mark,prepare,merge)))))
            stack.enter_context(patch.object(fast,"_kernels",return_value=(None,Launch(sparse))))
            stack.enter_context(patch.object(fast,"_masked_native",return_value=(native,{},Launch(lambda *a,**kw:None),top)))
            stack.enter_context(patch.object(torch.cuda,"get_device_properties",return_value=SimpleNamespace(multi_processor_count=188)))
            for name in ("item","cpu","tolist","__bool__"):
                stack.enter_context(patch.object(torch.Tensor,name,forbid(name)))
            # cpu_filter oracle uses NumPy conversions, not host-sync Tensor methods.
            observed=[]
            for mode in (0,1,2):
                pattern[0]=mode
                out,count=fast.async_rejection(x,k,p,t,mapping,local,None,None,tokens,cu,pos,req,seed,1,block=True)
                observed.append((mode,out,count))
        self.assertEqual(sync_calls,[])
        for mode,out,count in observed:
            expected=([1]*32 if mode==0 else [1,2]+[1]*30 if mode==1 else [2]*32)
            self.assertEqual(count.tolist(),expected)
            self.assertEqual(out[1,0].item(),7 if mode==0 else 9)
            self.assertEqual(out[0,0].item(),9 if mode==2 else 7)

    def test_production_hook_min_rows_and_async(self):
        base="vllm.v1.worker.gpu"
        modules={}
        def module(name):
            if name in modules:return modules[name]
            m=ModuleType(name);m.__path__=[];modules[name]=m
            parent,_,child=name.rpartition(".")
            if parent:setattr(module(parent),child,m)
            return m
        rs=module(base+".spec_decode.rejection_sampler")
        class Sampler:pass
        class RejectionSampler:
            def _verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                        idx_mapping, idx_mapping_np, expanded_idx_mapping,
                        expanded_local_pos, seq_lens_upper_bound_np):
                return "native",None,None
        class FakeCUDA(torch.Tensor):
            @property
            def is_cuda(self):return True
        rs.RejectionSampler=RejectionSampler
        s=Sampler();s.return_sampling_mask=False;s.get_logprobs_dims=lambda _:None;s.use_fp64_gumbel=False
        k,p,t=params(64)
        s.sampling_states=SimpleNamespace(**{n:SimpleNamespace(gpu=v) for n,v in
            (("top_k",k),("top_p",p),("temperature",t),("seeds",torch.arange(64)))})
        r=RejectionSampler();r.sampler=s;r.watermark_key=r.synthetic_conditional_rates=None
        r.fly_window_size=0;r.num_speculative_steps=7;r.use_block_verification=True
        def args(n):
            x=torch.zeros(n,128,dtype=torch.bfloat16).as_subclass(FakeCUDA)
            idx=torch.arange(n)
            return (x,None,idx,idx,torch.arange(n+1),idx,np.arange(n),idx,idx,np.arange(n))
        with patch.dict(sys.modules,modules),patch.dict(os.environ,{fast.FLAG:"1","Q35_FP8_ROUND6":"1",fast.MIN_ROWS:"32"}),patch.object(fast,"_eligible",return_value=True),patch.object(fast,"async_rejection",return_value=("sampled","counts")) as run:
            fast.install_fast_sampler()
            self.assertEqual(r._verify(*args(8))[0],"native")
            self.assertEqual(run.call_count,0)
            for n in (32,64):
                self.assertEqual(r._verify(*args(n))[1],"sampled")
            self.assertEqual(run.call_count,2)
