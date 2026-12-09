# SPDX-License-Identifier: Apache-2.0
"""Runtime-only production CUDA bitwise gate and 30-layer timing; CPU-safe import."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace
from . import gdn_defer as defer


def bitwise(actual,expected,label):
    import torch
    if actual.shape!=expected.shape or actual.dtype!=expected.dtype:
        raise AssertionError(label+': shape/dtype mismatch')
    if not torch.equal(actual.contiguous().view(torch.int32),expected.contiguous().view(torch.int32)):
        maximum=(actual.float()-expected.float()).abs().max().item()
        raise AssertionError(f'{label}: bits differ, max_abs={maximum}')


def reference_extension(w):
    import torch
    from torch.utils.cpp_extension import load
    source=(w.BASE/'csrc/gdn_recoverssm_lazy_ext.cu').read_text()
    source=w.substitute(source,{48:32})
    key=hashlib.sha256(source.encode()+torch.__version__.encode()).hexdigest()[:16]
    root=Path.home()/'.cache/flashspec-qwen4/q35_defer_reference'/key
    root.mkdir(parents=True,exist_ok=True);path=root/'reference.cu';path.write_text(source)
    return load(name='q35_defer_reference_'+key,sources=[str(path)],build_directory=str(root),
                extra_cflags=['-O3','-std=c++20'],
                extra_cuda_cflags=['-O3','-std=c++20','-arch=sm_120','--use_fast_math'])


def tables(tensors):
    import torch
    dev=tensors[0].device
    return (torch.tensor([x.data_ptr() for x in tensors],dtype=torch.int64,device=dev),
            torch.tensor([x.stride(0) for x in tensors],dtype=torch.int64,device=dev))


def context(c,p,layers,initial=None):
    import torch
    states=tuple(torch.randn(c+1,32,128,128,device='cuda')*.05 for _ in range(layers)) if initial is None else tuple(x.clone() for x in initial)
    records=tuple(torch.empty(c+1,32,p,257,device='cuda') for _ in states)
    sp,ss=tables(states);rp,rs=tables(records)
    return SimpleNamespace(checkpoints=states,replays=records,commit_lens=torch.zeros(c,dtype=torch.int32,device='cuda'),
        state_base_addrs=sp,state_block_strides=ss,replay_base_addrs=rp,replay_block_strides=rs)


def setup(c,p,layers=1):
    import torch
    from . import runtime as w
    ref=reference_extension(w)
    defer.prepare()
    r7,r11=w.recover_modules()
    Group=r11.Group
    Base=Group.__bases__[0] if defer.window()>1 else Group
    a=context(c,p,layers);b=context(c,p,layers,a.checkpoints)
    ga=Base(a,max_num_seqs=c);gb=Group(b,max_num_seqs=c)
    for g in (ga,gb):
        for slot in range(1,c+1):g.pool.bind(slot,slot)
    ids=torch.arange(1,c+1,dtype=torch.int32,device='cuda')
    cu=torch.arange(0,(c+1)*p,p,dtype=torch.int32,device='cuda')
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)*.1
    x=rand(c*p,8192);aa=rand(c*p,32);bb=rand(c*p,32)
    alog=torch.zeros(32,device='cuda');bias=rand(32);gate=rand(c*p,32,128);weight=rand(128)
    outa=tuple(torch.empty_like(gate) for _ in range(layers));outb=tuple(torch.empty_like(gate) for _ in range(layers))
    def call(g,outs,kernel):
        for i,state in enumerate(g.ctx.checkpoints):
            args=(x,aa,bb,alog,bias,ids[:,None],cu,state,g.ctx.replays[i],g.alternate[i],
                  g.pending,g.bank,g.slot_to_alt,gate,weight,outs[i],128**-.5,1e-6,'sigmoid')
            kernel.verify(*args)
    ext=w.extension() if defer.window()>1 else ref
    return SimpleNamespace(w=w,ref=ref,ext=ext,a=ga,b=gb,ids=ids,cu=cu,
        x=x,aa=aa,bb=bb,gate=gate,outa=outa,outb=outb,call=call,p=p,c=c)


def logical(g,raw,ids):
    c=g.ctx
    copies=tuple(x.clone() for x in c.checkpoints);sp,_=tables(copies)
    if hasattr(g,'histories'):g.flush_to(ids,states=sp,clear=False)
    else:raw.commit(sp,c.state_block_strides,c.replay_base_addrs,g.alt_ptrs,c.replay_block_strides,
        g.alt_strides,g.all_ids,g.pending,g.bank,g.slot_to_alt,g.alt_rows,c.replays[0].stride(1),c.replays[0].stride(2),True)
    return copies


def run_gate(out,wsize):
    import torch
    import vllm
    assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.device_count()==1
    assert 'bf151b7eb' in vllm.__version__
    torch.manual_seed(2100+wsize)
    rows=[]
    for graph_mode in (False,True):
        t=setup(64,8)
        # Exercise production commit plan capacity > live spec batch (R4 regression).
        lens=torch.full((256,),99,dtype=torch.int32,device='cuda');lens[:64].zero_()
        def candidate():t.call(t.b,t.outb,t.ext);t.b.publish(t.ids,lens)
        candidate();t.b.flush();t.b.pending.zero_();t.b.bank.zero_()
        if hasattr(t.b,'age'):t.b.age.zero_()
        for dst,src in zip(t.b.ctx.checkpoints,t.a.ctx.checkpoints):dst.copy_(src)
        graph=None
        if graph_mode:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):candidate()
            t.b.pending.zero_();t.b.bank.zero_();t.b.age.zero_()
        negatives=[]
        use_graph=graph is not None
        for step in range(20):
            for data in (t.x,t.aa,t.bb,t.gate):data.normal_(0,.1)
            counts=[8 if step in (0,2) else (0 if step in (3,4,5) else (0,1,2,4,7,8)[(i+step)%6]) for i in range(64)]
            lens[:64].copy_(torch.tensor(counts,device='cuda',dtype=torch.int32))
            # Reference uses the unmodified production W1 extension.
            t.call(t.a,t.outa,t.ref);t.a.publish(t.ids,lens)
            (graph.replay if use_graph else candidate)()
            bitwise(t.outb[0],t.outa[0],f'outputs W{wsize} step{step} graph{graph_mode}')
            expected=logical(t.a,t.ref,t.ids)[0]
            actual=logical(t.b,t.ref,t.ids)[0]
            bitwise(actual,expected,'materialized accepted state')
            if step==1:
                saved=t.b.pending.clone();t.b.pending[1]-=1
                try:bitwise(logical(t.b,t.ref,t.ids)[0],expected,'negative dropped token')
                except AssertionError:negatives.append('drop')
                else:raise RuntimeError('dropped token control accepted')
                t.b.pending.copy_(saved)
                history=t.b.histories[0];saved=history[1,:,:2].clone()
                history[1,:,0].copy_(saved[:,1]);history[1,:,1].copy_(saved[:,0])
                try:bitwise(logical(t.b,t.ref,t.ids)[0],expected,'negative reordered tokens')
                except AssertionError:negatives.append('reorder')
                else:raise RuntimeError('reorder control accepted')
                history[1,:,:2].copy_(saved)
            if step==8:
                # Exercise the exact selective-history path used by D1/R4A.
                selected=[1,3];keep=torch.ones_like(t.b.pending,dtype=torch.bool);keep[selected]=False
                before_base=t.b.ctx.checkpoints[0].clone();before_pending=t.b.pending.clone();before_age=t.b.age.clone()
                t.b.flush_selected_history(selected)
                for slot in selected:t.a.flush_slot(slot)
                bitwise(t.b.ctx.checkpoints[0][keep],before_base[keep],'selective flush unselected base')
                bitwise(t.b.pending[keep],before_pending[keep],'selective flush unselected pending')
                bitwise(t.b.age[keep],before_age[keep],'selective flush unselected age')
                if torch.count_nonzero(t.b.pending[selected]).item() or torch.count_nonzero(t.b.age[selected]).item():
                    raise RuntimeError('selective flush left pending/age')
                bitwise(logical(t.b,t.ref,t.ids)[0],logical(t.a,t.ref,t.ids)[0],'selective flush logical state')
            events={6:'prefill',10:'request_end_slot_reuse',12:'eager_flush',14:'graph_mode_change',16:'batch_change',18:'shutdown_flush'}
            if step in events:
                if step==10:
                    # Ownership release must flush BEFORE replacing the base.
                    t.a.pool.release(1);t.b.pool.release(1)
                    bitwise(t.b.ctx.checkpoints[0][1],t.a.ctx.checkpoints[0][1],'released slot')
                    replacement=torch.randn_like(t.a.ctx.checkpoints[0][1])*.05
                    for g in (t.a,t.b):g.ctx.checkpoints[0][1].copy_(replacement);g.pool.bind(1,1)
                else:
                    t.a.flush();t.b.flush();bitwise(t.b.ctx.checkpoints[0],t.a.ctx.checkpoints[0],events[step])
                    if step==12:use_graph=False
                    if step==14:use_graph=graph is not None
                    if step==16:
                        t.ids.copy_(t.ids.roll(1))
                        for row,slot in enumerate(t.ids.cpu().tolist(),1):
                            for g in (t.a,t.b):g.pool.bind(slot,row)
                    if step==6:
                        replacement=torch.randn_like(t.a.ctx.checkpoints[0])*.05
                        for g in (t.a,t.b):g.ctx.checkpoints[0].copy_(replacement)
            rows.append(dict(w=wsize,graph=graph_mode,step=step,max_abs=0.0,bitwise=True,event=events.get(step)))
        t.a.flush();t.b.flush();bitwise(t.b.ctx.checkpoints[0],t.a.ctx.checkpoints[0],'final flush')
        if negatives!=['drop','reorder']:raise RuntimeError('missing negative controls')
    receipt=dict(passed=True,digest=t.w.digest(),source_digest=t.w.digest(),geometry=t.w.GEOMETRY,
        torch=torch.__version__,reference=vllm.__version__,vllm=vllm.__version__,window=wsize,
        sequences=64,commit_lens_capacity=256,steps=20,negative_controls=['drop','reorder'],rows=rows,
        boundary_scope='synthetic lifecycle transitions with real production verify/replay; no full serving prefill or scheduler')
    Path(out).parent.mkdir(parents=True,exist_ok=True);Path(out).write_text(json.dumps(receipt,indent=2))
    return receipt
