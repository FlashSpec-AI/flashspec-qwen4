# SPDX-License-Identifier: Apache-2.0
"""GPU-only replay of frozen plans; no shipped file is an activation receipt."""
import json
import os
import statistics
import sys
import subprocess
import tempfile
from pathlib import Path
from .gate_common import setup, metrics, times, write

def seeds(name):
    return json.loads((Path(__file__).parent/"configs"/(name+".json")).read_text())

def route_gate():
    import torch
    from . import moe_route as route
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm import _custom_ops as ops
    flush=setup();rows=[];plans={};passed=True
    def native(ids,block):
        return moe_align_block_size(ids,block,256,ignore_invalid_experts=True)
    def semantic(a,b,block):
        # Expert-block ordering, count and padding exact; inside each expert,
        # native atomicAdd makes route order unspecified. Compare full membership.
        sa,ea,na=a;sb,eb,nb=b
        if not torch.equal(ea,eb) or not torch.equal(na,nb):return False
        n=int(na.item())
        es=ea[:n//block].tolist()
        start=0
        while start<len(es):
            end=start+1
            while end<len(es) and es[end]==es[start]:end+=1
            if not torch.equal(sa[start*block:end*block].sort().values,sb[start*block:end*block].sort().values):return False
            start=end
        return torch.equal(sa[n:],sb[n:])
    def router(logits):
        m=logits.shape[0]
        weights=torch.empty((m,8),device='cuda',dtype=torch.float32)
        ids=torch.empty((m,8),device='cuda',dtype=torch.int32)
        src=torch.empty_like(ids)
        ops.topk_softmax(weights,ids,src,logits,True)
        return weights,ids
    for m in (1,2,4,8):
        logits=torch.randn(m,256,device='cuda',dtype=torch.bfloat16)
        for block in route.BLOCKS:
            checks=[]
            for ids in (router(logits)[1],torch.arange(8,device='cuda',dtype=torch.int32).expand(m,8).contiguous(),
                        torch.full((m,8),-1,device='cuda',dtype=torch.int32),
                        torch.zeros(m,8,device='cuda',dtype=torch.int64),
                        torch.randint(-1,257,(m,8),device='cuda',dtype=torch.int32)):
                ref=native(ids,block);candidate=route.run(ids,block)
                expected=route.oracle(ids.cpu().tolist(),block)
                oracle_ok=(candidate[0].tolist()==expected[0] and candidate[1].tolist()==expected[1]
                           and candidate[2].item()==expected[2])
                equivalent=semantic(ref,candidate,block)
                checks.append(dict(semantic_equal=equivalent,stable_oracle_equal=oracle_ok,
                                   raw_native_order_equal=torch.equal(ref[0],candidate[0])))
                passed &= equivalent and oracle_ok
            def chain(fn):
                for _ in range(40):
                    weights,ids=router(logits)
                    out=fn(ids,block)
                return weights,ids,*out
            b,bo=times(lambda:chain(native),flush)
            c,co=times(lambda:chain(route.run),flush)
            graph_ok=torch.equal(bo[0],co[0]) and torch.equal(bo[1],co[1]) and semantic(bo[2:],co[2:],block)
            passed &= graph_ok
            plans[f"{m}:{block}"]=graph_ok
            rows.append(dict(m=m,block=block,checks=checks,graph_exact=graph_ok,native_40L=b,candidate_40L=c,
                             saved_40L_ms=b['ms_warm']-c['ms_warm']))
    return dict(passed=bool(passed),digest=route.digest(),plans=plans,rows=rows,scope="native topk + 1 CTA align/count/sort (2 launches instead of 3)",
                limitation="native inactive tail/padded sentinel and expert mapping exact; atomic intra-expert order is not guaranteed")

def conv_gate():
    import torch
    from . import conv_small as conv
    flush=setup();rows=[];plans={};passed=True
    rawfn=conv.native()
    p=8
    w=torch.randn(8192,4,device='cuda',dtype=torch.bfloat16)*.2
    ids=torch.ones(1,device='cuda',dtype=torch.int32)
    for m in range(1,9):
        cu=torch.tensor([0,m],device='cuda',dtype=torch.int32)
        x=torch.randn(m,8192,device='cuda',dtype=torch.bfloat16)*.2
        tests=[]
        for cfg in [tuple(seeds('conv_small')['plans'][str(m)])]:
            ok=True
            for transpose in (False,True):
                init=(torch.randn(2,10,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2)
                      if transpose else torch.randn(2,8192,10,device='cuda',dtype=torch.bfloat16))
                a=init.clone();b=init.clone()
                for accept in (1,3,8):
                    lens=torch.full((1,),accept,device='cuda',dtype=torch.int32)
                    u,v=x.clone(),x.clone()
                    kw=dict(conv_state_indices=ids,num_accepted_tokens=lens,query_start_loc=cu,max_query_len=p,validate_data=False)
                    y=rawfn(u,a,w,None,'silu',**kw)
                    z=conv.run(v,b,w,None,'silu',config=cfg,**kw)
                    ok &= torch.equal(y.view(torch.int16),z.view(torch.int16)) and torch.equal(a.view(torch.int16),b.view(torch.int16))
            tests.append(dict(config=list(cfg),bit_exact=ok))
        weights=[torch.randn_like(w)*.2 for _ in range(30)]
        states=[torch.randn(2,10,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2) for _ in range(30)]
        lens=torch.ones(1,device='cuda',dtype=torch.int32)
        ys=[torch.empty_like(x) for _ in weights]
        def chain(fn):
            for ww,ss,yy in zip(weights,states,ys):
                fn(x,ss,ww,None,'silu',conv_state_indices=ids,num_accepted_tokens=lens,
                   query_start_loc=cu,max_query_len=p,validate_data=False,out=yy)
            return ys[-1]
        b,_=times(lambda:chain(rawfn),flush)
        for test in tests:
            cfg=tuple(test['config'])
            score,_=times(lambda:chain(lambda *a,**kw:conv.run(*a,config=cfg,**kw)),flush)
            test.update(score)
        viable=[a for a in tests if a['bit_exact']]
        passed &= bool(viable)
        best=min(viable,key=lambda z:z['ms_warm']) if viable else None
        plans[str(m)]=best['config'] if best else None
        rows.append(dict(m=m,native_30L=b,candidates=tests,winner=plans[str(m)]))
    # Actual W=2 RecoverSSM integration: same conv buffers and accepted prefixes,
    # original W1 reference vs production W2 replay/commit, including graph replay.
    os.environ['Q35_FP8_GDN_DEFER_W']='2'
    os.environ['Q35_FP8_GDN_SPLITV_FIX']='1'
    from .gdn_projection import prepare
    prepare()
    from .gate_w2 import setup as gdn_setup,logical,bitwise
    t=gdn_setup(1,8)
    state0=torch.randn(2,10,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2)
    ca=state0.clone();cb=state0.clone();raw=torch.empty_like(t.x);xx=torch.empty_like(raw)
    prev=torch.ones(1,device='cuda',dtype=torch.int32)
    lens=torch.ones_like(prev)
    cfg=tuple(plans.get('8') or conv.CONFIGS[0])
    kw=dict(conv_state_indices=t.ids,num_accepted_tokens=prev,query_start_loc=t.cu,max_query_len=8,validate_data=False)
    def baseline():
        xx.copy_(raw);t.x.copy_(rawfn(xx,ca,w,None,'silu',**kw))
        t.call(t.a,t.outa,t.ref);t.a.publish(t.ids,lens)
    def candidate():
        xx.copy_(raw);t.x.copy_(conv.run(xx,cb,w,None,'silu',config=cfg,**kw))
        t.call(t.b,t.outb,t.ext);t.b.publish(t.ids,lens)
    # JIT before capture, then restore state/metadata after warmup.
    raw.normal_(0,.1);candidate();t.b.flush()
    saved=tuple(v.clone() for v in t.a.ctx.checkpoints)
    for dst,src in zip(t.b.ctx.checkpoints,saved):dst.copy_(src)
    for value in (t.b.pending,t.b.bank,t.b.age):value.zero_()
    cb.copy_(state0)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):candidate()
    for dst,src in zip(t.b.ctx.checkpoints,saved):dst.copy_(src)
    for value in (t.b.pending,t.b.bank,t.b.age):value.zero_()
    cb.copy_(state0)
    for step,accepted in enumerate((1,3,8,2,7,1,4,8)):
        raw.normal_(0,.1);lens.fill_(accepted)
        baseline();graph.replay()
        bitwise(t.outa[0],t.outb[0],f"GDN output step {step}")
        assert torch.equal(ca.view(torch.int16),cb.view(torch.int16))
        bitwise(logical(t.a,t.ref,t.ids)[0],logical(t.b,t.ref,t.ids)[0],f"W2 logical state step {step}")
        prev.copy_(lens)
    t.b.flush()
    del graph,t
    t=gdn_setup(1,8,30)
    gg=t.b
    lens=torch.full((1,),3,device='cuda',dtype=torch.int32)
    conv_weights=[torch.randn(8192,4,device='cuda',dtype=torch.bfloat16)*.2 for _ in range(30)]
    conv_states=[torch.randn(2,10,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2) for _ in range(30)]
    raw=torch.randn_like(t.x)*.1
    post=torch.empty_like(raw)
    alog=torch.zeros(32,device='cuda')
    bias=torch.randn(32,device='cuda',dtype=torch.bfloat16)*.1
    norm=torch.randn(128,device='cuda',dtype=torch.bfloat16)*.1
    def step_pair(fn):
        for _ in range(2):  # W=2 full cycle, not favorable phase only
            for i,(ww,ss,state) in enumerate(zip(conv_weights,conv_states,gg.ctx.checkpoints)):
                fn(raw,ss,ww,None,'silu',conv_state_indices=t.ids,num_accepted_tokens=lens,
                   query_start_loc=t.cu,max_query_len=8,validate_data=False,out=post)
                t.ext.verify(post,t.aa,t.bb,alog,bias,t.ids[:,None],t.cu,state,
                    gg.ctx.replays[i],gg.alternate[i],gg.pending,gg.bank,gg.slot_to_alt,
                    t.gate,norm,t.outb[i],128**-.5,1e-6,'sigmoid')
            gg.publish(t.ids,lens)
        return t.outb[-1]
    base_pair,_=times(lambda:step_pair(rawfn),flush)
    gg.flush()
    opt_pair,_=times(lambda:step_pair(lambda *a,**kw:conv.run(*a,config=cfg,**kw)),flush)
    gg.flush()
    full=dict(native_W2_30L={k:v/2 for k,v in base_pair.items()},
              candidate_W2_30L={k:v/2 for k,v in opt_pair.items()},config=list(cfg))
    return dict(passed=bool(passed),digest=conv.digest(),plans=plans,rows=rows,w2_graph_bit_exact=True,full_m8=full,
                blocker=conv.BLOCKER,scope="conv retile only, unchanged GDN verify; 30 distinct conv states and W buffers")

def moe_gate():
    import torch
    from vllm import _custom_ops as ops
    from . import moe_epilogue as m
    flush=setup();rows=[];passed=True;cert=[]
    for n in (128,256,280,320,384,448,512,576,640,704,768,832,896,976,1024,1152,1280):
        routes=torch.randn(n,8,2048,device='cuda',dtype=torch.bfloat16)*.1
        shared=torch.randn(n,2048,device='cuda',dtype=torch.bfloat16)*.1
        def base():
            out=torch.empty_like(shared);ops.moe_sum(routes,out);return shared+out
        b,y=times(base,flush)
        c,z=times(lambda:m.run(routes,shared),flush)
        same=torch.equal(y.view(torch.int16),z.view(torch.int16))
        ref=m.reference(routes,shared)
        passed &= same and torch.equal(z,ref)
        if same and n in seeds("moe_epilogue")["certified_m"]:cert.append(n)
        # Warm route buffers (GEMM2 producer just wrote), scale layer cost to 40L.
        rows.append(dict(m=n,bit_exact=same,baseline=b,candidate=c,
                       saved_40L_warm_ms=(b['ms_warm']-c['ms_warm'])*40))
    return dict(passed=bool(passed and cert),digest=m.digest(),certified_m=cert,rows=rows,
                scope="already-weighted BF16 route rows, native sum BF16 boundary + shared output add; no quantization changes")

def overlap_once(sms,geometries=((64,8),(256,5))):
    import torch,triton
    from .async_commit import ForkJoin,digest
    from .runtime import extension
    from .gdn_projection import prepare
    prepare()
    from . import runtime as w
    flush=setup();ext=extension()
    r7,_=w.recover_modules();r7.upstream_modules()
    from vllm.model_executor.layers.mamba.gdn import recoverssm_gdn as rec
    compact=rec.compact_conv_state_kernel
    rows=[];passed=True
    def table(v):return torch.tensor(v,device='cuda',dtype=torch.int64)
    def ptr(ts):return table([t.data_ptr() for t in ts])
    for c,p in geometries:
        layers=30;heads=32;slots=c+1;hist=3
        shape=(slots,heads,p,257)
        a=[torch.randint(-100,100,shape,device='cuda',dtype=torch.int32) for _ in range(layers)]
        b=[torch.randint(-100,100,shape,device='cuda',dtype=torch.int32) for _ in range(layers)]
        conv0=[torch.randn(slots,p+hist-1,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2) for _ in range(layers)]
        ids=torch.arange(1,slots,device='cuda',dtype=torch.int32)
        lens=torch.full((c,),min(3,p),device='cuda',dtype=torch.int32)
        mapping=torch.arange(slots,device='cuda',dtype=torch.int32)
        dead=torch.zeros_like(ids)
        def arm():
            h=[torch.zeros(slots,heads,2*p,257,device='cuda',dtype=torch.int32) for _ in a]
            conv=[x.clone() for x in conv0]
            pending,bank,age=[torch.zeros(slots,device='cuda',dtype=torch.int32) for _ in range(3)]
            ap=(ptr(a),ptr(b),table([x.stride(0) for x in a]),table([x.stride(0) for x in b]),
                ptr(h),table([x.stride(0) for x in h]),ids,lens,pending,bank,age,mapping,
                heads,p,2,slots,a[0].stride(1),257)
            cp=(conv[0],ptr(conv),table([x.stride(0) for x in conv]),table([x.stride(1) for x in conv]),
                table([x.stride(2) for x in conv]),ids,lens,ids,dead,dead,0,8192,hist,1)
            def commit():
                compact[(32,c,layers)](*cp,BLOCK_D=256,BLOCK_HISTORY=4,ALIGN_MODE=False,num_warps=4)
                ext.defer_publish(*ap)
            return commit,h+conv+[pending,bank,age]
        base,buf0=arm();opt,buf1=arm()
        fj=ForkJoin(torch.device('cuda'), green_ctx_sms=sms)
        if fj.green_ctx_sms != sms: raise RuntimeError('Green Context SM count drift')
        # Draft compute proxy uses a real independent BF16 graph. It does not
        # claim to reproduce complete DFlash2 attention/weight traffic.
        x=torch.randn(c*(8 if c==16 else 4),2048,device='cuda',dtype=torch.bfloat16)*.1
        ws=[torch.randn(8192,2048,device='cuda',dtype=torch.bfloat16)*.01 for _ in range(12)]
        def draft():
            for ww in ws:y=x@ww.T
            return y
        draft();torch.cuda.synchronize()
        dg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(dg):dy=draft()
        def seq():
            base();dg.replay()
        def par():
            fj.launch(opt);dg.replay();fj.join()
        vals=[[],[]]
        for step in range(6):
            lens.fill_(1+step%min(p,3))
            for i,fn in enumerate((seq,par)):
                flush.zero_()
                aa,bb=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                aa.record();fn();bb.record();bb.synchronize();vals[i].append(aa.elapsed_time(bb))
            equal=all(torch.equal(xx,yy) for xx,yy in zip(buf0,buf1))
            passed &= equal
        rows.append(dict(c=c,p=p,layers=layers,bit_exact=equal,serial_ms=statistics.median(vals[0]),
             parallel_ms=statistics.median(vals[1]),green_ctx_sms=fj.green_ctx_sms,side_launches=fj.launches,joins=fj.joins))
        # Drop closures before allocating the next working set.
        dg=dy=ws=x=buf0=buf1=base=opt=a=b=conv0=None
    return dict(passed=bool(passed),digest=digest(),rows=rows,scope="exact native append + compact kernels with isolated BF16 draft graph proxy; serving prefill/decode Tier0 still required")

def build(name, corrupt=False):
    import torch
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
    from vllm.model_executor.layers.fused_moe.oracle import fp8 as n
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Static128BlockSym, kFp8Dynamic128Sym
    cfg = FusedMoEConfig(num_experts=256, experts_per_token=8, hidden_dim=2048,
        intermediate_size=512, num_local_experts=256, num_logical_experts=256,
        activation=MoEActivation.SILU, device='cuda',
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16, routing_method=RoutingMethodType.TopK, max_num_tokens=1280)
    backend = n.Fp8MoeBackend[name.split('_')[0].upper()]
    cls, rejected = n.Fp8MoEKernelOracle(cfg, kFp8Static128BlockSym, kFp8Dynamic128Sym).try_backend(backend)
    if cls is None: raise RuntimeError(f'unsupported: {rejected}')
    gen = torch.Generator(device='cuda').manual_seed(42)
    w1 = (torch.randn((256,1024,2048),device='cuda',generator=gen)*.5).to(torch.float8_e4m3fn)
    w2 = (torch.randn((256,2048,512),device='cuda',generator=gen)*.5).to(torch.float8_e4m3fn)
    s1 = torch.rand((256,8,16),device='cuda',generator=gen)*.03+.01
    s2 = torch.rand((256,16,4),device='cuda',generator=gen)*.03+.01
    canonical = (w1.clone(), w2.clone(), s1.clone(), s2.clone())
    if corrupt: s1.mul_(4); s2.mul_(4)
    # Real type required by make_fp8_moe_quant_config(HUMMING); skip model ctor.
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config=cfg
    layer.weight_block_size=[128,128]
    layer.params_dtype=layer.orig_dtype=torch.bfloat16
    layer.layer_name='micro.experts'
    layer.activation=MoEActivation.SILU
    layer.num_experts=layer.local_num_experts=256
    layer.hidden_size=2048
    layer.intermediate_size_per_partition=512
    layer.ep_size=1
    layer.ep_rank=0
    layer.apply_router_weight_on_input=False
    attrs=('w13_weight','w2_weight','w13_weight_scale_inv','w2_weight_scale_inv')
    for attr,t in zip(attrs,(w1,w2,s1,s2)):
        setattr(layer,attr,torch.nn.Parameter(t,requires_grad=False))
    tensors=n.convert_to_fp8_moe_kernel_format(backend,layer,w1,w2,s1,s2,None,None)
    for attr,t in zip(attrs,tensors):
        setattr(layer,attr,torch.nn.Parameter(t,requires_grad=False))
    quant=n.make_fp8_moe_quant_config(backend,tensors[2],tensors[3],None,None,block_shape=[128,128],layer=layer)
    kernel=n.make_fp8_moe_kernel(quant,cfg,cls,backend)
    kernel.fused_experts.process_weights_after_loading(layer)
    return layer,kernel,canonical

def bits(a,b):
    import torch
    dt=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(dt),b.contiguous().view(dt))

def humming_gate():
    import random
    import torch
    import importlib.metadata as md
    from vllm.config import VllmConfig,set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.distributed import init_distributed_environment,initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts)
    from . import humming_c1 as h
    flush=setup()
    gemm_type="indexed"
    os.environ.update(VLLM_HUMMING_MOE_GEMM_TYPE=gemm_type,VLLM_HUMMING_USE_F16_ACCUM="0",
                      VLLM_USE_DEEP_GEMM="0",VLLM_MOE_USE_DEEP_GEMM="0")
    os.environ.pop("VLLM_HUMMING_INPUT_QUANT_CONFIG",None)
    cfg=VllmConfig()
    rows=[];plans={}
    with tempfile.TemporaryDirectory() as tmp,set_current_vllm_config(cfg),set_forward_context(None,cfg):
        init_distributed_environment(world_size=1,rank=0,distributed_init_method="file://"+tmp+"/init",local_rank=0,backend="nccl")
        initialize_model_parallel(1,1);init_workspace_manager(torch.device("cuda"))
        from vllm.model_executor.layers.quantization.utils import fp8_utils
        def forbidden(*a,**kw):raise RuntimeError("forbidden UE8M0 requant")
        fp8_utils.requant_weight_ue8m0_inplace=forbidden
        layer,kernel,canonical=build("humming")
        ex=kernel.fused_experts
        expected_cls=HummingIndexedExperts
        if type(ex) is not expected_cls:raise RuntimeError(f"expected {expected_cls.__name__}, got {type(ex).__name__}")
        for name,(n,k) in h.SHAPES.items():
            wc,sc=(canonical[0],canonical[2]) if name=="w13" else (canonical[1],canonical[3])
            lc=ex.humming_configs[name];ck=h.config_key(lc)
            weight=getattr(layer,name+"_weight")
            for m in range(1,9):
                expanded=m*8
                base=h.native_config(getattr(ex,name+"_tuning_config"),expanded)
                frozen=seeds("humming_indexed")["plans"].get(h.key(name,m))
                if frozen is None: continue
                if h.canonical(base)!=h.canonical(frozen["base"]) or ck!=frozen["layer_key"]:
                    raise RuntimeError("Humming frozen plan ABI drift")
                cases=[]
                # Candidate configs are independent of U, so require all routes (U=37, 48, 57).
                for u in sorted(set((min(37,expanded),min(48,expanded),min(57,expanded)))):
                    rng=random.Random(42+m+u)
                    experts=rng.sample(range(256),u)
                    pool=list(experts)
                    while len(pool)<expanded:pool.append(rng.choice(experts))
                    rng.shuffle(pool)
                    topk_ids=torch.tensor(pool,device="cuda",dtype=torch.int32).view(m,8)
                    kw1,kw2,_=ex.prepare_humming_moe_kwargs(topk_ids=topk_ids,expert_map=None,expert_tokens_meta=None)
                    kw_base=kw1 if name=="w13" else kw2
                    x=torch.randn(m if name=="w13" else expanded,k,device="cuda",dtype=torch.bfloat16)*.1
                    def call(config,kw_b=kw_base,inp=x):
                        y=torch.empty(expanded,n,device="cuda",dtype=torch.bfloat16)
                        return ex.humming_forward(name,inputs=inp,weight=weight,input_scale=None,outputs=y,
                                **{**kw_b,"tuning_config":json.dumps([[0,expanded,config]])})
                    ref=torch.empty(expanded,n,device="cuda",dtype=torch.float32)
                    flat_ids=topk_ids.view(-1).tolist()
                    for row_i,e in enumerate(flat_ids):
                        w=wc[e].float()*sc[e].repeat_interleave(128,0).repeat_interleave(128,1)
                        inp_row=x[row_i//8] if name=="w13" else x[row_i]
                        ref[row_i]=inp_row.float()@w.T
                    bt,by=times(lambda:call(base),flush,repeats=15)
                    base_acc=metrics(by,ref)
                    cr=[]
                    for label,candidate in [(frozen["label"],frozen["config"])]:
                        if label=="native":continue
                        try:
                            ct,y=times(lambda:call(candidate),flush,repeats=15)
                            acc=metrics(y,ref);vs=metrics(y,by.float())
                            passed=base_acc["passed"] and acc["passed"] and vs["passed"]
                            cr.append(dict(label=label,config=candidate,passed=passed,bit_exact=bits(y,by),
                                           accuracy=acc,native_accuracy=vs,**ct))
                        except Exception as e:cr.append(dict(label=label,passed=False,error=repr(e)))
                    cases.append(dict(u=u,native=bt,native_accuracy=base_acc,candidates=cr))
                labels={r["label"] for c in cases for r in c["candidates"]}
                viable=[]
                for label in labels:
                    rs=[next((r for r in c["candidates"] if r["label"]==label),None) for c in cases]
                    if all(r and r["passed"] for r,c in zip(rs,cases)):
                        viable.append((sum(r["ms_cold"] for r in rs),label,rs[0]["config"]))
                winner=min(viable) if viable else None
                if winner:plans[h.key(name,m)]=dict(layer_key=ck,base=base,config=winner[2],label=winner[1])
                rows.append(dict(sublayer=name,m=m,cases=cases,winner=winner[1] if winner else None))
    return dict(passed=set(plans)==set(seeds("humming_indexed")["plans"]),digest=h.digest(),gemm_type=gemm_type,humming_version=md.version("humming-kernels"),plans=plans,rows=rows,
                scope=f"actual {gemm_type} W8A16 transformed FP8 weights, BF16 inputs/output, both U=min(37/57,M*8), native+canonical FP32 metrics; Graph cold/warm")

def overlap_gate():
    from .async_commit import digest
    results={str(sms):overlap_once(sms) for sms in (64,80)}
    return dict(passed=all(r["passed"] for r in results.values()),digest=digest(),
                certified_sms=[int(k) for k,v in results.items() if v["passed"]],results=results)

def overlap_balanced_gate():
    result=overlap_once(48,((16,8),))
    result["passed"]=result["passed"] and all(r["parallel_ms"]<r["serial_ms"] for r in result["rows"])
    return dict(result,certified_sms=[48] if result["passed"] else [],min_reqs=16)

def gemm_gate(stream=False,plans=None,balanced=False):
    import torch
    from . import bf16_gemm as bf, streamk as sk
    module=sk if stream else bf
    flush=setup()
    if plans is None:plans=seeds("streamk_plans" if stream else "bf16_plans")["plans"]
    results={};rows=[]
    for shape,p in plans.items():
        m,n,k=map(int,shape.split("x"))
        x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)*.1
        w=torch.randn(n,k,device="cuda",dtype=torch.bfloat16)*.1
        native=lambda: x@w.T
        if p["backend"]=="native":
            results[shape]=dict(backend="native",passed=True,faster_than_native=False)
            continue
        if stream:
            if p["backend"]=="streamk":fn=lambda:sk.streamk(x,w,tuple(p["config"]))
            else:
                matches=[c for c in sk.lt_choices(x,w) if c[1:]==p["choice"][1:]]
                if not matches:raise RuntimeError(f"Unresolved Lt plan {shape}")
                fn=lambda:sk.lt(x,w,matches[0])
        else:
            r=bf.Runner(x,w,p)
            if p["backend"]=="lt" and r.algo<0: raise RuntimeError(f"Unresolved Lt plan {shape}")
            fn=lambda:r.run(x,w)
        if balanced:
            from .gate_advanced import timings
            bt,by=timings(native,flush,x);ct,y=timings(fn,flush,x)
        else:bt,by=times(native,flush);ct,y=times(fn,flush)
        ref=x.float()@w.float().T
        acc=metrics(y,ref);vs=metrics(y,by.float())
        if not (acc["passed"] and vs["passed"] and not metrics(y+1,ref)["passed"]):
            raise RuntimeError(f"GEMM accuracy or negative control failed: {shape}")
        faster=ct["ms_cold"]<bt["ms_cold"]
        results[shape]=dict(p,passed=True,faster_than_native=faster,graph_passed=True,negative_rejected=True)
        if stream and not faster:
            results[shape]=dict(backend="native")
        rows.append(dict(shape=shape,native=bt,candidate=ct,accuracy=acc,native_error=vs))
    return dict(passed=True,fingerprint=module.fingerprint(),plans=results,rows=rows)

def balanced_bf16_gate(base_path):
    from . import bf16_gemm as bf
    base=json.loads(Path(base_path).read_text())
    if base.get("passed") is not True or base.get("fingerprint")!=bf.fingerprint():
        raise RuntimeError("Balanced BF16 requires fresh common GPU receipt")
    frozen=seeds("balanced_round14")
    dense=gemm_gate(plans=frozen["bf16_plans"],balanced=True)
    hc=gemm_gate(plans=frozen["hc_up_plans"],balanced=True)
    # Failed timing never replaces the common measured plan; HC Up dispatches
    # only exact certified M and leaves non-winning rows on the upstream path.
    plans=dict(base["plans"])
    plans.update({k:v for k,v in dense["plans"].items() if v.get("faster_than_native")})
    return dict(passed=True,fingerprint=bf.fingerprint(),plans=plans,
                hc_up_plans={k:v for k,v in hc["plans"].items() if v.get("faster_than_native")},
                rows=base.get("rows",[])+dense["rows"],hc_up_rows=hc["rows"])


def shared_gate():
    import torch
    from . import shared_gate as sg
    from .shared_gate_triton import project
    flush=setup();rows=[]
    for m in (1,4,8,16,32,64,256,1280):
        shared=torch.randn(m,2048,device="cuda",dtype=torch.bfloat16)
        logits=torch.randn(m,1,device="cuda",dtype=torch.bfloat16)*4
        native=lambda:torch.sigmoid(logits)*shared
        fused=lambda:sg.fused(shared,logits)
        b,y=times(native,flush);c,z=times(fused,flush)
        assert torch.equal(y.view(torch.int16),z.view(torch.int16))
        assert not torch.equal(sg.fused(shared,-logits),y)
        projected=None
        if m<=32:
            x=torch.randn_like(shared);w=torch.randn(1,2048,device="cuda",dtype=torch.bfloat16)*.02
            bt,y=times(lambda:torch.sigmoid(torch.nn.functional.linear(x,w))*shared,flush)
            ct,z=times(lambda:project(shared,x,w),flush)
            assert torch.equal(y.view(torch.int16),z.view(torch.int16))
            assert not torch.equal(project(shared,x,-w),y)
            projected=dict(graph_passed=True,negative_rejected=True,max_bf16_ulp=0,native=bt,candidate=ct)
        rows.append(dict(m=m,projected=projected,native=b,candidate=c))
    return dict(passed=True,digest=sg.digest(),rows=rows)

COMMON=("gdn_w2","bf16","shared_gate")
LOW=("humming","moe_route","conv","hc_vec128","c1_pdl_chain")
HIGH=("streamk","overlap","moe_epilogue","cutlass_streamk","ple_green_ctx")
BALANCED=("bf16_balanced","overlap_balanced","hc_balanced","humming_balanced")
def rebuild(directory,only="all"):
    from .cli import child_env
    directory=Path(directory).expanduser().resolve()
    directory.mkdir(parents=True,exist_ok=True)
    checks={"all":COMMON+LOW+HIGH+BALANCED,"common":COMMON,"low-latency":COMMON+LOW,
            "high-throughput":COMMON+HIGH,"balanced":COMMON+BALANCED,"c16":COMMON+BALANCED}[only]
    env=child_env(dict(VLLM_USE_DEEP_GEMM="0",VLLM_MOE_USE_DEEP_GEMM="0",
        Q35_FP8_GDN_DEFER_W="2",Q35_FP8_GDN_SPLITV_FIX="1",Q35_FP8_FUSE_GDN_INPROJ="1",
        PYTHONPATH=str(Path(__file__).parent.parent)))
    for name in checks:
        path=directory/(name+".json")
        path.unlink(missing_ok=True)
        subprocess.run([sys.executable,"-m","flashspec_qwen4.gate",name,str(path)],env=env,check=True)
        if json.loads(path.read_text()).get("passed") is not True:
            raise RuntimeError(f"GPU gate failed: {name}")
    print(f"GPU receipts rebuilt: {directory}")

def main():
    import torch
    name,path=sys.argv[1:]
    setup()
    with torch.inference_mode():
        if name=="gdn_w2":
            from .gdn_projection import prepare
            from .gate_w2 import run_gate
            prepare()
            run_gate(path,2)
            return
        from . import gate_advanced as adv
        f={"cutlass_streamk":lambda:adv.cutlass_gate(Path(path).parent/"bf16.json",Path(path).parent/"streamk.json"),
           "ple_green_ctx":adv.ple_gate,"hc_vec128":lambda:adv.hc_gate(range(5,9)),
           "c1_pdl_chain":lambda:adv.chain_gate(range(1,9)),
           "overlap_balanced":overlap_balanced_gate,"hc_balanced":adv.hc_balanced_gate,"humming_balanced":adv.balanced_humming_gate,
           "bf16":gemm_gate,"bf16_balanced":lambda:balanced_bf16_gate(Path(path).parent/"bf16.json"),"streamk":lambda:gemm_gate(True),"shared_gate":shared_gate,
           "humming":humming_gate,"moe_route":route_gate,"conv":conv_gate,
           "overlap":overlap_gate,"moe_epilogue":moe_gate}[name]
        write(path,f())

if __name__=="__main__":
    main()
