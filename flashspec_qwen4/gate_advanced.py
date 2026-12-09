# SPDX-License-Identifier: Apache-2.0
"""GPU re-certification of frozen production plans; no copied receipt hashes."""
import json
import os
import statistics
from pathlib import Path
from .gate_common import setup,metrics,times,write
from . import cutlass_streamk as sk,ple_green_ctx as ple,hc_vec128 as hc,moe_tail as chain

def seeds(name):
    return json.loads((Path(__file__).parent/"configs"/(name+".json")).read_text())

def timings(fn,flush,x,repeats=5):
    import torch
    for _ in range(2):fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):y=fn()
    g.replay();torch.cuda.synchronize()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    results={}
    for mode in ("cold","warm"):
        values=[]
        for _ in range(repeats):
            if mode=="cold":
                flush.add_(1)
                # Hot X, cold W: read all X after L2 eviction, before event.
                x.sum(dtype=torch.float32)
            a.record();g.replay();b.record();b.synchronize()
            values.append(a.elapsed_time(b))
        results["ms_"+mode]=statistics.median(values)
    return results,y

def baseline_functions(x,w,r2_data,r6_data):
    from . import bf16_gemm as r2,streamk as r6
    native=lambda:x@w.T
    p2=r2.select(r2_data,x.shape[0],*w.shape)
    if p2["backend"]!="native":
        runner=r2.Runner(x,w,p2)
        base2=lambda:runner.run(x,w)
    else:base2=native
    p6=r6_data["plans"].get(sk.key(x.shape[0],*w.shape),{"backend":"native"})
    if p6["backend"]=="streamk":
        base6=lambda:r6.streamk(x,w,tuple(p6["config"]))
    elif p6["backend"]=="lt":
        matches=[c for c in r6.lt_choices(x,w) if c[1:]==p6["choice"][1:]]
        base6=(lambda:r6.lt(x,w,matches[0])) if matches else base2
    else:base6=base2
    return native,base2,base6,p2["backend"],p6["backend"]

def cutlass_gate(r2_cache,r6_cache,ms=None,base_only=False,repeats=5):
    import torch
    from . import bf16_gemm as r2,streamk as r6
    flush=setup();ext=sk.extension()
    os.environ.setdefault("Q35_FP8_CUTLASS_INCLUDE_DIR",str(sk.headers()[0]))
    r2_data=json.loads(Path(r2_cache).read_text());r6_data=json.loads(Path(r6_cache).read_text())
    if not (r2_data.get("passed") and r6_data.get("passed") and r2_data["fingerprint"]==r2.fingerprint()
            and r6_data["fingerprint"]==r6.fingerprint()):
        raise RuntimeError("R10 baseline cache/device/ABI mismatch")
    shapes=sk.SHAPES
    plans={};rows=[];arena_tested=set()
    def measure(m,n,k,tiles,origin):
        x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)*.125
        w=torch.randn(n,k,device="cuda",dtype=torch.bfloat16)*.125
        ref=x.float()@w.float().T
        native,b2,b6,name2,name6=baseline_functions(x,w,r2_data,r6_data)
        nt,_=timings(native,flush,x,repeats)
        b2t=nt if b2 is native else timings(b2,flush,x,repeats)[0]
        b6t=b2t if b6 is b2 else timings(b6,flush,x,repeats)[0]
        results=[]
        for tile in tiles:
            try:
                size=ext.workspace_size(m,n,k,tile,x.get_device())
                if size>256*1024**2:raise RuntimeError("tile workspace exceeds 256 MiB budget")
                ws=torch.empty(max(size,256),device=x.device,dtype=torch.uint8)
                # Dedicated output and workspace: no tensor allocation in captured candidate.
                out=x.new_empty((m,n))
                fn=lambda out=out,ws=ws,tile=tile:sk.run_out(x,w,out,ws,tile)
                eager=fn().clone()
                t,y=timings(fn,flush,x,repeats)
                a=metrics(y,ref);negative=not metrics(y+1,ref)["passed"]
                exact=torch.equal(eager.view(torch.int16),y.view(torch.int16))
                # Recompute with changed inputs, proving graph does not retain stale output.
                old=x.clone()
                try:
                    x.neg_()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):fn()
                    graph.replay();torch.cuda.synchronize()
                    changed=metrics(out,-ref)
                finally:x.copy_(old)
                graph.replay();torch.cuda.synchronize()
                exact &= torch.equal(eager.view(torch.int16),out.view(torch.int16))
                ok=bool(a["cosine"]>.99998 and a["rel_l2"]<.002 and changed["cosine"]>.99998
                        and changed["rel_l2"]<.002 and exact and negative
                        and t["ms_cold"]<min(nt["ms_cold"],b2t["ms_cold"],b6t["ms_cold"])*.995
                        and t["ms_warm"]<=min(nt["ms_warm"],b2t["ms_warm"],b6t["ms_warm"]))
                results.append(dict(tile=tile,name=sk.tile_name(tile),workspace_bytes=size,
                    **t,accuracy=a,changed_accuracy=changed,graph_bit_exact=bool(exact),negative_rejected=negative,passed=ok))
                del graph,ws,out
            except Exception as e:
                results.append(dict(tile=tile,name=sk.tile_name(tile),passed=False,error=repr(e)))
        winner=min((p for p in results if p["passed"]),key=lambda p:p["ms_cold"],default=None)
        key=sk.key(m,n,k)
        if winner and winner["tile"] not in arena_tested:
            tile=winner["tile"]
            arena=sk.Arena(winner["workspace_bytes"],2,x.device)
            out=x.new_empty((m,n))
            def arena_fn():
                ws=arena.acquire(x.device)
                if ws is None:raise RuntimeError("workspace slot unavailable")
                return sk.run_out(x,w,out,ws,tile)
            try:
                expected=arena_fn().clone()
                _,actual=timings(arena_fn,flush,x,2)
                if not torch.equal(expected.view(torch.int16),actual.view(torch.int16)):
                    raise RuntimeError("arena graph replay differs")
                arena_tested.add(tile)
            except Exception as exc:
                winner["passed"]=False;winner["arena_error"]=repr(exc);winner=None
        if winner:plans[key]=dict(tile=winner["tile"],passed=True,workspace_bytes=winner["workspace_bytes"])
        rows.append(dict(m=m,n=n,k=k,origin=origin,native=nt,r2=dict(backend=name2,**b2t),
            r6=dict(backend=name6,**b6t),candidates=results,winner=winner))
        print(key,winner["name"] if winner else "native",flush=True)
    for name,candidate in seeds("cutlass_plans")["plans"].items():
        m,n,k=map(int,name.split("x"))
        measure(m,n,k,(candidate["tile"],),"frozen_candidate_recertified")
    return dict(passed=bool(plans),fingerprint=sk.fingerprint(),baseline_hashes=sk.baseline_hashes(r2_cache,r6_cache),
                plans=plans,rows=rows,coverage=len(plans),requested_geometries=len(rows),arena_graph_tiles=sorted(arena_tested),
                scope="strict candidate graph replays, hot X cold W, FP32 and current R2/R6 baselines; intermediate M individually certified")

def ple_gate(repeats=7):
    import torch,triton
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    from vllm.models.qwen4_exp.common.ngram_embedding import _lookup_ple_embedding_from_pinned_kernel as native
    flush=setup();normal=torch.cuda.Stream()
    green,gctx,raw,actual=ple.create(torch,torch.device("cuda"),16)
    if actual!=16:raise RuntimeError(f"Green Context has {actual} SMs, expected 16")
    # Authentic pinned memory-UVA gather for both FP8 (128B) and BF16 (256B) PLE rows.
    rows=[]
    for rb in (128,256):
        host=torch.randint(0,256,(262144,rb),dtype=torch.uint8).pin_memory()
        uv=get_accelerator_view_from_cpu_tensor(host)
        for n in (4096,8192,12288,16384,20480):
            ids=torch.randint(0,host.shape[0],(n,),device="cuda",dtype=torch.long)
            ids[0]=-1;ids[1]=host.shape[0];ids[2]=0;ids[3]=host.shape[0]-1
            a=torch.empty(n,rb,device="cuda",dtype=torch.uint8);b=torch.empty_like(a)
            def lookup(out,uv_=uv,ids_=ids,rb_=rb,n_=n,hrows=host.shape[0]):
                native[(n_,)](uv_,ids_,out,rb_,0,hrows,BLOCK_D=rb_)
            x=torch.randn(n//16,2048,device="cuda",dtype=torch.bfloat16)
            ws=[torch.randn(12352,2048,device="cuda",dtype=torch.bfloat16)*.02 for _ in range(12)]
            def compute(x_=x,ws_=ws):
                for w in ws_:y=x_@w.T
                return y
            compute();torch.cuda.synchronize()
            dg=torch.cuda.CUDAGraph()
            with torch.cuda.graph(dg):y=compute()
            def joint(side,out,dg_=dg,lk=lookup):
                main=torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):lk(out)
                dg_.replay()
                main.wait_stream(side)
            lookup(a);torch.cuda.synchronize()
            expected=a.clone()
            for _ in range(2):
                joint(normal,a);joint(green,b)
            torch.cuda.synchronize()
            vals=[[],[]];exact=True
            for _ in range(repeats):
                ids[4:].random_(0,host.shape[0])
                for i,(side,out) in enumerate(((normal,a),(green,b))):
                    flush.add_(1)
                    t0,t1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    t0.record();joint(side,out);t1.record();t1.synchronize()
                    vals[i].append(t0.elapsed_time(t1))
                exact &= torch.equal(a,b) and not torch.equal(a,expected)
                exact &= bool((b[:2]==0).all().item())
            neg=b.clone();neg[-1,0]^=1
            negative=not torch.equal(a,neg)
            normal_ms,green_ms=map(statistics.median,vals)
            rows.append(dict(rows=n,row_bytes=rb,normal_joint_ms=normal_ms,green_joint_ms=green_ms,
                             bit_exact=bool(exact),negative_rejected=negative,
                             graph_replay=True,saved_ms=normal_ms-green_ms))
        del host,uv
    high=[r for r in rows if r["rows"]>=8192]
    passed=all(r["bit_exact"] and r["negative_rejected"] for r in rows) and sum(r["saved_ms"] for r in high)>0
    return dict(passed=bool(passed),fingerprint=ple.fingerprint(),certified_sms=16,row_bytes=256,
                certified_row_bytes=[128,256],rows=rows,
                scope="native pinned UVA lookup (128B FP8 & 256B BF16) with invalid/boundary IDs, fork/join, main CUDA Graph replay; true serving overlap remains E2E gate")

def bits(a,b):
    import torch
    return torch.equal(a.contiguous().view(torch.int16),b.contiguous().view(torch.int16))

def hc_gate(ms,repeats=7):
    import torch
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    flush=setup();hc.extension();rows=[];plans={}
    for m in ms:
        for n in (260,272):
            res=torch.randn(m,8192,device="cuda",dtype=torch.bfloat16)*.3
            block=torch.randn(m,2048,device="cuda",dtype=torch.bfloat16)*.3
            inj=torch.randn(m,272,device="cuda",dtype=torch.bfloat16)[:,:4]
            norm=torch.randn(8192,device="cuda",dtype=torch.bfloat16)*.1
            # 340.8 MB semantic Down weights; 80 distinct matrices, not one
            # repeatedly cached synthetic weight. Both paths use same hot X.
            weights=[torch.randn(n,8192,device="cuda",dtype=torch.bfloat16)*.02 for _ in range(80)]
            def norm_fn():return hc_combine_norm(res,block,inj,norm,1e-6,4)
            def one_native(w):
                r,x=norm_fn();lo,i=hc_down_silu(x,w,256,4);return r,x,lo,i
            def series(fn):return [fn(w) for w in weights]
            bt,bo=times(lambda:series(one_native),flush,repeats)
            _,xn=norm_fn()
            dt,_=times(lambda:[hc_down_silu(xn,w,256,4) for w in weights],flush,repeats)
            candidates=[]
            frozen=seeds("hc_vec128_plans")["plans"].get(f"{m}:{n}")
            for cfg in (() if frozen is None else (frozen["config"],)):
                for pdl in (frozen["pdl"],):
                    try:
                        attrs=hc.extension().attrs(cfg,pdl)
                        scratch=hc.Scratch(xn.device)
                        def run(x,w):
                            ws=scratch.acquire(x.device)
                            if ws is None:raise RuntimeError("HC scratch slot exhaustion")
                            return hc.run(x,w,ws,cfg,pdl)
                        def one(w):
                            r,x=norm_fn();lo,i=run(x,w);return r,x,lo,i
                        # Every output is validated independently after full Graph chain.
                        ct,co=times(lambda:series(one),flush,repeats)
                        down_t,_=times(lambda:[run(xn,w) for w in weights],flush,repeats)
                        res_exact=all(bits(a[0],b[0]) for a,b in zip(co,bo))
                        xn_exact=all(bits(a[1],b[1]) for a,b in zip(co,bo))
                        native_y=torch.cat([torch.cat((z[2],z[3]),dim=-1) for z in bo])
                        y=torch.cat([torch.cat((z[2],z[3]),dim=-1) for z in co])
                        acc=metrics(y,native_y.float())
                        ratio=float((y.view(torch.int16)==native_y.view(torch.int16)).float().mean())
                        # Native changes the reduction tree; report observed bits,
                        # require stringent numerical bound, not a false exact claim.
                        fp32=(co[0][1].float()@weights[0][:260].float().T).bfloat16().float()
                        a=fp32[:,:256]*.25
                        ref=torch.cat((a*torch.sigmoid(a),fp32[:,256:]),dim=-1)
                        score=metrics(torch.cat((co[0][2],co[0][3]),dim=-1),ref)
                        negative=not metrics(y+1,native_y.float())["passed"]
                        # Check last-arrival counters on every slot after replay.
                        reset=all(int(c.count_nonzero())==0 for _,c in scratch.buffers)
                        # Repeated graph with alternating data to reject stale output/counters.
                        x=xn.clone()
                        ws=scratch.acquire(x.device)
                        lo,i=hc.run(x,weights[0],ws,cfg,pdl)
                        expected=torch.cat((lo,i),dim=-1)
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):a,b=run(x,weights[0])
                        stable=True
                        for sign in (-1,1,-1,1):
                            x.copy_(xn*sign);g.replay();torch.cuda.synchronize()
                            actual=torch.cat((a,b),dim=-1)
                            baseline=hc_down_silu(x,weights[0],256,4)
                            check=metrics(actual,torch.cat(baseline,dim=-1).float())
                            stable &= check["cosine"]>.999998 and check["rel_l2"]<.002
                        stable &= bits(torch.cat((a,b),dim=-1),expected)
                        reset &= all(int(c.count_nonzero())==0 for _,c in scratch.buffers)
                        numerical=(acc["cosine"]>.999998 and acc["rel_l2"]<.002
                                   and score["cosine"]>.999998 and score["rel_l2"]<.002
                                   and acc["max_abs"]<=max(.002,.01*float(native_y.abs().max())))
                        passed=bool(res_exact and xn_exact and numerical and stable and reset and negative
                            and ct["ms_cold"]<bt["ms_cold"]*.98 and ct["ms_warm"]<bt["ms_warm"]*.98)
                        candidates.append(dict(config=cfg,pdl=pdl,timing=ct,down_80L=down_t,
                            kernel_resources=dict(registers_per_thread=attrs[0],smem_bytes=attrs[1],resident_ctas_per_sm=attrs[2],threads=attrs[3]),
                            residual_bit_exact=res_exact,xn_bit_exact=xn_exact,down_native_bit_fraction=ratio,
                            native_accuracy=acc,fp32_accuracy=score,graph_stable=bool(stable),
                            counters_reset=reset,negative_rejected=negative,passed=passed))
                    except Exception as e:candidates.append(dict(config=cfg,pdl=pdl,passed=False,error=repr(e)))
            winner=min((x for x in candidates if x["passed"]),key=lambda x:x["timing"]["ms_cold"],default=None)
            key=f"{m}:{n}"
            if winner:plans[key]=dict(config=winner["config"],pdl=winner["pdl"])
            rows.append(dict(key=key,native_80L=bt,native_down_80L=dt,candidates=candidates,winner=winner))
            print(key,plans.get(key),flush=True)
    return dict(passed=bool(plans),fingerprint=hc.fingerprint(),plans=plans,rows=rows,
        scope="80L native combine+norm kept; native TensorCore vs new CUDA MMA, FP32 tolerance, unchanged residual/xn exact; PDL independently timed")

def chain_gate(ms,repeats=7):
    import torch
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
    flush=setup();hc.extension();rows=[];plans={}
    for m in ms:
        route=[torch.randn(m,8,2048,device="cuda",dtype=torch.bfloat16)*.1 for _ in range(40)]
        weights=[torch.softmax(torch.randn(m,8,device="cuda"),dim=-1) for _ in route]
        ids=[torch.randint(0,256,(m,8),device="cuda",dtype=torch.int32) for _ in route]
        shared=[torch.randn(m,2048,device="cuda",dtype=torch.bfloat16)*.1 for _ in route]
        seed=[torch.randn_like(z) for z in shared]
        a=[z.clone() for z in seed];b=[z.clone() for z in seed]
        def native():
            out=[]
            for r,w,i,s,o in zip(route,weights,ids,shared,a):
                moe_fused_mul_sum(r,w,o,i);out.append(s+o)
            return out
        bt,bo=times(native,flush,repeats)
        candidates=[]
        frozen=seeds("moe_tail_plans")["plans"].get(str(m))
        for t in (() if frozen is None else (frozen[0],)):
            for pdl in (frozen[1],):
                cfg=(t,pdl)
                try:
                    def cand():return [chain.tail(r,w,i,s,o,cfg) for r,w,i,s,o in zip(route,weights,ids,shared,b)]
                    ct,co=times(cand,flush,repeats)
                    exact=all(bits(x,y) for x,y in zip(bo,co)) and all(bits(x,y) for x,y in zip(a,b))
                    # Negative control and invalid route test, including stale NaNs.
                    neg=co[0].clone();neg[0,0]+=1
                    negative=not bits(neg,bo[0])
                    savei=ids[0].clone();saver=route[0].clone()
                    try:
                        ids[0][0].fill_(-1);route[0][0].fill_(float("nan"))
                        if m>1:ids[0][1,::2]=-1;route[0][1,::2].fill_(float("nan"))
                        a[0].copy_(seed[0]);b[0].copy_(seed[0])
                        pa=native()[0];pb=cand()[0]
                        padding=bits(pa,pb) and bits(a[0],b[0])
                    finally:
                        ids[0].copy_(savei);route[0].copy_(saver)
                    # Restore native result after adversarial test.
                    bo=native()
                    passed=bool(exact and padding and negative and ct["ms_cold"]<bt["ms_cold"]*.98
                                and ct["ms_warm"]<bt["ms_warm"]*.98)
                    candidates.append(dict(config=list(cfg),bit_exact=exact,padding_exact=padding,
                        negative_rejected=negative,timing=ct,passed=passed))
                except Exception as e:candidates.append(dict(config=list(cfg),passed=False,error=repr(e)))
        winner=min((x for x in candidates if x["passed"]),key=lambda x:x["timing"]["ms_warm"],default=None)
        if winner:plans[str(m)]=winner["config"]
        rows.append(dict(m=m,native_40L=bt,candidates=candidates,winner=winner))
    return dict(passed=bool(plans),fingerprint=chain.fingerprint(),plans=plans,rows=rows,
                scope="actual native Humming weighted sum+add vs 128-bit CUDA tail, 40L, strict bit equality and Graph")


def hc_balanced_gate(repeats=7):
    """Certify only exact, observed low-M shapes; no extrapolation."""
    import torch
    import torch.nn.functional as F
    from . import hc_pad as pad
    flush=setup();rows=[];cert=[]
    for key in seeds("hc_balanced")["certified"]:
        m,n=map(int,key.split(":"))
        x=torch.randn(m,8192,device="cuda",dtype=torch.bfloat16)*.1
        ws=[torch.randn(n,8192,device="cuda",dtype=torch.bfloat16)*.02 for _ in range(80)]
        if n>260:
            for w in ws:w[260:].zero_()
        pads=[pad.pad_weight(w) for w in ws]
        bt,bo=times(lambda:[F.linear(x,w)[:,:260] for w in ws],flush,repeats)
        ct,co=times(lambda:[pad.pad_linear(x,w) for w in pads],flush,repeats)
        exact=all(bits(a,b) for a,b in zip(bo,co))
        neg=not bits(bo[-1],co[-1]+1)
        good=bool(exact and neg and ct["ms_cold"]<bt["ms_cold"] and ct["ms_warm"]<bt["ms_warm"])
        if good:cert.append(key)
        rows.append(dict(m=m,n=n,bit_exact=exact,negative_rejected=neg,native_80L=bt,padded_80L=ct,passed=good))
    return dict(passed=bool(cert),certified=cert,rows=rows,digest=pad.digest())

def balanced_humming_gate(repeats=7):
    import tempfile
    import importlib.metadata as md
    os.environ.update(VLLM_HUMMING_MOE_GEMM_TYPE="indexed",VLLM_HUMMING_USE_F16_ACCUM="0")
    os.environ.pop("VLLM_HUMMING_INPUT_QUANT_CONFIG",None)
    import torch
    from vllm.config import VllmConfig,set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.distributed import init_distributed_environment,initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from .gate import build
    from . import balanced_humming as h
    def forbidden(*a,**kw):raise RuntimeError("UE8M0 requantization forbidden")
    fp8_utils.requant_weight_ue8m0_inplace=forbidden
    flush=setup();cfg=VllmConfig();plans={};rows=[]
    frozen=seeds("humming_balanced")
    version=md.version("humming-kernels")
    if version!=frozen["humming_version"]:raise RuntimeError("Humming version drift")
    with tempfile.TemporaryDirectory() as tmp,set_current_vllm_config(cfg):
        init_distributed_environment(world_size=1,rank=0,distributed_init_method="file://"+tmp+"/init",local_rank=0,backend="nccl")
        initialize_model_parallel(1,1);init_workspace_manager(torch.device("cuda"))
        layer,kernel,(w1,w2,s1,s2)=build("humming")
        ex=kernel.fused_experts
        if type(ex) is not HummingIndexedExperts:raise RuntimeError("Expected indexed Humming")
        for key,plan in frozen["plans"].items():
            m=int(key)
            keys=[h.config_key(ex.humming_configs[n]) for n in ("w13","w2")]
            bases=[h.native_config(getattr(ex,n+"_tuning_config"),m*8) for n in ("w13","w2")]
            if keys!=plan["layer_keys"] or h.canonical(bases)!=h.canonical(plan["base"]):
                raise RuntimeError("Balanced Humming plan ABI drift")
            cases=[]
            for route in ("uniform","skew"):
                x=torch.randn(m,2048,device="cuda",dtype=torch.bfloat16)*.1
                scores=torch.randn(m,256,device="cuda")
                if route=="skew":scores[:,:128]+=3
                v,ids=scores.topk(8);ids=ids.int();weights=v.softmax(-1)
                ref=torch.zeros_like(x,dtype=torch.float32)
                for e in ids.unique().tolist():
                    rr,ss=torch.where(ids==e)
                    a=w1[e].float()*s1[e].repeat_interleave(128,0).repeat_interleave(128,1)
                    b=w2[e].float()*s2[e].repeat_interleave(128,0).repeat_interleave(128,1)
                    gate,up=(x[rr].float()@a.T).chunk(2,-1)
                    ref.index_add_(0,rr,((torch.nn.functional.silu(gate)*up)@b.T)*weights[rr,ss,None])
                def call(pair):
                    with set_forward_context(None,cfg,num_tokens=m),h.configured(ex,m,pair):
                        return kernel.apply(hidden_states=x,w1=layer.w13_weight,w2=layer.w2_weight,
                            topk_weights=weights,topk_ids=ids,activation=layer.activation,
                            global_num_experts=256,expert_map=None,apply_router_weight_on_input=False)
                bt,by=timings(lambda:call(None),flush,x,repeats)
                ct,cy=timings(lambda:call(plan["config"]),flush,x,repeats)
                a,b,vs=metrics(by,ref),metrics(cy,ref),metrics(cy,by.float())
                peak=float(ref.abs().max())
                good=(max(a["max_abs"],b["max_abs"])<=max(1e-6,.1*peak) and a["cosine"]>.9999 and a["rel_l2"]<.06 and b["cosine"]>.9999 and b["rel_l2"]<.06
                    and vs["cosine"]>.9999 and vs["rel_l2"]<.008 and metrics(cy*4,ref)["rel_l2"]>.06)
                if not good:raise RuntimeError("Balanced Humming accuracy gate failed")
                cases.append(dict(route=route,native=bt,candidate=ct,fp32=b,vs_native=vs,negative_rejected=True))
            win=all(c["candidate"]["ms_cold"]<c["native"]["ms_cold"]*1.01 for c in cases) and sum(c["candidate"]["ms_cold"] for c in cases)<sum(c["native"]["ms_cold"] for c in cases)*.99
            if win:plans[key]=plan
            rows.append(dict(m=m,cases=cases,selected=bool(win)))
    return dict(passed=True,digest=h.digest(),humming_version=version,backend="indexed",plans=plans,rows=rows,
                scope="full native indexed expert call (alignment + both GEMMs), FP32 and Graph; losing plan retains native")
