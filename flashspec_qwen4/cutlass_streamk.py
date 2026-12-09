# SPDX-License-Identifier: Apache-2.0
"""Certified CUTLASS 2.x Stream-K layer above R2/R6. CPU-safe import."""
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock,get_ident

FLAG="Q35_FP8_R11B_CUTLASS_STREAMK"
CACHE="Q35_FP8_R11B_CUTLASS_CACHE"
SHAPES=((12352,2048),(2048,4096),(9856,2048))
MS=(256,280,320,384,448,512,576,640,704,768,832,896,976,1024,1152,1280)
ALL_MS=tuple(range(256,1281,8))
TILES=((128,256,32,4),(128,128,64,3),(128,128,32,3),(256,128,32,3),
       (256,128,32,4),(64,128,64,3),(128,64,64,3),(64,256,32,4))
HEADERS=("cutlass/version.h","cutlass/gemm/device/gemm_universal.h",
         "cutlass/gemm/device/gemm_universal_base.h","cutlass/gemm/kernel/gemm_universal_streamk.h",
         "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h")
BASE=Path(__file__).parent
SRC=BASE/"csrc/cutlass_streamk.cu"
_INSTALLED=False


def key(m,n,k):return f"{m}x{n}x{k}"
def geometry(m,n,k):return m in ALL_MS and (n,k) in SHAPES

def tile_name(tile):
    m,n,k,s=TILES[tile];return f"sk_{m}x{n}x{k}_s{s}"


def inspect_headers(path):
    p=Path(path)
    if not all((p/f).is_file() for f in HEADERS):raise ValueError("CUTLASS 2.x headers missing")
    version=(p/HEADERS[0]).read_text()
    parts=[re.search(r"#define\s+CUTLASS_"+a+r"\s+(\d+)",version) for a in ("MAJOR","MINOR","PATCH")]
    if not all(parts) or tuple(int(a[1]) for a in parts)!=(4,8,0):
        raise ValueError("CUTLASS 4.8.0 required")
    h=hashlib.sha256()
    for f in HEADERS:h.update((p/f).read_bytes())
    return dict(version="4.8.0",headers_sha256=h.hexdigest())


@lru_cache(None)
def headers():
    roots=[Path(os.environ[v]).expanduser() for v in ("CUTLASS_INCLUDE_DIR","Q35_FP8_CUTLASS_INCLUDE_DIR","CUTLASS_PATH","CUTLASS_ROOT") if os.getenv(v)]
    roots.append(Path(sys.prefix)/"include")
    for dist in importlib.metadata.distributions():
        if any(x in (dist.metadata.get("Name") or "").lower() for x in ("cutlass","flashinfer","vllm")):
            for f in dist.files or ():
                if str(f).endswith("include/cutlass/version.h"):roots.append(Path(dist.locate_file(f)).parent.parent)
    for p in roots:
        for inc in (p,p/"include"):
            try:return inc,inspect_headers(inc)
            except ValueError:continue
    raise RuntimeError("set CUTLASS_INCLUDE_DIR to the CUTLASS 4.8.0 C++ include directory")


def digest():
    return hashlib.sha256(Path(__file__).read_bytes()+SRC.read_bytes()).hexdigest()


def fingerprint():
    import torch
    return dict(digest=digest(),headers=headers()[1],torch=torch.__version__,cuda=torch.version.cuda,
                cap=list(torch.cuda.get_device_capability()),sms=torch.cuda.get_device_properties(0).multi_processor_count,
                device=torch.cuda.get_device_name())


@lru_cache(None)
def extension():
    import torch
    from torch.utils.cpp_extension import load
    inc,meta=headers()
    if torch.cuda.get_device_capability()!=(12,0):raise RuntimeError("SM120 required")
    tag=hashlib.sha256((digest()+json.dumps(meta)+torch.__version__+str(torch.version.cuda)).encode()).hexdigest()[:16]
    return load(name="q35_r11b_sk_"+tag,sources=[str(SRC)],extra_include_paths=[str(inc)],
                extra_cflags=["-O3","-std=c++20"],
                extra_cuda_cflags=["-O3","-std=c++20","--expt-relaxed-constexpr","--expt-extended-lambda","-arch=sm_120"],
                verbose=False)


def baseline_hashes(r2,r6):
    return {name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for name,p in (("r2",r2),("r6",r6))}


def choose(plans,m,n,k):
    # No extrapolation: intermediate M records are independently tested using
    # nearest certified base tile. A missing or losing row remains native.
    if not geometry(m,n,k):return None
    p=plans.get(key(m,n,k))
    if p and p.get("passed") is True and type(p.get("tile")) is int and 0<=p["tile"]<len(TILES):
        return p
    return None


def nearest(plans,m,n,k):
    valid=[(abs(b-m),b,choose(plans,b,n,k)) for b in MS if choose(plans,b,n,k)]
    return min(valid,key=lambda x:(x[0],x[1]))[2] if valid else None


class Slots:
    """CPU-only permanent assignment; never recycle a stream's graph arena."""
    def __init__(self,count):
        if count<=0:raise ValueError("positive slots")
        self.count=count;self.ids={};self.lock=Lock()
    def claim(self,stream):
        with self.lock:
            if stream in self.ids:return self.ids[stream]
            if len(self.ids)>=self.count:return None
            self.ids[stream]=len(self.ids)
            return self.ids[stream]


class Arena:
    def __init__(self,bytes_,count=2,device="cuda:0"):
        import torch
        if torch.cuda.is_current_stream_capturing():raise RuntimeError("allocate workspace before capture")
        self.device=torch.device(device)
        self.buffers=[torch.empty(max(256,bytes_),device=device,dtype=torch.uint8) for _ in range(count)]
        # Synchronize once eagerly outside capture so every future stream/capture
        # stream sees initialized allocations without cross-stream wait_event().
        torch.cuda.current_stream(device).synchronize()
        self.slots=Slots(count)
    def acquire(self,device):
        import torch
        if torch.device(device)!=self.device:return None
        stream=torch.cuda.current_stream(device)
        slot=self.slots.claim((str(device),stream.cuda_stream))
        return None if slot is None else self.buffers[slot]


def valid(x,w):
    import torch
    return (x.ndim==w.ndim==2 and x.shape[1]==w.shape[1] and geometry(x.shape[0],*w.shape)
            and x.is_cuda and w.device==x.device and x.dtype==w.dtype==torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and x.data_ptr()%16==0 and w.data_ptr()%16==0)


def run_out(x,w,out,workspace,tile):
    if not valid(x,w):raise ValueError("unsupported CUTLASS shape")
    extension().run_out(x,w,out,workspace,tile)
    return out


def run(x,w,workspace,tile):
    # Output has its normal tensor lifetime (graph-private allocation during
    # capture). Scratch is fixed and replay allocates neither output nor scratch.
    return run_out(x,w,x.new_empty((x.shape[0],w.shape[0])),workspace,tile)


def install():
    global _INSTALLED
    if _INSTALLED or os.getenv(FLAG)!="1":return False
    import torch
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply
    from . import bf16_gemm as r2
    data=json.loads(Path(os.environ[CACHE]).read_text())
    hashes=baseline_hashes(os.environ["Q35_FP8_BF16_GEMM_CACHE"],os.environ["Q35_FP8_R6_GEMM_CACHE"])
    if data.get("passed") is not True or data.get("fingerprint")!=fingerprint() or data.get("baseline_hashes")!=hashes:
        raise RuntimeError("R11B real GPU cache/baseline mismatch")
    ext=extension();plans=data["plans"]
    # Query every certified geometry at startup; this also initializes CUTLASS
    # static per-thread device properties before capture.
    maxbytes=max(ext.workspace_size(*map(int,k.split("x")),p["tile"],torch.cuda.current_device())
                 for k,p in plans.items() if p.get("passed"))
    if maxbytes>256*1024**2:raise RuntimeError("certified workspace exceeds budget")
    # A launcher/frontend may import the overlay without ever executing a
    # target GEMM. Allocate only on the first eligible eager profile call in
    # the actual worker, once before capture, not in every importing process.
    count=int(os.getenv("Q35_FP8_R11B_WORKSPACE_SLOTS","2"))
    if not 1<=count<=4:raise ValueError("workspace slots must be 1..4")
    arena=None;allocation_failed=False;owner_thread=None;lock=Lock()
    base=r2.linear
    def select(x,w):
        nonlocal arena,allocation_failed,owner_thread
        if envs.VLLM_BATCH_INVARIANT or not valid(x,w):return None,None
        p=choose(plans,x.shape[0],*w.shape)
        if p is None:return None,None
        if arena is None:
            if allocation_failed or torch.cuda.is_current_stream_capturing():return None,None
            with lock:
                if arena is None and not allocation_failed:
                    try:
                        # CUTLASS property/occupancy caches are thread-local.
                        # Preflight one geometry per winning tile on the actual
                        # worker thread before any graph can enter this path.
                        warmed=set()
                        for name,plan in plans.items():
                            tile=plan["tile"]
                            if tile not in warmed:
                                ext.workspace_size(*map(int,name.split("x")),tile,x.get_device())
                                warmed.add(tile)
                        arena=Arena(maxbytes,count,x.device)
                        owner_thread=get_ident()
                        print(f"Q35 FP8 R11B CUTLASS Stream-K active: plans={len(plans)} max_ws={maxbytes}",flush=True)
                    except torch.OutOfMemoryError:allocation_failed=True
        return (p,arena.acquire(x.device)) if arena is not None and owner_thread==get_ident() else (None,None)
    def linear(x,w):
        p,ws=select(x,w)
        return run(x,w,ws,p["tile"]) if ws is not None else base(x,w)
    def wrap(old):
        def apply(self,layer,x,bias=None):
            w=getattr(layer,"weight",None)
            p,ws=select(x,w) if bias is None and isinstance(w,torch.Tensor) and isinstance(x,torch.Tensor) else (None,None)
            return run(x,w,ws,p["tile"]) if ws is not None else old(self,layer,x,bias)
        return apply
    r2.linear=linear
    for cls in (UnquantizedLinearMethod,_Qwen4ExpLowLatencyApply):cls.apply=wrap(cls.apply)
    _INSTALLED=True
    return True
