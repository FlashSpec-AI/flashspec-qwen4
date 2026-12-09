# SPDX-License-Identifier: Apache-2.0
"""GPU-only validation helpers, no remote provisioning."""
import json
import math
import statistics
from pathlib import Path


def setup():
    import torch
    assert torch.cuda.get_device_capability()==(12,0)
    assert torch.cuda.get_device_properties(0).multi_processor_count==188
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.manual_seed(42)
    return torch.zeros(256*1024**2//4,device='cuda',dtype=torch.int32)


def metrics(y,ref):
    import torch
    y=y.float();diff=y-ref
    rel=float(diff.norm()/ref.norm().clamp_min(1e-12))
    cos=float((y*ref).sum()/(y.norm()*ref.norm()).clamp_min(1e-12))
    max_abs=float(diff.abs().max())
    return dict(cosine=cos,rel_l2=rel,max_abs=max_abs,
                passed=math.isfinite(cos) and cos>0.99995 and rel<0.006
                and max_abs<max(1e-5,0.02*float(ref.abs().max())))


def times(fn,flush,repeats=7):
    import torch
    # Graph replay validates static addresses and times only GPU ops.
    for _ in range(3):fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=fn()
    g.replay();torch.cuda.synchronize()
    cold=[];warm=[]
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for target,evict in ((cold,True),(warm,False)):
        for _ in range(repeats):
            if evict:flush.add_(1)
            a.record();g.replay();b.record();b.synchronize()
            target.append(a.elapsed_time(b))
    return dict(ms_cold=statistics.median(cold),ms_warm=statistics.median(warm)),out


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
