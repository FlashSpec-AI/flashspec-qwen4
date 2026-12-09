# SPDX-License-Identifier: Apache-2.0
"""Replace only pinned PLE lazy stream construction, never its data/event path."""
import hashlib
import inspect
import json
import os
import textwrap
from pathlib import Path

FLAG="Q35_FP8_R11B_PLE_GREEN_CTX"
SMS_FLAG="Q35_FP8_R11B_PLE_GREEN_CTX_SMS"
CACHE="Q35_FP8_R11B_PLE_CACHE"
SMS=16
ROW_BYTES=256
ROW_BYTES_VALID=(128,256)

MARKER="""self._prefetch_stream = torch.cuda.Stream(
                device=self._uva_weight.device
            )"""

def patch_source(source):
    source=textwrap.dedent(source)
    # Match the exact native constructor including indentation and only replace
    # that expression. Original eager_break decorator/lock/buffer/event code stays.
    import re
    pattern=r"self\._prefetch_stream = torch\.cuda\.Stream\(\s*device=self\._uva_weight\.device\s*\)"
    patched,count=re.subn(pattern,"self._prefetch_stream = _r11b_ple_stream(self)",source)
    if count!=1 or "@eager_break_during_capture" not in source:
        raise RuntimeError("pinned PLE source/decorator drift")
    return patched


def native_class():
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding
    return Qwen4ExpPLEPinnedHostEmbedding


def source_digest(source):
    from . import async_commit as green
    return hashlib.sha256(Path(__file__).read_bytes()+inspect.getsource(green._create_green_stream).encode()+source.encode()).hexdigest()


def digest():
    return source_digest(inspect.getsource(native_class().start_prefetch))


def fingerprint():
    import torch,vllm
    return dict(digest=digest(),torch=torch.__version__,cuda=torch.version.cuda,vllm=vllm.__version__,
                device=torch.cuda.get_device_name(),cap=list(torch.cuda.get_device_capability()),
                sms=torch.cuda.get_device_properties(0).multi_processor_count)


def create(torch,device,sms=SMS):
    from .async_commit import _create_green_stream
    return _create_green_stream(torch,device,sms)


def make_stream(owner,torch,sms=SMS,creator=create):
    device=owner._uva_weight.device
    rb=owner.embedding_dim*owner.weight.element_size()
    if (sms!=SMS or getattr(owner,"tp_size",None)!=1 or getattr(owner,"etp_data_parallel_size",None)!=1
        or rb not in ROW_BYTES_VALID
        or torch.cuda.get_device_capability(device)!=(12,0)
        or torch.cuda.get_device_properties(device).multi_processor_count!=188):
        return torch.cuda.Stream(device=device)
    try:
        # Called once under native _prefetch_alloc_lock, before CUDA capture.
        stream,gctx,raw,actual=creator(torch,device,sms)
        owner._r11b_ple_green_handles=(gctx,raw,stream)
        if actual==sms:
            print(f"Q35 FP8 R11B PLE GreenCtx active: sms={actual} row_bytes={rb}",flush=True)
            return stream
    except (RuntimeError,ImportError,AttributeError,TypeError,OSError):
        pass
    return torch.cuda.Stream(device=device)


def install():
    if os.getenv(FLAG)!="1":return False
    import torch
    cls=native_class();old=cls.start_prefetch
    if getattr(old,"_r11b_ple_green",False):return False
    sms=int(os.getenv(SMS_FLAG,str(SMS)))
    if sms!=SMS:raise ValueError("only measured 16-SM PLE Green Context is supported")
    # Production's decorator is required to run the UVA segment outside graphs.
    if os.getenv("VLLM_USE_BREAKABLE_CUDAGRAPH")!="1":
        return False
    gate=json.loads(Path(os.environ[CACHE]).read_text())
    if (gate.get("passed") is not True or gate.get("fingerprint")!=fingerprint()
        or gate.get("certified_sms")!=sms
        or not set(ROW_BYTES_VALID).issubset(set(gate.get("certified_row_bytes",[gate.get("row_bytes")])))):
        raise RuntimeError("R11B PLE GPU receipt missing/stale")
    scope=dict(inspect.unwrap(old).__globals__,_r11b_ple_stream=lambda self:make_stream(self,torch,sms))
    patched=patch_source(inspect.getsource(old))
    exec(compile(patched,"<r11b-ple-green>","exec"),scope)
    method=scope["start_prefetch"];method._r11b_ple_green=True
    cls.start_prefetch=method
    return True
