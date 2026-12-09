# SPDX-License-Identifier: Apache-2.0
"""Fork only RecoverSSM commit, join before sample_tokens returns.

The native request-state post_update and PLE accepted-offset publication remain
on the main stream. No unfinished event survives a step/slot reuse boundary.
"""
import os
import hashlib
from pathlib import Path
from contextvars import ContextVar
from functools import wraps

FLAG="Q35_FP8_R8_ASYNC_DEFER"
GREEN_CTX_FLAG="Q35_FP8_R8_GREEN_CTX_SMS"
_ACTIVE=ContextVar("q35_r8_commit_scope",default=None)


def digest():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _create_green_stream(torch,device,sms):
    """Mode A: partition `sms` SMs for the side stream via CUDA Green Contexts.
    Main stream remains unmodified on the full GPU. Keeps handles alive on caller.
    """
    from cuda.bindings import driver as cu
    err,dev=cu.cuCtxGetDevice()
    if err!=cu.CUresult.CUDA_SUCCESS:raise RuntimeError(f"cuCtxGetDevice failed: {err}")
    err,dev_res=cu.cuDeviceGetDevResource(dev,cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    if err!=cu.CUresult.CUDA_SUCCESS:raise RuntimeError(f"cuDeviceGetDevResource failed: {err}")
    err,parts,_,_=cu.cuDevSmResourceSplitByCount(1,dev_res,0,sms)
    if err!=cu.CUresult.CUDA_SUCCESS:raise RuntimeError(f"cuDevSmResourceSplitByCount({sms}) failed: {err}")
    err,desc=cu.cuDevResourceGenerateDesc(parts,1)
    if err!=cu.CUresult.CUDA_SUCCESS:raise RuntimeError(f"cuDevResourceGenerateDesc failed: {err}")
    err,gctx=cu.cuGreenCtxCreate(desc,dev,cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
    if err!=cu.CUresult.CUDA_SUCCESS:raise RuntimeError(f"cuGreenCtxCreate failed: {err}")
    err,gstream=cu.cuGreenCtxStreamCreate(gctx,cu.CUstream_flags.CU_STREAM_NON_BLOCKING,0)
    if err!=cu.CUresult.CUDA_SUCCESS:
        cu.cuGreenCtxDestroy(gctx)
        raise RuntimeError(f"cuGreenCtxStreamCreate failed: {err}")
    return torch.cuda.ExternalStream(int(gstream),device=device),gctx,gstream,int(parts[0].sm.smCount)


class ForkJoin:
    """Device events, no device→host synchronization."""
    def __init__(self,device,green_ctx_sms=None):
        import torch
        self.torch=torch;self.device=device
        sms=int(os.getenv(GREEN_CTX_FLAG,"0")) if green_ctx_sms is None else int(green_ctx_sms)
        self._gctx=None;self._gstream=None;self.green_ctx_sms=0
        if sms>0:
            self.side,self._gctx,self._gstream,self.green_ctx_sms=_create_green_stream(torch,device,sms)
        else:
            self.side=torch.cuda.Stream(device=device)
        self.ready=torch.cuda.Event();self.done=torch.cuda.Event()
        self.main=None;self.pending=False;self.refs=[];self.launches=0;self.joins=0

    def launch(self,fn,*args,retain=()):
        t=self.torch
        main=t.cuda.current_stream(self.device)
        if self.main is not None and main!=self.main:raise RuntimeError("R8 commit main stream changed")
        self.main=main
        self.ready.record(main)
        self.pending=True;self.launches+=1
        self.refs.extend((fn,args,retain))
        with t.cuda.stream(self.side):
            self.side.wait_event(self.ready)
            for v in (*args,*retain):
                if isinstance(v,t.Tensor) and v.is_cuda:v.record_stream(self.side)
            return fn(*args)

    def join(self):
        if self.pending:
            self.done.record(self.side)
            self.main.wait_event(self.done)
            self.pending=False;self.main=None;self.refs.clear();self.joins+=1


def allowed(parallel,*,capturing,prefix,tracker,native_recoverssm,dflash2):
    return (tuple(parallel)==(1,1,1) and not capturing and not prefix and not tracker
            and not native_recoverssm and dflash2)


def install():
    if os.getenv(FLAG)!="1":return False
    import torch
    import json
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
    from vllm.v1.attention.backends.gdn_recoverssm import GDNRecoverSSMMetadata
    if os.getenv("Q35_FP8_GDN_DEFER_W") not in ("2","3"):
        raise RuntimeError("R8 overlap requires deferred GDN")
    path=os.environ.get("Q35_FP8_R8_ASYNC_CACHE")
    if not path:raise RuntimeError("R8 overlap GPU receipt required")
    gate=json.loads(Path(path).read_text())
    if not gate.get("passed") or gate.get("digest")!=digest():raise RuntimeError("R8 overlap receipt mismatch")
    minimum=int(os.getenv("Q35_FP8_R8_ASYNC_MIN_REQS","64"))
    if minimum<16 or (minimum<32 and gate.get("min_reqs")!=16):
        raise ValueError("Overlap threshold below 32 requires a balanced receipt")
    green_sms=int(os.getenv(GREEN_CTX_FLAG,"0"))
    if green_sms not in gate.get("certified_sms", []):raise RuntimeError("Green Context SM count not certified")
    original=GPUModelRunner.sample_tokens
    if getattr(original,"_r8_overlap",False):return False
    commit=GDNRecoverSSMMetadata.commit_recoverssm_state
    @wraps(commit)
    def commit_async(self,num_accepted_tokens):
        scope=_ACTIVE.get()
        c=self.recoverssm_commit
        if scope is None or c is None or c.block_table is not None:
            # Any synchronous commit must see earlier side-stream work.
            if scope is not None:scope.join()
            return commit(self,num_accepted_tokens)
        # Prefix-aligned commits return metadata; the non-aligned path returns
        # None and only touches this GDN group's conv/replay/metadata buffers.
        retained=(self,c,c.state_indices,c.query_start_loc,c.request_indices,c.num_computed_tokens)
        scope.launch(lambda n:commit(self,n),num_accepted_tokens,retain=retained)
        return None
    @wraps(original)
    def sample_tokens(self,*a,**kw):
        pc=self.vllm_config.parallel_config
        state=self.model_state
        step=getattr(self,"execute_model_state",None)
        if (step is None or step.input_batch.num_reqs<minimum or step.num_spec_tokens_to_schedule<=0
                or self.kv_connector is not NO_OP_KV_CONNECTOR or self.pcp_manager is not None
                or not allowed((pc.tensor_parallel_size,pc.pipeline_parallel_size,pc.data_parallel_size),
                capturing=torch.cuda.is_current_stream_capturing(),
                prefix=getattr(state,"prefix_caching",True),
                tracker=getattr(state,"_use_replayssm_trackers",False),
                native_recoverssm=getattr(state,"recoverssm",None) is not None,
                dflash2=type(self.speculator) is DFlash2Speculator)
                or getattr(state,"_r7b_dummy_depth",0)):
            return original(self,*a,**kw)
        scope=getattr(self,"_r8_commit_stream",None)
        if scope is None:
            scope=ForkJoin(self.device,green_ctx_sms=green_sms);self._r8_commit_stream=scope
        token=_ACTIVE.set(scope)
        try:return original(self,*a,**kw)
        finally:
            # Also joins on exceptions. Draft graph stays on its original stream.
            scope.join();_ACTIVE.reset(token)
    sample_tokens._r8_overlap=True
    GDNRecoverSSMMetadata.commit_recoverssm_state=commit_async
    GPUModelRunner.sample_tokens=sample_tokens
    print(f"Q35 FP8 R8 async defer overlap installed: min_reqs={minimum}, green_ctx_sms={green_sms}",flush=True)
    return True
