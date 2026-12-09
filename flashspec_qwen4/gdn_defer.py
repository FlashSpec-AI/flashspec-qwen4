# SPDX-License-Identifier: Apache-2.0
"""W=2/3 FP32 accepted-record replay; W=1 is a no-op at import and prepare."""
from __future__ import annotations
import ctypes
import hashlib
import os
from pathlib import Path
import struct
import weakref
import types

_INSTALLED=False
_GROUPS=weakref.WeakValueDictionary()
BOUNDARIES=('prefill','request_end','cancel','preemption','evict','slot_reuse',
            'eager_fallback','graph_mode_change','batch_change','dummy','capture',
            'bos','eos','shutdown')


def window(env=None):
    value=int((os.environ if env is None else env).get('Q35_FP8_GDN_DEFER_W','1'))
    if value not in (1,2,3):raise ValueError('Q35_FP8_GDN_DEFER_W must be 1, 2 or 3')
    return value


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def replay_scalar(value, records):
    # libc fmaf provides the same single-rounding FP32 operation as CUDA fmaf.
    fma=ctypes.CDLL(None).fmaf
    fma.argtypes=(ctypes.c_float,ctypes.c_float,ctypes.c_float);fma.restype=ctypes.c_float
    for correction,key,decay in records:
        value=fma(correction,key,f32(value*decay))
    return value


class SlotMachine:
    """CPU oracle mirrors prologue/reset -> verify -> append -> publish ordering."""
    def __init__(self,w=1,p=8,base=0.):
        if w not in (1,2,3) or not 1<=p<=9:raise ValueError('invalid geometry')
        self.w,self.p,self.base=w,p,f32(base)
        self.records=[];self.age=0;self.candidate=None;self.writes=0
    def logical(self):return replay_scalar(self.base,self.records)
    def verify(self,records):
        if self.candidate is not None:raise RuntimeError('unpublished step')
        if len(records)>self.p:raise ValueError('draft window exceeded')
        if self.age>=self.w or len(self.records)+self.p>self.w*self.p:self.flush()
        self.candidate=list(records)
        return replay_scalar(self.logical(),records)
    def accept(self,n):
        if self.candidate is None or not 0<=n<=len(self.candidate):raise ValueError('invalid accepted prefix')
        self.records.extend(self.candidate[:n]);self.candidate=None;self.age+=1
        if len(self.records)>self.w*self.p:raise RuntimeError('history overflow')
    def flush(self):
        if self.candidate is not None:raise RuntimeError('boundary during partial verify')
        if self.records:self.base=self.logical();self.writes+=1
        self.records=[];self.age=0
    def boundary(self,event):
        if event not in BOUNDARIES:raise ValueError('unknown boundary')
        self.flush()


def once(source,old,new):
    if source.count(old)!=1:raise RuntimeError('defer source drift: '+old[:70])
    return source.replace(old,new)


def patch_cuda(source):
    source=once(source,'  int alt_rows = 0;','''  int alt_rows = 0;
  const float* history = nullptr;
  int64_t history_slot = 0, history_head = 0;
  int history_positions = 0;
  const int* age = nullptr;
  int defer_w = 1;''')
    marker='  const bool write_replay_key = WriteReplay && split_rank == 0;'
    source=once(source,marker,'''  if (replay.history) {
    if (pending_count < 0 || pending_count > replay.history_positions) { __trap(); return; }
    previous_record = replay.history + static_cast<int64_t>(alt_row) * replay.history_slot
        + static_cast<int64_t>(value_head) * replay.history_head;
  }
'''+marker)
    source=once(source,'const float* rec = previous_record + t * replay.position;',
        'const float* rec = previous_record + t * (replay.history ? 257 : replay.position);')
    source=once(source,'    if (pending_count) {','''    const bool defer_commit = !replay.history || replay.age[source_slot] >= replay.defer_w
        || pending_count + replay.positions > replay.history_positions;
    if (pending_count && defer_commit) {''')
    source=once(source,'torch::Tensor* bank = nullptr, torch::Tensor* slot_to_alt = nullptr) {',
        '''torch::Tensor* bank = nullptr, torch::Tensor* slot_to_alt = nullptr,
    torch::Tensor* history = nullptr, torch::Tensor* age = nullptr, int defer_w = 1) {''')
    marker='    replay_record.alt_rows = alternate->size(0);'
    source=once(source,marker,marker+'''
    if(history) {
      TORCH_CHECK(age && defer_w>=2 && defer_w<=3 && state.scalar_type()==at::kFloat, "defer metadata/window/FP32 state");
      TORCH_CHECK(history->device()==state.device() && history->scalar_type()==at::kFloat && history->is_contiguous(), "defer history storage");
      TORCH_CHECK(history->dim()==4 && history->size(0)==alternate->size(0) && history->size(1)==num_value_heads && history->size(2)==defer_w*replay->size(2) && history->size(3)==257, "defer history layout");
      TORCH_CHECK(age->device()==state.device() && age->scalar_type()==at::kInt && age->is_contiguous() && age->numel()==state.size(0), "defer age layout");
      replay_record.history=history->data_ptr<float>();
      replay_record.history_slot=history->stride(0);replay_record.history_head=history->stride(1);
      replay_record.history_positions=history->size(2);replay_record.age=age->data_ptr<int>();replay_record.defer_w=defer_w;
    }''')
    source=once(source,'const std::string& activation) {\n run_gdn_decode_post_conv_mtp(x,a,b,alog,bias,ids,cu,nullptr,state,&r0,gate,weight,out,\n                             scale,eps,activation,&r1,&pending,&bank,&slot_to_alt);',
        '''const std::string& activation, torch::Tensor history, torch::Tensor age, int64_t defer_w) {
 run_gdn_decode_post_conv_mtp(x,a,b,alog,bias,ids,cu,nullptr,state,&r0,gate,weight,out,
                             scale,eps,activation,&r1,&pending,&bank,&slot_to_alt,&history,&age,defer_w);''')
    supplement=Path(__file__).with_name('csrc')/'gdn_defer_history.cu'
    source=once(source,'PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){',supplement.read_text()+'''\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
 m.def("defer_publish",&defer_publish);
 m.def("defer_flush",&defer_flush);''')
    return source


class ExtensionAdapter:
    def __init__(self,raw):self.raw=raw
    def __getattr__(self,key):return getattr(self.raw,key)
    def verify(self,*args):
        group=_GROUPS.get(args[10].data_ptr()) # pending tensor in existing R11 ABI
        if group is None:raise RuntimeError('unregistered deferred GDN group')
        layer=group.by_replay.get(args[8].data_ptr())
        if layer is None:raise RuntimeError('unregistered layer replay')
        rows=args[7].size(0)
        if rows>group.age.numel():raise RuntimeError('defer state exceeds group age capacity')
        # Match R11's pending[:rows]/bank[:rows] prefix views; never copy metadata.
        return self.raw.verify(*args,group.histories[layer],group.age[:rows],group.w)


def group_class(base,extension):
    class DeferredGroup(base):
        def __init__(self,*args,**kw):
            import torch
            super().__init__(*args,**kw)
            self.w=window();self.p=self.ctx.replays[0].shape[2]
            self.histories=tuple(torch.empty(self.alt_rows,r.shape[1],self.w*self.p,257,device=r.device,dtype=r.dtype) for r in self.ctx.replays)
            with torch.inference_mode(False):self.age=torch.zeros_like(self.pending)
            self.history_ptrs=torch.tensor([x.data_ptr() for x in self.histories],device=self.pending.device,dtype=torch.int64)
            self.history_strides=torch.tensor([x.stride(0) for x in self.histories],device=self.pending.device,dtype=torch.int64)
            self.by_replay={r.data_ptr():i for i,r in enumerate(self.ctx.replays)}
            _GROUPS[self.pending.data_ptr()]=self
            print(f'Q35 deferred GDN W={self.w} history_bytes={sum(t.numel()*t.element_size() for t in self.histories)}',flush=True)
        def flush_to(self,ids,states=None,clear=True):
            c=self.ctx
            extension().defer_flush(c.state_base_addrs if states is None else states,c.state_block_strides,
                self.history_ptrs,self.history_strides,ids,self.pending,self.age,self.slot_to_alt,
                c.replays[0].shape[1],self.w*self.p,self.alt_rows,clear)
        def flush_selected_history(self,slots):
            flush_selected_history(self,slots)
        def flush_slot(self,slot):
            self.flush_to(self.all_ids[slot:slot+1]);self.single_flushes+=1
        def flush(self):
            self.flush_to(self.all_ids);self.full_flushes+=1
        def publish(self,ids,lens):
            c=self.ctx
            # R7B commit_lens is capacity-sized, while ids contains only active spec rows.
            if lens.numel()<ids.numel():raise ValueError("accepted counts shorter than spec rows")
            lens=lens[:ids.numel()]
            if not ids.is_contiguous():
                self.ids_buffer[:ids.numel()].copy_(ids);ids=self.ids_buffer[:ids.numel()]
            extension().defer_publish(c.replay_base_addrs,self.alt_ptrs,c.replay_block_strides,self.alt_strides,
                self.history_ptrs,self.history_strides,ids,lens,self.pending,self.bank,self.age,self.slot_to_alt,
                c.replays[0].shape[1],self.p,self.w,self.alt_rows,c.replays[0].stride(1),c.replays[0].stride(2))
    return DeferredGroup


def prepare():
    global _INSTALLED
    wsize=window()
    if wsize==1 or _INSTALLED:return False
    from . import runtime as w
    if w._EXT is not None:raise RuntimeError('defer overlay must precede CUDA extension loading')
    specialize,original_digest,original_module,original_extension=w.specialize,w.digest,w.module,w.extension
    salt=Path(__file__).read_bytes()+(Path(__file__).with_name('csrc')/'gdn_defer_history.cu').read_bytes()
    w.digest=lambda:hashlib.sha256(original_digest().encode()+salt+str(wsize).encode()).hexdigest()
    def transformed(name):
        source=specialize(name)
        return patch_cuda(source) if name=='csrc/gdn_recoverssm_lazy_ext.cu' else source
    w.specialize=transformed
    adapter=[]
    def extension():
        if not adapter:adapter.append(ExtensionAdapter(original_extension()))
        return adapter[0]
    w.extension=extension
    def module(name):
        mod=original_module(name)
        if name=='lazy' and not getattr(mod,'_r2_defer',False):
            mod.Group=group_class(mod.Group,extension)
            old_install=mod.install
            def install():
                result=old_install()
                install_boundaries()
                return result
            mod.install=install;mod._r2_defer=True
        return mod
    w.module=module
    install_selected_flush()
    _INSTALLED=True
    return True


def flush_all():
    for group in tuple(_GROUPS.values()):group.flush()


def install_boundaries():
    from functools import wraps
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState as State
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if getattr(State,'_q35_defer_boundaries',False):return
    # R11 owns graph/dummy/prefill transitions; D1 flushes only prefill slots.
    # Do not insert a pre-prepare global flush: it runs outside R7B's pending
    # guard and defeats R11's selective slot ownership on mixed batches.
    shutdown=GPUModelRunner.shutdown
    @wraps(shutdown)
    def close(self,*args,**kw):
        if not getattr(getattr(self,"model_state",None),"_r7b_pending",()):
            flush_all()
        return shutdown(self,*args,**kw)
    GPUModelRunner.shutdown=close
    State._q35_defer_boundaries=True


def flush_selected_history(group,slots):
    """Fold only selected histories, then clear their pending+age on the stream."""
    import torch
    slots=tuple(slots)
    if not slots:return
    if len(set(slots))!=len(slots) or any(s<=0 or s>=group.pending.numel() for s in slots):
        raise ValueError('invalid/duplicate deferred flush slots')
    if not hasattr(group,'_defer_selected_ids'):
        with torch.inference_mode(False):
            group._defer_selected_ids=torch.empty_like(group.pending)
    ids=group._defer_selected_ids[:len(slots)]
    if ids.is_cuda:
        from vllm.utils.torch_utils import async_tensor_h2d
        async_tensor_h2d(slots,out=ids)
    else:
        ids.copy_(torch.tensor(slots,dtype=ids.dtype))
    # Dedicated history kernel uses per-slot counts and preserves all other slots.
    group.flush_to(ids,clear=True)


def _selected_flush_trampoline(group,slots):
    return _q35_defer_dispatch_flush(group,slots)  # noqa: F821


def install_selected_flush():
    from . import scheduling as turbo
    target=turbo.flush_selected
    if getattr(target,'_q35_defer_selected',False):return
    original=types.FunctionType(target.__code__,target.__globals__,target.__name__,target.__defaults__,target.__closure__)
    def dispatch(group,slots):
        method=getattr(group,'flush_selected_history',None)
        return method(slots) if method is not None else original(group,slots)
    # Preserve identity: finish_wrapper binds this function as a default, and
    # D1 may already hold an imported/captured alias. Rebinding the module name
    # alone would leave both call sites using the old W1 commit routine.
    target.__globals__['_q35_defer_dispatch_flush']=dispatch
    target.__code__=_selected_flush_trampoline.__code__
    target._q35_defer_selected=True
