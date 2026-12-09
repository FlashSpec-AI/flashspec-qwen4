# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import hashlib
import json
import os
from functools import wraps
from pathlib import Path

_EXT = None
_VERIFY = None
_LAZY_PUBLISH_LOGGED = False


def digest():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for p in (
        Path(__file__),
        root / "csrc/gdn_recoverssm_lazy_ext.cu",
        root / "gate_lazy.py",
        root / "recover.py",
        root / "csrc/gdn_recoverssm_ext.cu",
    ):
        h.update(p.read_bytes())
    return h.hexdigest()


def load_extension():
    global _EXT
    if _EXT is None:
        import torch
        from torch.utils.cpp_extension import load

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("R11 requires authorized SM120 host")
        key = hashlib.sha256(
            (digest() + torch.__version__ + str(torch.version.cuda)).encode()
        ).hexdigest()[:16]
        directory = Path.home() / ".cache/flashspec-qwen4/r11" / key
        directory.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _EXT = load(
            name="flashspec_r11_" + key,
            sources=[str(Path(__file__).parent / "csrc/gdn_recoverssm_lazy_ext.cu")],
            build_directory=str(directory),
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-arch=sm_120", "--use_fast_math"],
            verbose=True,
        )
    return _EXT


def register():
    global _VERIFY
    if _VERIFY is not None:
        return _VERIFY
    import torch

    globals()["torch"] = torch
    extension = load_extension()

    @torch.library.custom_op("flashspec_r11::lazy_verify", mutates_args=("state", "r0", "r1", "out"))
    def verify(
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        alog: torch.Tensor,
        bias: torch.Tensor,
        ids: torch.Tensor,
        cu: torch.Tensor,
        state: torch.Tensor,
        r0: torch.Tensor,
        r1: torch.Tensor,
        pending: torch.Tensor,
        bank: torch.Tensor,
        slot_to_alt: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        scale: float,
        eps: float,
        activation: str,
    ) -> None:
        extension.verify(
            x,
            a,
            b,
            alog,
            bias,
            ids,
            cu,
            state,
            r0,
            r1,
            pending,
            bank,
            slot_to_alt,
            gate,
            weight,
            out,
            scale,
            eps,
            activation,
        )

    @verify.register_fake
    def fake(
        x,
        a,
        b,
        alog,
        bias,
        ids,
        cu,
        state,
        r0,
        r1,
        pending,
        bank,
        slot_to_alt,
        gate,
        weight,
        out,
        scale,
        eps,
        activation,
    ):
        return None

    _VERIFY = verify
    return verify


class AltPool:

    def __init__(self, rows, flush, write):
        self.owners = [0] * rows
        self.by_slot = {}
        self.flush = flush
        self.write = write

    def bind(self, slot, row):
        assert slot > 0 and 0 < row < len(self.owners)
        if self.by_slot.get(slot) == row:
            return
        if slot in self.by_slot:
            self.release(slot)
        old = self.owners[row]
        if old:
            self.release(old)
        assert self.owners[row] == 0 and row not in self.by_slot.values()
        self.write(slot, row)
        self.by_slot[slot] = row
        self.owners[row] = slot

    def release(self, slot):
        row = self.by_slot.get(slot)
        if row is None:
            return
        self.flush(slot)
        self.write(slot, 0)
        del self.by_slot[slot]
        self.owners[row] = 0


class Group:
    def __init__(self, ctx, alternate_cache=None, *, double_buffer=True, max_num_seqs=None):
        import torch

        self.ctx = ctx
        nb = ctx.checkpoints[0].shape[0]
        limit = ctx.commit_lens.numel() if max_num_seqs is None else max_num_seqs
        self.alt_rows = min(nb, limit + 1)

        alternate = [
            torch.empty(
                (self.alt_rows, *record.shape[1:]), device=record.device, dtype=record.dtype
            )
            if double_buffer
            else record
            for record in ctx.replays
        ]
        if alternate_cache is not None:
            for record in alternate:
                alternate_cache[id(record)] = record
        self.alternate = tuple(alternate)
        dev = ctx.checkpoints[0].device
        nb = ctx.checkpoints[0].shape[0]
        self.pending = torch.zeros(nb, dtype=torch.int32, device=dev)
        self.bank = torch.zeros_like(self.pending)
        self.all_ids = torch.arange(nb, dtype=torch.int32, device=dev)
        self.ids_buffer = torch.empty(ctx.commit_lens.shape[0], dtype=torch.int32, device=dev)
        self.alt_ptrs = torch.tensor(
            [r.data_ptr() for r in self.alternate], dtype=torch.int64, device=dev
        )
        self.alt_strides = torch.tensor(
            [r.stride(0) for r in self.alternate], dtype=torch.int64, device=dev
        )
        self.slot_to_alt = torch.zeros(nb, dtype=torch.int32, device=dev)
        self.dummy_saved_map = torch.empty_like(self.slot_to_alt)
        self.dummy_depth = 0
        self.dummy_logged = False
        self.single_flushes = 0
        self.full_flushes = 0
        self.pool = AltPool(self.alt_rows, self.flush_slot, self.write_mapping)
        self.lazy_step = False

    def begin_dummy(self):
        if self.dummy_depth == 0:
            self.dummy_saved_map.copy_(self.slot_to_alt)
            self.slot_to_alt.zero_()
            self.slot_to_alt[1 : self.alt_rows].copy_(self.all_ids[1 : self.alt_rows])
            if not self.dummy_logged:
                print(
                    f"R11 dummy map slots=1..{self.alt_rows - 1} "
                    f"alt_rows={self.alt_rows} pending_flushed=1",
                    flush=True,
                )
                self.dummy_logged = True
        self.dummy_depth += 1

    def end_dummy(self):
        assert self.dummy_depth > 0
        self.dummy_depth -= 1
        if self.dummy_depth == 0:
            self.slot_to_alt.copy_(self.dummy_saved_map)

    def commit(self, ids, lens, flush=False):
        c = self.ctx

        if not flush and not ids.is_contiguous():
            self.ids_buffer[: ids.numel()].copy_(ids)
            ids = self.ids_buffer[: ids.numel()]
        load_extension().commit(
            c.state_base_addrs,
            c.state_block_strides,
            c.replay_base_addrs,
            self.alt_ptrs,
            c.replay_block_strides,
            self.alt_strides,
            ids,
            lens,
            self.bank,
            self.slot_to_alt,
            self.alt_rows,
            c.replays[0].stride(1),
            c.replays[0].stride(2),
            flush,
        )

    def write_mapping(self, slot, row):
        assert self.dummy_depth == 0
        assert 0 < slot < self.pending.numel()
        self.slot_to_alt[slot].fill_(row)

    def flush_slot(self, slot):
        c = self.ctx
        load_extension().flush_one(
            c.state_base_addrs,
            c.state_block_strides,
            c.replay_base_addrs,
            self.alt_ptrs,
            c.replay_block_strides,
            self.alt_strides,
            self.pending,
            self.bank,
            self.slot_to_alt,
            self.alt_rows,
            c.replays[0].stride(1),
            c.replays[0].stride(2),
            slot,
        )
        self.single_flushes += 1

    def flush(self):
        self.full_flushes += 1
        self.commit(self.all_ids, self.pending, True)

        self.pending.zero_()

    def publish(self, ids, lens):
        global _LAZY_PUBLISH_LOGGED
        if not ids.is_contiguous():
            self.ids_buffer[: ids.numel()].copy_(ids)
            ids = self.ids_buffer[: ids.numel()]
        load_extension().publish(ids, lens, self.pending, self.bank)
        if not _LAZY_PUBLISH_LOGGED:
            print("R11 first lazy publish", flush=True)
            _LAZY_PUBLISH_LOGGED = True


class FoldDispatch:

    def __init__(self, groups):
        self.groups = groups

    def __getitem__(self, grid):
        def fold(*args, **kw):
            if kw.get("BOUNDARY"):
                raise RuntimeError("R11 requires prefix caching off")
            g = self.groups[id(args[1])]
            ids, lens = args[6], args[7]
            if g.lazy_step:
                g.publish(ids, lens)
            else:
                g.commit(ids, lens)

        return fold


def lazy_step(mode, capture, dummy, has_prefill, ready):
    return capture or (
        not dummy and ready and not has_prefill and str(mode).split(".")[-1] == "FULL"
    )


def require_receipt(path):
    value = json.loads(Path(path).read_text())
    if value.get("passed") is not True or value.get("digest") != digest():
        raise RuntimeError("R11 GPU gate missing or stale")
    return value


def install():
    mode = os.environ.get("R11_COMMIT_MODE", "off")
    if mode == "off":
        return {}
    if mode not in ("cuda", "lazy"):
        raise ValueError("R11_COMMIT_MODE=off|cuda|lazy")
    if os.environ.get("QWEN4EXP_R7B_RECOVERSSM") != "1":
        raise ValueError("R11 requires the locked R7B single-checkpoint hooks")
    receipt = require_receipt(os.environ["R11_GATE_RECEIPT"])
    import torch
    import vllm

    if receipt["torch"] != torch.__version__ or receipt["vllm"] != vllm.__version__:
        raise RuntimeError("R11 gate ABI differs")
    from . import recover as r7

    r7.install()
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
    from vllm.model_executor.layers.mamba.gdn import recoverssm_gdn as rec
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState as State

    if getattr(State, "_r11", False):
        return {"r11": mode}
    groups = {}
    layers = {}
    requests = {}

    def flush_all():
        if mode == "lazy":
            for g in groups.values():
                g.flush()

    init = State.initialize_kv_cache

    def initialize(self, *args, **kw):
        register()
        result = init(self, *args, **kw)
        groups.clear()
        layers.clear()
        requests.clear()
        alternate_cache = {}
        modules = self.vllm_config.compilation_config.static_forward_context.values()
        for ctx in r7._COMMIT_CONTEXTS.values():
            g = Group(
                ctx,
                alternate_cache,
                double_buffer=mode == "lazy",
                max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
            )
            groups[id(ctx.state_base_addrs)] = g
            for i, state in enumerate(ctx.checkpoints):
                for module in modules:
                    cache = getattr(module, "kv_cache", ())
                    if len(cache) > 1 and cache[1] is state:
                        layers[id(module)] = (g, i)
        config = kw.get("kv_cache_config", args[0] if args else None)
        for gid, kvgroup in enumerate(config.kv_cache_groups):
            for name in kvgroup.layer_names:
                module = self.vllm_config.compilation_config.static_forward_context.get(name)
                if id(module) in layers:
                    layers[id(module)][0].gid = gid
        extra_records = (
            sum(t.numel() * 4 for t in alternate_cache.values()) if mode == "lazy" else 0
        )
        metadata_bytes = sum(
            g.pending.numel() * 8
            + g.all_ids.numel() * 4
            + g.ids_buffer.numel() * 4
            + g.alt_ptrs.numel() * 8
            + g.alt_strides.numel() * 8
            + g.slot_to_alt.numel() * 4
            + g.dummy_saved_map.numel() * 4
            for g in groups.values()
        )
        print(
            "R11 buffers extra_bytes="
            + str(extra_records + metadata_bytes)
            + " r1_bytes="
            + str(extra_records)
            + " alt_rows="
            + str([g.alt_rows for g in groups.values()]),
            flush=True,
        )
        return result

    State.initialize_kv_cache = initialize
    rec._commit_gdn_state_kernel = FoldDispatch(groups)
    prepare = State.prepare_attn

    def prepare_attn(self, *args, **kw):
        batch = kw.get("input_batch", args[0] if args else None)
        graphmode = kw.get("cudagraph_mode", args[1] if len(args) > 1 else None)
        capture = kw.get("for_capture", args[6] if len(args) > 6 else False)
        use = mode == "lazy" and lazy_step(
            graphmode,
            capture,
            bool(getattr(self, "_r7b_dummy_depth", 0)),
            bool(batch.is_prefilling_np.any()),
            getattr(self, "_r7b_graphs_ready", False),
        )
        if use and not capture:
            for req_id, req_index in zip(batch.req_ids, batch.idx_mapping_np):
                bindings = requests.get(req_id)
                if bindings is None:
                    use = False
                    break
                for g in groups.values():
                    g.pool.bind(bindings[id(g)], int(req_index) + 1)
        if mode == "lazy" and not use:
            flush_all()
        for g in groups.values():
            g.lazy_step = use
        return prepare(self, *args, **kw)

    State.prepare_attn = prepare_attn
    post = q.QwenGatedDeltaNetAttention._forward_core_decode_spec_post_conv_fused_norm

    def post_conv(self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata):
        g, i = layers[id(self)]
        if not g.lazy_step:
            return post(self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata)
        n = attn_metadata.num_spec_decodes
        rows = self.kv_cache[1].shape[0]
        _VERIFY(
            mixed_qkv,
            a,
            b,
            self.A_log,
            self.dt_bias,
            attn_metadata.spec_state_indices_tensor[:n, :1],
            attn_metadata.spec_query_start_loc[: n + 1],
            self.kv_cache[1],
            self.kv_cache[2],
            g.alternate[i],
            g.pending[:rows],
            g.bank[:rows],
            g.slot_to_alt[:rows],
            output_gate,
            self.norm.weight,
            core_attn_out,
            self.head_k_dim**-0.5,
            self.layer_norm_epsilon,
            self.norm.activation,
        )

    q.QwenGatedDeltaNetAttention._forward_core_decode_spec_post_conv_fused_norm = post_conv
    core = q.QwenGatedDeltaNetAttention._forward_core

    def guarded_core(self, *args, **kw):
        entry = layers.get(id(self))
        if entry is not None and entry[0].lazy_step:


            raise RuntimeError(
                "R11 unexpected fallback during lazy step; refusing stale-state read"
            )
        return core(self, *args, **kw)

    q.QwenGatedDeltaNetAttention._forward_core = guarded_core

    def boundary(original):
        @wraps(original)
        def call(*args, **kw):
            flush_all()
            active = tuple(groups.values())
            for g in active:
                g.begin_dummy()
            try:
                return original(*args, **kw)
            finally:
                for g in reversed(active):
                    g.end_dummy()

        return call

    if mode == "lazy":
        add = State.add_request

        def add_request(self, req_index, new_req_data):
            bindings = {}
            for g in groups.values():
                slots = new_req_data.block_ids[g.gid]
                if len(slots) != 1 or slots[0] <= 0:
                    raise RuntimeError("R11B requires one physical checkpoint per request/group")
                slot = slots[0]
                g.pool.bind(slot, req_index + 1)
                bindings[id(g)] = slot
            requests[new_req_data.req_id] = bindings
            return add(self, req_index, new_req_data)

        State.add_request = add_request
        remove = State.remove_request

        def remove_request(self, req_id):
            before_single = sum(g.single_flushes for g in groups.values())
            before_full = sum(g.full_flushes for g in groups.values())
            bindings = requests.pop(req_id, None)
            if bindings is not None:
                for g in groups.values():
                    g.pool.release(bindings[id(g)])
            elif not getattr(self, "_r11_absent_request", False):
                flush_all()
            stats = getattr(self, "_r11_remove_stats", {"single": 0, "full": 0})
            stats["single"] += sum(g.single_flushes for g in groups.values()) - before_single
            stats["full"] += sum(g.full_flushes for g in groups.values()) - before_full
            self._r11_remove_stats = stats
            print("R11 remove flush " + json.dumps(stats), flush=True)
            return remove(self, req_id)

        State.remove_request = remove_request
        runner_remove = GPUModelRunner._remove_request

        @wraps(runner_remove)
        def remove_from_runner(self, req_id):

            previous = getattr(self.model_state, "_r11_absent_request", False)
            self.model_state._r11_absent_request = req_id not in self.req_states.req_id_to_index
            try:
                return runner_remove(self, req_id)
            finally:
                self.model_state._r11_absent_request = previous

        GPUModelRunner._remove_request = remove_from_runner
        for name in ("_dummy_run", "capture_model"):
            setattr(GPUModelRunner, name, boundary(getattr(GPUModelRunner, name)))
    State._r11 = True
    return {"r11": mode}


class SlotOracle:

    def __init__(self):
        self.pending = 0
        self.bank = 0
        self.records = [None, None]
        self.base = []

    def flush(self):
        if self.pending:
            self.base.extend(self.records[self.bank][: self.pending])
        self.pending = 0

    def verify(self, records):
        self.flush()
        self.records[self.bank ^ 1] = list(records)

    def accept(self, n):
        if not 1 <= n <= len(self.records[self.bank ^ 1]):
            raise ValueError("accepted count includes anchor")
        self.bank ^= 1
        self.pending = n

    def boundary(self):
        self.flush()


