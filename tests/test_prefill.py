import torch
import ast

import functools

import hashlib

import subprocess

import sys

from pathlib import Path

from types import SimpleNamespace as NS

import numpy as np

import pytest

from flashspec_qwen4 import runtime as weapons

from flashspec_qwen4 import scheduling as turbo

from flashspec_qwen4 import verification as speed

def setup():
    trace = []
    r11 = weapons.module("lazy")
    group = NS(lazy_step=False, pending={2: 2, 3: 4}, _r5_prefill_count=0)
    group.pool = r11.AltPool(
        5,
        lambda slot: trace.append(("retire_flush", slot)),
        lambda slot, row: trace.append(("mapping", slot, row)),
    )
    group.pool.bind(2, 1)
    group.pool.bind(3, 2)
    trace.clear()
    groups = {1: group}
    requests = {"decode": {id(group): 2}, "prefill": {id(group): 3}}

    def inner(self, *args, **kw):
        trace.append(("prepare", group.lazy_step))
        return "native metadata"

    def original(self, *args, **kw):
        trace.append(("global_flush",))
        group.lazy_step = False
        return inner(self, *args, **kw)

    def flush(group, slots):
        trace.append(("partial_flush", tuple(slots)))
        for slot in slots:
            group.pending[slot] = 0

    state = NS(_r7b_graphs_ready=True)
    batch = NS(
        req_ids=["decode", "prefill"],
        idx_mapping_np=np.array([0, 1]),
        is_prefilling_np=np.array([False, True]),
        prefill_runs_as_decode_np=None,
    )
    audit = turbo.Audit()
    closure = {"groups": groups, "requests": requests, "prepare": inner, "mode": "lazy"}
    return group, state, batch, audit, trace, speed.partial_prepare(original, closure, audit, flush)

def test_dirty_prefill_folds_before_core_decode_pending_is_preserved():
    g, state, batch, audit, trace, prepare = setup()
    assert prepare(state, batch, "NONE") == "native metadata"
    assert trace == [("partial_flush", (3,)), ("prepare", True)]
    assert g.pending == {2: 2, 3: 0} and g.lazy_step and g._r5_prefill_count == 1
    assert audit.counts["skipped_global_flush_all"] == 1
    assert audit.counts["flushed_prefill_slots"] == 1

def test_new_clean_prefill_and_chunk_continuation_are_both_flushed():
    g, state, batch, audit, trace, prepare = setup()
    g.pending[3] = 0
    prepare(state, batch, "NONE")
    g.pending[3] = 3  # an existing checkpoint re-enters prefill
    prepare(state, batch, "NONE")
    assert g.pending[3] == 0 and g.pending[2] == 2
    assert audit.counts["partial_prefill_flushes"] == 2
    assert not any(t[0] == "global_flush" for t in trace)

def test_owner_rebinding_flushes_old_slot_before_overwriting_mapping():
    g, state, batch, _, trace, prepare = setup()
    batch.idx_mapping_np = np.array([1, 0])  # slot migration
    prepare(state, batch, "NONE")
    clear_index = trace.index(("mapping", 3, 0))
    assert trace.index(("retire_flush", 3)) < clear_index
    assert g.pool.by_slot == {2: 2, 3: 1}
    # Retirement still invokes original pool.flush before releasing this new owner.
    trace.clear()
    g.pool.release(2)
    assert trace == [("retire_flush", 2), ("mapping", 2, 0)]

@pytest.mark.parametrize(
    "case",
    [
        "dummy",
        "capture",
        "not_ready",
        "unknown",
        "full",
        "pure_prefill",
        "pure_decode",
        "tail_as_decode",
    ],
)
def test_ineligible_batches_keep_original_global_flush_and_reset_permission(case):
    g, state, batch, _, trace, prepare = setup()
    mode = "NONE"
    kw = {}
    if case == "dummy":
        state._r7b_dummy_depth = 1
    elif case == "capture":
        kw["for_capture"] = True
    elif case == "not_ready":
        state._r7b_graphs_ready = False
    elif case == "unknown":
        batch.req_ids[0] = "new_unknown"
    elif case == "full":
        mode = "FULL"
    elif case == "pure_prefill":
        batch.is_prefilling_np[:] = True
    elif case == "pure_decode":
        batch.is_prefilling_np[:] = False
    elif case == "tail_as_decode":
        batch.prefill_runs_as_decode_np = np.array([False, True])
    g._r5_prefill_count = 7
    prepare(state, batch, mode, **kw)
    assert trace[0] == ("global_flush",) and not g.lazy_step and g._r5_prefill_count == 0

def test_prefill_guard_only_allows_registered_flushed_prefill_slice():
    g = NS(lazy_step=True, _r5_prefill_count=1)
    layer = NS(prefix="layer")
    m = NS(num_prefills=1, num_spec_decodes=0, num_decodes=0)

    def denied(*args, **kw):
        raise RuntimeError("unexpected lazy core")

    wrapper = speed.guarded_prefill(
        denied,
        lambda *args, **kw: "prefill",
        {id(layer): (g, 0)},
        lambda: NS(attn_metadata={"layer": m}),
    )
    assert wrapper(layer) == "prefill"
    for field in ("num_spec_decodes", "num_decodes"):
        setattr(m, field, 1)
        with pytest.raises(RuntimeError):
            wrapper(layer)
        setattr(m, field, 0)
    g._r5_prefill_count = 0
    with pytest.raises(RuntimeError):
        wrapper(layer)

def test_outer_dummy_wrapper_unwraps_to_live_closure_without_editing_source():
    groups, requests, prepare, mode = {}, {}, lambda: None, "lazy"

    def native():
        return groups, requests, prepare, mode

    @functools.wraps(native)
    def outer():
        return native()

    found, state = speed.closure_with(outer, ("groups", "requests", "prepare", "mode"))
    assert found is native and state["groups"] is groups

class FakeKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def call(*args, **kw):
            self.calls.append((grid, args, kw))

        return call

def test_sparse_launch_contract_matches_pinned_positional_arguments(monkeypatch):
    monkeypatch.setattr(speed, "_triton", NS(next_power_of_2=lambda x: 1 << (x - 1).bit_length()))
    ids = torch.zeros(4, 4, 16, dtype=torch.long)
    scores = torch.zeros(4, 4, 16)
    audit = turbo.Audit()
    dense, stats, residual = FakeKernel(), FakeKernel(), FakeKernel()
    token = speed._ACTIVE.set((ids, scores))
    try:
        a = list(range(21))
        a[19] = 248320
        a[20] = 20
        speed.StatsLaunch(dense, stats, audit)[(20, 31)](*a, HAS_DRAFT_LOGITS=True, BLOCK_SIZE=8192)
        assert dense.calls[0][2]["HAS_DRAFT_LOGITS"] is False
        assert stats.calls[0][0] == (20,)
        assert stats.calls[0][1][:4] == (6, 7, 8, 9)
        assert stats.calls[0][1][6:] == (15, 16, 17, 18, 248320, 20)
        b = list(range(24))
        b[21] = 248320
        b[22] = 20
        b[23] = 31
        speed.ResidualLaunch(dense, residual, audit)[(20, 31)](
            *b, BLOCK_SIZE=8192, PADDED_VOCAB_NUM_BLOCKS=32
        )
        assert residual.calls[0][0] == (20,)
        assert residual.calls[0][1][11:] == (12, 13, 14, 15, 16, 17, 18, 19, 20, 20)
        assert residual.calls[0][2]["NB"] == 31
    finally:
        speed._ACTIVE.reset(token)
    speed.StatsLaunch(dense, stats, audit)[(20, 31)](*a, HAS_DRAFT_LOGITS=True, BLOCK_SIZE=8192)
    assert dense.calls[-1][2]["HAS_DRAFT_LOGITS"] is True

def test_registry_does_not_leak_to_other_models_and_context_resets(monkeypatch):
    monkeypatch.setattr(speed, "_CACHE", speed.weakref.WeakKeyDictionary())
    global _compute_local_logits_stats_kernel, _compute_local_residual_mass_kernel
    _compute_local_logits_stats_kernel = "dense stats"
    _compute_local_residual_mass_kernel = "dense residual"

    def native(target_logits, draft_logits_cache):
        return (
            _compute_local_logits_stats_kernel,
            _compute_local_residual_mass_kernel,
            speed._ACTIVE.get(),
        )

    wrapped = speed.isolated_rejection(native, "sparse stats", "sparse residual")

    class Cache:
        values = torch.empty(1, 4, 16)

    cache, other = Cache(), Cache()
    ids, scores = torch.zeros(1, 4, 2), torch.zeros(1, 4, 2)
    speed._CACHE[cache] = (ids, scores)
    assert wrapped(torch.empty(1, 16), cache) == (
        "sparse stats",
        "sparse residual",
        (ids, scores),
    )
    assert wrapped(torch.empty(1, 16), other) == ("dense stats", "dense residual", None)
    assert wrapped(torch.empty(1, 17), cache) == ("dense stats", "dense residual", None)
    assert wrapped(torch.empty(1, 16), None) == ("dense stats", "dense residual", None)
    assert speed._ACTIVE.get() is None

def test_default_install_is_noop_and_cpu_import_needs_no_vllm(monkeypatch):
    monkeypatch.delenv("Q35_R5_PARTIAL_PREFILL_FLUSH", raising=False)
    monkeypatch.delenv("Q35_R5_SPARSE_VERIFY", raising=False)
    assert speed.install() is None
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [0.0, 1e-8, 0.1, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("block", [False, True])
def test_sparse_identity_matches_dense_random_extremes(dtype, alpha, block):
    gen = torch.Generator().manual_seed(771)
    p = torch.softmax(torch.randn(128, 4096, generator=gen, dtype=dtype) * 4, -1)
    ids = torch.stack([torch.randperm(4096, generator=gen)[:32] for _ in range(128)])
    qs = torch.softmax(torch.randn(128, 32, generator=gen, dtype=dtype) * 6, -1)
    # Include exact 0/1 mass and sparse support misses.
    p[0].zero_()
    p[0, ids[0, 0]] = 1
    qs[1].zero_()
    qs[1, 0] = 1
    q = torch.zeros_like(p).scatter_(-1, ids, qs)
    dense = (alpha * p - q if block else p - alpha * q).clamp_min(0).sum(-1)
    actual = speed.sparse_mass(p, qs, ids, alpha, block=block)
    assert (actual - dense).abs().max() < (1e-6 if dtype == torch.float32 else 1e-12)

def test_sparse_q_normalization_and_temperature_matches_full_vocab():
    scores = torch.tensor([[-12.0, 1.0, 4.0], [100.0, 99.0, -1.0]], dtype=torch.float64)
    ids = torch.tensor([[1, 4, 9], [2, 5, 7]])
    for temp in (0.1, 1.0, 2.0):
        full = torch.full((2, 16), -torch.inf, dtype=torch.float64).scatter_(-1, ids, scores)
        assert torch.allclose(
            torch.logsumexp(scores / temp, -1), torch.logsumexp(full / temp, -1), atol=1e-12, rtol=0
        )

class Ptr:
    """Tiny tensor-pointer oracle to execute the *actual* Triton function AST."""

    def __init__(self, value, index=0):
        self.value, self.index = value.flatten(), torch.as_tensor(index, dtype=torch.long)

    def __add__(self, offset):
        return Ptr(self.value, self.index + offset)

    def __sub__(self, offset):
        return Ptr(self.value, self.index - offset)

class CpuTL:
    int64 = torch.int64
    float32 = torch.float32
    pid = 0

    @classmethod
    def program_id(cls, axis):
        return torch.tensor(cls.pid)

    @staticmethod
    def arange(a, b):
        return torch.arange(a, b)

    @staticmethod
    def load(ptr, mask=True, other=0.0):
        mask = torch.as_tensor(mask).expand(ptr.index.shape)
        index = torch.where(mask, ptr.index, 0)
        return torch.where(mask, ptr.value[index], torch.as_tensor(other, dtype=ptr.value.dtype))

    @staticmethod
    def store(ptr, value, mask=True):
        mask = torch.as_tensor(mask).expand(ptr.index.shape)
        value = torch.as_tensor(value, dtype=ptr.value.dtype).expand(ptr.index.shape)
        ptr.value[ptr.index[mask]] = value[mask]

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def minimum(a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    where = staticmethod(torch.where)
    exp = staticmethod(torch.exp)
    log = staticmethod(torch.log)

    @staticmethod
    def sum(a, axis):
        return a.sum(axis)

    @staticmethod
    def max(a, axis):
        return a.max(axis).values

def cpu_kernels():
    tree = ast.parse(Path(speed.__file__).read_text())
    funcs = []
    for node in tree.body:
        if isinstance(node, ast.If):
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef):
                    fn.decorator_list = []
                    for a in fn.args.args:
                        a.annotation = None
                    funcs.append(fn)
    scope = {"tl": CpuTL}
    exec(  # noqa: S102 -- execute only kernel AST from this repository, with CPU pointers
        compile(
            ast.fix_missing_locations(ast.Module(body=funcs, type_ignores=[])), "cpu-r5d", "exec"
        ),
        scope,
    )
    return scope

def test_actual_sparse_gpu_kernel_formulas_mapping_temperature_and_bonus_on_cpu():
    funcs = cpu_kernels()
    k, steps, nb = 4, 2, 2
    scores = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 3.0]],
            [[4.0, 3.0, 2.0, 1.0], [0.0, 1.0, -2.0, 3.0]],
        ]
    )
    persistent = torch.full((3, steps, k), -torch.inf)
    reqs = torch.tensor([2, 2, 0, 0])
    for i in range(4):
        CpuTL.pid = i
        funcs["_persist_scores"](Ptr(persistent), Ptr(scores), Ptr(reqs), None, k, steps, k)
    assert torch.equal(persistent[2], scores[0]) and torch.equal(persistent[0], scores[1])
    assert torch.isneginf(persistent[1]).all()
    ids = torch.tensor(
        [
            [[1, 2, 3, 4], [5, 6, 7, 8]],
            [[0, 1, 2, 3], [0, 1, 2, 3]],
            [[9, 10, 11, 12], [13, 14, 15, 16]],
        ]
    )
    temps = torch.tensor([0.7, 1.0, 1.4])
    expanded = torch.tensor([2, 2, 2, 0, 0, 0])
    positions = torch.tensor([0, 1, 2, 0, 1, 2])
    dm = torch.full((6, nb), float("nan"))
    ds = dm.clone()
    for i in range(6):
        CpuTL.pid = i
        funcs["_sparse_stats"](
            Ptr(dm),
            nb,
            Ptr(ds),
            nb,
            Ptr(ids),
            Ptr(persistent),
            None,
            Ptr(expanded),
            Ptr(positions),
            Ptr(temps),
            64,
            6,
            k,
            steps,
            nb,
            k,
            nb,
        )
    for i in (0, 1, 3, 4):
        req, step = int(expanded[i]), int(positions[i])
        got = funcs["_lse"](Ptr(dm), nb, Ptr(ds), nb, i, nb, nb)
        assert torch.allclose(
            got, torch.logsumexp(persistent[req, step] / temps[req], 0), atol=1e-6, rtol=0
        )
    assert dm[[2, 5]].isnan().all()  # no invalid step-2 access at bonus rows
    target = torch.randn(6, 64, generator=torch.Generator().manual_seed(71))
    blocks = target.view(6, nb, 32)
    tm = blocks.max(-1).values
    tsum = torch.exp(blocks - tm[..., None]).sum(-1)
    joint = torch.full((6,), np.log(0.7), dtype=torch.float32)
    sampled = torch.zeros(6, dtype=torch.long)
    out = torch.full((6, nb), float("nan"))
    for i in range(6):
        CpuTL.pid = i
        funcs["_sparse_residual"](
            Ptr(out),
            nb,
            Ptr(joint),
            Ptr(target),
            64,
            Ptr(tm),
            nb,
            Ptr(tsum),
            nb,
            Ptr(ids),
            Ptr(persistent),
            None,
            Ptr(dm),
            nb,
            Ptr(ds),
            nb,
            Ptr(sampled),
            Ptr(expanded),
            Ptr(positions),
            Ptr(temps),
            6,
            k,
            steps,
            nb,
            k,
            nb,
        )
    for i in (1, 4):
        req = int(expanded[i])
        lse = funcs["_lse"](Ptr(tm), nb, Ptr(tsum), nb, i, nb, nb)
        p = torch.exp(target[i] - lse)
        q = torch.zeros(64)
        q[ids[req, 1]] = torch.softmax(persistent[req, 1] / temps[req], 0)
        expected = (0.7 * p - q).clamp_min(0).sum()
        assert abs(out[i].sum() - expected) < 1e-6
    assert out[[0, 2, 3, 5]].isnan().all()



def test_dynk_k15_warmup_uses_dense_q_instead_of_k7_sidecar(monkeypatch):
    monkeypatch.setattr(speed, "_CACHE", speed.weakref.WeakKeyDictionary())
    class Cache:
        # The final request row exposes the OOB hidden by adjacent request rows.
        values = torch.full((1, 15, 64), -torch.inf)
    cache = Cache()
    cache.values[:, 7:, 0] = 0  # exact warmup delta-q tail
    ids = torch.zeros(1, 7, 16, dtype=torch.long)
    scores = torch.zeros(1, 7, 16)
    speed._CACHE[cache] = (ids, scores)
    funcs = cpu_kernels()
    dm, ds = torch.zeros(16, 1), torch.zeros(16, 1)
    steps, reqs, temps = torch.arange(16), torch.zeros(16, dtype=torch.long), torch.ones(1)
    CpuTL.pid = 7
    # Reproduce the actual old Triton AST's invalid access on CPU.
    with pytest.raises(IndexError):
        funcs['_sparse_stats'](Ptr(dm), 1, Ptr(ds), 1, Ptr(ids), Ptr(scores), None,
                               Ptr(reqs), Ptr(steps), Ptr(temps), 64, 16, 16, 7, 1, 16, 1)

    def native(target_logits, draft_logits_cache):
        assert speed._ACTIVE.get() is None  # no sparse stats/residual launches
        return torch.softmax(draft_logits_cache.values[:, 7:], -1)

    result = speed.isolated_rejection(native, 'forbidden stats', 'forbidden residual')(
        torch.zeros(16, 64), cache)
    expected = torch.zeros(1, 8, 64)
    expected[..., 0] = 1
    assert torch.equal(result, expected)
