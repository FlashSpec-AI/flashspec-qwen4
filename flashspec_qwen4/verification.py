# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import atexit
import inspect
import os
import types
import weakref
from contextvars import ContextVar
from functools import wraps

_ACTIVE = ContextVar("r5_sparse_cache", default=None)
_CACHE = weakref.WeakKeyDictionary()
_INSTALLED = False


def closure_with(fn, names):
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        state = inspect.getclosurevars(fn).nonlocals
        if set(names) <= state.keys():
            return fn, state
        fn = getattr(fn, "__wrapped__", None) or state.get("original") or state.get("prepare")
    raise RuntimeError(f"R5D cannot find native closure {names}")


def partial_prepare(original, state, audit, flush):
    groups, requests, prepare = state["groups"], state["requests"], state["prepare"]

    @wraps(original)
    def call(self, *args, **kw):
        import numpy as np

        batch = kw.get("input_batch", args[0] if args else None)
        mode = kw.get("cudagraph_mode", args[1] if len(args) > 1 else None)
        capture = kw.get("for_capture", args[6] if len(args) > 6 else False)
        for group in groups.values():
            group._r5_prefill_count = 0
        flags = np.asarray(batch.is_prefilling_np, dtype=bool)
        as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
        if as_decode is not None:
            flags = flags & ~as_decode
        eligible = (
            state["mode"] == "lazy"
            and not capture
            and not getattr(self, "_r7b_dummy_depth", 0)
            and getattr(self, "_r7b_graphs_ready", False)
            and str(mode).split(".")[-1] in ("NONE", "PIECEWISE")
            and flags.any()
            and not flags.all()
            and len(flags) == len(batch.req_ids)
            and all(rid in requests for rid in batch.req_ids)
        )
        if not eligible:
            return original(self, *args, **kw)

        for rid, index in zip(batch.req_ids, batch.idx_mapping_np):
            for group in groups.values():
                group.pool.bind(requests[rid][id(group)], int(index) + 1)
        for group in groups.values():
            slots = sorted(
                {requests[rid][id(group)] for rid, prefill in zip(batch.req_ids, flags) if prefill}
            )
            flush(group, slots)
            audit.counts["partial_prefill_flushes"] += 1
            audit.counts["flushed_prefill_slots"] += len(slots)
            group._r5_prefill_count = int(flags.sum())
            group.lazy_step = True
        audit.counts["skipped_global_flush_all"] += 1
        audit.counts["preserved_lazy_decode_steps"] += 1
        if (
            audit.counts["preserved_lazy_decode_steps"] == 1
            or audit.counts["preserved_lazy_decode_steps"] % 100 == 0
        ):
            audit.dump(quiet=True)
        try:
            return prepare(self, *args, **kw)
        except BaseException:
            for group in groups.values():
                group._r5_prefill_count = 0
            raise

    return call


def guarded_prefill(original, core, layers, context):
    @wraps(original)
    def call(self, *args, **kw):
        entry = layers.get(id(self))
        if entry is not None:
            group = entry[0]
            metadata = context().attn_metadata
            m = metadata.get(self.prefix) if isinstance(metadata, dict) else None

            if (
                group.lazy_step
                and getattr(group, "_r5_prefill_count", 0)
                and m is not None
                and m.num_prefills == group._r5_prefill_count
                and m.num_spec_decodes == 0
                and m.num_decodes == 0
            ):
                return core(self, *args, **kw)
        return original(self, *args, **kw)

    return call


def sparse_mass(p, q_support, ids, alpha=1.0, *, block=False):
    selected = p.gather(-1, ids)


    total = p.sum(-1)
    if block:
        return (alpha * total - (alpha * selected).minimum(q_support).sum(-1)).clamp_min(0)
    return (total - selected.minimum(alpha * q_support).sum(-1)).clamp_min(0)


def isolated_rejection(original, stats, residual):
    scope = dict(original.__globals__)
    scope["_compute_local_logits_stats_kernel"] = stats
    scope["_compute_local_residual_mass_kernel"] = residual
    clone = types.FunctionType(
        original.__code__, scope, original.__name__, original.__defaults__, original.__closure__
    )
    clone.__kwdefaults__ = original.__kwdefaults__

    @wraps(original)
    def call(*args, **kw):
        cache = kw.get("draft_logits_cache", args[1] if len(args) > 1 else None)
        sparse = _CACHE.get(cache) if cache is not None else None
        target = kw.get("target_logits", args[0] if args else None)
        if cache is not None and target.shape[-1] != cache.values.shape[-1]:
            sparse = None
        # Sparse sidecars must represent every dense q-cache column. Dynamic K
        # adds delta-q tail columns that the K7 candidate sampler does not own.
        if sparse is not None and sparse[0].shape[:2] != cache.values.shape[:2]:
            sparse = None
        if sparse is None:
            return original(*args, **kw)
        token = _ACTIVE.set(sparse)
        try:
            return clone(*args, **kw)
        finally:
            _ACTIVE.reset(token)

    return call


class StatsLaunch:
    def __init__(self, original, kernel, audit):
        self.original, self.kernel, self.audit = original, kernel, audit

    def __getitem__(self, grid):
        def launch(*a, **kw):
            sidecar = _ACTIVE.get()
            if sidecar is None or not kw.get("HAS_DRAFT_LOGITS"):
                return self.original[grid](*a, **kw)
            dense_kw = dict(kw, HAS_DRAFT_LOGITS=False)
            result = self.original[grid](*a, **dense_kw)
            ids, scores = sidecar
            rows = a[20]
            self.kernel[(rows,)](
                a[6],
                a[7],
                a[8],
                a[9],
                ids,
                scores,
                a[15],
                a[16],
                a[17],
                a[18],
                a[19],
                rows,
                K=ids.shape[2],
                STEPS=ids.shape[1],
                NB=grid[1],
                BK=_triton.next_power_of_2(ids.shape[2]),
                BB=_triton.next_power_of_2(grid[1]),
                num_warps=1,
            )
            self.audit.counts["sparse_stats_launches"] += 1
            if (
                self.audit.counts["sparse_stats_launches"] == 1
                or self.audit.counts["sparse_stats_launches"] % 1000 == 0
            ):
                self.audit.dump(quiet=True)
            return result

        return launch


class ResidualLaunch:
    def __init__(self, original, kernel, audit):
        self.original, self.kernel, self.audit = original, kernel, audit

    def __getitem__(self, grid):
        def launch(*a, **kw):
            sidecar = _ACTIVE.get()
            if sidecar is None:
                return self.original[grid](*a, **kw)
            ids, scores = sidecar
            self.kernel[(a[22],)](
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5],
                a[6],
                a[7],
                a[8],
                ids,
                scores,
                a[12],
                a[13],
                a[14],
                a[15],
                a[16],
                a[17],
                a[18],
                a[19],
                a[20],
                a[22],
                K=ids.shape[2],
                STEPS=ids.shape[1],
                NB=a[23],
                BK=_triton.next_power_of_2(ids.shape[2]),
                BB=kw["PADDED_VOCAB_NUM_BLOCKS"],
                num_warps=1,
            )
            self.audit.counts["sparse_residual_launches"] += 1
            if (
                self.audit.counts["sparse_residual_launches"] == 1
                or self.audit.counts["sparse_residual_launches"] % 1000 == 0
            ):
                self.audit.dump(quiet=True)

        return launch


try:
    import triton as _triton
    import triton.language as tl
except ImportError:
    _triton = None


if _triton is not None:

    @_triton.jit
    def _row(req, mapping):
        if mapping is not None:
            req = tl.load(mapping + req, mask=req >= 0, other=-1)
        return tl.maximum(req, 0).to(tl.int64)

    @_triton.jit
    def _lse(maxes, ms, sums, ss, row, NB: tl.constexpr, BB: tl.constexpr):
        b = tl.arange(0, BB)
        m = tl.load(maxes + row * ms + b, b < NB, float("-inf"))
        s = tl.load(sums + row * ss + b, b < NB, 0.0)
        maximum = tl.max(m, 0)
        return maximum + tl.log(tl.sum(s * tl.exp(m - maximum), 0))

    @_triton.jit
    def _persist_scores(
        out, scores, reqs, mapping, K: tl.constexpr, STEPS: tl.constexpr, BK: tl.constexpr
    ):
        flat = tl.program_id(0)
        req = tl.load(reqs + flat)
        row = _row(req, mapping)
        k = tl.arange(0, BK)
        v = tl.load(scores + flat * K + k, k < K, float("-inf"))
        tl.store(out + (row * STEPS + flat % STEPS) * K + k, v, (k < K) & (req >= 0))

    @_triton.jit(do_not_specialize=["rows"])
    def _sparse_stats(
        dm,
        dms,
        ds,
        dss,
        ids,
        scores,
        mapping,
        reqs,
        steps,
        temps,
        vocab,
        rows,
        K: tl.constexpr,
        STEPS: tl.constexpr,
        NB: tl.constexpr,
        BK: tl.constexpr,
        BB: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64)
        nxt = tl.load(steps + i + 1, i + 1 < rows, 0)
        req = tl.load(reqs + i).to(tl.int64)
        temp = tl.load(temps + req)
        if nxt == 0 or temp == 0.0:
            return
        step = tl.load(steps + i)
        row = _row(req, mapping)
        k = tl.arange(0, BK)
        token = tl.load(ids + (row * STEPS + step) * K + k, k < K, 0)
        x = (
            tl.load(scores + (row * STEPS + step) * K + k, (k < K) & (token < vocab), float("-inf"))
            / temp
        )
        m = tl.max(x, 0)
        s = tl.sum(tl.exp(x - m), 0)
        b = tl.arange(0, BB)
        tl.store(dm + i * dms + b, tl.where(b == 0, m, float("-inf")), b < NB)
        tl.store(ds + i * dss + b, tl.where(b == 0, s, 0.0), b < NB)

    @_triton.jit(do_not_specialize=["rows"])
    def _sparse_residual(
        out,
        stride,
        joint,
        target,
        ts,
        tm,
        tms,
        tsum,
        tss,
        ids,
        scores,
        mapping,
        dm,
        dms,
        ds,
        dss,
        sampled,
        reqs,
        steps,
        temps,
        rows,
        K: tl.constexpr,
        STEPS: tl.constexpr,
        NB: tl.constexpr,
        BK: tl.constexpr,
        BB: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64)
        step = tl.load(steps + i)
        nxt = tl.load(steps + i + 1, i + 1 < rows, 0)
        if step == 0 or nxt == 0:
            return
        if tl.load(sampled + i + 1) < 0:
            return
        req = tl.load(reqs + i).to(tl.int64)
        temp = tl.load(temps + req)
        if temp == 0.0:
            return
        row = _row(req, mapping)
        k = tl.arange(0, BK)
        token = tl.load(ids + (row * STEPS + step) * K + k, k < K, 0)
        t = tl.load(target + i * ts + token, k < K, float("-inf")).to(tl.float32)
        q = tl.load(scores + (row * STEPS + step) * K + k, k < K, float("-inf")) / temp
        plse = _lse(tm, tms, tsum, tss, i, NB, BB)
        qlse = _lse(dm, dms, ds, dss, i, NB, BB)
        prefix = tl.exp(tl.load(joint + i - 1))

        overlap = tl.sum(tl.minimum(prefix * tl.exp(t - plse), tl.exp(q - qlse)), 0)
        blocks = tl.arange(0, BB)
        maxima = tl.load(tm + i * tms + blocks, blocks < NB, float("-inf"))
        sums = tl.load(tsum + i * tss + blocks, blocks < NB, 0.0)
        total = tl.sum(sums * tl.exp(maxima - plse), 0)
        mass = tl.maximum(prefix * total - overlap, 0.0)
        b = tl.arange(0, BB)
        tl.store(out + i * stride + b, tl.where(b == 0, mass, 0.0), b < NB)


def install_sparse(audit):
    import torch
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as utils
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
        CandidateSampler,
        DFlash2Speculator,
    )

    init = DFlash2Speculator.__init__

    @wraps(init)
    def initialize(self, *args, **kw):
        init(self, *args, **kw)

        if (
            type(self) is DFlash2Speculator
            and self.vllm_config.parallel_config.tensor_parallel_size == 1
        ):
            self.candidate_sampler._r5_sparse = True
            self.candidate_sampler._r5_scores = torch.empty_like(self.candidate_sampler.scores)

    DFlash2Speculator.__init__ = initialize
    cache = CandidateSampler._cache_draft_logits

    @wraps(cache)
    def cache_logits(self, candidate_ids, num_sample, idx_mapping, draft_logits):
        result = cache(self, candidate_ids, num_sample, idx_mapping, draft_logits)
        if getattr(self, "_r5_sparse", False):
            _persist_scores[(num_sample,)](
                self._r5_scores,
                self.scores,
                idx_mapping,
                draft_logits.row_mapping,
                K=self.top_k,
                STEPS=self.num_steps,
                BK=_triton.next_power_of_2(self.top_k),
                num_warps=1,
            )
            _CACHE[draft_logits] = (self.cached_candidate_ids, self._r5_scores)
        return result

    CandidateSampler._cache_draft_logits = cache_logits
    original = utils.rejection_sample
    private = isolated_rejection(
        original,
        StatsLaunch(utils._compute_local_logits_stats_kernel, _sparse_stats, audit),
        ResidualLaunch(utils._compute_local_residual_mass_kernel, _sparse_residual, audit),
    )
    if rejection_sampler.rejection_sample is not original:
        raise RuntimeError("R5D unknown rejection wrapper; refusing sparse q registration")
    utils.rejection_sample = rejection_sampler.rejection_sample = private


def install():
    global _INSTALLED
    d1 = os.environ.get("Q35_R5_PARTIAL_PREFILL_FLUSH") == "1"
    d3 = os.environ.get("Q35_R5_SPARSE_VERIFY") == "1"
    if _INSTALLED or not (d1 or d3):
        return
    from .scheduling import Audit, flush_selected

    audit = Audit(os.environ.get("Q35_R5_AUDIT_DIR"))
    audit.config = {"partial_prefill_flush": d1, "sparse_verify": d3}
    if d1:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState as State

        _, state = closure_with(State.prepare_attn, ("groups", "requests", "prepare", "mode"))
        r11_prepare, _ = closure_with(State.prepare_attn, ("groups", "requests", "prepare", "mode"))
        replacement = partial_prepare(r11_prepare, state, audit, flush_selected)

        if State.prepare_attn is r11_prepare:
            State.prepare_attn = replacement
        else:
            fn = State.prepare_attn
            while fn is not r11_prepare:
                nonlocals = inspect.getclosurevars(fn).nonlocals
                child = getattr(fn, "__wrapped__", None) or nonlocals.get("original")
                if child is r11_prepare:
                    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__))
                    matching = [cell for cell in cells.values() if cell.cell_contents is child]
                    if len(matching) != 1:
                        raise RuntimeError("R5D ambiguous prepare wrapper")
                    matching[0].cell_contents = replacement
                    fn.__wrapped__ = replacement
                    break
                fn = child
        _, guarded = closure_with(q.QwenGatedDeltaNetAttention._forward_core, ("layers", "core"))
        q.QwenGatedDeltaNetAttention._forward_core = guarded_prefill(
            q.QwenGatedDeltaNetAttention._forward_core,
            guarded["core"],
            guarded["layers"],
            q.get_forward_context,
        )
    if d3:
        if _triton is None:
            raise RuntimeError("R5D sparse verification requires Triton")
        install_sparse(audit)
    atexit.register(audit.dump)
    _INSTALLED = True
    print("Q35 R5D enabled " + str(audit.config), flush=True)


