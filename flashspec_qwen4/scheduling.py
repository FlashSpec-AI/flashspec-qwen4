# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import atexit
import inspect
import json
import math
import os
import re
import time
from collections import Counter
from functools import wraps
from pathlib import Path

_INSTALLED = False
_AUDIT = None


def settings(env=None):
    e = os.environ if env is None else env
    result = {
        "coalesce": e.get("Q35_R4_COALESCE", "1") == "1",
        "quiet": e.get("Q35_R4_QUIET", "1") == "1",
        "single": e.get("Q35_R4_SINGLE_BYPASS", "1") == "1",
        "calibrate": e.get("Q35_R4_CALIBRATE_AV", "1") == "1",
        "batch_flush": e.get("Q35_R4_BATCH_FLUSH", "0") == "1",
        "min_batch": int(e.get("Q35_R4_PREFILL_COALESCE_MIN", "4")),
        "min_tokens": int(e.get("Q35_R4_PREFILL_COALESCE_MIN_TOKENS", "0")),
        "max_wait": int(e.get("Q35_R4_PREFILL_COALESCE_MAX_WAIT_STEPS", "2")),
        "slope": float(e.get("Q35_R4_AV_SLOPE", "0.0303")),
    }
    if result["min_batch"] < 1 or result["max_wait"] < 0 or result["min_tokens"] < 0:
        raise ValueError("invalid coalescing limits")
    if not math.isfinite(result["slope"]) or result["slope"] <= 0:
        raise ValueError("Q35_R4_AV_SLOPE must be finite and positive")
    if int(e.get("Q35_R4_HIGHC_KDRAFT", "0")):
        raise ValueError(
            "dynamic K_draft unavailable: DFlash query/conv/sampler/FULL graph are K=7"
        )
    return result


class Audit:
    def __init__(self, directory=None):
        self.directory = directory
        self.counts = Counter()
        self.by_num_reqs = {}
        self.quiet = {}
        self.config = {}
        self.finalized = set()
        self.last_checkpoint = 0.0

    def dump(self, component=None, *, quiet=False):
        if component:
            self.finalized.add(component)
        data = {
            "schema_version": 1,
            "written_ns": time.time_ns(),
            "pid": os.getpid(),
            "counts": dict(self.counts),
            "by_num_reqs": self.by_num_reqs,
            "quiet": self.quiet,
            "config": self.config,
            "finalized": sorted(self.finalized),
        }
        if self.directory:
            root = Path(self.directory)
            root.mkdir(parents=True, exist_ok=True)
            path = root / f"r4a_{os.getpid()}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, sort_keys=True))
            temp.replace(path)
        self.last_checkpoint = time.monotonic()
        if not quiet:
            print("Q35 R4 summary " + json.dumps(data, sort_keys=True), flush=True)
        return data


def bounded_print(original, prefix, audit, interval=2000):

    def emit(*args, **kwargs):
        text = str(args[0]) if args else ""
        if not text.startswith(prefix):
            return original(*args, **kwargs)
        row = audit.quiet.setdefault(prefix, {"calls": 0, "emitted": 0, "last": ""})
        row["calls"] += 1
        row["last"] = text
        if row["calls"] == 1 or row["calls"] % interval == 0:
            row["emitted"] += 1
            return original(*args, **kwargs)
        return None

    return emit


class Coalescer:
    def __init__(self, min_batch=4, max_wait=2, min_tokens=0):
        self.min_batch, self.max_wait, self.waited = min_batch, max_wait, 0
        self.min_tokens = min_tokens
        self.started = None

    def hold(self, active_decode, pending, audit, pending_tokens=0, chunked=False):
        below = pending_tokens < self.min_tokens if self.min_tokens else pending < self.min_batch
        hold = (
            active_decode
            and pending > 0
            and below
            and self.waited < self.max_wait
            and not (self.min_tokens and chunked)
        )
        if hold:
            if not self.waited:
                self.started = time.monotonic()
            self.waited += 1
            audit.counts["deferred_steps"] += 1
            audit.counts["max_own_wait_steps"] = max(
                audit.counts["max_own_wait_steps"], self.waited
            )
        else:
            if pending:
                audit.counts["prefill_releases"] += 1
                audit.counts["pending_prefill_tokens_on_release"] += pending_tokens
                audit.counts["last_pending_prefill_tokens_on_release"] = pending_tokens
            if self.started is not None:
                audit.counts["max_own_wait_ms"] = max(
                    audit.counts["max_own_wait_ms"], (time.monotonic() - self.started) * 1000
                )
            self.waited, self.started = 0, None
        return hold


def scheduler_wrapper(original, cfg, audit):
    @wraps(original)
    def schedule(self, throttle_prefills=False):
        requests = getattr(self, "requests", {})
        running = self.running
        queues = [
            getattr(self, name, ())
            for name in ("waiting", "kv_holding_waiting", "async_kv_waiting")
        ]
        pending = sum(len(q) for q in queues) + sum(r.is_prefill_chunk for r in running)
        pending_requests = {id(r): r for q in queues for r in q}
        pending_requests.update(
            {id(r): r for r in running if getattr(r, "is_prefill_chunk", False)}
        )
        pending_tokens = sum(
            max(0, getattr(r, "num_tokens", 0) - getattr(r, "num_computed_tokens", 0))
            for r in pending_requests.values()
        )
        prefill_ids = {r.request_id for r in running if r.is_prefill_chunk}

        prefill_ids.update(
            rid
            for rid, r in requests.items()
            if r.is_prefill_chunk or r.num_computed_tokens < r.num_tokens - 1
        )
        if not hasattr(self, "_q35_r4_coalescer"):
            self._q35_r4_coalescer = Coalescer(
                cfg["min_batch"], cfg["max_wait"], cfg.get("min_tokens", 0)
            )
        own_hold = cfg["coalesce"] and self._q35_r4_coalescer.hold(
            any(not r.is_prefill_chunk for r in running),
            pending,
            audit,
            pending_tokens,
            chunked=any(r.is_prefill_chunk for r in running),
        )
        capacity = self.prefill_capacity_bound
        if own_hold:

            self.prefill_capacity_bound = False
        try:
            out = original(self, throttle_prefills=throttle_prefills or own_hold)
        finally:
            if own_hold:
                self.prefill_capacity_bound = capacity
        ids = {rid for rid, n in out.num_scheduled_tokens.items() if n > 0}
        prefill = bool(ids & prefill_ids)
        decode = bool(ids - prefill_ids)
        label = (
            "mixed_prefill_steps"
            if prefill and decode
            else (
                "prefill_only_steps" if prefill else "decode_only_steps" if decode else "idle_steps"
            )
        )
        audit.counts["total_steps"] += 1
        audit.counts[label] += 1
        row = audit.by_num_reqs.setdefault(str(len(ids)), Counter())
        row["total_steps"] += 1
        row[label] += 1
        if audit.counts["total_steps"] == 1 or audit.counts["total_steps"] % 2000 == 0:
            audit.dump()
        elif time.monotonic() - audit.last_checkpoint >= 1.0:
            audit.dump(quiet=True)
        if not ids and getattr(self, "_q35_r4_was_busy", False):
            audit.dump()
        self._q35_r4_was_busy = bool(ids)
        return out

    return schedule


class CalibratedCost:

    def __init__(self, original, slope):
        self.original, self.slope = original, slope

    def __getattr__(self, name):
        return getattr(self.original, name)

    def verify_costs_range(self, num_reqs, b_start, count, **kwargs):
        import numpy as np

        base = float(self.original.verify_costs_range(num_reqs, num_reqs, 1)[0])
        anchor = self.original.pad_bucket(num_reqs)
        padded = np.array([self.original.pad_bucket(b) for b in range(b_start, b_start + count)])
        return np.maximum(base + self.slope * (padded - anchor), 1e-6)


def calibrated_solver(original, cfg, audit):
    @wraps(original)
    def solve(**kw):
        if (
            cfg["calibrate"]
            and not kw.get("has_prefill")
            and kw["num_non_draft_tokens_total"] == kw["num_reqs"]
        ):
            kw["cost_model"] = CalibratedCost(kw["cost_model"], cfg["slope"])
            audit.counts["av_calibrated_steps"] += 1
        return original(**kw)

    return solve


def single_bypass(original, audit):
    @wraps(original)
    def choose(self, num_tokens_per_req, draft_tokens):
        if len(num_tokens_per_req) == 1:
            rid, total = next(iter(num_tokens_per_req.items()))
            n = len(draft_tokens.get(rid, ()))
            slot = self.req_states.req_id_to_index[rid]
            state = self.req_states
            if (
                total - n == 1
                and n <= self.num_speculative_steps
                and state.num_computed_tokens_np[slot] + 1 >= state.prefill_len.np[slot]
                and n + self.num_bonus_tokens <= self._max_total_logits
            ):
                self._batch_budget = ({rid: n}, {rid: 1}, n)
                self._flashspec_prev_step_ts = None
                self._flashspec_prev_step_info = None
                audit.counts["single_bypass_steps"] += 1
                return total
        return original(self, num_tokens_per_req, draft_tokens)

    return choose


def single_confidences(original, audit):
    @wraps(original)
    def record(self, confidence_probs, input_batch):
        if input_batch.num_reqs == 1:


            audit.counts["single_confidence_copy_skips"] += 1
            return None
        return original(self, confidence_probs, input_batch)

    return record


def flush_selected(group, slots):
    import torch

    if not hasattr(group, "_q35_r4_counts"):
        group._q35_r4_counts = torch.zeros_like(group.pending)
        group._q35_r4_selected = torch.empty_like(group.pending)
        group._q35_r4_ids = torch.empty_like(group.pending, dtype=torch.int64)
    n = len(slots)
    ids = group._q35_r4_ids[:n]
    if ids.is_cuda:
        from vllm.utils.torch_utils import async_tensor_h2d


        async_tensor_h2d(slots, out=ids)
    else:
        ids.copy_(torch.tensor(slots, dtype=torch.int64))
    counts = group._q35_r4_counts
    selected = group._q35_r4_selected[:n]
    counts.zero_()
    torch.index_select(group.pending, 0, ids, out=selected)
    counts.index_copy_(0, ids, selected)
    group.commit(group.all_ids, counts, True)
    group.pending.index_fill_(0, ids, 0)


def finish_wrapper(original, groups, requests, audit, flush=flush_selected):
    @wraps(original)
    def finish(self, output):
        retired = output.finished_req_ids | (output.preempted_req_ids or set())
        saved = []
        try:
            for group in groups.values():
                slots = sorted({requests[rid][id(group)] for rid in retired if rid in requests})
                if len(slots) < 2:
                    continue
                if len(slots) > group.ids_buffer.numel():
                    raise RuntimeError("R4A retirement exceeds fixed metadata buffer")
                if any(slot not in group.pool.by_slot for slot in slots):
                    raise RuntimeError("R4A retirement ownership mismatch")
                flush(group, slots)
                audit.counts["batched_flush_calls"] += 1
                audit.counts["batched_flush_slots"] += len(slots)
                old = group.pool.flush
                selected = frozenset(slots)
                group.pool.flush = lambda slot, old=old, selected=selected: (
                    None if slot in selected else old(slot)
                )
                saved.append((group.pool, old))
            return original(self, output)
        finally:
            for pool, old in reversed(saved):
                pool.flush = old

    return finish


def shutdown_wrapper(original, audit, component):
    @wraps(original)
    def shutdown(*args, **kwargs):
        audit.dump(component)
        return original(*args, **kwargs)

    return shutdown


def install():
    global _INSTALLED, _AUDIT
    if _INSTALLED:
        return
    cfg = settings()
    if cfg["single"]:
        os.environ["FLASHSPEC_AV_SINGLE_FAST_PATH"] = "1"
    else:
        os.environ.pop("FLASHSPEC_AV_SINGLE_FAST_PATH", None)
    from . import runtime as weapons

    weapons.install()
    audit = _AUDIT = Audit(os.environ.get("Q35_R4_AUDIT_DIR"))
    audit.config = cfg
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    Scheduler.schedule = scheduler_wrapper(Scheduler.schedule, cfg, audit)
    Scheduler.shutdown = shutdown_wrapper(Scheduler.shutdown, audit, "scheduler")
    GPUModelRunner.shutdown = shutdown_wrapper(GPUModelRunner.shutdown, audit, "worker")
    if os.environ.get("Q35_BUCKET") == "1":
        from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
            AdaptiveVerificationManager,
        )

        from flashspec_qwen4 import av_budget as av

        av.choose_iter2_draft_budget = calibrated_solver(av.choose_iter2_draft_budget, cfg, audit)
        if cfg["single"]:
            AdaptiveVerificationManager.get_num_tokens = single_bypass(
                AdaptiveVerificationManager.get_num_tokens, audit
            )
            AdaptiveVerificationManager.record_confidences = single_confidences(
                AdaptiveVerificationManager.record_confidences, audit
            )
        if cfg["quiet"]:
            r15 = weapons.module("bucket")
            r15.print = bounded_print(print, "Round15 bucket=", audit)
    if os.environ.get("Q35_LAZY") == "1":
        r11 = weapons.module("lazy")
        if cfg["quiet"]:
            r11.print = bounded_print(print, "R11 remove flush ", audit)
        if cfg["batch_flush"]:
            from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

            fn = MambaHybridModelState.remove_request
            while True:
                state = inspect.getclosurevars(fn).nonlocals
                if "groups" in state and "requests" in state:
                    break
                fn = getattr(fn, "__wrapped__", None)
                if fn is None:
                    raise RuntimeError("R4A cannot find R11 retirement ownership")
            GPUModelRunner.finish_requests = finish_wrapper(
                GPUModelRunner.finish_requests, state["groups"], state["requests"], audit
            )
    elif cfg["batch_flush"]:
        raise RuntimeError("R4A batch flush requires Q35_LAZY=1")
    atexit.register(audit.dump)
    _INSTALLED = True
    print("Q35 R4 activated " + json.dumps(cfg), flush=True)


