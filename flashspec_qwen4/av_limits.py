# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import argparse
import atexit
import json
import os
from functools import wraps
from pathlib import Path

_INSTALLED = False


def diagnosis(vocab=248320, c=320, k=7):
    rows = max(1, 2**30 // (vocab * 4))
    return {
        "root_cause": "sampler single-chunk byte limit inherited by AV before budget optimization",
        "old_bytes": 2**30,
        "old_rows": rows,
        "old_draft_bound_at_c": max(0, rows - c),
        "full_rows": c * (k + 1),
        "full_logits_bytes": c * (k + 1) * vocab * 4,
        "evidence": {
            "byte_limit": "bf151b7eb:vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:32-44",
            "factory": "bf151b7eb:vllm/v1/worker/gpu/model_runner.py:765",
            "budget_truncation": "tasks/vllm_av/av_budget.py:3304-3308",
            "single_chunk_invariant": "bf151b7eb:vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:337-345",
            "manager_invariant": "bf151b7eb:vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:243-246",
        },
        "explanation": "1081 rows gives 761 draft slots at c=320, regardless of K=4 or K=7. "
        "The paid-bucket optimum may then be 1024/1040. It is not a CG-table ceiling. "
        "R15 refill cannot exceed max_draft_budget. Slope tuning cannot exceed truncated scores.",
        "limits": "Unlock does not guarantee T1 coverage under miscalibrated scores or a speedup; "
        "fixed-K draft cost remains. Test dev and math in the same configured engine.",
    }


class ChunkLimits:
    def __init__(self, original, max_bytes=4 * 2**30):
        self.original, self.max_bytes = original, max_bytes
        self.rows = {}

    def __call__(self, vocab_size):
        return max(self.original(vocab_size), self.rows.get(vocab_size, 0))

    def reserve(self, vocab, max_seqs, k, bonus=1):
        if min(vocab, max_seqs, bonus) <= 0 or k < 1:
            raise ValueError("invalid AV logits geometry")
        needed = max_seqs * (k + bonus)
        rows = max(self.original(vocab), self.rows.get(vocab, 0), needed)
        if rows * vocab * 4 > self.max_bytes:
            raise ValueError(
                f"R7A full verification needs {rows * vocab * 4} logits bytes; "
                f"Q35_R7_MAX_LOGITS_MIB budget is {self.max_bytes}; refusing silent recapping"
            )
        return rows


def factory_wrapper(original, limits, audit):
    @wraps(original)
    def create(**kw):
        if not kw["enable_adaptive_verification"]:
            return original(**kw)
        cfg = kw["vllm_config"]
        vocab = cfg.model_config.get_vocab_size()
        rows = limits.reserve(
            vocab,
            cfg.scheduler_config.max_num_seqs,
            kw["req_states"].num_speculative_steps,
            kw["num_bonus_tokens"],
        )
        kw["max_total_logits"] = max(kw["max_total_logits"], rows)
        if kw["max_total_logits"] * vocab * 4 > limits.max_bytes:
            raise ValueError("R7A existing AV ceiling exceeds configured byte budget")

        result = original(**kw)
        if result is not None:
            if result._max_total_logits != kw["max_total_logits"]:
                raise RuntimeError("R7A manager did not honor single-chunk limit")
            limits.rows[vocab] = kw["max_total_logits"]
            audit.config.update(
                old_rows=limits.original(vocab),
                new_rows=limits.rows[vocab],
                full_rows=rows,
                vocab=vocab,
                logits_bytes=limits.rows[vocab] * vocab * 4,
            )
            audit.counts["coupled_manager_installs"] += 1
            audit.dump(quiet=True)
        return result

    return create


def observing_solver(original, audit):
    @wraps(original)
    def solve(**kw):
        result = original(**kw)
        best, _, _, diag = result
        audit.counts["budget_steps"] += 1
        audit.counts["budget_bound_max"] = max(
            audit.counts["budget_bound_max"], kw["max_draft_budget"]
        )
        audit.counts["selected_total_max"] = max(
            audit.counts["selected_total_max"], kw["num_non_draft_tokens_total"] + best
        )
        if kw["num_non_draft_tokens_total"] + best > 1081:
            audit.counts["above_old_limit_steps"] += 1
        audit.config["last_budget"] = {
            "num_reqs": kw["num_reqs"],
            "max_drafts": kw["max_draft_budget"],
            "chosen_drafts": best,
            "chosen_total": kw["num_non_draft_tokens_total"] + best,
            "paid_total": diag["b_pad_chosen"],
            "mixed": diag["is_mixed"],
        }
        if audit.counts["budget_steps"] == 1 or audit.counts["budget_steps"] % 1000 == 0:
            audit.dump(quiet=True)
        return result

    return solve


def install():
    global _INSTALLED
    if _INSTALLED or os.environ.get("Q35_R7_UNLOCK_AV_CAP") != "1":
        return
    from vllm.v1.worker.gpu import model_runner as runner
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as sampler

    from flashspec_qwen4 import av_budget as av

    from .scheduling import Audit

    if runner.get_max_chunk_logits is not sampler.get_max_chunk_logits:
        raise RuntimeError("R7A unknown chunk-limit wrapper")
    if (
        runner.maybe_create_adaptive_verification_manager
        is not adaptive.maybe_create_adaptive_verification_manager
    ):
        raise RuntimeError("R7A unknown AV factory wrapper")
    max_bytes = int(os.environ.get("Q35_R7_MAX_LOGITS_MIB", "4096")) * 2**20
    if max_bytes < 2**30:
        raise ValueError("R7A byte budget must cover the native 1-GiB limit")
    audit = Audit(os.environ.get("Q35_R7_AUDIT_DIR"))
    audit.config = {"unlock": True, "max_logits_bytes": max_bytes}
    limits = ChunkLimits(sampler.get_max_chunk_logits, max_bytes)
    factory = factory_wrapper(adaptive.maybe_create_adaptive_verification_manager, limits, audit)
    runner.get_max_chunk_logits = sampler.get_max_chunk_logits = limits
    runner.maybe_create_adaptive_verification_manager = (
        adaptive.maybe_create_adaptive_verification_manager
    ) = factory
    av.choose_iter2_draft_budget = observing_solver(av.choose_iter2_draft_budget, audit)
    atexit.register(audit.dump)
    _INSTALLED = True
    print("Q35 R7A coupled AV/sampler limit enabled", flush=True)


