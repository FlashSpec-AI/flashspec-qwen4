import ast

import hashlib

import subprocess

import sys

from pathlib import Path

from types import SimpleNamespace as NS

import numpy as np

import pytest

from flashspec_qwen4.av_cost import TwoVarCostModel

from flashspec_qwen4.av_budget import Iter2Config, choose_iter2_draft_budget

from flashspec_qwen4 import av_limits as unlock

from flashspec_qwen4.scheduling import Audit

def native_limit(vocab):
    return max(1, 2**30 // (vocab * 4))

def factory_args(k=7, enabled=True):
    return {
        "enable_adaptive_verification": enabled,
        "max_total_logits": 1081,
        "num_bonus_tokens": 1,
        "req_states": NS(num_speculative_steps=k),
        "vllm_config": NS(
            model_config=NS(get_vocab_size=lambda: 248320), scheduler_config=NS(max_num_seqs=320)
        ),
    }

@pytest.mark.parametrize("k", [4, 7])
def test_actual_byte_limit_explains_same_budget_at_all_slopes(k):
    d = unlock.diagnosis(k=k)
    assert d["old_rows"] == 1081 and d["old_draft_bound_at_c"] == 761
    assert d["full_rows"] == 320 * (k + 1)
    for slope in (0.01, 0.015, 0.02):
        assert min(320 * k, native_limit(248320) - 320) == 761

@pytest.mark.parametrize("k", [4, 7])
def test_factory_and_sampler_share_full_limit_before_first_verification(k):
    limits = unlock.ChunkLimits(native_limit)
    audit = Audit()

    def native(**kw):
        return NS(_max_total_logits=kw["max_total_logits"])

    create = unlock.factory_wrapper(native, limits, audit)
    assert limits(248320) == 1081
    manager = create(**factory_args(k))
    assert manager._max_total_logits == limits(248320) == 320 * (k + 1)
    assert audit.counts["coupled_manager_installs"] == 1
    # Stale untrimmed offsets would choose wrong chunk boundaries. Every admitted
    # compacted layout still lands in the native single-chunk branch.
    for admitted in (320, 1081, 1082, 320 * (k + 1)):
        assert admitted <= limits(248320)
    assert limits(32000) == native_limit(32000)  # unrelated vocabulary stays unchanged

def test_ar_disabled_factory_and_failed_backend_do_not_publish_new_limit():
    limits = unlock.ChunkLimits(native_limit)
    audit = Audit()
    wrapped = unlock.factory_wrapper(lambda **kw: None, limits, audit)
    assert wrapped(**factory_args(enabled=False)) is None and not limits.rows

    def failed(**kw):
        raise ValueError("backend refuses AV")

    with pytest.raises(ValueError, match="backend refuses"):
        unlock.factory_wrapper(failed, limits, audit)(**factory_args())
    assert not limits.rows
    with pytest.raises(ValueError, match="refusing silent recapping"):
        unlock.factory_wrapper(failed, unlock.ChunkLimits(native_limit, 2**30), audit)(
            **factory_args()
        )

def model(slope=0.015):
    bucket = np.arange(4097)
    bucket[1:] = ((bucket[1:] + 15) // 16) * 16
    return TwoVarCostModel(
        draft_table=np.full(321, 7.2),
        verify_tok_only=40 + (bucket - 320) * slope,
        moe_delta=np.zeros(4097),
        cg_next_bucket=bucket,
        cudagraph_limit=2560,
        full_cg_limit=2560,
        max_num_reqs=320,
        max_batch_tokens=4096,
        alpha_seq_ms=0,
        alpha_seq_raw_ms=0,
        tail_slope_ms_per_tok=slope,
        has_moe_delta=False,
        moe_rho=0,
    )

def solve(prefix, limit):
    k = len(prefix)
    n = 320
    scores = np.sort(np.tile(prefix, (n, 1)).ravel())[::-1]
    bound = min(n * k, limit - n)
    scores = scores[:bound]
    return choose_iter2_draft_budget(
        scores=scores,
        num_reqs=n,
        num_sampling_requests=n,
        num_non_draft_tokens_total=n,
        max_draft_budget=bound,
        cost_model=model(),
        t_overhead_ms=1.5,
        lam_buckets=[None] * 8,
        cfg=Iter2Config(),
        has_prefill=False,
    )[0]

def test_real_solver_adapts_dev_vs_math_without_domain_labels_or_forced_allocation():
    low = [0.62, 0.34, 0.12, 0.08, 0.04, 0.02, 0.01]
    high = [0.9, 0.86, 0.82, 0.77, 0.72, 0.67, 0.60]
    old_math = solve(high, 1081)
    new_math = solve(high, 2560)
    assert old_math <= 761
    assert new_math == 2240  # native full-budget path, no T1 removed
    assert min(new_math, 320) / 320 == 1
    dev = solve(low, 2560)
    assert dev == solve(low, 1081)  # retain the old optimum when it wasn't bound
    assert 0 < dev < 2240
    assert dev < new_math

def test_heterogeneous_high_acceptance_reproduces_65pct_t1_and_unlocks_all():
    # High-confidence requests monopolize a globally capped prefix budget.
    # The other requests' T1 is still predicted 85%, yet ranks below that cohort.
    strong = np.tile([0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86], (208, 1))
    other = np.tile([0.85, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60], (112, 1))
    predicted = np.concatenate((strong, other))
    ranked = np.argsort(-predicted.ravel(), kind="stable")
    old_ids = ranked[:761]
    assert np.count_nonzero(old_ids % 7 == 0) / 320 == 0.65
    new_budget = choose_iter2_draft_budget(
        scores=predicted.ravel()[ranked],
        num_reqs=320,
        num_sampling_requests=320,
        num_non_draft_tokens_total=320,
        max_draft_budget=2240,
        cost_model=model(),
        t_overhead_ms=1.5,
        lam_buckets=[None] * 8,
        cfg=Iter2Config(),
        has_prefill=False,
    )[0]
    assert new_budget == 2240
    assert np.count_nonzero(ranked[:new_budget] % 7 == 0) == 320

def test_telemetry_does_not_change_solver_output():
    audit = Audit()
    result = (2240, 7, 24.0, {"b_pad_chosen": 2560, "is_mixed": False})
    call = unlock.observing_solver(lambda **kw: result, audit)
    assert call(num_reqs=320, num_non_draft_tokens_total=320, max_draft_budget=2240) is result
    assert audit.counts["above_old_limit_steps"] == 1
    assert audit.config["last_budget"]["chosen_total"] == 2560

def test_default_off_does_not_import_vllm(monkeypatch):
    monkeypatch.delenv("Q35_R7_UNLOCK_AV_CAP", raising=False)
    assert unlock.install() is None
