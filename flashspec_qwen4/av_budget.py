# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import atexit
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from flashspec_qwen4.av_cost import (
    Iter1Config,
    TwoVarCostModel,
    _env_bool,
    _env_float,
    build_two_var_cost_model,
)

try:
    import torch
except Exception:
    torch = None

try:
    from vllm.triton_utils import tl, triton
except Exception:
    tl = None
    triton = None


STAGE2_ALGOS = ("scorer", "shifted_dcut_cal", "routed_stock_scorer")
NUM_LAM_BUCKETS = 8


def concurrency_bucket(num_reqs: int) -> int:
    c = max(1, int(num_reqs))
    return min(NUM_LAM_BUCKETS - 1, (c - 1).bit_length())


@dataclass
class Iter2Config:


    algo: str = "iter2"


    patch_av_budgeter: bool = True
    slot_scorer_mode: str = "shifted_hybrid"                                     
    gate_qmax_on_headless: bool = False
    moe_mixed_lambda_scale: float = 0.85


    t_overhead_init_ms: float = 1.15
    t_overhead_min_ms: float = 0.6
    t_overhead_max_ms: float = 1.5
    t_overhead_ema_alpha: float = 0.05
    t_overhead_max_wall_dt_ms: float = 14.0
    enable_online_t_fixed: bool = True


    lambda_ema_alpha: float = 0.10
    max_wall_dt_ms: float = 220.0


    enable_c1_tile_guard: bool = True
    c1_tile_max_tokens: int = 16


    moe_intra_seq_rho: float = 0.55
    alpha_seq_slope_cap_frac: float = 0.85
    alpha_seq_max_ms: float = 0.35
    enable_dual_profiling: bool = True
    enable_varlen_uniform_profile: bool = True
    enable_cg_bucket_fill: bool = True
    enable_dinkelbach_mixed: bool = True
    mixed_prefill_min_extra_tokens: int = 1
    record_stock_shadow: bool = True


    enable_iter3_cost_curve: bool = False
    slope_floor_frac: float = 0.45
    enable_wall_lam_ema: bool = False


    enable_slot_scorer: bool = True
    enable_shifted_logq: bool = True
    enable_req_acc_ema: bool = True
    enable_online_scorer_cal: bool = True
    req_ema_gamma: float = 0.85
    req_eb_kappa: float = 4.0
    req_delta_clip: float = 1.5
    w_req_init: float = 0.45
    w_req_max: float = 0.85
    w_shift_init: float = 0.45
    w_shift_max: float = 1.0
    scorer_lr: float = 0.08
    scorer_l2_prior: float = 0.02


    enable_greedy_qmax_tap: bool = False
    w_qmax_init: float = 0.45
    w_qmax_max: float = 1.0
    qmax_center_logit_init: float = 0.619

    @classmethod
    def from_env(cls, *, algo: str | None = None) -> "Iter2Config":
        resolved_algo = (algo or os.environ.get("FLASHSPEC_AV_ALGO", "iter2")).strip().lower()
        if resolved_algo == "shifted_dcut":
            resolved_algo = "shifted_dcut_stock_budget"
        is_shifted_dcut = resolved_algo in ("shifted_dcut_stock_budget", "shifted_dcut_v2")
        is_stage2 = resolved_algo in STAGE2_ALGOS
        is_iter3_family = is_stage2 or resolved_algo in ("iter3", "iter3_1", "shifted_dcut_v2")
        is_iter3_1 = resolved_algo == "iter3_1"
        patch_budgeter = resolved_algo != "shifted_dcut_stock_budget"
        return cls(
            algo=resolved_algo
            if resolved_algo
            in ("iter2", "iter3", "iter3_1", "shifted_dcut_stock_budget", "shifted_dcut_v2", *STAGE2_ALGOS)
            else "iter2",
            patch_av_budgeter=patch_budgeter,
            slot_scorer_mode=(
                resolved_algo if is_stage2 else "shifted_dcut" if is_shifted_dcut else "shifted_hybrid"
            ),
            moe_mixed_lambda_scale=_env_float("FLASHSPEC_AV_MOE_MIXED_LAMBDA_SCALE", 0.85),
            gate_qmax_on_headless=_env_bool("FLASHSPEC_ITER3_GATE_QMAX_HEADLESS", is_iter3_1),
            t_overhead_init_ms=_env_float("FLASHSPEC_ITER2_T_OVERHEAD_MS", 1.15),
            t_overhead_min_ms=_env_float("FLASHSPEC_ITER2_T_OVERHEAD_MIN_MS", 0.6),
            t_overhead_max_ms=_env_float("FLASHSPEC_ITER2_T_OVERHEAD_MAX_MS", 1.5),
            t_overhead_ema_alpha=_env_float("FLASHSPEC_ITER2_T_OVERHEAD_ALPHA", 0.05),
            enable_online_t_fixed=_env_bool("FLASHSPEC_ITER2_ONLINE_T_FIXED", True),
            lambda_ema_alpha=_env_float("FLASHSPEC_ITER2_LAMBDA_ALPHA", 0.10),
            max_wall_dt_ms=_env_float(
                "FLASHSPEC_ITER3_MAX_WALL_DT_MS", 350.0 if is_iter3_family else 220.0
            ),
            enable_c1_tile_guard=_env_bool("FLASHSPEC_ITER2_C1_TILE_GUARD", True),
            c1_tile_max_tokens=int(_env_float("FLASHSPEC_ITER2_C1_TILE_MAX_B", 16)),
            moe_intra_seq_rho=_env_float("FLASHSPEC_ITER2_MOE_RHO", 0.55),
            alpha_seq_slope_cap_frac=_env_float("FLASHSPEC_ITER2_ALPHA_SEQ_CAP", 0.85),
            enable_dual_profiling=_env_bool("FLASHSPEC_ITER2_DUAL_PROFILE", True),
            enable_varlen_uniform_profile=_env_bool("FLASHSPEC_ITER2_VARLEN_PROFILE", True),
            enable_cg_bucket_fill=_env_bool("FLASHSPEC_ITER2_CG_FILL", True),
            enable_dinkelbach_mixed=_env_bool("FLASHSPEC_ITER2_DINKELBACH", True),
            record_stock_shadow=_env_bool("FLASHSPEC_ITER2_SHADOW_STATS", True),
            enable_iter3_cost_curve=_env_bool("FLASHSPEC_ITER3_COST_CURVE", is_iter3_family),
            slope_floor_frac=_env_float("FLASHSPEC_ITER3_SLOPE_FLOOR_FRAC", 0.45),
            enable_wall_lam_ema=_env_bool("FLASHSPEC_ITER3_WALL_LAM_EMA", is_iter3_family),
            enable_slot_scorer=_env_bool("FLASHSPEC_ITER2_SLOT_SCORER", resolved_algo != "routed_stock_scorer"),
            enable_shifted_logq=_env_bool("FLASHSPEC_ITER2_SHIFTED_LOGQ", True),
            enable_req_acc_ema=_env_bool("FLASHSPEC_ITER2_REQ_EMA", not is_shifted_dcut),
            enable_online_scorer_cal=_env_bool(
                "FLASHSPEC_ITER2_ONLINE_SCORER_CAL", not is_shifted_dcut
            ),
            w_req_init=_env_float("FLASHSPEC_ITER2_W_REQ_INIT", 0.45),
            w_shift_init=_env_float("FLASHSPEC_ITER2_W_SHIFT_INIT", 0.45),
            enable_greedy_qmax_tap=_env_bool(
                "FLASHSPEC_ITER3_GREEDY_QMAX", is_iter3_family or is_shifted_dcut
            ),
            w_qmax_init=_env_float("FLASHSPEC_ITER3_W_QMAX_INIT", 0.45),
        )

    @classmethod
    def iter3_defaults(cls, **overrides: Any) -> "Iter2Config":
        defaults: dict[str, Any] = {
            "algo": "iter3",
            "max_wall_dt_ms": 350.0,
            "enable_iter3_cost_curve": True,
            "enable_wall_lam_ema": True,
            "enable_greedy_qmax_tap": True,
            "gate_qmax_on_headless": False,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def iter3_1_defaults(cls, **overrides: Any) -> "Iter2Config":
        defaults: dict[str, Any] = {
            "algo": "iter3_1",
            "max_wall_dt_ms": 350.0,
            "enable_iter3_cost_curve": True,
            "enable_wall_lam_ema": True,
            "enable_greedy_qmax_tap": True,
            "gate_qmax_on_headless": True,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def shifted_dcut_stock_defaults(cls, **overrides: Any) -> "Iter2Config":
        defaults: dict[str, Any] = {
            "algo": "shifted_dcut_stock_budget",
            "patch_av_budgeter": False,
            "slot_scorer_mode": "shifted_dcut",
            "gate_qmax_on_headless": False,
            "enable_slot_scorer": True,
            "enable_greedy_qmax_tap": True,
            "enable_req_acc_ema": False,
            "enable_online_scorer_cal": False,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def shifted_dcut_v2_defaults(cls, **overrides: Any) -> "Iter2Config":
        defaults: dict[str, Any] = {
            "algo": "shifted_dcut_v2",
            "patch_av_budgeter": True,
            "slot_scorer_mode": "shifted_dcut",
            "gate_qmax_on_headless": False,
            "max_wall_dt_ms": 350.0,
            "enable_iter3_cost_curve": True,
            "enable_wall_lam_ema": True,
            "enable_slot_scorer": True,
            "enable_greedy_qmax_tap": True,
            "enable_req_acc_ema": False,
            "enable_online_scorer_cal": False,
        }
        defaults.update(overrides)
        return cls(**defaults)

    def to_iter1_cost_cfg(self) -> Iter1Config:
        return Iter1Config(
            t_fixed_init_ms=self.t_overhead_init_ms,
            t_fixed_min_ms=self.t_overhead_min_ms,
            t_fixed_max_ms=self.t_overhead_max_ms,
            enable_online_rls=False,
            lambda_ema_alpha=self.lambda_ema_alpha,
            max_wall_dt_ms=self.max_wall_dt_ms,
            moe_intra_seq_rho=self.moe_intra_seq_rho,
            alpha_seq_slope_cap_frac=self.alpha_seq_slope_cap_frac,
            alpha_seq_max_ms=self.alpha_seq_max_ms,
            enable_dual_profiling=self.enable_dual_profiling,
            enable_cg_bucket_fill=self.enable_cg_bucket_fill,
            enable_dinkelbach_mixed=self.enable_dinkelbach_mixed,
            mixed_prefill_min_extra_tokens=self.mixed_prefill_min_extra_tokens,
            record_stock_shadow=self.record_stock_shadow,
        )


def build_iter3_cost_model(
    *,
    draft_curve: list[tuple[int, float]],
    verify_curve_zero: list[tuple[int, float]],
    verify_curve_rand: list[tuple[int, float]] | None,
    profiled_reqs_by_b: dict[int, float] | None,
    uniform_decode_by_b: dict[int, bool] | None,
    capture_sizes: list[int],
    full_cg_limit: int,
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int,
    q_stride: int,
    alpha_seq_raw_ms: float,
    cfg: Iter2Config,
) -> TwoVarCostModel:
    from flashspec_qwen4.av_cost import _build_step_table

    cost_cfg = cfg.to_iter1_cost_cfg()
    if cfg.enable_varlen_uniform_profile:
        cost_cfg.alpha_seq_slope_cap_frac = 10.0


    base_cm = build_two_var_cost_model(
        draft_curve=draft_curve,
        verify_curve_zero=verify_curve_zero,
        verify_curve_rand=verify_curve_rand,
        profiled_reqs_by_b=profiled_reqs_by_b,
        capture_sizes=capture_sizes,
        full_cg_limit=full_cg_limit,
        max_num_reqs=max_num_reqs,
        max_batch_tokens=max_batch_tokens,
        cudagraph_limit=cudagraph_limit,
        alpha_seq_raw_ms=alpha_seq_raw_ms,
        cfg=cost_cfg,
    )

    base_curve = sorted(
        (int(b), float(y))
        for b, y in (verify_curve_zero if verify_curve_zero else (verify_curve_rand or [(1, 1.0)]))
    )
    reqs_map = {int(k): float(v) for k, v in (profiled_reqs_by_b or {}).items()}
    ud_map = {int(k): bool(v) for k, v in (uniform_decode_by_b or {}).items()}
    q = max(1, int(q_stride))
    alpha_seq_ms = float(base_cm.alpha_seq_ms)


    min_floor = max(1e-4, float(base_curve[0][1]) * 0.50)
    raw_tok_points: list[tuple[int, float]] = []
    sub_reqs_used: dict[int, float] = {}
    for b_pt, y_pt in base_curve:
        c_rep = float(reqs_map.get(b_pt, min(b_pt, max_num_reqs)))
        c_varlen_cap = float(min(max_num_reqs, math.ceil(b_pt / float(q)))) if q >= 2 else c_rep


        if q >= 2 and b_pt > max_num_reqs and (
            (cudagraph_limit > 0 and b_pt <= cudagraph_limit) or ud_map.get(b_pt, False)
        ):
            c_eff = min(c_rep, c_varlen_cap)
        else:
            c_eff = c_rep
        sub_reqs_used[b_pt] = c_eff
        y_tok = max(min_floor, y_pt - c_eff * alpha_seq_ms)
        raw_tok_points.append((b_pt, y_tok))


    tok_by_b = dict(raw_tok_points)

    def _seg_slope(b_lo_t: int, b_hi_t: int) -> float:
        bs_sorted = sorted(tok_by_b)
        lo_cands = [b for b in bs_sorted if b <= b_lo_t]
        hi_cands = [b for b in bs_sorted if b >= b_hi_t]
        if not lo_cands or not hi_cands:
            return 0.0
        b1, b2 = lo_cands[-1], hi_cands[0]
        if b2 <= b1:
            return 0.0
        return max(0.0, (tok_by_b[b2] - tok_by_b[b1]) / float(b2 - b1))

    low_tok_slope = _seg_slope(32, 64)

    eager_anchor_lo = max(512, cudagraph_limit) if cudagraph_limit > 0 else 512
    high_tok_slope = _seg_slope(eager_anchor_lo, eager_anchor_lo * 2)
    if high_tok_slope <= 0.0:
        high_tok_slope = _seg_slope(1024, 2048)

    if low_tok_slope > 0.0 and high_tok_slope > 0.0:
        slope_anchor = min(low_tok_slope, high_tok_slope)
    else:
        slope_anchor = max(low_tok_slope, high_tok_slope)
    slope_floor = max(0.0, float(cfg.slope_floor_frac) * slope_anchor)


    cleaned_tok_curve: list[tuple[int, float]] = []
    prev_b: int | None = None
    prev_y: float = 0.0
    for b_pt, y_tok in raw_tok_points:
        y_adj = y_tok
        if prev_b is not None:
            if b_pt > 64 and slope_floor > 0.0:
                min_allowed = prev_y + slope_floor * float(b_pt - prev_b)
                if y_adj < min_allowed:
                    y_adj = min_allowed
            elif y_adj < prev_y:
                y_adj = prev_y
        cleaned_tok_curve.append((b_pt, y_adj))
        prev_b = b_pt
        prev_y = y_adj

    verify_tok_only, tail_slope = _build_step_table(
        max_batch_tokens, cleaned_tok_curve, cudagraph_limit
    )

    key_bs = [
        b
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 384, 512, 1024, 2048, 4096)
        if b <= max_batch_tokens
    ]
    raw_by_b = dict(base_curve)
    summary = dict(base_cm.profile_summary)
    summary.update(
        {
            "iter3_cost_curve": True,
            "iter3_low_tok_slope_ms_per_tok": round(float(low_tok_slope), 5),
            "iter3_high_tok_slope_ms_per_tok": round(float(high_tok_slope), 5),
            "iter3_slope_floor_ms_per_tok": round(float(slope_floor), 5),
            "tail_slope_ms_per_tok": round(float(tail_slope), 5),
            "verify_tok_only_key_ms": {
                str(b): round(float(verify_tok_only[b]), 3) for b in key_bs
            },
            "raw_verify_key_ms": {
                str(b): round(float(raw_by_b[b]), 3) for b in key_bs if b in raw_by_b
            },
            "tok_only_sub_reqs_sample": {
                str(b): round(float(sub_reqs_used[b]), 1) for b in key_bs if b in sub_reqs_used
            },
        }
    )

    return TwoVarCostModel(
        draft_table=base_cm.draft_table,
        verify_tok_only=verify_tok_only,
        moe_delta=base_cm.moe_delta,
        cg_next_bucket=base_cm.cg_next_bucket,
        cudagraph_limit=base_cm.cudagraph_limit,
        full_cg_limit=base_cm.full_cg_limit,
        max_num_reqs=base_cm.max_num_reqs,
        max_batch_tokens=base_cm.max_batch_tokens,
        alpha_seq_ms=base_cm.alpha_seq_ms,
        alpha_seq_raw_ms=base_cm.alpha_seq_raw_ms,
        tail_slope_ms_per_tok=tail_slope,
        has_moe_delta=base_cm.has_moe_delta,
        moe_rho=base_cm.moe_rho,
        profile_summary=summary,
    )


def update_wall_lam_ema(
    lam_buckets: list[float | None],
    *,
    prev_bucket: int,
    prev_est_tokens: float,
    dt_wall_ms: float,
    cfg: Iter2Config,
) -> tuple[float | None, bool]:
    if not (0 <= prev_bucket < len(lam_buckets)):
        return None, False
    if prev_est_tokens <= 0.0 or not (0.5 < dt_wall_ms < cfg.max_wall_dt_ms):
        return lam_buckets[prev_bucket], False
    rate_wall = float(prev_est_tokens) / float(dt_wall_ms)
    old = lam_buckets[prev_bucket]
    updated = (
        rate_wall
        if old is None
        else (1.0 - cfg.lambda_ema_alpha) * old + cfg.lambda_ema_alpha * rate_wall
    )
    lam_buckets[prev_bucket] = updated
    return updated, True


def update_t_overhead_ema(
    t_overhead_ema: float,
    *,
    dt_wall_ms: float,
    prev_draft_ms: float,
    prev_verify_ms: float,
    cfg: Iter2Config,
    prev_num_reqs: int = 1,
) -> tuple[float, bool]:
    if not cfg.enable_online_t_fixed or prev_num_reqs > 2:
        return t_overhead_ema, False
    if not (0.5 < dt_wall_ms < cfg.t_overhead_max_wall_dt_ms):
        return t_overhead_ema, False
    obs = dt_wall_ms - (prev_draft_ms + prev_verify_ms)
    obs = max(cfg.t_overhead_min_ms, min(cfg.t_overhead_max_ms, obs))
    alpha = cfg.t_overhead_ema_alpha
    updated = (1.0 - alpha) * t_overhead_ema + alpha * obs
    updated = max(cfg.t_overhead_min_ms, min(cfg.t_overhead_max_ms, updated))
    return updated, True


def choose_iter2_draft_budget(
    *,
    scores: np.ndarray,
    num_reqs: int,
    num_sampling_requests: int,
    num_non_draft_tokens_total: int,
    max_draft_budget: int,
    cost_model: TwoVarCostModel,
    t_overhead_ms: float,
    lam_buckets: list[float | None],
    cfg: Iter2Config,
    update_lam_from_model: bool = True,
    has_prefill: bool | None = None,
) -> tuple[int, int, float, dict[str, Any]]:
    m_max = max(0, min(int(max_draft_budget), len(scores)))
    b_base = int(num_non_draft_tokens_total)
    is_mixed = (
        (b_base - int(num_reqs)) >= cfg.mixed_prefill_min_extra_tokens
        if has_prefill is None else has_prefill
    )
    bucket = concurrency_bucket(num_reqs)
    lam_ema = lam_buckets[bucket]

    draft_ms = cost_model.draft_cost(num_reqs)
    t_fixed_total = draft_ms + max(
        cfg.t_overhead_min_ms, min(cfg.t_overhead_max_ms, float(t_overhead_ms))
    )

    if m_max == 0:
        v0 = float(cost_model.verify_costs_range(num_reqs, b_base, 1)[0])
        dt0 = t_fixed_total + v0
        new_lam = lam_ema
        if update_lam_from_model and (not is_mixed) and dt0 > 0.0 and num_sampling_requests > 0:
            rate = float(num_sampling_requests) / dt0
            new_lam = (
                rate
                if lam_ema is None
                else (1.0 - cfg.lambda_ema_alpha) * lam_ema + cfg.lambda_ema_alpha * rate
            )
        return (
            0,
            bucket,
            float(new_lam if new_lam is not None else 0.0),
            {
                "is_mixed": is_mixed,
                "snapped_cg": False,
                "c1_tile_guarded": False,
                "step_ms_est": dt0,
                "draft_ms_est": draft_ms,
                "verify_ms_est": v0,
                "b_pad_chosen": cost_model.pad_bucket(b_base),
                "est_tokens_chosen": float(num_sampling_requests),
            },
        )

    exp_acc = np.empty(m_max + 1, dtype=np.float64)
    exp_acc[0] = 0.0
    np.cumsum(scores[:m_max], out=exp_acc[1:])
    est_tokens = float(num_sampling_requests) + exp_acc

    verify_ms = cost_model.verify_costs_range(num_reqs, b_base, m_max + 1)


    c1_tile_guarded = False
    if (
        cfg.enable_c1_tile_guard
        and (not is_mixed)
        and int(num_reqs) == 1
        and (b_base + m_max) <= cfg.c1_tile_max_tokens
    ):
        verify_ms = np.full_like(verify_ms, verify_ms[0])
        c1_tile_guarded = True

    total_ms = t_fixed_total + verify_ms
    snapped_cg = False

    if (not is_mixed) or (not cfg.enable_dinkelbach_mixed):
        rates = est_tokens / np.maximum(total_ms, 1e-6)
        max_rate = float(rates.max())
        best_m = m_max if c1_tile_guarded else int(np.flatnonzero(rates >= max_rate - 1e-9)[-1])

        if cfg.enable_cg_bucket_fill and b_base + best_m <= cost_model.cudagraph_limit:
            bucket_end = cost_model.pad_bucket(b_base + best_m)
            cand_m = min(m_max, max(best_m, bucket_end - b_base))
            if cand_m > best_m and verify_ms[cand_m] <= verify_ms[best_m] + 1e-9:
                best_m = cand_m
                snapped_cg = True

        step_ms_est = float(total_ms[best_m])
        new_lam = lam_ema
        if update_lam_from_model and (not is_mixed) and step_ms_est > 0.0:
            rate_t = float(est_tokens[best_m]) / step_ms_est
            new_lam = (
                rate_t
                if lam_ema is None
                else (1.0 - cfg.lambda_ema_alpha) * lam_ema + cfg.lambda_ema_alpha * rate_t
            )
    else:
        if lam_ema is None or lam_ema <= 0.0:
            v_pure = cost_model.verify_costs_range(num_reqs, num_reqs, m_max + 1)
            t_pure = t_fixed_total + v_pure
            lam_ref = float(np.max(est_tokens / np.maximum(t_pure, 1e-6)))
        else:
            lam_ref = float(lam_ema)

        if cost_model.routed_verify_table is not None:
            lam_ref *= cfg.moe_mixed_lambda_scale
        delta_verify = verify_ms - verify_ms[0]
        surplus = exp_acc - lam_ref * delta_verify
        max_surp = float(surplus.max())
        best_m = int(np.flatnonzero(surplus >= max_surp - 1e-9)[-1])

        if cfg.enable_cg_bucket_fill and b_base + best_m <= cost_model.cudagraph_limit:
            bucket_end = cost_model.pad_bucket(b_base + best_m)
            cand_m = min(m_max, max(best_m, bucket_end - b_base))
            if cand_m > best_m and verify_ms[cand_m] <= verify_ms[best_m] + 1e-9:
                best_m = cand_m
                snapped_cg = True

        step_ms_est = float(total_ms[best_m])
        new_lam = lam_ema if (lam_ema is not None or not update_lam_from_model) else lam_ref

    b_chosen = b_base + best_m
    b_pad_chosen = cost_model.pad_bucket(b_chosen)
    v_prof_chosen = float(cost_model.verify_costs_range(num_reqs, b_chosen, 1)[0])
    return (
        best_m,
        bucket,
        float(new_lam if new_lam is not None else 0.0),
        {
            "is_mixed": is_mixed,
            "snapped_cg": snapped_cg,
            "c1_tile_guarded": c1_tile_guarded,
            "step_ms_est": step_ms_est,
            "draft_ms_est": draft_ms,
            "verify_ms_est": v_prof_chosen,
            "b_pad_chosen": b_pad_chosen,
            "est_tokens_chosen": float(est_tokens[best_m]),
        },
    )


if triton is not None and tl is not None:

    @triton.jit
    def _shifted_delta_logq_kernel(
        logits_ptr,
        logits_stride_0,
        logits_stride_1,
        row_mapping_ptr,
        idx_mapping_ptr,
        draft_tokens_ptr,
        draft_tokens_stride_0,
        temperature_ptr,
        out_delta_logq_ptr,
        out_stride_0,
        vocab_size,
        HAS_ROW_MAPPING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        step_t = tl.program_id(1).to(tl.int64)

        req_state = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        if req_state < 0:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        temp = tl.load(temperature_ptr + req_state).to(tl.float32)
        if temp <= 0.0:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        if HAS_ROW_MAPPING:
            row = tl.load(row_mapping_ptr + req_state).to(tl.int64)
        else:
            row = req_state
        if row < 0:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        sampled_id = tl.load(
            draft_tokens_ptr + req_b * draft_tokens_stride_0 + step_t
        ).to(tl.int64)
        if (sampled_id < 0) or (sampled_id >= vocab_size):
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        row_base = logits_ptr + row * logits_stride_0 + step_t * logits_stride_1
        inv_temp = 1.0 / temp
        sampled_logit = tl.load(row_base + sampled_id).to(tl.float32) * inv_temp
        if sampled_logit <= -1e20:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        m_run = float("-inf")
        z_run = 0.0
        s_run = 0.0

        for start in range(0, vocab_size, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            in_bounds = offs < vocab_size
            x = tl.load(row_base + offs, mask=in_bounds, other=float("-inf")).to(
                tl.float32
            ) * inv_temp
            valid = in_bounds & (x > -1e20)
            x_safe = tl.where(valid, x, float("-inf"))
            m_b = tl.max(x_safe, axis=0)
            has_any = m_b > -1e20
            m_b_eff = tl.where(has_any, m_b, 0.0)
            diff_b = tl.where(valid, x - m_b_eff, 0.0)
            w_b = tl.where(valid, tl.exp(diff_b), 0.0)
            z_b = tl.sum(w_b, axis=0)
            s_b = tl.sum(w_b * diff_b, axis=0)

            m_new = tl.maximum(m_run, m_b)

            old_valid = m_run > -1e20
            dm_old = tl.where(old_valid, m_run - m_new, 0.0)
            scale_old = tl.where(old_valid, tl.exp(dm_old), 0.0)
            dm_b = tl.where(has_any, m_b - m_new, 0.0)
            scale_b = tl.where(has_any, tl.exp(dm_b), 0.0)

            z_new = z_run * scale_old + z_b * scale_b
            s_new = (s_run + z_run * dm_old) * scale_old + (s_b + z_b * dm_b) * scale_b
            m_run = m_new
            z_run = z_new
            s_run = s_new

        if z_run <= 0.0 or (m_run <= -1e20):
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        log_z = tl.log(z_run)
        lse = m_run + log_z
        entropy = tl.maximum(0.0, log_z - (s_run / z_run))
        log_q_sampled = sampled_logit - lse
        delta = log_q_sampled + entropy
        delta = tl.minimum(tl.maximum(delta, -6.0), 3.0)
        delta = tl.where(delta == delta, delta, 0.0)
        tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, delta)

    @triton.jit
    def _dflash2_topk_delta_logq_kernel(
        scores_ptr,
        scores_stride_0,
        scores_stride_1,
        cand_ids_ptr,
        cand_stride_0,
        cand_stride_1,
        row_mapping_ptr,
        idx_mapping_ptr,
        draft_tokens_ptr,
        draft_tokens_stride_0,
        temperature_ptr,
        out_delta_logq_ptr,
        out_stride_0,
        cand_num_rows,
        top_k,
        HAS_ROW_MAPPING: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        step_t = tl.program_id(1).to(tl.int64)
        req_state = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        if req_state < 0:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return
        temp = tl.load(temperature_ptr + req_state).to(tl.float32)
        if temp <= 0.0:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return
        row = tl.load(row_mapping_ptr + req_state).to(tl.int64) if HAS_ROW_MAPPING else req_state
        if (row < 0) or (row >= cand_num_rows):
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return

        sampled_id = tl.load(draft_tokens_ptr + req_b * draft_tokens_stride_0 + step_t).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        kmask = offs < top_k
        sc = tl.load(
            scores_ptr + req_b * scores_stride_0 + step_t * scores_stride_1 + offs,
            mask=kmask,
            other=float("-inf"),
        ).to(tl.float32) / temp
        cids = tl.load(
            cand_ids_ptr + row * cand_stride_0 + step_t * cand_stride_1 + offs,
            mask=kmask,
            other=-1,
        ).to(tl.int64)

        valid = kmask & (sc > -1e20)
        m = tl.max(tl.where(valid, sc, float("-inf")), axis=0)
        if m <= -1e20:
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return
        diff = tl.where(valid, sc - m, 0.0)
        w = tl.where(valid, tl.exp(diff), 0.0)
        z = tl.sum(w, axis=0)
        s = tl.sum(w * diff, axis=0)
        is_hit = kmask & (cids == sampled_id)
        hit_cnt = tl.sum(is_hit.to(tl.int32), axis=0)
        if (hit_cnt <= 0) or (z <= 0.0):
            tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, 0.0)
            return
        sampled_sc = tl.max(tl.where(is_hit, sc, float("-inf")), axis=0)
        log_z = tl.log(z)
        entropy = tl.maximum(0.0, log_z - (s / z))
        delta = (sampled_sc - (m + log_z)) + entropy
        delta = tl.minimum(tl.maximum(delta, -6.0), 3.0)
        delta = tl.where(delta == delta, delta, 0.0)
        tl.store(out_delta_logq_ptr + req_b * out_stride_0 + step_t, delta)

    @triton.jit
    def _greedy_qmax_kernel(
        logits_ptr,
        logits_stride_0,
        out_qmax_ptr,
        vocab_size,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_base = logits_ptr + row * logits_stride_0
        m_run = float("-inf")
        z_run = 0.0
        for start in range(0, vocab_size, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            in_bounds = offs < vocab_size
            x = tl.load(row_base + offs, mask=in_bounds, other=float("-inf")).to(tl.float32)
            valid = in_bounds & (x > -1e20)
            x_safe = tl.where(valid, x, float("-inf"))
            m_b = tl.max(x_safe, axis=0)
            has_any = m_b > -1e20
            m_b_eff = tl.where(has_any, m_b, 0.0)
            w_b = tl.where(valid, tl.exp(x - m_b_eff), 0.0)
            z_b = tl.sum(w_b, axis=0)

            m_new = tl.maximum(m_run, m_b)
            old_valid = m_run > -1e20
            scale_old = tl.where(old_valid, tl.exp(tl.where(old_valid, m_run - m_new, 0.0)), 0.0)
            scale_b = tl.where(has_any, tl.exp(tl.where(has_any, m_b - m_new, 0.0)), 0.0)
            z_run = z_run * scale_old + z_b * scale_b
            m_run = m_new

        q_max = tl.where(z_run > 0.0, 1.0 / tl.maximum(z_run, 1.0), 0.5)
        q_max = tl.minimum(tl.maximum(q_max, 1e-4), 0.9999)
        q_max = tl.where(q_max == q_max, q_max, 0.5)
        tl.store(out_qmax_ptr + row, q_max)

    @triton.jit(do_not_specialize=["num_reqs"])
    def _iter2_observe_ema_kernel(
        idx_mapping_ptr,
        num_sampled_ptr,
        num_rejected_ptr,
        s_acc_ptr,
        s_pred_ptr,
        s_obs_ptr,
        last_l_base_ptr,
        last_d_req_ptr,
        last_d_logq_ptr,
        last_d_qmax_ptr,
        state_vec_ptr,
        num_reqs,
        max_num_reqs,
        GAMMA: tl.constexpr,
        LR: tl.constexpr,
        L2_PRIOR: tl.constexpr,
        W_REQ_INIT: tl.constexpr,
        W_REQ_MAX: tl.constexpr,
        W_SHIFT_INIT: tl.constexpr,
        W_SHIFT_MAX: tl.constexpr,
        W_QMAX_INIT: tl.constexpr,
        W_QMAX_MAX: tl.constexpr,
        ENABLE_ONLINE_CAL: tl.constexpr,
        ENABLE_REQ_EMA: tl.constexpr,
        ENABLE_SHIFT: tl.constexpr,
        ENABLE_QMAX: tl.constexpr,
        NUM_STEPS: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        r = tl.arange(0, BLOCK_R)
        rmask = r < num_reqs
        req_idx = tl.load(idx_mapping_ptr + r, mask=rmask, other=-1).to(tl.int64)
        valid = rmask & (req_idx >= 0) & (req_idx < max_num_reqs)
        safe_idx = tl.where(valid, req_idx, 0)

        ns = tl.load(num_sampled_ptr + r, mask=valid, other=0).to(tl.int32)
        nr = tl.load(num_rejected_ptr + r, mask=valid, other=0).to(tl.int32)
        n_acc = tl.maximum(ns - 1, 0)
        n_adm = tl.minimum(n_acc + tl.maximum(nr, 0), NUM_STEPS)
        n_acc = tl.minimum(n_acc, NUM_STEPS)
        n_obs = tl.where(valid, tl.minimum(n_acc + 1, n_adm), 0)

        g_acc = tl.load(state_vec_ptr + 0).to(tl.float32)
        g_obs = tl.load(state_vec_ptr + 1).to(tl.float32)
        w_req = tl.load(state_vec_ptr + 2).to(tl.float32)
        w_shift = tl.load(state_vec_ptr + 3).to(tl.float32)
        w_qmax = tl.load(state_vec_ptr + 4).to(tl.float32)
        qmax_center = tl.load(state_vec_ptr + 5).to(tl.float32)

        d_req = tl.load(last_d_req_ptr + safe_idx, mask=valid, other=0.0).to(tl.float32)
        pred_base_sum = tl.zeros([BLOCK_R], dtype=tl.float32)
        grad_req_acc = 0.0
        grad_shift_acc = 0.0
        grad_qmax_acc = 0.0
        dq_sum = 0.0
        obs_tot = 0.0
        obs_m1_tot = 0.0
        k_m1 = tl.maximum(1, NUM_STEPS - 1)

        for k in tl.static_range(NUM_STEPS):
            obs_k = valid & (k < n_obs)
            obs_f = tl.where(obs_k, 1.0, 0.0)
            y_k = tl.where(k < n_acc, 1.0, 0.0)
            lb_k = tl.load(
                last_l_base_ptr + safe_idx * NUM_STEPS + k, mask=obs_k, other=0.0
            ).to(tl.float32)
            p0_k = tl.sigmoid(lb_k)
            pred_base_sum += tl.where(obs_k, p0_k, 0.0)
            obs_tot += tl.sum(obs_f, axis=0)

            dq_k = tl.zeros([BLOCK_R], dtype=tl.float32)
            if ENABLE_QMAX:
                dq_k = tl.load(
                    last_d_qmax_ptr + safe_idx * NUM_STEPS + k, mask=obs_k, other=0.0
                ).to(tl.float32)
                dq_sum += tl.sum(tl.where(obs_k, dq_k, 0.0), axis=0)

            if ENABLE_ONLINE_CAL and ENABLE_REQ_EMA:
                pr_k = tl.sigmoid(lb_k + w_req * d_req + (w_qmax * dq_k if ENABLE_QMAX else 0.0))
                grad_req_acc += tl.sum(tl.where(obs_k, (y_k - pr_k) * d_req, 0.0), axis=0)

            if ENABLE_ONLINE_CAL and ENABLE_QMAX:
                pq_k = tl.sigmoid(lb_k + w_req * d_req + w_qmax * dq_k)
                grad_qmax_acc += tl.sum(tl.where(obs_k, (y_k - pq_k) * dq_k, 0.0), axis=0)

            if ENABLE_ONLINE_CAL and ENABLE_SHIFT and (NUM_STEPS > 1) and (k < NUM_STEPS - 1):
                dl_k = tl.load(
                    last_d_logq_ptr + safe_idx * k_m1 + k, mask=obs_k, other=0.0
                ).to(tl.float32)
                pp_k = tl.sigmoid(
                    lb_k
                    + w_req * d_req
                    + (w_qmax * dq_k if ENABLE_QMAX else 0.0)
                    + w_shift * dl_k
                )
                grad_shift_acc += tl.sum(tl.where(obs_k, (y_k - pp_k) * dl_k, 0.0), axis=0)
                obs_m1_tot += tl.sum(obs_f, axis=0)

        if ENABLE_ONLINE_CAL:
            if ENABLE_REQ_EMA and (obs_tot > 0.0):
                g_r = (grad_req_acc / (obs_tot + 32.0)) - L2_PRIOR * (w_req - W_REQ_INIT)
                w_req = tl.minimum(tl.maximum(w_req + LR * g_r, 0.0), W_REQ_MAX)
                tl.store(state_vec_ptr + 2, w_req)
            if ENABLE_SHIFT and (obs_m1_tot > 0.0):
                g_s = (grad_shift_acc / (obs_m1_tot + 32.0)) - L2_PRIOR * (
                    w_shift - W_SHIFT_INIT
                )
                w_shift = tl.minimum(tl.maximum(w_shift + LR * g_s, 0.0), W_SHIFT_MAX)
                tl.store(state_vec_ptr + 3, w_shift)
            if ENABLE_QMAX and (obs_tot > 0.0):
                g_q = (grad_qmax_acc / (obs_tot + 32.0)) - L2_PRIOR * (w_qmax - W_QMAX_INIT)
                w_qmax = tl.minimum(tl.maximum(w_qmax + LR * g_q, 0.0), W_QMAX_MAX)
                tl.store(state_vec_ptr + 4, w_qmax)

                qmax_center_new = tl.minimum(
                    tl.maximum(qmax_center + 0.02 * (dq_sum / obs_tot), -4.0), 6.0
                )
                tl.store(state_vec_ptr + 5, qmax_center_new)

        has_obs = valid & (n_obs > 0)
        old_sa = tl.load(s_acc_ptr + safe_idx, mask=has_obs, other=0.0).to(tl.float32)
        old_sp = tl.load(s_pred_ptr + safe_idx, mask=has_obs, other=0.0).to(tl.float32)
        old_so = tl.load(s_obs_ptr + safe_idx, mask=has_obs, other=0.0).to(tl.float32)
        tl.store(s_acc_ptr + safe_idx, GAMMA * old_sa + n_acc.to(tl.float32), mask=has_obs)
        tl.store(s_pred_ptr + safe_idx, GAMMA * old_sp + pred_base_sum, mask=has_obs)
        tl.store(s_obs_ptr + safe_idx, GAMMA * old_so + n_obs.to(tl.float32), mask=has_obs)

        step_obs_sum = tl.sum(tl.where(valid, n_obs.to(tl.float32), 0.0), axis=0)
        step_acc_sum = tl.sum(tl.where(valid, n_acc.to(tl.float32), 0.0), axis=0)
        if step_obs_sum > 0.0:
            tl.store(state_vec_ptr + 0, 0.985 * g_acc + 0.015 * step_acc_sum)
            tl.store(state_vec_ptr + 1, 0.985 * g_obs + 0.015 * step_obs_sum)

    @triton.jit(do_not_specialize=["num_reqs"])
    def _iter2_score_slots_kernel(
        conf_ptr,
        conf_stride_0,
        idx_mapping_ptr,
        s_acc_ptr,
        s_pred_ptr,
        s_obs_ptr,
        delta_logq_ptr,
        delta_logq_stride_0,
        qmax_ptr,
        qmax_stride_0,
        last_l_base_ptr,
        last_d_req_ptr,
        last_d_logq_ptr,
        last_d_qmax_ptr,
        state_vec_ptr,
        num_reqs,
        max_num_reqs,
        KAPPA: tl.constexpr,
        REQ_CLIP: tl.constexpr,
        ENABLE_REQ_EMA: tl.constexpr,
        HAS_SHIFT_DL: tl.constexpr,
        HAS_QMAX: tl.constexpr,
        NUM_STEPS: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        if req_b >= num_reqs:
            return
        req_idx = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        valid = (req_idx >= 0) & (req_idx < max_num_reqs)
        if not valid:
            return

        g_acc = tl.load(state_vec_ptr + 0).to(tl.float32)
        g_obs = tl.load(state_vec_ptr + 1).to(tl.float32)
        w_req = tl.load(state_vec_ptr + 2).to(tl.float32) if ENABLE_REQ_EMA else 0.0
        w_shift = tl.load(state_vec_ptr + 3).to(tl.float32) if HAS_SHIFT_DL else 0.0
        w_qmax = tl.load(state_vec_ptr + 4).to(tl.float32) if HAS_QMAX else 0.0
        qmax_center = tl.load(state_vec_ptr + 5).to(tl.float32) if HAS_QMAX else 0.0

        delta_req = 0.0
        if ENABLE_REQ_EMA:
            p_glob = tl.minimum(tl.maximum((g_acc + 1.3) / (g_obs + 2.0), 0.05), 0.95)
            sa = tl.load(s_acc_ptr + req_idx).to(tl.float32)
            sp = tl.load(s_pred_ptr + req_idx).to(tl.float32)
            so = tl.load(s_obs_ptr + req_idx).to(tl.float32)
            p_req = tl.minimum(tl.maximum((sa + KAPPA * p_glob) / (so + KAPPA), 0.02), 0.98)
            p_pred = tl.minimum(tl.maximum((sp + KAPPA * p_glob) / (so + KAPPA), 0.02), 0.98)
            lr_q = tl.log(p_req / (1.0 - p_req)) - tl.log(p_pred / (1.0 - p_pred))
            delta_req = tl.minimum(tl.maximum(lr_q, -REQ_CLIP), REQ_CLIP)

        tl.store(last_d_req_ptr + req_idx, delta_req)
        req_term = w_req * delta_req

        prefix_surv = 1.0
        s_prev = 1.0
        k_m1 = tl.maximum(1, NUM_STEPS - 1)

        for k in tl.static_range(NUM_STEPS):
            pb = tl.load(conf_ptr + req_b * conf_stride_0 + k).to(tl.float32)
            pb_c = tl.minimum(tl.maximum(pb, 1e-4), 0.9999)
            lb = tl.log(pb_c / (1.0 - pb_c))
            tl.store(last_l_base_ptr + req_idx * NUM_STEPS + k, lb)

            dq_k = 0.0
            if HAS_QMAX:
                qm = tl.load(qmax_ptr + req_b * qmax_stride_0 + k).to(tl.float32)
                qm_c = tl.minimum(tl.maximum(qm, 1e-4), 0.9999)
                dq_k = tl.minimum(
                    tl.maximum(tl.log(qm_c / (1.0 - qm_c)) - qmax_center, -4.0), 4.0
                )
            tl.store(last_d_qmax_ptr + req_idx * NUM_STEPS + k, dq_k)
            qmax_term = w_qmax * dq_k

            p_cal = tl.sigmoid(lb + req_term + qmax_term)
            s_raw = prefix_surv * p_cal
            if k == 0:
                s_mono = tl.minimum(tl.maximum(s_raw, 1e-5), 0.999)
                p_eff = s_mono
            else:
                s_mono = tl.maximum(tl.minimum(s_raw, s_prev * 0.999), 1e-12)
                p_eff = tl.minimum(tl.maximum(s_mono / tl.maximum(s_prev, 1e-12), 1e-4), 0.999)

            tl.store(conf_ptr + req_b * conf_stride_0 + k, p_eff)
            s_prev = s_mono

            if (NUM_STEPS > 1) and (k < NUM_STEPS - 1):
                dl_k = 0.0
                if HAS_SHIFT_DL:
                    dl_k = tl.load(delta_logq_ptr + req_b * delta_logq_stride_0 + k).to(
                        tl.float32
                    )
                tl.store(last_d_logq_ptr + req_idx * k_m1 + k, dl_k)
                p_post = tl.minimum(
                    tl.maximum(tl.sigmoid(lb + req_term + qmax_term + w_shift * dl_k), 1e-4),
                    0.999,
                )
                prefix_surv = prefix_surv * p_post

    @triton.jit
    def _shifted_q_sampled_kernel(
        logits_ptr,
        logits_stride_0,
        logits_stride_1,
        row_mapping_ptr,
        idx_mapping_ptr,
        draft_tokens_ptr,
        draft_tokens_stride_0,
        temperature_ptr,
        out_q_ptr,
        out_stride_0,
        vocab_size,
        HAS_ROW_MAPPING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        step_t = tl.program_id(1).to(tl.int64)

        req_state = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        if req_state < 0:
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return

        row = tl.load(row_mapping_ptr + req_state).to(tl.int64) if HAS_ROW_MAPPING else req_state
        if row < 0:
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return

        temp = tl.load(temperature_ptr + req_state).to(tl.float32)
        is_greedy = temp <= 0.0
        inv_temp = tl.where(is_greedy, 1.0, 1.0 / tl.maximum(temp, 1e-6))

        sampled_id = tl.load(
            draft_tokens_ptr + req_b * draft_tokens_stride_0 + step_t
        ).to(tl.int64)
        valid_id = (sampled_id >= 0) & (sampled_id < vocab_size)

        row_base = logits_ptr + row * logits_stride_0 + step_t * logits_stride_1
        m_run = float("-inf")
        z_run = 0.0
        for start in range(0, vocab_size, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            in_bounds = offs < vocab_size
            x = tl.load(row_base + offs, mask=in_bounds, other=float("-inf")).to(
                tl.float32
            ) * inv_temp
            valid = in_bounds & (x > -1e20)
            x_safe = tl.where(valid, x, float("-inf"))
            m_b = tl.max(x_safe, axis=0)
            has_any = m_b > -1e20
            m_b_eff = tl.where(has_any, m_b, 0.0)
            w_b = tl.where(valid, tl.exp(x - m_b_eff), 0.0)
            z_b = tl.sum(w_b, axis=0)

            m_new = tl.maximum(m_run, m_b)
            old_valid = m_run > -1e20
            scale_old = tl.where(old_valid, tl.exp(tl.where(old_valid, m_run - m_new, 0.0)), 0.0)
            scale_b = tl.where(has_any, tl.exp(tl.where(has_any, m_b - m_new, 0.0)), 0.0)
            z_run = z_run * scale_old + z_b * scale_b
            m_run = m_new

        if (z_run <= 0.0) or (m_run <= -1e20):
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return

        if is_greedy or (not valid_id):
            q_val = 1.0 / tl.maximum(z_run, 1.0)
        else:
            s_logit = tl.load(row_base + sampled_id).to(tl.float32) * inv_temp
            if s_logit <= -1e20:
                q_val = 1e-4
            else:
                q_val = tl.exp(s_logit - (m_run + tl.log(z_run)))

        q_val = tl.minimum(tl.maximum(q_val, 1e-4), 0.9999)
        q_val = tl.where(q_val == q_val, q_val, 0.5)
        tl.store(out_q_ptr + req_b * out_stride_0 + step_t, q_val)

    @triton.jit
    def _dflash2_topk_q_sampled_kernel(
        scores_ptr,
        scores_stride_0,
        scores_stride_1,
        cand_ids_ptr,
        cand_stride_0,
        cand_stride_1,
        row_mapping_ptr,
        idx_mapping_ptr,
        draft_tokens_ptr,
        draft_tokens_stride_0,
        temperature_ptr,
        out_q_ptr,
        out_stride_0,
        cand_num_rows,
        top_k,
        HAS_ROW_MAPPING: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        step_t = tl.program_id(1).to(tl.int64)

        req_state = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        if req_state < 0:
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return
        row = tl.load(row_mapping_ptr + req_state).to(tl.int64) if HAS_ROW_MAPPING else req_state
        if (row < 0) or (row >= cand_num_rows):
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return

        temp = tl.load(temperature_ptr + req_state).to(tl.float32)
        is_greedy = temp <= 0.0
        inv_temp = tl.where(is_greedy, 1.0, 1.0 / tl.maximum(temp, 1e-6))

        sampled_id = tl.load(
            draft_tokens_ptr + req_b * draft_tokens_stride_0 + step_t
        ).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        kmask = offs < top_k
        sc = (
            tl.load(
                scores_ptr + req_b * scores_stride_0 + step_t * scores_stride_1 + offs,
                mask=kmask,
                other=float("-inf"),
            ).to(tl.float32)
            * inv_temp
        )
        cids = tl.load(
            cand_ids_ptr + row * cand_stride_0 + step_t * cand_stride_1 + offs,
            mask=kmask,
            other=-1,
        ).to(tl.int64)

        valid = kmask & (sc > -1e20)
        m = tl.max(tl.where(valid, sc, float("-inf")), axis=0)
        if m <= -1e20:
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return
        w = tl.where(valid, tl.exp(tl.where(valid, sc - m, 0.0)), 0.0)
        z = tl.sum(w, axis=0)
        if z <= 0.0:
            tl.store(out_q_ptr + req_b * out_stride_0 + step_t, 0.5)
            return

        is_hit = kmask & (cids == sampled_id)
        hit_cnt = tl.sum(is_hit.to(tl.int32), axis=0)
        if is_greedy or (hit_cnt <= 0):
            q_val = 1.0 / tl.maximum(z, 1.0)
        else:
            sampled_sc = tl.max(tl.where(is_hit, sc, float("-inf")), axis=0)
            q_val = tl.exp(sampled_sc - (m + tl.log(z)))

        q_val = tl.minimum(tl.maximum(q_val, 1e-4), 0.9999)
        q_val = tl.where(q_val == q_val, q_val, 0.5)
        tl.store(out_q_ptr + req_b * out_stride_0 + step_t, q_val)

    @triton.jit(do_not_specialize=["num_reqs"])
    def _shifted_dcut_write_conf_kernel(
        conf_ptr,
        conf_stride_0,
        q_ptr,
        q_stride_0,
        num_reqs,
        NUM_STEPS: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        if req_b >= num_reqs:
            return
        tl.store(conf_ptr + req_b * conf_stride_0 + 0, 1.0)
        for k in tl.static_range(1, NUM_STEPS):
            qk = tl.load(q_ptr + req_b * q_stride_0 + (k - 1)).to(tl.float32)
            qk = tl.minimum(tl.maximum(qk, 1e-4), 0.9999)
            qk = tl.where(qk == qk, qk, 0.5)
            tl.store(conf_ptr + req_b * conf_stride_0 + k, qk)

    @triton.jit(do_not_specialize=["num_reqs"])
    def _shifted_dcut_from_ae_features_kernel(
        conf_ptr,
        conf_stride_0,
        ae_features_ptr,
        ae_features_stride_0,
        idx_mapping_ptr,
        num_reqs,
        max_num_reqs,
        NUM_STEPS: tl.constexpr,
    ):
        req_b = tl.program_id(0).to(tl.int64)
        if req_b >= num_reqs:
            return
        req_idx = tl.load(idx_mapping_ptr + req_b).to(tl.int64)
        valid = (req_idx >= 0) & (req_idx < max_num_reqs)
        tl.store(conf_ptr + req_b * conf_stride_0 + 0, 1.0)
        for k in tl.static_range(1, NUM_STEPS):
            if valid:
                feat = tl.load(ae_features_ptr + req_idx * ae_features_stride_0 + (k - 1)).to(
                    tl.float32
                )
                qk = tl.sigmoid(feat)
                qk = tl.minimum(tl.maximum(qk, 1e-4), 0.9999)
                qk = tl.where(qk == qk, qk, 0.5)
            else:
                qk = 0.5
            tl.store(conf_ptr + req_b * conf_stride_0 + k, qk)

else:
    _shifted_delta_logq_kernel = None
    _dflash2_topk_delta_logq_kernel = None
    _greedy_qmax_kernel = None
    _iter2_observe_ema_kernel = None
    _iter2_score_slots_kernel = None
    _shifted_q_sampled_kernel = None
    _dflash2_topk_q_sampled_kernel = None
    _shifted_dcut_write_conf_kernel = None
    _shifted_dcut_from_ae_features_kernel = None


def compute_greedy_qmax_from_logits(logits: Any, out_buf: Any | None = None) -> Any:
    assert torch is not None
    orig_shape = tuple(logits.shape[:-1])
    vocab_size = int(logits.shape[-1])
    flat_2d = logits.reshape(-1, vocab_size)
    n_rows = int(flat_2d.shape[0])
    if out_buf is not None and out_buf.numel() >= n_rows and out_buf.device == logits.device:
        out_1d = out_buf.view(-1)[:n_rows]
    else:
        out_1d = torch.empty(n_rows, dtype=torch.float32, device=logits.device)

    if _greedy_qmax_kernel is not None and flat_2d.is_cuda and n_rows > 0:
        _greedy_qmax_kernel[(n_rows,)](
            flat_2d,
            flat_2d.stride(0),
            out_1d,
            vocab_size,
            BLOCK_V=4096,
            num_warps=4,
        )
        return out_1d.view(*orig_shape)


    x = flat_2d.to(torch.float32)
    row_max = x.max(dim=-1, keepdim=True).values
    all_neg_inf = row_max <= -1e20
    x_safe = torch.where(all_neg_inf, torch.zeros_like(x), x)
    q_max = torch.softmax(x_safe, dim=-1).amax(dim=-1).clamp(1e-4, 0.9999)
    q_max = torch.where(all_neg_inf.squeeze(-1), torch.full_like(q_max, 0.5), q_max)
    out_1d.copy_(q_max)
    return out_1d.view(*orig_shape)


def compute_delta_logq_from_logits_torch(
    logits: Any,
    sampled_indices: Any,
    temperature: Any,
) -> Any:
    assert torch is not None
    is_greedy = temperature <= 0.0
    safe_temp = torch.where(is_greedy, torch.ones_like(temperature), temperature).to(
        torch.float32
    )
    scaled = logits.to(torch.float32) / safe_temp[:, None, None]

    row_max = scaled.max(dim=-1, keepdim=True).values
    all_neg_inf = row_max <= -1e20
    scaled_safe = torch.where(all_neg_inf, torch.zeros_like(scaled), scaled)
    log_probs = torch.log_softmax(scaled_safe, dim=-1)
    probs = log_probs.exp()
    neg_entropy = torch.where(
        probs > 0.0, probs * log_probs, torch.zeros_like(log_probs)
    ).sum(dim=-1)
    entropy = (-neg_entropy).clamp(min=0.0)

    valid_idx = (sampled_indices >= 0) & (sampled_indices < logits.shape[-1])
    safe_idx = sampled_indices.clamp(0, logits.shape[-1] - 1).unsqueeze(-1)
    log_q = log_probs.gather(dim=-1, index=safe_idx).squeeze(-1)

    valid = valid_idx & (~is_greedy[:, None]) & (~all_neg_inf.squeeze(-1))
    delta = (log_q + entropy).clamp(-6.0, 3.0)
    delta = torch.where(valid & torch.isfinite(delta), delta, torch.zeros_like(delta))
    return delta


def compute_shifted_hybrid_p_eff(
    *,
    p_base: Any,
    delta_req: Any,
    delta_logq_prefix: Any,
    w_req: Any,
    w_shift: Any,
    delta_qmax: Any | None = None,
    w_qmax: Any = 0.0,
) -> tuple[Any, Any, Any]:
    assert torch is not None
    p_clamped = p_base.to(torch.float32).clamp(1e-4, 1.0 - 1e-4)
    l_base = torch.logit(p_clamped)
    req_term = w_req * delta_req.to(torch.float32).unsqueeze(-1)
    qmax_term = (
        w_qmax * delta_qmax.to(torch.float32)
        if delta_qmax is not None
        else torch.zeros_like(l_base)
    )
    p_cal = torch.sigmoid(l_base + req_term + qmax_term)

    num_reqs, k_steps = p_clamped.shape
    if k_steps <= 1:
        s0 = p_cal.clamp(1e-5, 0.999)
        return s0, s0, l_base


    p_post_prev = torch.sigmoid(
        l_base[:, :-1] + req_term + qmax_term[:, :-1] + w_shift * delta_logq_prefix.to(torch.float32)
    ).clamp(1e-4, 0.999)


    prefix_surv = torch.ones_like(p_cal)
    prefix_surv[:, 1:] = torch.cumprod(p_post_prev, dim=1)


    s_raw = prefix_surv * p_cal


    s_cols = [s_raw[:, 0].clamp(1e-5, 0.999)]
    for k in range(1, k_steps):
        s_k = torch.minimum(s_raw[:, k], s_cols[-1] * 0.999).clamp(min=1e-12)
        s_cols.append(s_k)
    s_mono = torch.stack(s_cols, dim=1)

    p_eff = torch.empty_like(s_mono)
    p_eff[:, 0] = s_mono[:, 0]
    p_eff[:, 1:] = (s_mono[:, 1:] / s_mono[:, :-1].clamp(min=1e-12)).clamp(1e-4, 0.999)
    return p_eff, s_mono, l_base


class ShiftedHybridSlotScorer:

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        device: Any,
        cfg: Iter2Config,
    ) -> None:
        assert torch is not None
        self.max_num_reqs = int(max_num_reqs)
        self.num_steps = int(num_steps)
        self.device = device
        self.cfg = cfg


        self.s_acc = torch.zeros(self.max_num_reqs, dtype=torch.float32, device=device)
        self.s_pred = torch.zeros(self.max_num_reqs, dtype=torch.float32, device=device)
        self.s_obs = torch.zeros(self.max_num_reqs, dtype=torch.float32, device=device)


        self.last_base_logit = torch.zeros(
            (self.max_num_reqs, self.num_steps), dtype=torch.float32, device=device
        )
        self.last_delta_logq = torch.zeros(
            (self.max_num_reqs, max(1, self.num_steps - 1)),
            dtype=torch.float32,
            device=device,
        )
        self.last_delta_qmax = torch.zeros(
            (self.max_num_reqs, self.num_steps),
            dtype=torch.float32,
            device=device,
        )
        self.last_req_delta = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )


        self.state_vec = torch.tensor(
            [
                0.0,
                0.0,
                float(cfg.w_req_init if cfg.enable_req_acc_ema else 0.0),
                float(cfg.w_shift_init if cfg.enable_shifted_logq else 0.0),
                float(cfg.w_qmax_init if cfg.enable_greedy_qmax_tap else 0.0),
                float(cfg.qmax_center_logit_init),
            ],
            dtype=torch.float32,
            device=device,
        )
        self._obs_block_r = max(256, 1 << (max(1, self.max_num_reqs) - 1).bit_length())
        self._k_arange = torch.arange(self.num_steps, dtype=torch.int64, device=device)
        self._scratch_delta_logq = torch.zeros(
            (self.max_num_reqs, max(1, self.num_steps - 1)),
            dtype=torch.float32,
            device=device,
        )
        self._scratch_qmax = torch.full(
            (self.max_num_reqs, self.num_steps),
            0.5,
            dtype=torch.float32,
            device=device,
        )
        self._pending_qmax: Any | None = None
        self._qmax_buf_armed: bool = False


        self.score_steps: int = 0
        self.observe_steps: int = 0
        self.qmax_steps: int = 0
        self.last_extractor: str = "none"

    @property
    def global_acc_ema(self) -> Any:
        return self.state_vec[0]

    @property
    def global_obs_ema(self) -> Any:
        return self.state_vec[1]

    @property
    def w_req(self) -> Any:
        return self.state_vec[2]

    @property
    def w_shift(self) -> Any:
        return self.state_vec[3]

    @property
    def w_qmax(self) -> Any:
        return self.state_vec[4]

    @property
    def qmax_center_logit(self) -> Any:
        return self.state_vec[5]

    def reset_request(self, req_idx: int) -> None:
        if 0 <= req_idx < self.max_num_reqs:
            self.s_acc[req_idx] = 0.0
            self.s_pred[req_idx] = 0.0
            self.s_obs[req_idx] = 0.0
            self.last_base_logit[req_idx].zero_()
            self.last_delta_logq[req_idx].zero_()
            self.last_delta_qmax[req_idx].zero_()
            self.last_req_delta[req_idx] = 0.0

    def capture_greedy_qmax(self, logits: Any) -> None:
        if (
            not self.cfg.enable_greedy_qmax_tap
            or torch is None
            or not isinstance(logits, torch.Tensor)
            or logits.ndim < 2
            or logits.shape[-1] <= 1
        ):
            return
        max_rows = self._scratch_qmax.numel()
        flat_rows = int(logits.numel() // logits.shape[-1])
        if flat_rows <= 0 or flat_rows > max_rows:
            return
        qm = compute_greedy_qmax_from_logits(logits, out_buf=self._scratch_qmax)
        self._pending_qmax = qm
        self._qmax_buf_armed = True

    def _consume_pending_qmax(self, num_reqs: int) -> Any | None:
        qm = self._pending_qmax
        self._pending_qmax = None
        if not self.cfg.enable_greedy_qmax_tap:
            return None
        need = num_reqs * self.num_steps
        if qm is not None:
            if qm.ndim == 2 and qm.shape[0] >= num_reqs and qm.shape[1] >= self.num_steps:
                return qm[:num_reqs, : self.num_steps].contiguous()
            if qm.numel() >= need:
                return qm.reshape(-1)[:need].view(num_reqs, self.num_steps).contiguous()


        if self._qmax_buf_armed and num_reqs <= self.max_num_reqs:
            return self._scratch_qmax[:num_reqs, : self.num_steps]
        return None

    def observe_verification(
        self,
        idx_mapping: Any,
        num_sampled: Any,
        num_rejected: Any,
    ) -> None:
        if not self.cfg.enable_slot_scorer:
            return
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs <= 0:
            return


        if _iter2_observe_ema_kernel is not None and idx_mapping.is_cuda:
            _iter2_observe_ema_kernel[(1,)](
                idx_mapping,
                num_sampled,
                num_rejected,
                self.s_acc,
                self.s_pred,
                self.s_obs,
                self.last_base_logit,
                self.last_req_delta,
                self.last_delta_logq,
                self.last_delta_qmax,
                self.state_vec,
                num_reqs,
                self.max_num_reqs,
                GAMMA=float(self.cfg.req_ema_gamma),
                LR=float(self.cfg.scorer_lr),
                L2_PRIOR=float(self.cfg.scorer_l2_prior),
                W_REQ_INIT=float(self.cfg.w_req_init),
                W_REQ_MAX=float(self.cfg.w_req_max),
                W_SHIFT_INIT=float(self.cfg.w_shift_init),
                W_SHIFT_MAX=float(self.cfg.w_shift_max),
                W_QMAX_INIT=float(self.cfg.w_qmax_init),
                W_QMAX_MAX=float(self.cfg.w_qmax_max),
                ENABLE_ONLINE_CAL=bool(self.cfg.enable_online_scorer_cal),
                ENABLE_REQ_EMA=bool(self.cfg.enable_req_acc_ema),
                ENABLE_SHIFT=bool(self.cfg.enable_shifted_logq),
                ENABLE_QMAX=bool(self.cfg.enable_greedy_qmax_tap and self.qmax_steps > 0),
                NUM_STEPS=self.num_steps,
                BLOCK_R=self._obs_block_r,
                num_warps=4,
            )
            self.observe_steps += 1
            return

        idx = idx_mapping.to(torch.int64)
        valid_req = (idx >= 0) & (idx < self.max_num_reqs)
        safe_idx = idx.clamp(0, self.max_num_reqs - 1)

        num_acc = (num_sampled.to(torch.int64) - 1).clamp(min=0)
        num_rej = num_rejected.to(torch.int64).clamp(min=0)
        num_adm = (num_acc + num_rej).clamp(max=self.num_steps)

        n_obs = torch.minimum(num_acc + 1, num_adm)
        n_obs = torch.where(valid_req, n_obs, torch.zeros_like(n_obs))
        num_acc = torch.where(valid_req, num_acc.clamp(max=self.num_steps), torch.zeros_like(num_acc))

        k_idx = self._k_arange.unsqueeze(0)
        observed = k_idx < n_obs.unsqueeze(1)
        labels = (k_idx < num_acc.unsqueeze(1)).to(torch.float32)

        l_base = self.last_base_logit[safe_idx]
        d_req = self.last_req_delta[safe_idx]
        d_logq = self.last_delta_logq[safe_idx]
        d_qmax = self.last_delta_qmax[safe_idx]
        use_qmax = bool(self.cfg.enable_greedy_qmax_tap and self.qmax_steps > 0)
        qmax_term = (self.w_qmax * d_qmax) if use_qmax else torch.zeros_like(l_base)


        if self.cfg.enable_online_scorer_cal:
            obs_f = observed.to(torch.float32)
            n_tot = obs_f.sum()
            has_any = (n_tot > 0.0).to(torch.float32)
            denom = n_tot + 32.0

            if self.cfg.enable_req_acc_ema:
                pred_req = torch.sigmoid(l_base + self.w_req * d_req.unsqueeze(1) + qmax_term)
                resid_req = (labels - pred_req) * obs_f
                g_req = (resid_req * d_req.unsqueeze(1)).sum() / denom - self.cfg.scorer_l2_prior * (
                    self.w_req - self.cfg.w_req_init
                )
                self.state_vec[2] = (self.w_req + has_any * self.cfg.scorer_lr * g_req).clamp(
                    0.0, self.cfg.w_req_max
                )

            if use_qmax:
                pred_qm = torch.sigmoid(l_base + self.w_req * d_req.unsqueeze(1) + self.w_qmax * d_qmax)
                resid_qm = (labels - pred_qm) * obs_f
                g_qm = (resid_qm * d_qmax).sum() / denom - self.cfg.scorer_l2_prior * (
                    self.w_qmax - self.cfg.w_qmax_init
                )
                self.state_vec[4] = (self.w_qmax + has_any * self.cfg.scorer_lr * g_qm).clamp(
                    0.0, self.cfg.w_qmax_max
                )
                mean_dq = (d_qmax * obs_f).sum() / n_tot.clamp(min=1.0)
                self.state_vec[5] = (self.qmax_center_logit + has_any * 0.02 * mean_dq).clamp(
                    -4.0, 6.0
                )

            if self.cfg.enable_shifted_logq and self.num_steps > 1:
                k_m1 = self.num_steps - 1
                obs_m1 = obs_f[:, :k_m1]
                n_m1 = obs_m1.sum()
                has_m1 = (n_m1 > 0.0).to(torch.float32)
                pred_post = torch.sigmoid(
                    l_base[:, :k_m1]
                    + self.w_req * d_req.unsqueeze(1)
                    + qmax_term[:, :k_m1]
                    + self.w_shift * d_logq[:, :k_m1]
                )
                resid_post = (labels[:, :k_m1] - pred_post) * obs_m1
                g_shift = (resid_post * d_logq[:, :k_m1]).sum() / (
                    n_m1 + 32.0
                ) - self.cfg.scorer_l2_prior * (self.w_shift - self.cfg.w_shift_init)
                self.state_vec[3] = (
                    self.w_shift + has_m1 * self.cfg.scorer_lr * g_shift
                ).clamp(0.0, self.cfg.w_shift_max)


        has_obs = valid_req & (n_obs > 0)
        pred_base_sum = (torch.sigmoid(l_base) * observed.to(torch.float32)).sum(dim=1)
        gamma = float(self.cfg.req_ema_gamma)

        old_acc = self.s_acc[safe_idx]
        old_pred = self.s_pred[safe_idx]
        old_obs = self.s_obs[safe_idx]

        new_acc = torch.where(has_obs, gamma * old_acc + num_acc.to(torch.float32), old_acc)
        new_pred = torch.where(has_obs, gamma * old_pred + pred_base_sum, old_pred)
        new_obs = torch.where(has_obs, gamma * old_obs + n_obs.to(torch.float32), old_obs)

        self.s_acc[safe_idx] = new_acc
        self.s_pred[safe_idx] = new_pred
        self.s_obs[safe_idx] = new_obs


        step_obs_sum = n_obs.to(torch.float32).sum()
        step_acc_sum = num_acc.to(torch.float32).sum()
        has_step = (step_obs_sum > 0.0).to(torch.float32)
        self.state_vec[0] = torch.where(
            has_step > 0.0, 0.985 * self.global_acc_ema + 0.015 * step_acc_sum, self.global_acc_ema
        )
        self.state_vec[1] = torch.where(
            has_step > 0.0, 0.985 * self.global_obs_ema + 0.015 * step_obs_sum, self.global_obs_ema
        )
        self.observe_steps += 1

    def _extract_shifted_delta_logq(
        self,
        speculator: Any,
        idx_mapping: Any,
        draft_tokens: Any,
        num_reqs: int,
    ) -> Any:
        k_m1 = max(0, self.num_steps - 1)
        out = self._scratch_delta_logq[:num_reqs, : max(1, k_m1)]
        if k_m1 == 0 or not self.cfg.enable_shifted_logq:
            out.zero_()
            self.last_extractor = "disabled"
            return out[:, :k_m1]

        draft_logits = getattr(speculator, "draft_logits", None)
        temperature = getattr(speculator, "temperature", None)
        if draft_logits is None or temperature is None:
            self.last_extractor = "no_draft_logits"
            return None

        row_mapping = getattr(draft_logits, "row_mapping", None)
        cand_sampler = getattr(speculator, "candidate_sampler", None)


        if (
            cand_sampler is not None
            and hasattr(cand_sampler, "scores")
            and hasattr(cand_sampler, "cached_candidate_ids")
        ):
            scores = cand_sampler.scores
            cand_ids = cand_sampler.cached_candidate_ids
            if _dflash2_topk_delta_logq_kernel is not None and scores.is_cuda:
                out_view = out[:, :k_m1]
                top_k = int(scores.shape[2])
                block_k = max(16, 1 << (max(1, top_k) - 1).bit_length())
                _dflash2_topk_delta_logq_kernel[(num_reqs, k_m1)](
                    scores,
                    scores.stride(0),
                    scores.stride(1),
                    cand_ids,
                    cand_ids.stride(0),
                    cand_ids.stride(1),
                    row_mapping if row_mapping is not None else idx_mapping,
                    idx_mapping,
                    draft_tokens,
                    draft_tokens.stride(0),
                    temperature,
                    out_view,
                    out_view.stride(0),
                    int(cand_ids.shape[0]),
                    top_k,
                    HAS_ROW_MAPPING=row_mapping is not None,
                    BLOCK_K=block_k,
                    num_warps=1,
                )
                self.last_extractor = "dflash2_topk_triton"
                return out_view


            idx = idx_mapping[:num_reqs].to(torch.int64)
            safe_idx = idx.clamp(0, self.max_num_reqs - 1)
            temp_req = temperature[safe_idx]
            rows = safe_idx if row_mapping is None else row_mapping[safe_idx].to(torch.int64)
            sampled_ids = draft_tokens[:num_reqs, :k_m1].to(torch.int64)
            scores_sub = scores[:num_reqs, :k_m1, :]
            valid_row = (idx >= 0) & (rows >= 0) & (rows < cand_ids.shape[0])
            safe_rows = rows.clamp(0, cand_ids.shape[0] - 1)
            cids_sub = cand_ids[safe_rows, :k_m1, :]
            match = cids_sub == sampled_ids.unsqueeze(-1)
            has_match = match.any(dim=-1) & valid_row.unsqueeze(-1)
            matched_idx = match.to(torch.int64).argmax(dim=-1)
            matched_idx = torch.where(has_match, matched_idx, torch.full_like(matched_idx, -1))
            delta = compute_delta_logq_from_logits_torch(scores_sub, matched_idx, temp_req)
            out[:, :k_m1].copy_(delta)
            self.last_extractor = "dflash2_topk"
            return out[:, :k_m1]


        values = getattr(draft_logits, "values", None)
        if values is not None and values.ndim == 3 and values.shape[1] >= k_m1:
            vocab_size = int(values.shape[2])
            if (
                _shifted_delta_logq_kernel is not None
                and values.is_cuda
                and draft_tokens.is_cuda
            ):
                out_view = out[:, :k_m1]
                _shifted_delta_logq_kernel[(num_reqs, k_m1)](
                    values,
                    values.stride(0),
                    values.stride(1),
                    row_mapping if row_mapping is not None else idx_mapping,
                    idx_mapping,
                    draft_tokens,
                    draft_tokens.stride(0),
                    temperature,
                    out_view,
                    out_view.stride(0),
                    vocab_size,
                    HAS_ROW_MAPPING=row_mapping is not None,
                    BLOCK_V=4096,
                    num_warps=4,
                )
                self.last_extractor = "triton_full_vocab"
                return out_view


            idx = idx_mapping[:num_reqs].to(torch.int64)
            safe_idx = idx.clamp(0, self.max_num_reqs - 1)
            temp_req = temperature[safe_idx]
            rows = safe_idx if row_mapping is None else row_mapping[safe_idx].to(torch.int64)
            sampled_ids = draft_tokens[:num_reqs, :k_m1].to(torch.int64)
            valid_row = (idx >= 0) & (rows >= 0) & (rows < values.shape[0])
            safe_rows = rows.clamp(0, values.shape[0] - 1)
            sub_logits = values[safe_rows, :k_m1, :]
            s_idx = torch.where(valid_row.unsqueeze(-1), sampled_ids, torch.full_like(sampled_ids, -1))
            delta = compute_delta_logq_from_logits_torch(sub_logits, s_idx, temp_req)
            out[:, :k_m1].copy_(delta)
            self.last_extractor = "torch_fallback"
            return out[:, :k_m1]

        self.last_extractor = "unsupported"
        return None

    def score_and_update_confidences(
        self,
        speculator: Any,
        idx_mapping: Any,
        draft_tokens: Any,
        confidence_probs: Any,
    ) -> Any:
        if not self.cfg.enable_slot_scorer:
            self._pending_qmax = None
            return confidence_probs
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs <= 0 or confidence_probs is None:
            self._pending_qmax = None
            return confidence_probs
        k_steps = int(confidence_probs.shape[1])
        if k_steps <= 0 or k_steps != self.num_steps:
            self._pending_qmax = None
            return confidence_probs

        qmax_opt = self._consume_pending_qmax(num_reqs)
        has_qmax = qmax_opt is not None


        if _iter2_score_slots_kernel is not None and confidence_probs.is_cuda:
            dl_opt = self._extract_shifted_delta_logq(
                speculator, idx_mapping, draft_tokens, num_reqs
            )
            has_dl = dl_opt is not None and dl_opt.numel() > 0
            if has_qmax:
                self.qmax_steps += 1
                if not has_dl:
                    self.last_extractor = "dflash2_greedy_qmax_triton"
            dl_buf = dl_opt if has_dl else self._scratch_delta_logq
            qm_buf = qmax_opt if has_qmax else self._scratch_qmax
            _iter2_score_slots_kernel[(num_reqs,)](
                confidence_probs,
                confidence_probs.stride(0),
                idx_mapping,
                self.s_acc,
                self.s_pred,
                self.s_obs,
                dl_buf,
                dl_buf.stride(0),
                qm_buf,
                qm_buf.stride(0),
                self.last_base_logit,
                self.last_req_delta,
                self.last_delta_logq,
                self.last_delta_qmax,
                self.state_vec,
                num_reqs,
                self.max_num_reqs,
                KAPPA=float(self.cfg.req_eb_kappa),
                REQ_CLIP=float(self.cfg.req_delta_clip),
                ENABLE_REQ_EMA=bool(self.cfg.enable_req_acc_ema),
                HAS_SHIFT_DL=bool(has_dl and self.cfg.enable_shifted_logq),
                HAS_QMAX=bool(has_qmax),
                NUM_STEPS=self.num_steps,
                num_warps=1,
            )
            self.score_steps += 1
            return confidence_probs

        idx = idx_mapping[:num_reqs].to(torch.int64)
        valid_req = (idx >= 0) & (idx < self.max_num_reqs)
        safe_idx = idx.clamp(0, self.max_num_reqs - 1)


        if self.cfg.enable_req_acc_ema:
            kappa = float(self.cfg.req_eb_kappa)
            p_glob = ((self.global_acc_ema + 2.0 * 0.65) / (self.global_obs_ema + 2.0)).clamp(
                0.05, 0.95
            )
            obs_r = self.s_obs[safe_idx]
            p_req = ((self.s_acc[safe_idx] + kappa * p_glob) / (obs_r + kappa)).clamp(0.02, 0.98)
            p_pred = ((self.s_pred[safe_idx] + kappa * p_glob) / (obs_r + kappa)).clamp(0.02, 0.98)
            delta_req = (torch.logit(p_req) - torch.logit(p_pred)).clamp(
                -self.cfg.req_delta_clip, self.cfg.req_delta_clip
            )
            delta_req = torch.where(valid_req, delta_req, torch.zeros_like(delta_req))
        else:
            delta_req = torch.zeros(num_reqs, dtype=torch.float32, device=self.device)


        dl_opt = self._extract_shifted_delta_logq(
            speculator, idx, draft_tokens, num_reqs
        )
        delta_logq_prefix = (
            dl_opt
            if dl_opt is not None
            else torch.zeros(
                (num_reqs, max(0, self.num_steps - 1)),
                dtype=torch.float32,
                device=self.device,
            )
        )


        delta_qmax = torch.zeros((num_reqs, self.num_steps), dtype=torch.float32, device=self.device)
        if has_qmax:
            self.qmax_steps += 1
            if dl_opt is None:
                self.last_extractor = "dflash2_greedy_qmax_torch"
            qm_c = qmax_opt.to(torch.float32).clamp(1e-4, 0.9999)
            delta_qmax = (torch.logit(qm_c) - self.qmax_center_logit).clamp(-4.0, 4.0)
            delta_qmax = torch.where(valid_req.unsqueeze(-1), delta_qmax, torch.zeros_like(delta_qmax))


        p_base = confidence_probs[:num_reqs]
        w_req_eff = self.w_req if self.cfg.enable_req_acc_ema else 0.0
        w_shift_eff = self.w_shift if self.cfg.enable_shifted_logq else 0.0
        w_qmax_eff = self.w_qmax if has_qmax else 0.0
        p_eff, _, l_base = compute_shifted_hybrid_p_eff(
            p_base=p_base,
            delta_req=delta_req,
            delta_logq_prefix=delta_logq_prefix,
            w_req=w_req_eff,
            w_shift=w_shift_eff,
            delta_qmax=delta_qmax if has_qmax else None,
            w_qmax=w_qmax_eff,
        )


        self.last_base_logit[safe_idx] = torch.where(
            valid_req.unsqueeze(-1), l_base, self.last_base_logit[safe_idx]
        )
        self.last_req_delta[safe_idx] = torch.where(
            valid_req, delta_req, self.last_req_delta[safe_idx]
        )
        self.last_delta_qmax[safe_idx] = torch.where(
            valid_req.unsqueeze(-1), delta_qmax, self.last_delta_qmax[safe_idx]
        )
        if self.num_steps > 1:
            self.last_delta_logq[safe_idx, : self.num_steps - 1] = torch.where(
                valid_req.unsqueeze(-1),
                delta_logq_prefix,
                self.last_delta_logq[safe_idx, : self.num_steps - 1],
            )

        confidence_probs[:num_reqs] = p_eff.to(confidence_probs.dtype)
        self.score_steps += 1
        return confidence_probs

    def snapshot_for_stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enable_slot_scorer),
            "extractor": self.last_extractor,
            "score_steps": int(self.score_steps),
            "observe_steps": int(self.observe_steps),
            "qmax_steps": int(self.qmax_steps),
            "w_req": round(float(self.w_req.detach().cpu().item()), 4),
            "w_shift": round(float(self.w_shift.detach().cpu().item()), 4),
            "w_qmax": round(float(self.w_qmax.detach().cpu().item()), 4),
            "qmax_center_logit": round(float(self.qmax_center_logit.detach().cpu().item()), 4),
            "global_p_acc": round(
                float(
                    (
                        (self.global_acc_ema + 1.3) / (self.global_obs_ema + 2.0)
                    ).detach().cpu().item()
                ),
                4,
            ),
        }


def _speculator_has_confidence_head(speculator: Any) -> bool:
    if bool(getattr(speculator, "use_confidence_head", False)):
        return True
    if getattr(speculator, "confidence_head", None) is not None:
        return True
    if bool(getattr(speculator, "has_confidence_head", False)):
        return True
    for attr in ("draft_model", "model"):
        sub = getattr(speculator, attr, None)
        if sub is None:
            continue
        if getattr(sub, "confidence_head", None) is not None:
            return True
        inner = getattr(sub, "model", None)
        if inner is not None and getattr(inner, "confidence_head", None) is not None:
            return True
    return False


def compute_q_sampled_from_logits_torch(
    logits: Any,
    sampled_indices: Any,
    temperature: Any,
) -> Any:
    assert torch is not None
    is_greedy = temperature <= 0.0
    safe_temp = torch.where(is_greedy, torch.ones_like(temperature), temperature).to(
        torch.float32
    )
    scaled = logits.to(torch.float32) / safe_temp[:, None, None]
    row_max = scaled.max(dim=-1, keepdim=True).values
    all_neg_inf = row_max <= -1e20
    scaled_safe = torch.where(all_neg_inf, torch.zeros_like(scaled), scaled)
    probs = torch.softmax(scaled_safe, dim=-1)

    q_max = probs.amax(dim=-1)
    valid_idx = (sampled_indices >= 0) & (sampled_indices < logits.shape[-1])
    safe_idx = sampled_indices.clamp(0, logits.shape[-1] - 1).unsqueeze(-1)
    q_sampled = probs.gather(dim=-1, index=safe_idx).squeeze(-1)

    use_sampled = (~is_greedy[:, None]) & valid_idx
    q_out = torch.where(use_sampled, q_sampled, q_max)
    q_out = torch.where(all_neg_inf.squeeze(-1), torch.full_like(q_out, 0.5), q_out)
    return q_out.clamp(1e-4, 0.9999)


def compute_shifted_dcut_p_eff(q_prefix: Any) -> tuple[Any, Any]:
    assert torch is not None
    num_reqs, k_m1 = q_prefix.shape
    k_steps = k_m1 + 1
    p_eff = torch.empty((num_reqs, k_steps), dtype=torch.float32, device=q_prefix.device)
    p_eff[:, 0] = 1.0
    if k_m1 > 0:
        q_clamped = q_prefix.to(torch.float32).clamp(1e-4, 0.9999)
        q_clamped = torch.where(torch.isfinite(q_clamped), q_clamped, torch.full_like(q_clamped, 0.5))
        p_eff[:, 1:] = q_clamped
    s_shifted = torch.cumprod(p_eff, dim=1)
    return p_eff, s_shifted


class ShiftedDCutSlotScorer:

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        device: Any,
        cfg: Iter2Config,
    ) -> None:
        assert torch is not None
        self.max_num_reqs = int(max_num_reqs)
        self.num_steps = int(num_steps)
        self.device = device
        self.cfg = cfg

        self._scratch_q = torch.full(
            (self.max_num_reqs, max(1, self.num_steps - 1)),
            0.5,
            dtype=torch.float32,
            device=device,
        )
        self._scratch_qmax = torch.full(
            (self.max_num_reqs, self.num_steps),
            0.5,
            dtype=torch.float32,
            device=device,
        )
        self._pending_qmax: Any | None = None
        self._qmax_buf_armed: bool = False

        self.score_steps: int = 0
        self.observe_steps: int = 0
        self.qmax_steps: int = 0
        self.last_extractor: str = "none"

    def reset_request(self, req_idx: int) -> None:
        return

    def observe_verification(
        self,
        idx_mapping: Any,
        num_sampled: Any,
        num_rejected: Any,
    ) -> None:
        self.observe_steps += 1

    def capture_greedy_qmax(self, logits: Any) -> None:
        if (
            not self.cfg.enable_greedy_qmax_tap
            or torch is None
            or not isinstance(logits, torch.Tensor)
            or logits.ndim < 2
            or logits.shape[-1] <= 1
        ):
            return
        max_rows = self._scratch_qmax.numel()
        flat_rows = int(logits.numel() // logits.shape[-1])
        if flat_rows <= 0 or flat_rows > max_rows:
            return
        qm = compute_greedy_qmax_from_logits(logits, out_buf=self._scratch_qmax)
        self._pending_qmax = qm
        self._qmax_buf_armed = True

    def _consume_pending_qmax(self, num_reqs: int) -> Any | None:
        qm = self._pending_qmax
        self._pending_qmax = None
        if not self.cfg.enable_greedy_qmax_tap:
            return None
        need = num_reqs * self.num_steps
        if qm is not None:
            if qm.ndim == 2 and qm.shape[0] >= num_reqs and qm.shape[1] >= self.num_steps:
                return qm[:num_reqs, : self.num_steps].contiguous()
            if qm.numel() >= need:
                return qm.reshape(-1)[:need].view(num_reqs, self.num_steps).contiguous()
        if self._qmax_buf_armed and num_reqs <= self.max_num_reqs:
            return self._scratch_qmax[:num_reqs, : self.num_steps]
        return None

    def _extract_q_prefix(
        self,
        speculator: Any,
        idx_mapping: Any,
        draft_tokens: Any,
        num_reqs: int,
    ) -> Any | None:
        k_m1 = max(0, self.num_steps - 1)
        if k_m1 == 0:
            self.last_extractor = "k_eq_1"
            return self._scratch_q[:num_reqs, :0]

        out_view = self._scratch_q[:num_reqs, :k_m1]
        draft_logits = getattr(speculator, "draft_logits", None)
        temperature = getattr(speculator, "temperature", None)

        if draft_logits is not None and temperature is not None:
            row_mapping = getattr(draft_logits, "row_mapping", None)
            cand_sampler = getattr(speculator, "candidate_sampler", None)


            if (
                cand_sampler is not None
                and hasattr(cand_sampler, "scores")
                and hasattr(cand_sampler, "cached_candidate_ids")
            ):
                scores = cand_sampler.scores
                cand_ids = cand_sampler.cached_candidate_ids
                if _dflash2_topk_q_sampled_kernel is not None and scores.is_cuda:
                    top_k = int(scores.shape[2])
                    block_k = max(16, 1 << (max(1, top_k) - 1).bit_length())
                    _dflash2_topk_q_sampled_kernel[(num_reqs, k_m1)](
                        scores,
                        scores.stride(0),
                        scores.stride(1),
                        cand_ids,
                        cand_ids.stride(0),
                        cand_ids.stride(1),
                        row_mapping if row_mapping is not None else idx_mapping,
                        idx_mapping,
                        draft_tokens,
                        draft_tokens.stride(0),
                        temperature,
                        out_view,
                        out_view.stride(0),
                        int(cand_ids.shape[0]),
                        top_k,
                        HAS_ROW_MAPPING=row_mapping is not None,
                        BLOCK_K=block_k,
                        num_warps=1,
                    )
                    self.last_extractor = "shifted_dcut_dflash2_topk_triton"
                    return out_view

                idx = idx_mapping[:num_reqs].to(torch.int64)
                safe_idx = idx.clamp(0, self.max_num_reqs - 1)
                temp_req = temperature[safe_idx]
                rows = safe_idx if row_mapping is None else row_mapping[safe_idx].to(torch.int64)
                sampled_ids = draft_tokens[:num_reqs, :k_m1].to(torch.int64)
                scores_sub = scores[:num_reqs, :k_m1, :]
                valid_row = (idx >= 0) & (rows >= 0) & (rows < cand_ids.shape[0])
                safe_rows = rows.clamp(0, cand_ids.shape[0] - 1)
                cids_sub = cand_ids[safe_rows, :k_m1, :]
                match = cids_sub == sampled_ids.unsqueeze(-1)
                has_match = match.any(dim=-1) & valid_row.unsqueeze(-1)
                matched_idx = match.to(torch.int64).argmax(dim=-1)
                matched_idx = torch.where(has_match, matched_idx, torch.full_like(matched_idx, -1))
                q_vals = compute_q_sampled_from_logits_torch(scores_sub, matched_idx, temp_req)
                out_view.copy_(q_vals)
                self.last_extractor = "shifted_dcut_dflash2_topk_torch"
                return out_view


            values = getattr(draft_logits, "values", None)
            if values is not None and values.ndim == 3 and values.shape[1] >= k_m1:
                vocab_size = int(values.shape[2])
                if (
                    _shifted_q_sampled_kernel is not None
                    and values.is_cuda
                    and draft_tokens.is_cuda
                ):
                    _shifted_q_sampled_kernel[(num_reqs, k_m1)](
                        values,
                        values.stride(0),
                        values.stride(1),
                        row_mapping if row_mapping is not None else idx_mapping,
                        idx_mapping,
                        draft_tokens,
                        draft_tokens.stride(0),
                        temperature,
                        out_view,
                        out_view.stride(0),
                        vocab_size,
                        HAS_ROW_MAPPING=row_mapping is not None,
                        BLOCK_V=4096,
                        num_warps=4,
                    )
                    self.last_extractor = "shifted_dcut_full_vocab_triton"
                    return out_view

                idx = idx_mapping[:num_reqs].to(torch.int64)
                safe_idx = idx.clamp(0, self.max_num_reqs - 1)
                temp_req = temperature[safe_idx]
                rows = safe_idx if row_mapping is None else row_mapping[safe_idx].to(torch.int64)
                sampled_ids = draft_tokens[:num_reqs, :k_m1].to(torch.int64)
                valid_row = (idx >= 0) & (rows >= 0) & (rows < values.shape[0])
                safe_rows = rows.clamp(0, values.shape[0] - 1)
                sub_logits = values[safe_rows, :k_m1, :]
                s_idx = torch.where(
                    valid_row.unsqueeze(-1), sampled_ids, torch.full_like(sampled_ids, -1)
                )
                q_vals = compute_q_sampled_from_logits_torch(sub_logits, s_idx, temp_req)
                out_view.copy_(q_vals)
                self.last_extractor = "shifted_dcut_full_vocab_torch"
                return out_view


        qmax_opt = self._consume_pending_qmax(num_reqs)
        if qmax_opt is not None:
            self.qmax_steps += 1
            self.last_extractor = (
                "shifted_dcut_greedy_qmax_triton"
                if qmax_opt.is_cuda
                else "shifted_dcut_greedy_qmax_torch"
            )
            return qmax_opt[:, :k_m1]

        self.last_extractor = "shifted_dcut_fallback_shift_conf"
        return None

    def score_and_update_confidences(
        self,
        speculator: Any,
        idx_mapping: Any,
        draft_tokens: Any,
        confidence_probs: Any,
    ) -> Any:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs <= 0 or confidence_probs is None:
            self._pending_qmax = None
            return confidence_probs
        k_steps = int(confidence_probs.shape[1])
        if k_steps <= 0 or k_steps != self.num_steps:
            self._pending_qmax = None
            return confidence_probs


        draft_logits = getattr(speculator, "draft_logits", None)
        ae = getattr(speculator, "acceptance_estimator", None)
        ae_features = getattr(ae, "features", None) if ae is not None else None
        if (
            draft_logits is None
            and ae_features is not None
            and isinstance(ae_features, torch.Tensor)
            and ae_features.ndim == 2
            and ae_features.shape[1] >= k_steps
        ):
            self._pending_qmax = None
            if _shifted_dcut_from_ae_features_kernel is not None and confidence_probs.is_cuda:
                _shifted_dcut_from_ae_features_kernel[(num_reqs,)](
                    confidence_probs,
                    confidence_probs.stride(0),
                    ae_features,
                    ae_features.stride(0),
                    idx_mapping,
                    num_reqs,
                    int(ae_features.shape[0]),
                    NUM_STEPS=self.num_steps,
                    num_warps=1,
                )
                self.last_extractor = "shifted_dcut_ae_features_triton"
            else:
                idx = idx_mapping[:num_reqs].to(torch.int64)
                valid_req = (idx >= 0) & (idx < ae_features.shape[0])
                safe_idx = idx.clamp(0, ae_features.shape[0] - 1)
                q_from_feat = torch.sigmoid(ae_features[safe_idx, : max(0, k_steps - 1)].to(torch.float32))
                q_from_feat = torch.where(
                    valid_req.unsqueeze(-1), q_from_feat, torch.full_like(q_from_feat, 0.5)
                )
                p_eff, _ = compute_shifted_dcut_p_eff(q_from_feat)
                confidence_probs[:num_reqs] = p_eff.to(confidence_probs.dtype)
                self.last_extractor = "shifted_dcut_ae_features_torch"
            self.score_steps += 1
            return confidence_probs

        q_prefix = self._extract_q_prefix(speculator, idx_mapping, draft_tokens, num_reqs)
        if q_prefix is None:

            if k_steps > 1:
                q_prefix = confidence_probs[:num_reqs, : k_steps - 1].clone()
            else:
                q_prefix = self._scratch_q[:num_reqs, :0]

        if _shifted_dcut_write_conf_kernel is not None and confidence_probs.is_cuda:
            q_buf = q_prefix if q_prefix.numel() > 0 else self._scratch_q
            _shifted_dcut_write_conf_kernel[(num_reqs,)](
                confidence_probs,
                confidence_probs.stride(0),
                q_buf,
                q_buf.stride(0),
                num_reqs,
                NUM_STEPS=self.num_steps,
                num_warps=1,
            )
        else:
            p_eff, _ = compute_shifted_dcut_p_eff(q_prefix)
            confidence_probs[:num_reqs] = p_eff.to(confidence_probs.dtype)

        self.score_steps += 1
        return confidence_probs

    def snapshot_for_stats(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "shifted_dcut",
            "zero_param": True,
            "budget_mode": "v2" if self.cfg.patch_av_budgeter else "stock",
            "extractor": self.last_extractor,
            "score_steps": int(self.score_steps),
            "observe_steps": int(self.observe_steps),
            "qmax_steps": int(self.qmax_steps),
        }


@dataclass
class Iter2Stats:
    algo: str = "iter2"
    total_steps: int = 0
    pure_decode_steps: int = 0
    mixed_prefill_steps: int = 0
    pure_zero_draft_steps: int = 0
    mixed_zero_draft_steps: int = 0
    cg_bucket_snaps: int = 0
    c1_tile_guard_steps: int = 0
    t_overhead_updates: int = 0
    t_overhead_ms: float = 1.2
    wall_lam_updates: int = 0
    lam_buckets: list[float | None] = field(default_factory=lambda: [None] * NUM_LAM_BUCKETS)
    pure_m_per_req: list[float] = field(default_factory=list)
    pure_b_total: list[int] = field(default_factory=list)
    mixed_m_per_req: list[float] = field(default_factory=list)
    mixed_b_base: list[int] = field(default_factory=list)
    shadow_stock_pure_m_per_req: list[float] = field(default_factory=list)
    shadow_stock_mixed_m_per_req: list[float] = field(default_factory=list)
    profile_summary: dict[str, Any] = field(default_factory=dict)
    max_samples: int = 50000

    def record(
        self,
        *,
        num_reqs: int,
        b_base: int,
        m_chosen: int,
        is_mixed: bool,
        snapped_cg: bool,
        c1_tile_guarded: bool,
        m_stock_shadow: int | None,
        t_overhead_ms: float,
        t_overhead_updates: int,
        lam_buckets: list[float | None],
        wall_lam_updates: int = 0,
    ) -> None:
        self.total_steps += 1
        self.t_overhead_ms = t_overhead_ms
        self.t_overhead_updates = t_overhead_updates
        self.wall_lam_updates = wall_lam_updates
        self.lam_buckets = list(lam_buckets)
        if snapped_cg:
            self.cg_bucket_snaps += 1
        if c1_tile_guarded:
            self.c1_tile_guard_steps += 1
        denom = max(1, num_reqs)
        if is_mixed:
            self.mixed_prefill_steps += 1
            if m_chosen == 0:
                self.mixed_zero_draft_steps += 1
            if len(self.mixed_m_per_req) < self.max_samples:
                self.mixed_m_per_req.append(m_chosen / denom)
                self.mixed_b_base.append(b_base)
            if (
                m_stock_shadow is not None
                and len(self.shadow_stock_mixed_m_per_req) < self.max_samples
            ):
                self.shadow_stock_mixed_m_per_req.append(m_stock_shadow / denom)
        else:
            self.pure_decode_steps += 1
            if m_chosen == 0:
                self.pure_zero_draft_steps += 1
            if len(self.pure_m_per_req) < self.max_samples:
                self.pure_m_per_req.append(m_chosen / denom)
                self.pure_b_total.append(b_base + m_chosen)
            if (
                m_stock_shadow is not None
                and len(self.shadow_stock_pure_m_per_req) < self.max_samples
            ):
                self.shadow_stock_pure_m_per_req.append(m_stock_shadow / denom)

    def summarize(self, scorer: ShiftedHybridSlotScorer | None = None, *, include_gpu_snapshot: bool = False) -> dict[str, Any]:
        def _mean(xs: list[float] | list[int]) -> float | None:
            return round(statistics.fmean(xs), 3) if xs else None

        def _pct(xs: list[float] | list[int], p: float) -> float | None:
            if not xs:
                return None
            arr = sorted(float(v) for v in xs)
            k = (len(arr) - 1) * (p / 100.0)
            lo = int(math.floor(k))
            hi = min(lo + 1, len(arr) - 1)
            return round(arr[lo] * (1.0 - (k - lo)) + arr[hi] * (k - lo), 3)

        bucket_names = ["c=1", "c=2", "c=3-4", "c=5-8", "c=9-16", "c=17-32", "c=33-64", "c=65+"]
        lam_dict = {
            bucket_names[i]: (round(v, 4) if v is not None else None)
            for i, v in enumerate(self.lam_buckets)
        }
        scorer_summary: dict[str, Any] | None = None
        if scorer is not None:
            if include_gpu_snapshot:
                try:
                    scorer_summary = scorer.snapshot_for_stats()
                except Exception:
                    scorer_summary = {
                        "enabled": bool(scorer.cfg.enable_slot_scorer),
                        "extractor": scorer.last_extractor,
                        "score_steps": int(scorer.score_steps),
                        "observe_steps": int(scorer.observe_steps),
                        "qmax_steps": int(scorer.qmax_steps),
                    }
            else:
                scorer_summary = {
                    "enabled": bool(scorer.cfg.enable_slot_scorer),
                    "extractor": scorer.last_extractor,
                    "score_steps": int(scorer.score_steps),
                    "observe_steps": int(scorer.observe_steps),
                    "qmax_steps": int(scorer.qmax_steps),
                }

        return {
            "algo": self.algo,
            "version": (
                self.algo if self.algo in STAGE2_ALGOS else "3.1"
                if self.algo == "iter3_1"
                else (
                    "shifted_dcut"
                    if self.algo.startswith("shifted_dcut")
                    else ("3.0" if self.algo == "iter3" else "2.0")
                )
            ),
            "pid": os.getpid(),
            "total_steps": self.total_steps,
            "pure_decode_steps": self.pure_decode_steps,
            "mixed_prefill_steps": self.mixed_prefill_steps,
            "pure_zero_draft_steps": self.pure_zero_draft_steps,
            "mixed_zero_draft_steps": self.mixed_zero_draft_steps,
            "cg_bucket_snaps": self.cg_bucket_snaps,
            "c1_tile_guard_steps": self.c1_tile_guard_steps,
            "t_overhead_ema_ms": round(self.t_overhead_ms, 3),
            "t_overhead_updates": self.t_overhead_updates,
            "wall_lam_updates": self.wall_lam_updates,
            "lam_ema_by_bucket_tok_per_ms": lam_dict,
            "slot_scorer": scorer_summary,
            "pure_decode": {
                "mean_m_per_req": _mean(self.pure_m_per_req),
                "mean_B_total": _mean(self.pure_b_total),
                "p50_B_total": _pct(self.pure_b_total, 50),
                "p95_B_total": _pct(self.pure_b_total, 95),
                "stock_shadow_mean_m_per_req": _mean(self.shadow_stock_pure_m_per_req),
            },
            "mixed_prefill": {
                "mean_m_per_req": _mean(self.mixed_m_per_req),
                "mean_B_base": _mean(self.mixed_b_base),
                "zero_draft_frac": round(
                    self.mixed_zero_draft_steps / max(1, self.mixed_prefill_steps), 4
                )
                if self.mixed_prefill_steps
                else None,
                "stock_shadow_mean_m_per_req": _mean(self.shadow_stock_mixed_m_per_req),
            },
            "profile_summary": self.profile_summary,
        }


_PATCH_STATE: dict[str, Any] = {
    "installed": False,
    "av_budgeter_patched": False,
    "av_cls": None,
    "spec_base_cls": None,
    "dflash_cls": None,
    "orig_batches_to_profile": None,
    "orig_set_initial_cost_curves": None,
    "orig_set_cost_curves": None,
    "orig_get_num_tokens": None,
    "orig_add_request": None,
    "orig_observe_verification": None,
    "orig_maybe_predict_acceptance": None,
    "orig_dflash_propose": None,
    "cfg": Iter2Config(),
    "stats": Iter2Stats(),
    "stats_path": None,
    "active_scorer": None,
    "atexit_registered": False,
}


def flush_iter2_stats(
    out_path: Path | str | None = None,
    *,
    include_gpu_snapshot: bool = False,
) -> dict[str, Any]:
    stats: Iter2Stats = _PATCH_STATE["stats"]
    scorer: ShiftedHybridSlotScorer | ShiftedDCutSlotScorer | None = _PATCH_STATE.get(
        "active_scorer"
    )
    summary = stats.summarize(scorer, include_gpu_snapshot=include_gpu_snapshot)
    target = (
        out_path
        or _PATCH_STATE.get("stats_path")
        or os.environ.get("FLASHSPEC_AV_SHIFTED_DCUT_STATS_PATH")
        or os.environ.get("FLASHSPEC_AV_ITER3_STATS_PATH")
        or os.environ.get("FLASHSPEC_AV_ITER2_STATS_PATH")
    )
    has_activity = stats.total_steps > 0 or (scorer is not None and scorer.score_steps > 0)
    if target and has_activity:
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    return summary


def _atexit_flush() -> None:
    flush_iter2_stats(include_gpu_snapshot=True)


def get_iter2_stats(*, include_gpu_snapshot: bool = False) -> dict[str, Any]:
    return _PATCH_STATE["stats"].summarize(
        _PATCH_STATE.get("active_scorer"), include_gpu_snapshot=include_gpu_snapshot
    )


def _get_or_create_scorer(
    speculator: Any, cfg: Iter2Config
) -> ShiftedHybridSlotScorer | ShiftedDCutSlotScorer | None:
    if not cfg.enable_slot_scorer or torch is None:
        return None
    if cfg.slot_scorer_mode in ("scorer", "shifted_dcut_cal"):
        from flashspec_qwen4.scorer import ShiftedLogitScorer

        want_cls = ShiftedLogitScorer
    else:
        want_cls = ShiftedDCutSlotScorer if cfg.slot_scorer_mode == "shifted_dcut" else ShiftedHybridSlotScorer
    scorer = getattr(speculator, "_flashspec_iter2_scorer", None)
    if scorer is not None and isinstance(scorer, want_cls):
        _PATCH_STATE["active_scorer"] = scorer
        return scorer
    max_reqs = int(getattr(speculator, "max_num_reqs", 0))
    num_steps = int(getattr(speculator, "num_speculative_steps", 0))
    device = getattr(speculator, "device", None)
    if max_reqs <= 0 or num_steps <= 0 or device is None:
        return None
    scorer = want_cls(max_reqs, num_steps, device, cfg)
    speculator._flashspec_iter2_scorer = scorer
    _PATCH_STATE["active_scorer"] = scorer
    return scorer


def _attach_greedy_qmax_tap(
    speculator: Any,
    scorer: ShiftedHybridSlotScorer | ShiftedDCutSlotScorer,
    *,
    gate_on_headless: bool = False,
) -> bool:
    if gate_on_headless and _speculator_has_confidence_head(speculator):
        return False
    if getattr(speculator, "_flashspec_qmax_tap_installed", False):
        return True
    candidates = [
        speculator,
        getattr(speculator, "draft_model", None),
        getattr(speculator, "model", None),
        getattr(speculator, "target_model", None),
    ]
    attached = False
    for owner in candidates:
        if owner is None:
            continue
        orig_fn = getattr(owner, "compute_logits", None)
        if orig_fn is None or not callable(orig_fn):
            continue
        if getattr(orig_fn, "_flashspec_qmax_wrapped", False):
            attached = True
            continue

        def _make_wrapper(fn: Any) -> Any:
            def _wrapped_compute_logits(*args: Any, **kwargs: Any) -> Any:
                logits = fn(*args, **kwargs)
                if getattr(speculator, "_flashspec_capture_qmax", False) and logits is not None:
                    try:
                        scorer.capture_greedy_qmax(logits)
                    except Exception:
                        pass
                return logits

            _wrapped_compute_logits._flashspec_qmax_wrapped = True
            return _wrapped_compute_logits

        try:
            setattr(owner, "compute_logits", _make_wrapper(orig_fn))
            attached = True
        except Exception:
            continue


    if not attached:
        for attr in ("lm_head", "target_lm_head"):
            head = getattr(speculator, attr, None)
            if head is not None and callable(head) and not getattr(head, "_flashspec_qmax_wrapped", False):
                def _make_head_wrapper(fn: Any) -> Any:
                    def _wrapped_head(*args: Any, **kwargs: Any) -> Any:
                        logits = fn(*args, **kwargs)
                        if getattr(speculator, "_flashspec_capture_qmax", False) and logits is not None:
                            try:
                                scorer.capture_greedy_qmax(logits)
                            except Exception:
                                pass
                        return logits

                    _wrapped_head._flashspec_qmax_wrapped = True
                    return _wrapped_head

                try:
                    setattr(speculator, attr, _make_head_wrapper(head))
                    attached = True
                except Exception:
                    continue

    speculator._flashspec_qmax_tap_installed = attached
    return attached


def install_iter2_patch(
    av_cls: Any | None = None,
    *,
    spec_base_cls: Any | None = None,
    dflash_cls: Any | None = None,
    cfg: Iter2Config | None = None,
    stats_path: str | Path | None = None,
    runner_cls: Any | None = None,
    input_batch_cls: Any | None = None,
) -> bool:
    if av_cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
                AdaptiveVerificationManager,
            )

            av_cls = AdaptiveVerificationManager
        except Exception:
            return False

    if spec_base_cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

            spec_base_cls = DraftModelSpeculator
        except Exception:
            spec_base_cls = None

    if dflash_cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

            dflash_cls = DFlashSpeculator
        except Exception:
            dflash_cls = None

    active_cfg = cfg or Iter2Config.from_env()
    single_fast_path = os.environ.get("FLASHSPEC_AV_SINGLE_FAST_PATH") == "1"

    if (_PATCH_STATE["installed"] and _PATCH_STATE["av_cls"] is av_cls
            and _PATCH_STATE["cfg"] == active_cfg):
        _PATCH_STATE["cfg"] = active_cfg
        if stats_path is not None:
            _PATCH_STATE["stats_path"] = str(stats_path)
        return True

    if _PATCH_STATE["installed"]:
        uninstall_iter2_patch()

    orig_batches_to_profile = getattr(av_cls, "batches_to_profile", None)
    orig_set_initial_cost_curves = getattr(av_cls, "set_initial_cost_curves", None)
    orig_set_cost_curves = getattr(av_cls, "set_cost_curves", None)
    orig_get_num_tokens = av_cls.get_num_tokens
    orig_add_request = getattr(av_cls, "add_request", None)

    orig_observe_verification = (
        getattr(spec_base_cls, "observe_verification", None)
        if spec_base_cls is not None
        else None
    )
    orig_maybe_predict_acceptance = (
        getattr(spec_base_cls, "_maybe_predict_acceptance", None)
        if spec_base_cls is not None
        else None
    )
    orig_dflash_propose = (
        getattr(dflash_cls, "propose", None) if dflash_cls is not None else None
    )

    stats = Iter2Stats(algo=active_cfg.algo, t_overhead_ms=active_cfg.t_overhead_init_ms)
    stage2 = active_cfg.algo in STAGE2_ALGOS
    shifted_logit = active_cfg.slot_scorer_mode in ("scorer", "shifted_dcut_cal")
    restore_routed_profile = None
    if stage2:
        from flashspec_qwen4.routed_profile import install_routed_profile

        restore_routed_profile = install_routed_profile(runner_cls, input_batch_cls)

    def _patched_add_request(self: Any, req_idx: int) -> None:
        if orig_add_request is not None:
            orig_add_request(self, req_idx)
        scorer: ShiftedHybridSlotScorer | None = _PATCH_STATE.get("active_scorer")
        if scorer is not None:
            scorer.reset_request(int(req_idx))

    def _patched_batches_to_profile(self: Any, capture_sizes: list[int]) -> Iterator[dict[str, Any]]:
        caps = sorted(int(s) for s in capture_sizes)
        self._flashspec_profile_shapes = []
        self._flashspec_capture_sizes = caps
        self._flashspec_probe_tags: list[str] = []
        self._flashspec_probe_ud: dict[int, bool] = {}

        if not active_cfg.enable_dual_profiling or orig_batches_to_profile is None:
            for item in orig_batches_to_profile(self, capture_sizes):
                self._flashspec_probe_tags.append("zero")
                yield item
            return

        q = int(getattr(self, "num_speculative_steps", 0)) + int(
            getattr(self, "num_bonus_tokens", 1)
        )
        max_reqs = int(getattr(self.req_states, "max_num_reqs", 128))
        max_tok = int(getattr(self.req_states, "max_num_batched_tokens", 4096))
        cg_limit = caps[-1] if caps else 0


        ctx_len = 0
        for item in orig_batches_to_profile(self, capture_sizes):
            ctx_len = int(item.get("context_len", 0))
            b_tok = int(item["num_tokens"])
            out_item = dict(item)
            use_ud = (
                active_cfg.enable_varlen_uniform_profile
                and q >= 2
                and b_tok >= q
                and (b_tok % q == 0)
                and (b_tok // q) <= max_reqs
            )
            if use_ud:
                out_item["uniform_decode"] = True
            if (os.environ.get("FLASHSPEC_ROUTED_FULL_WIDTHS") == "1"
                    and stage2 and q >= 2 and not use_ud) or (
                    stage2 and os.environ.get("QWEN4EXP_R4_PROFILE_FIX") == "1"):
                from flashspec_qwen4.routed_profile import legal_profile_requests
                out_item["flashspec_num_reqs"] = legal_profile_requests(b_tok, q, max_reqs)
                out_item["uniform_decode"] = False
                out_item["flashspec_zero_tokens"] = True
            self._flashspec_probe_ud[b_tok] = use_ud
            self._flashspec_probe_tags.append("zero")
            yield out_item


        if active_cfg.enable_varlen_uniform_profile and q >= 2 and cg_limit > 0:
            max_varlen_c = min(max_reqs, cg_limit // q)
            if max_reqs > max_varlen_c and max_reqs <= cg_limit:
                b_hi = next((s for s in caps if s >= max_reqs), None)
                if b_hi is not None and b_hi <= cg_limit:
                    for _ in range(3):
                        self._flashspec_probe_tags.append("draft_hi")
                        yield {"num_tokens": b_hi, "context_len": ctx_len}


        if stage2:
            if getattr(self, "_flashspec_route_profile", False):
                from flashspec_qwen4.routed_profile import routed_profile_shapes

                route_shapes = routed_profile_shapes(max_reqs, max_tok, q)
                from flashspec_qwen4.routed_profile import route_repeats
                if os.environ.get('QWEN4EXP_ROUTE_DESC_WITHIN_C') == '1':
                    route_shapes = sorted(route_shapes, key=lambda cb: (cb[0], -cb[1]))
                elif 'reverse' in os.environ.get('QWEN4EXP_ROUTE_DIAG_MODE', ''):
                    route_shapes = list(reversed(route_shapes))
                for c, b in route_shapes:
                    for tag, options in route_repeats():
                        self._flashspec_probe_tags.append(tag)
                        yield {"num_tokens": b, "context_len": ctx_len, "flashspec_num_reqs": c, **options}

                for c, b in route_shapes:
                    if b == c * q and (b in (32, 64, 128, 256) or os.environ.get("QWEN4EXP_R4_PROFILE_FIX") == "1"):
                        for _ in range(3):
                            self._flashspec_probe_tags.append("route_zero")
                            yield {
                                "num_tokens": b, "context_len": ctx_len,
                                "flashspec_num_reqs": c, "flashspec_zero_tokens": True,
                            }

        probe_bs: list[int] = []
        for target in (() if stage2 else (16, 64, 128, 256)):
            if target > max_tok:
                continue
            snapped = (
                next((s for s in caps if s >= target), target)
                if (caps and target <= cg_limit)
                else target
            )
            if snapped not in probe_bs:
                probe_bs.append(snapped)
        for b in probe_bs:
            use_ud = (
                active_cfg.enable_varlen_uniform_profile
                and q >= 2
                and b >= q
                and (b % q == 0)
                and (b // q) <= max_reqs
            )
            for _ in range(3):
                self._flashspec_probe_tags.append("rand")
                kw: dict[str, Any] = {
                    "num_tokens": b,
                    "context_len": ctx_len,
                    "randomize_inputs": True,
                }
                if use_ud:
                    kw["uniform_decode"] = True
                yield kw


        if q >= 2 and max_tok > cg_limit + q:
            start_b = max(cg_limit + 1, max_reqs + q)
            b_seq = ((start_b + q - 1) // q) * q
            if b_seq <= max_tok and (b_seq // q) <= max_reqs - 16:
                for _ in range(3):
                    self._flashspec_probe_tags.append("seq_hi")
                    yield {"num_tokens": b_seq, "context_len": ctx_len}
                for _ in range(3):
                    self._flashspec_probe_tags.append("seq_lo")
                    yield {
                        "num_tokens": b_seq,
                        "context_len": ctx_len,
                        "uniform_decode": True,
                    }

    def _patched_set_initial_cost_curves(self: Any, samples: list[Any]) -> None:
        tags: list[str] = list(getattr(self, "_flashspec_probe_tags", []))
        if len(tags) != len(samples):
            tags = ["zero"] * len(samples)

        def _median_curve(points: Iterable[tuple[int, float]]) -> list[tuple[int, float]]:
            grouped: defaultdict[int, list[float]] = defaultdict(list)
            for k, v in points:
                grouped[int(k)].append(float(v))
            return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]

        zero_samples = [s for s, tag in zip(samples, tags) if tag == "zero"]
        draft_hi_samples = [s for s, tag in zip(samples, tags) if tag == "draft_hi"]
        rand_samples = [s for s, tag in zip(samples, tags) if tag == "rand"]
        seq_hi_samples = [s for s, tag in zip(samples, tags) if tag == "seq_hi"]
        seq_lo_samples = [s for s, tag in zip(samples, tags) if tag == "seq_lo"]

        routed_samples = [s for s, tag in zip(samples, tags) if tag == "route"]
        if stage2 and getattr(self, "_flashspec_route_profile", False) and not routed_samples:
            raise RuntimeError("routed MoE profile failed to produce timing samples")
        draft_pool = [s for s in (routed_samples + zero_samples + draft_hi_samples) if s.full_cudagraph]
        draft_curve = _median_curve((s.num_reqs, s.drafter_ms) for s in draft_pool)
        if not draft_curve:
            draft_curve = _median_curve((s.num_reqs, s.drafter_ms) for s in samples)

        verify_curve_zero = _median_curve(
            (s.num_target_tokens, s.forward_ms) for s in zero_samples
        )
        verify_curve_rand = (
            _median_curve((s.num_target_tokens, s.forward_ms) for s in rand_samples)
            if rand_samples
            else None
        )
        reqs_by_b_list: defaultdict[int, list[int]] = defaultdict(list)
        for s in zero_samples:
            reqs_by_b_list[int(s.num_target_tokens)].append(int(s.num_reqs))
        profiled_reqs_by_b = {k: float(np.median(v)) for k, v in reqs_by_b_list.items()}

        full_cg_tokens = [int(s.num_target_tokens) for s in zero_samples if s.full_cudagraph]
        full_cg_limit = (
            max(full_cg_tokens) if full_cg_tokens else int(getattr(self, "_cudagraph_limit", 0))
        )

        alpha_seq_raw_ms = 0.0
        if seq_hi_samples and seq_lo_samples:
            c_hi = float(np.median([s.num_reqs for s in seq_hi_samples]))
            t_hi = float(np.median([s.forward_ms for s in seq_hi_samples]))
            c_lo = float(np.median([s.num_reqs for s in seq_lo_samples]))
            t_lo = float(np.median([s.forward_ms for s in seq_lo_samples]))
            if c_hi - c_lo >= 8.0:
                alpha_seq_raw_ms = max(0.0, (t_hi - t_lo) / (c_hi - c_lo))

        from flashspec_qwen4.routed_profile import profile_sample_diagnostics

        self._flashspec_pending_meta = {
            "verify_curve_rand": verify_curve_rand,
            "profiled_reqs_by_b": profiled_reqs_by_b,
            "uniform_decode_by_b": dict(getattr(self, "_flashspec_probe_ud", {})),
            "full_cg_limit": full_cg_limit,
            "alpha_seq_raw_ms": alpha_seq_raw_ms,
            "raw_profile_samples": profile_sample_diagnostics(samples, tags,
                getattr(self, "_flashspec_profile_shapes", [])),
            "dispatched_profile_shapes": list(getattr(self, "_flashspec_profile_shapes", [])),
            "routed_samples": [(s.num_reqs, s.num_target_tokens, s.forward_ms) for s in routed_samples],
            "routed_zero_controls_ms": _median_curve(
                (s.num_target_tokens, s.forward_ms)
                for s, tag in zip(samples, tags) if tag == "route_zero"
            ),
        }
        self.set_cost_curves(draft_curve, verify_curve_zero)

    def _patched_set_cost_curves(
        self: Any,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
    ) -> None:
        orig_set_cost_curves(self, draft_curve, verify_curve)

        meta = getattr(self, "_flashspec_pending_meta", None) or {}
        try:
            from vllm.distributed.parallel_state import get_tp_group

            meta = get_tp_group().broadcast_object(meta, src=0)
        except Exception:
            pass

        caps = list(getattr(self, "_flashspec_capture_sizes", []))
        full_cg_lim = int(meta.get("full_cg_limit", getattr(self, "_cudagraph_limit", 0)))
        alpha_raw = float(meta.get("alpha_seq_raw_ms", 0.0))
        reqs_map = dict(meta.get("profiled_reqs_by_b") or {})
        ud_map = dict(meta.get("uniform_decode_by_b") or {})
        q_stride = int(getattr(self, "num_speculative_steps", 0)) + int(
            getattr(self, "num_bonus_tokens", 1)
        )

        if active_cfg.enable_iter3_cost_curve:
            cost_model = build_iter3_cost_model(
                draft_curve=draft_curve,
                verify_curve_zero=verify_curve,
                verify_curve_rand=meta.get("verify_curve_rand"),
                profiled_reqs_by_b=reqs_map,
                uniform_decode_by_b=ud_map,
                capture_sizes=caps,
                full_cg_limit=full_cg_lim,
                max_num_reqs=int(self.req_states.max_num_reqs),
                max_batch_tokens=int(self.req_states.max_num_batched_tokens),
                cudagraph_limit=int(getattr(self, "_cudagraph_limit", 0)),
                q_stride=q_stride,
                alpha_seq_raw_ms=alpha_raw,
                cfg=active_cfg,
            )
        else:
            cost_cfg = active_cfg.to_iter1_cost_cfg()
            if active_cfg.enable_varlen_uniform_profile:
                cost_cfg.alpha_seq_slope_cap_frac = 10.0
            cost_model = build_two_var_cost_model(
                draft_curve=draft_curve,
                verify_curve_zero=verify_curve,
                verify_curve_rand=meta.get("verify_curve_rand"),
                profiled_reqs_by_b=reqs_map,
                capture_sizes=caps,
                full_cg_limit=full_cg_lim,
                max_num_reqs=int(self.req_states.max_num_reqs),
                max_batch_tokens=int(self.req_states.max_num_batched_tokens),
                cudagraph_limit=int(getattr(self, "_cudagraph_limit", 0)),
                alpha_seq_raw_ms=alpha_raw,
                cfg=cost_cfg,
            )

        if routed := meta.get("routed_samples"):
            from flashspec_qwen4.moe_cost_curve import build_routed_verify_table

            cost_model.routed_verify_table, points = build_routed_verify_table(routed, cost_model)
            cost_model.profile_summary["routed_moe_verify_ms"] = points
            cost_model.profile_summary["routed_zero_controls_ms"] = dict(
                meta["routed_zero_controls_ms"]
            )
        self._flashspec_cost_model = cost_model
        self._flashspec_lam_buckets = [None] * NUM_LAM_BUCKETS
        self._flashspec_t_overhead_ema = float(active_cfg.t_overhead_init_ms)
        self._flashspec_t_overhead_updates = 0
        self._flashspec_wall_lam_updates = 0
        self._flashspec_prev_step_ts = None
        self._flashspec_prev_step_info = None
        cost_model.profile_summary["raw_profile_samples"] = meta.get("raw_profile_samples", [])
        cost_model.profile_summary["dispatched_profile_shapes"] = meta.get("dispatched_profile_shapes", [])
        if os.environ.get("QWEN4EXP_R4_PROFILE_FIX") == "1":
            from flashspec_qwen4.routed_profile import profile_warnings
            cost_model.profile_summary['profile_warnings'] = profile_warnings(meta.get('raw_profile_samples', []))
            cost_model.profile_summary['routed_moe_verify_monotonic_ms'] = {
                c: {b: float(cost_model.routed_verify_table[int(c), int(b)]) for b in points_c}
                for c, points_c in cost_model.profile_summary.get('routed_moe_verify_ms', {}).items()}
        stats.profile_summary = cost_model.profile_summary

        print(
            f"[flashspec-qwen4:{active_cfg.algo} pid={os.getpid()}] Calibrated TwoVarCostModel: "
            f"{json.dumps(cost_model.profile_summary, ensure_ascii=False)}",
            file=sys.stderr,
            flush=True,
        )

    def _ensure_cost_model(self: Any) -> TwoVarCostModel:
        cm = getattr(self, "_flashspec_cost_model", None)
        if cm is not None:
            return cm
        assert self.cost_tables is not None
        draft_tbl, verify_tbl = self.cost_tables
        draft_curve = [(int(i), float(v)) for i, v in enumerate(draft_tbl) if i > 0]
        verify_curve = [(int(i), float(v)) for i, v in enumerate(verify_tbl) if i > 0]
        cm = build_two_var_cost_model(
            draft_curve=draft_curve or [(1, 1.0)],
            verify_curve_zero=verify_curve or [(1, 1.0)],
            verify_curve_rand=None,
            capture_sizes=list(getattr(self, "_flashspec_capture_sizes", [])),
            full_cg_limit=int(getattr(self, "_cudagraph_limit", 0)),
            max_num_reqs=int(self.req_states.max_num_reqs),
            max_batch_tokens=int(self.req_states.max_num_batched_tokens),
            cudagraph_limit=int(getattr(self, "_cudagraph_limit", 0)),
            alpha_seq_raw_ms=0.0,
            cfg=active_cfg.to_iter1_cost_cfg(),
        )
        self._flashspec_cost_model = cm
        if not hasattr(self, "_flashspec_lam_buckets"):
            self._flashspec_lam_buckets = [None] * NUM_LAM_BUCKETS
        if not hasattr(self, "_flashspec_t_overhead_ema"):
            self._flashspec_t_overhead_ema = float(active_cfg.t_overhead_init_ms)
            self._flashspec_t_overhead_updates = 0
        if not hasattr(self, "_flashspec_wall_lam_updates"):
            self._flashspec_wall_lam_updates = 0
        return cm

    def _patched_get_num_tokens(
        self: Any,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
    ) -> int:
        assert self.cost_tables is not None
        now_ts = time.perf_counter()
        cm = _ensure_cost_model(self)
        lam_buckets: list[float | None] = getattr(self, "_flashspec_lam_buckets", None)
        if lam_buckets is None or len(lam_buckets) != NUM_LAM_BUCKETS:
            lam_buckets = [None] * NUM_LAM_BUCKETS
            self._flashspec_lam_buckets = lam_buckets

        t_overhead_ema = float(
            getattr(self, "_flashspec_t_overhead_ema", active_cfg.t_overhead_init_ms)
        )
        t_overhead_updates = int(getattr(self, "_flashspec_t_overhead_updates", 0))
        wall_lam_updates = int(getattr(self, "_flashspec_wall_lam_updates", 0))


        prev_ts = getattr(self, "_flashspec_prev_step_ts", None)
        prev_info = getattr(self, "_flashspec_prev_step_info", None)
        if prev_ts is not None and prev_info is not None and (not prev_info["is_mixed"]):
            dt_wall_ms = (now_ts - prev_ts) * 1000.0
            t_overhead_ema, did_upd = update_t_overhead_ema(
                t_overhead_ema,
                dt_wall_ms=dt_wall_ms,
                prev_draft_ms=prev_info["draft_ms_est"],
                prev_verify_ms=prev_info["verify_ms_est"],
                cfg=active_cfg,
                prev_num_reqs=int(prev_info.get("num_reqs", 1)),
            )
            if did_upd:
                t_overhead_updates += 1


            if active_cfg.enable_wall_lam_ema:
                _, did_lam = update_wall_lam_ema(
                    lam_buckets,
                    prev_bucket=int(prev_info.get("bucket", 0)),
                    prev_est_tokens=float(prev_info.get("est_tokens_chosen", 0.0)),
                    dt_wall_ms=dt_wall_ms,
                    cfg=active_cfg,
                )
                if did_lam:
                    wall_lam_updates += 1

        self._flashspec_t_overhead_ema = t_overhead_ema
        self._flashspec_t_overhead_updates = t_overhead_updates
        self._flashspec_wall_lam_updates = wall_lam_updates

        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        stale_confidences = self._stale_confidences[self._stale_idx].np[slots]
        survival_probability = np.cumprod(stale_confidences.astype(np.float64), axis=1)
        steps = np.arange(self.num_speculative_steps)
        valid = steps[None, :] < scheduled_drafts[:, None]
        scores = np.sort(survival_probability[valid])[::-1]

        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
        max_draft_budget = min(
            int(scheduled_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        scores = scores[:max_draft_budget]

        num_sampling_requests = int(
            np.count_nonzero(
                self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
                >= self.req_states.prefill_len.np[slots]
            )
        )

        draft_budget, bucket, new_lam, diag = choose_iter2_draft_budget(
            scores=scores,
            num_reqs=num_reqs,
            num_sampling_requests=num_sampling_requests,
            num_non_draft_tokens_total=num_non_draft_tokens_total,
            max_draft_budget=max_draft_budget,
            cost_model=cm,
            t_overhead_ms=t_overhead_ema,
            lam_buckets=lam_buckets,
            cfg=active_cfg,
            update_lam_from_model=(not active_cfg.enable_wall_lam_ema),
            has_prefill=getattr(self, "_flashspec_has_prefill", None),
        )
        if (not active_cfg.enable_wall_lam_ema) and new_lam > 0.0:
            lam_buckets[bucket] = new_lam

        m_stock_shadow: int | None = None
        if active_cfg.record_stock_shadow and max_draft_budget > 0:
            draft_tbl, verify_tbl = self.cost_tables
            b_end = num_non_draft_tokens_total + max_draft_budget + 1
            if b_end <= len(verify_tbl):
                est_tok = np.concatenate(
                    ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
                )
                stock_costs = draft_tbl[min(num_reqs, len(draft_tbl) - 1)] + verify_tbl[
                    num_non_draft_tokens_total:b_end
                ]
                m_stock_shadow = int(np.argmax(est_tok / np.maximum(stock_costs, 1e-6)))

        num_drafts_per_req = {
            req_id: int(num_drafts)
            for req_id, num_drafts in zip(req_ids, scheduled_drafts, strict=True)
        }
        num_non_draft_tokens_per_req = {
            req_id: int(num_tokens)
            for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
        }
        self._batch_budget = (
            num_drafts_per_req,
            num_non_draft_tokens_per_req,
            draft_budget,
        )

        self._flashspec_prev_step_ts = now_ts
        self._flashspec_prev_step_info = {
            "is_mixed": diag["is_mixed"],
            "num_reqs": num_reqs,
            "bucket": bucket,
            "est_tokens_chosen": diag["est_tokens_chosen"],
            "draft_ms_est": diag["draft_ms_est"],
            "verify_ms_est": diag["verify_ms_est"],
            "b_pad_chosen": diag["b_pad_chosen"],
        }

        stats.record(
            num_reqs=num_reqs,
            b_base=num_non_draft_tokens_total,
            m_chosen=draft_budget,
            is_mixed=diag["is_mixed"],
            snapped_cg=diag["snapped_cg"],
            c1_tile_guarded=diag["c1_tile_guarded"],
            m_stock_shadow=m_stock_shadow,
            t_overhead_ms=t_overhead_ema,
            t_overhead_updates=t_overhead_updates,
            lam_buckets=lam_buckets,
            wall_lam_updates=wall_lam_updates,
        )
        if stats.total_steps % 200 == 0:
            flush_iter2_stats(include_gpu_snapshot=False)

        return num_non_draft_tokens_total + draft_budget

    def _patched_observe_verification(
        self: Any,
        idx_mapping: Any,
        num_sampled: Any,
        num_rejected: Any,
    ) -> None:
        if orig_observe_verification is not None:
            orig_observe_verification(self, idx_mapping, num_sampled, num_rejected)
        if (
            active_cfg.enable_slot_scorer
            and getattr(self, "enable_adaptive_verification", False)
            and not (single_fast_path and idx_mapping.numel() == 1)
        ):
            scorer = _get_or_create_scorer(self, active_cfg)
            if scorer is not None:
                scorer.observe_verification(idx_mapping, num_sampled, num_rejected)

    def _patched_maybe_predict_acceptance(
        self: Any,
        logits: Any,
        idx_mapping: Any,
        draft_step: Any,
    ) -> None:
        estimator = getattr(self, "acceptance_estimator", None)
        capture_peak = (
            shifted_logit and active_cfg.enable_slot_scorer
            and (active_cfg.enable_shifted_logq or active_cfg.slot_scorer_mode == "shifted_dcut_cal")
            and estimator is not None and logits is not None and logits.is_cuda
            and getattr(self, "draft_logits", None) is not None
            and getattr(self, "draft_watermarker", None) is None
        )
        if capture_peak:
            scorer = _get_or_create_scorer(self, active_cfg)
            scorer.capture_peak_logits(
                estimator, logits, idx_mapping, draft_step,
                self.draft_token_confidence_probs, self.temperature,
            )
        elif orig_maybe_predict_acceptance is not None:
            orig_maybe_predict_acceptance(self, logits, idx_mapping, draft_step)


        ae_has_features = (
            getattr(getattr(self, "acceptance_estimator", None), "features", None) is not None
        )
        is_seq_per_step = (
            draft_step is not None
            and hasattr(draft_step, "dim")
            and int(draft_step.dim()) == 0
        )
        skip_for_shifted_dcut_ae = (
            (active_cfg.slot_scorer_mode == "shifted_dcut" or shifted_logit) and ae_has_features
        )
        skip_for_iter3_1_gate = active_cfg.gate_qmax_on_headless and (
            _speculator_has_confidence_head(self) or (is_seq_per_step and ae_has_features)
        )
        if (
            active_cfg.enable_greedy_qmax_tap
            and active_cfg.enable_slot_scorer
            and getattr(self, "enable_adaptive_verification", False)
            and getattr(self, "draft_logits", None) is None
            and (dflash_cls is not None and isinstance(self, dflash_cls))
            and (not skip_for_shifted_dcut_ae)
            and (not skip_for_iter3_1_gate)
            and (not shifted_logit or not is_seq_per_step)
            and logits is not None
        ):
            scorer = _get_or_create_scorer(self, active_cfg)
            if scorer is not None:
                scorer.capture_greedy_qmax(logits)

    def _patched_dflash_propose(self: Any, input_batch: Any, *args: Any, **kwargs: Any) -> Any:
        dummy_run = bool(kwargs.get("dummy_run", False))
        is_profile = bool(kwargs.get("is_profile", False))
        should_score = (
            (not dummy_run)
            and (not is_profile)
            and not (single_fast_path and input_batch.num_reqs == 1)
            and active_cfg.enable_slot_scorer
            and getattr(self, "enable_adaptive_verification", False)
            and getattr(self, "draft_token_confidence_probs", None) is not None
        )
        scorer: ShiftedHybridSlotScorer | ShiftedDCutSlotScorer | None = None
        if should_score:
            scorer = _get_or_create_scorer(self, active_cfg)
            if (
                scorer is not None
                and active_cfg.enable_greedy_qmax_tap
                and orig_maybe_predict_acceptance is None
                and (
                    not active_cfg.gate_qmax_on_headless
                    or not _speculator_has_confidence_head(self)
                )
            ):
                if _attach_greedy_qmax_tap(
                    self, scorer, gate_on_headless=active_cfg.gate_qmax_on_headless
                ):
                    self._flashspec_capture_qmax = True
        try:
            draft_tokens = orig_dflash_propose(self, input_batch, *args, **kwargs)
        finally:
            if hasattr(self, "_flashspec_capture_qmax"):
                self._flashspec_capture_qmax = False

        if should_score and scorer is not None:
            scorer.score_and_update_confidences(
                self,
                input_batch.idx_mapping,
                draft_tokens,
                self.draft_token_confidence_probs,
            )
            if (not active_cfg.patch_av_budgeter) and scorer.score_steps % 200 == 0:
                flush_iter2_stats(include_gpu_snapshot=False)
        return draft_tokens

    patch_budgeter = bool(active_cfg.patch_av_budgeter)
    if patch_budgeter:
        if orig_batches_to_profile is not None:
            av_cls.batches_to_profile = _patched_batches_to_profile
        if orig_set_initial_cost_curves is not None:
            av_cls.set_initial_cost_curves = _patched_set_initial_cost_curves
        if orig_set_cost_curves is not None:
            av_cls.set_cost_curves = _patched_set_cost_curves
        if orig_add_request is not None:
            av_cls.add_request = _patched_add_request
        av_cls.get_num_tokens = _patched_get_num_tokens

    if (
        spec_base_cls is not None
        and orig_observe_verification is not None
        and active_cfg.slot_scorer_mode != "shifted_dcut"
    ):
        spec_base_cls.observe_verification = _patched_observe_verification
    if (
        active_cfg.enable_slot_scorer
        and spec_base_cls is not None
        and orig_maybe_predict_acceptance is not None
    ):
        spec_base_cls._maybe_predict_acceptance = _patched_maybe_predict_acceptance
    if active_cfg.enable_slot_scorer and dflash_cls is not None and orig_dflash_propose is not None:
        dflash_cls.propose = _patched_dflash_propose

    _PATCH_STATE.update(
        {
            "installed": True,
            "av_budgeter_patched": patch_budgeter,
            "restore_routed_profile": restore_routed_profile,
            "av_cls": av_cls,
            "spec_base_cls": spec_base_cls,
            "dflash_cls": dflash_cls,
            "orig_batches_to_profile": orig_batches_to_profile,
            "orig_set_initial_cost_curves": orig_set_initial_cost_curves,
            "orig_set_cost_curves": orig_set_cost_curves,
            "orig_get_num_tokens": orig_get_num_tokens,
            "orig_add_request": orig_add_request,
            "orig_observe_verification": orig_observe_verification,
            "orig_maybe_predict_acceptance": orig_maybe_predict_acceptance,
            "orig_dflash_propose": orig_dflash_propose,
            "cfg": active_cfg,
            "stats": stats,
            "stats_path": str(stats_path)
            if stats_path is not None
            else (
                os.environ.get("FLASHSPEC_AV_SHIFTED_DCUT_STATS_PATH")
                or os.environ.get("FLASHSPEC_AV_ITER3_STATS_PATH")
                or os.environ.get("FLASHSPEC_AV_ITER2_STATS_PATH")
            ),
            "active_scorer": None,
        }
    )
    if not _PATCH_STATE["atexit_registered"]:
        atexit.register(_atexit_flush)
        _PATCH_STATE["atexit_registered"] = True
    return True


def install_iter3_patch(
    av_cls: Any | None = None,
    *,
    spec_base_cls: Any | None = None,
    dflash_cls: Any | None = None,
    cfg: Iter2Config | None = None,
    stats_path: str | Path | None = None,
) -> bool:
    return install_iter2_patch(
        av_cls,
        spec_base_cls=spec_base_cls,
        dflash_cls=dflash_cls,
        cfg=cfg or Iter2Config.from_env(algo="iter3"),
        stats_path=stats_path,
    )


def install_iter3_1_patch(
    av_cls: Any | None = None,
    *,
    spec_base_cls: Any | None = None,
    dflash_cls: Any | None = None,
    cfg: Iter2Config | None = None,
    stats_path: str | Path | None = None,
) -> bool:
    return install_iter2_patch(
        av_cls,
        spec_base_cls=spec_base_cls,
        dflash_cls=dflash_cls,
        cfg=cfg or Iter2Config.from_env(algo="iter3_1"),
        stats_path=stats_path,
    )


def install_shifted_dcut_patch(
    av_cls: Any | None = None,
    *,
    spec_base_cls: Any | None = None,
    dflash_cls: Any | None = None,
    budget_mode: str = "stock",
    cfg: Iter2Config | None = None,
    stats_path: str | Path | None = None,
) -> bool:
    algo = "shifted_dcut_v2" if budget_mode == "v2" else "shifted_dcut_stock_budget"
    return install_iter2_patch(
        av_cls,
        spec_base_cls=spec_base_cls,
        dflash_cls=dflash_cls,
        cfg=cfg or Iter2Config.from_env(algo=algo),
        stats_path=stats_path,
    )


def uninstall_iter2_patch() -> bool:
    if not _PATCH_STATE["installed"]:
        return False
    if restore := _PATCH_STATE.pop("restore_routed_profile", None):
        restore()
    av_cls = _PATCH_STATE["av_cls"]
    if _PATCH_STATE.get("av_budgeter_patched", True) and av_cls is not None:
        if _PATCH_STATE["orig_batches_to_profile"] is not None:
            av_cls.batches_to_profile = _PATCH_STATE["orig_batches_to_profile"]
        if _PATCH_STATE["orig_set_initial_cost_curves"] is not None:
            av_cls.set_initial_cost_curves = _PATCH_STATE["orig_set_initial_cost_curves"]
        if _PATCH_STATE["orig_set_cost_curves"] is not None:
            av_cls.set_cost_curves = _PATCH_STATE["orig_set_cost_curves"]
        if _PATCH_STATE["orig_add_request"] is not None:
            av_cls.add_request = _PATCH_STATE["orig_add_request"]
        av_cls.get_num_tokens = _PATCH_STATE["orig_get_num_tokens"]

    if (
        _PATCH_STATE["spec_base_cls"] is not None
        and _PATCH_STATE["orig_observe_verification"] is not None
    ):
        _PATCH_STATE["spec_base_cls"].observe_verification = _PATCH_STATE[
            "orig_observe_verification"
        ]
    if (
        _PATCH_STATE["spec_base_cls"] is not None
        and _PATCH_STATE["orig_maybe_predict_acceptance"] is not None
    ):
        _PATCH_STATE["spec_base_cls"]._maybe_predict_acceptance = _PATCH_STATE[
            "orig_maybe_predict_acceptance"
        ]
    if (
        _PATCH_STATE["dflash_cls"] is not None
        and _PATCH_STATE["orig_dflash_propose"] is not None
    ):
        _PATCH_STATE["dflash_cls"].propose = _PATCH_STATE["orig_dflash_propose"]

    _PATCH_STATE.update(
        {
            "installed": False,
            "av_budgeter_patched": False,
            "av_cls": None,
            "spec_base_cls": None,
            "dflash_cls": None,
            "orig_batches_to_profile": None,
            "orig_set_initial_cost_curves": None,
            "orig_set_cost_curves": None,
            "orig_get_num_tokens": None,
            "orig_add_request": None,
            "orig_observe_verification": None,
            "orig_maybe_predict_acceptance": None,
            "orig_dflash_propose": None,
            "active_scorer": None,
        }
    )
    return True
