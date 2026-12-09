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


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Iter1Config:


    t_fixed_init_ms: float = 1.0
    t_fixed_min_ms: float = 0.8
    t_fixed_max_ms: float = 3.0
    slope_corr_init_ms_per_tok: float = 0.0
    slope_corr_min_ms_per_tok: float = 0.0
    slope_corr_max_ms_per_tok: float = 0.025
    rls_forgetting: float = 0.985
    rls_huber_ms: float = 20.0
    enable_online_rls: bool = True


    lambda_ema_alpha: float = 0.10

    max_wall_dt_ms: float = 220.0


    moe_intra_seq_rho: float = 0.55


    alpha_seq_slope_cap_frac: float = 0.85
    alpha_seq_max_ms: float = 0.35


    enable_dual_profiling: bool = True
    enable_cg_bucket_fill: bool = True
    enable_dinkelbach_mixed: bool = True
    mixed_prefill_min_extra_tokens: int = 1
    record_stock_shadow: bool = True

    @classmethod
    def from_env(cls) -> "Iter1Config":
        return cls(
            t_fixed_init_ms=_env_float("FLASHSPEC_ITER1_T_FIXED_MS", 1.0),
            enable_online_rls=_env_bool("FLASHSPEC_ITER1_ONLINE_RLS", True),
            slope_corr_max_ms_per_tok=_env_float("FLASHSPEC_ITER1_SLOPE_MAX", 0.025),
            lambda_ema_alpha=_env_float("FLASHSPEC_ITER1_LAMBDA_ALPHA", 0.10),
            moe_intra_seq_rho=_env_float("FLASHSPEC_ITER1_MOE_RHO", 0.55),
            alpha_seq_slope_cap_frac=_env_float("FLASHSPEC_ITER1_ALPHA_SEQ_CAP", 0.85),
            enable_dual_profiling=_env_bool("FLASHSPEC_ITER1_DUAL_PROFILE", True),
            enable_cg_bucket_fill=_env_bool("FLASHSPEC_ITER1_CG_FILL", True),
            enable_dinkelbach_mixed=_env_bool("FLASHSPEC_ITER1_DINKELBACH", True),
            record_stock_shadow=_env_bool("FLASHSPEC_ITER1_SHADOW_STATS", True),
        )


@dataclass
class OnlineWallResidualRLS:

    theta_0: float = 1.0
    theta_1: float = 0.0

    p00: float = 0.5
    p01: float = 0.0
    p11: float = 2e-5
    n_updates: int = 0

    def update(self, b_pad: int, residual_ms: float, cfg: Iter1Config) -> None:
        x0 = 1.0
        x1 = float(max(1, b_pad))
        pred = self.theta_0 * x0 + self.theta_1 * x1
        err = residual_ms - pred

        if err > cfg.rls_huber_ms:
            err = cfg.rls_huber_ms
        elif err < -cfg.rls_huber_ms:
            err = -cfg.rls_huber_ms

        lam = cfg.rls_forgetting

        px0 = self.p00 * x0 + self.p01 * x1
        px1 = self.p01 * x0 + self.p11 * x1
        denom = lam + x0 * px0 + x1 * px1
        if denom <= 1e-12:
            return
        k0 = px0 / denom
        k1 = px1 / denom

        self.theta_0 = max(cfg.t_fixed_min_ms, min(cfg.t_fixed_max_ms, self.theta_0 + k0 * err))
        self.theta_1 = max(
            cfg.slope_corr_min_ms_per_tok,
            min(cfg.slope_corr_max_ms_per_tok, self.theta_1 + k1 * err),
        )


        self.p00 = max(1e-3, min(2.0, (self.p00 - k0 * px0) / lam))
        self.p01 = max(-0.05, min(0.05, (self.p01 - k0 * px1) / lam))
        self.p11 = max(1e-7, min(5e-4, (self.p11 - k1 * px1) / lam))
        self.n_updates += 1


@dataclass
class TwoVarCostModel:

    draft_table: np.ndarray
    verify_tok_only: np.ndarray
    moe_delta: np.ndarray
    cg_next_bucket: np.ndarray
    cudagraph_limit: int
    full_cg_limit: int
    max_num_reqs: int
    max_batch_tokens: int
    alpha_seq_ms: float
    alpha_seq_raw_ms: float
    tail_slope_ms_per_tok: float
    has_moe_delta: bool
    moe_rho: float
    profile_summary: dict[str, Any] = field(default_factory=dict)
    routed_verify_table: np.ndarray | None = None

    def pad_bucket(self, b: int) -> int:
        if b <= 0:
            return 0
        if b <= self.cudagraph_limit and b < len(self.cg_next_bucket):
            return int(self.cg_next_bucket[b])
        return b

    def draft_cost(self, num_reqs: int) -> float:
        idx = max(0, min(int(num_reqs), len(self.draft_table) - 1))
        return float(self.draft_table[idx])

    def verify_costs_range(
        self,
        num_reqs: int,
        b_start: int,
        count: int,
        *,
        slope_corr_ms_per_tok: float = 0.0,
    ) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.float64)
        bs = np.arange(b_start, b_start + count, dtype=np.int64)
        max_idx = len(self.verify_tok_only) - 1
        clamped = np.minimum(bs, max_idx)


        b_pad = np.where(bs <= self.cudagraph_limit, self.cg_next_bucket[clamped], bs)

        if self.routed_verify_table is not None:
            c = min(num_reqs, self.routed_verify_table.shape[0] - 1)
            base = self.routed_verify_table[c, clamped].copy()
            base += self.tail_slope_ms_per_tok * np.maximum(bs - max_idx, 0)
            return base

        base = self.verify_tok_only[clamped].copy()
        overflow = bs > max_idx
        if overflow.any():
            base[overflow] += self.tail_slope_ms_per_tok * (bs[overflow] - max_idx)


        if self.alpha_seq_ms > 0.0:
            base = base + float(num_reqs) * self.alpha_seq_ms


        if slope_corr_ms_per_tok > 0.0:
            base = base + slope_corr_ms_per_tok * b_pad.astype(np.float64)


        if self.has_moe_delta:
            b_eff = np.rint(
                float(num_reqs) + (1.0 - self.moe_rho) * np.maximum(0, b_pad - num_reqs)
            ).astype(np.int64)
            b_eff = np.clip(b_eff, 0, len(self.moe_delta) - 1)
            base = base + self.moe_delta[b_eff]

        floor_ms = max(1e-4, float(self.verify_tok_only[min(1, max_idx)]) * 0.65)
        np.maximum(base, floor_ms, out=base)
        np.maximum.accumulate(base, out=base)
        return base


def _build_step_table(
    limit: int,
    curve: list[tuple[int, float]],
    cudagraph_limit: int,
) -> tuple[np.ndarray, float]:
    xs, ys = np.asarray(curve, dtype=np.float64).T
    ys = np.maximum.accumulate(ys)
    values = np.arange(limit + 1, dtype=np.float64)
    idx = np.searchsorted(xs, values, side="left")
    result = ys[np.minimum(idx, len(xs) - 1)]

    if cudagraph_limit > 0:
        smooth = values > cudagraph_limit
        above = xs > cudagraph_limit
        if smooth.any() and above.any():
            result[smooth] = np.interp(values[smooth], xs[above], ys[above])

    tail_slope = 0.0
    if len(xs) > 1 and xs[-1] > xs[-2]:
        tail_slope = max(0.0, float((ys[-1] - ys[-2]) / (xs[-1] - xs[-2])))
        after = values > xs[-1]
        if after.any():
            result[after] = ys[-1] + tail_slope * (values[after] - xs[-1])

    return np.maximum(result, 1e-6), tail_slope


def build_two_var_cost_model(
    *,
    draft_curve: list[tuple[int, float]],
    verify_curve_zero: list[tuple[int, float]],
    verify_curve_rand: list[tuple[int, float]] | None,
    profiled_reqs_by_b: dict[int, float] | None = None,
    capture_sizes: list[int],
    full_cg_limit: int,
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int,
    alpha_seq_raw_ms: float,
    cfg: Iter1Config,
) -> TwoVarCostModel:
    draft_table, _ = _build_step_table(max_num_reqs, draft_curve, 0)
    draft_table = np.maximum(draft_table, 0.0)

    base_curve = verify_curve_zero if verify_curve_zero else (verify_curve_rand or [(1, 1.0)])

    raw_verify_table, _ = _build_step_table(max_batch_tokens, base_curve, cudagraph_limit)
    b_ref = min(64, max_num_reqs, max_batch_tokens)
    if b_ref > 1:
        low_b_slope = max(0.0, float(raw_verify_table[b_ref] - raw_verify_table[1]) / float(b_ref - 1))
    else:
        low_b_slope = 0.0
    alpha_cap = min(cfg.alpha_seq_max_ms, cfg.alpha_seq_slope_cap_frac * low_b_slope)
    alpha_seq_ms = max(0.0, min(float(alpha_seq_raw_ms), alpha_cap))


    reqs_map = profiled_reqs_by_b or {}
    tok_only_curve: list[tuple[int, float]] = []
    min_floor = max(1e-4, float(base_curve[0][1]) * 0.50)
    for b_pt, y_pt in base_curve:
        c_pt = float(reqs_map.get(int(b_pt), min(int(b_pt), max_num_reqs)))
        y_tok = max(min_floor, float(y_pt) - c_pt * alpha_seq_ms)
        tok_only_curve.append((int(b_pt), y_tok))

    verify_tok_only, tail_slope = _build_step_table(max_batch_tokens, tok_only_curve, cudagraph_limit)


    caps = sorted({int(s) for s in capture_sizes if 0 < int(s) <= max_batch_tokens})
    if not caps:
        caps = sorted({int(x) for x, _ in base_curve if 0 < int(x) <= max(1, cudagraph_limit)})
    cg_next = np.arange(max_batch_tokens + 1, dtype=np.int32)
    if caps and cudagraph_limit > 0:
        cap_arr = np.asarray(caps, dtype=np.int32)
        vals = np.arange(min(cudagraph_limit, max_batch_tokens) + 1, dtype=np.int32)
        pos = np.searchsorted(cap_arr, vals, side="left")
        in_range = pos < len(cap_arr)
        cg_next[: len(vals)][in_range] = cap_arr[pos[in_range]]
        cg_next[0] = 0


    moe_delta = np.zeros(max_batch_tokens + 1, dtype=np.float64)
    has_moe_delta = False
    if verify_curve_rand and verify_curve_zero:
        rand_by_b = dict(verify_curve_rand)
        zero_by_b = dict(verify_curve_zero)
        common_bs = sorted(b for b in (rand_by_b.keys() & zero_by_b.keys()) if b <= max_batch_tokens)
        if common_bs:
            raw_deltas: list[tuple[int, float]] = [(0, 0.0)]
            max_rel_diff = 0.0
            for b in common_bs:
                z = max(1e-6, float(zero_by_b[b]))
                r = float(rand_by_b[b])
                diff = max(0.0, r - z)
                if diff >= 0.25 and (diff / z) >= 0.04:
                    raw_deltas.append((int(b), diff))
                    max_rel_diff = max(max_rel_diff, diff / z)
                else:
                    raw_deltas.append((int(b), 0.0))
            if max_rel_diff >= 0.08:
                d_xs = np.asarray([p[0] for p in raw_deltas], dtype=np.float64)
                d_ys = np.maximum.accumulate(np.asarray([p[1] for p in raw_deltas], dtype=np.float64))
                all_b = np.arange(max_batch_tokens + 1, dtype=np.float64)
                moe_delta = np.interp(all_b, d_xs, d_ys)
                has_moe_delta = float(moe_delta.max()) >= 0.5

    key_bs = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 384, 512, 1024, 2048, 4096) if b <= max_batch_tokens]
    summary = {
        "cudagraph_limit": int(cudagraph_limit),
        "full_cg_limit": int(full_cg_limit),
        "n_capture_sizes": len(caps),
        "alpha_seq_raw_ms": round(float(alpha_seq_raw_ms), 4),
        "alpha_seq_eff_ms": round(float(alpha_seq_ms), 4),
        "low_b_slope_ms_per_tok": round(float(low_b_slope), 4),
        "tail_slope_ms_per_tok": round(float(tail_slope), 5),
        "has_moe_delta": bool(has_moe_delta),
        "moe_delta_at_64_ms": round(float(moe_delta[min(64, max_batch_tokens)]), 3),
        "draft_ms_at_c1_c32": [
            round(float(draft_table[min(1, len(draft_table) - 1)]), 3),
            round(float(draft_table[min(32, len(draft_table) - 1)]), 3),
        ],
        "verify_tok_only_key_ms": {str(b): round(float(verify_tok_only[b]), 3) for b in key_bs},
        "profiled_reqs_sample": {str(b): round(float(reqs_map[b]), 1) for b in key_bs if b in reqs_map},
    }

    return TwoVarCostModel(
        draft_table=draft_table,
        verify_tok_only=verify_tok_only,
        moe_delta=moe_delta,
        cg_next_bucket=cg_next,
        cudagraph_limit=int(cudagraph_limit),
        full_cg_limit=int(full_cg_limit),
        max_num_reqs=int(max_num_reqs),
        max_batch_tokens=int(max_batch_tokens),
        alpha_seq_ms=alpha_seq_ms,
        alpha_seq_raw_ms=float(alpha_seq_raw_ms),
        tail_slope_ms_per_tok=tail_slope,
        has_moe_delta=has_moe_delta,
        moe_rho=float(cfg.moe_intra_seq_rho),
        profile_summary=summary,
    )


def choose_iter1_draft_budget(
    *,
    scores: np.ndarray,
    num_reqs: int,
    num_sampling_requests: int,
    num_non_draft_tokens_total: int,
    max_draft_budget: int,
    cost_model: TwoVarCostModel,
    t_fixed_ms: float,
    lam_ema: float | None,
    cfg: Iter1Config,
    slope_corr_ms_per_tok: float = 0.0,
) -> tuple[int, float, dict[str, Any]]:
    m_max = max(0, min(int(max_draft_budget), len(scores)))
    b_base = int(num_non_draft_tokens_total)
    is_mixed = (b_base - int(num_reqs)) >= cfg.mixed_prefill_min_extra_tokens

    if m_max == 0:
        v0 = float(
            cost_model.verify_costs_range(
                num_reqs, b_base, 1, slope_corr_ms_per_tok=slope_corr_ms_per_tok
            )[0]
        )
        dt0 = t_fixed_ms + cost_model.draft_cost(num_reqs) + v0
        new_lam = lam_ema
        if not is_mixed and dt0 > 0 and num_sampling_requests > 0:
            rate = float(num_sampling_requests) / dt0
            new_lam = rate if lam_ema is None else (1.0 - cfg.lambda_ema_alpha) * lam_ema + cfg.lambda_ema_alpha * rate
        return 0, (new_lam if new_lam is not None else 0.0), {
            "is_mixed": is_mixed,
            "snapped_cg": False,
            "step_ms_est": dt0,
            "gpu_prof_ms_est": cost_model.draft_cost(num_reqs) + float(
                cost_model.verify_costs_range(num_reqs, b_base, 1, slope_corr_ms_per_tok=0.0)[0]
            ),
            "b_pad_chosen": cost_model.pad_bucket(b_base),
        }

    exp_acc = np.empty(m_max + 1, dtype=np.float64)
    exp_acc[0] = 0.0
    np.cumsum(scores[:m_max], out=exp_acc[1:])
    est_tokens = float(num_sampling_requests) + exp_acc

    draft_ms = cost_model.draft_cost(num_reqs)
    verify_ms = cost_model.verify_costs_range(
        num_reqs, b_base, m_max + 1, slope_corr_ms_per_tok=slope_corr_ms_per_tok
    )
    total_ms = t_fixed_ms + draft_ms + verify_ms

    snapped_cg = False

    if (not is_mixed) or (not cfg.enable_dinkelbach_mixed):
        rates = est_tokens / np.maximum(total_ms, 1e-6)
        max_rate = float(rates.max())
        best_m = int(np.flatnonzero(rates >= max_rate - 1e-9)[-1])

        if cfg.enable_cg_bucket_fill and b_base + best_m <= cost_model.cudagraph_limit:
            bucket_end = cost_model.pad_bucket(b_base + best_m)
            cand_m = min(m_max, max(best_m, bucket_end - b_base))
            if cand_m > best_m and verify_ms[cand_m] <= verify_ms[best_m] + 1e-9:
                best_m = cand_m
                snapped_cg = True

        step_ms_est = float(total_ms[best_m])
        new_lam = lam_ema
        if not is_mixed and step_ms_est > 0.0:
            rate_t = float(est_tokens[best_m]) / step_ms_est
            new_lam = rate_t if lam_ema is None else (
                (1.0 - cfg.lambda_ema_alpha) * lam_ema + cfg.lambda_ema_alpha * rate_t
            )
    else:
        if lam_ema is None or lam_ema <= 0.0:
            v_pure = cost_model.verify_costs_range(
                num_reqs, num_reqs, m_max + 1, slope_corr_ms_per_tok=slope_corr_ms_per_tok
            )
            t_pure = t_fixed_ms + draft_ms + v_pure
            lam_ref = float(np.max(est_tokens / np.maximum(t_pure, 1e-6)))
        else:
            lam_ref = float(lam_ema)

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
        new_lam = lam_ema if lam_ema is not None else lam_ref

    b_chosen = b_base + best_m
    b_pad_chosen = cost_model.pad_bucket(b_chosen)
    v_prof_chosen = float(
        cost_model.verify_costs_range(num_reqs, b_chosen, 1, slope_corr_ms_per_tok=0.0)[0]
    )
    return best_m, float(new_lam if new_lam is not None else 0.0), {
        "is_mixed": is_mixed,
        "snapped_cg": snapped_cg,
        "step_ms_est": step_ms_est,
        "gpu_prof_ms_est": draft_ms + v_prof_chosen,
        "b_pad_chosen": b_pad_chosen,
    }


@dataclass
class Iter1Stats:
    total_steps: int = 0
    pure_decode_steps: int = 0
    mixed_prefill_steps: int = 0
    pure_zero_draft_steps: int = 0
    mixed_zero_draft_steps: int = 0
    cg_bucket_snaps: int = 0
    pure_m_per_req: list[float] = field(default_factory=list)
    pure_b_total: list[int] = field(default_factory=list)
    mixed_m_per_req: list[float] = field(default_factory=list)
    mixed_b_base: list[int] = field(default_factory=list)
    shadow_stock_pure_m_per_req: list[float] = field(default_factory=list)
    shadow_stock_mixed_m_per_req: list[float] = field(default_factory=list)
    t_fixed_ms: float = 1.0
    slope_corr_ms_per_tok: float = 0.0
    rls_updates: int = 0
    lam_ema: float | None = None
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
        m_stock_shadow: int | None,
        t_fixed_ms: float,
        slope_corr_ms_per_tok: float,
        rls_updates: int,
        lam_ema: float | None,
    ) -> None:
        self.total_steps += 1
        self.t_fixed_ms = t_fixed_ms
        self.slope_corr_ms_per_tok = slope_corr_ms_per_tok
        self.rls_updates = rls_updates
        self.lam_ema = lam_ema
        if snapped_cg:
            self.cg_bucket_snaps += 1
        denom = max(1, num_reqs)
        if is_mixed:
            self.mixed_prefill_steps += 1
            if m_chosen == 0:
                self.mixed_zero_draft_steps += 1
            if len(self.mixed_m_per_req) < self.max_samples:
                self.mixed_m_per_req.append(m_chosen / denom)
                self.mixed_b_base.append(b_base)
            if m_stock_shadow is not None and len(self.shadow_stock_mixed_m_per_req) < self.max_samples:
                self.shadow_stock_mixed_m_per_req.append(m_stock_shadow / denom)
        else:
            self.pure_decode_steps += 1
            if m_chosen == 0:
                self.pure_zero_draft_steps += 1
            if len(self.pure_m_per_req) < self.max_samples:
                self.pure_m_per_req.append(m_chosen / denom)
                self.pure_b_total.append(b_base + m_chosen)
            if m_stock_shadow is not None and len(self.shadow_stock_pure_m_per_req) < self.max_samples:
                self.shadow_stock_pure_m_per_req.append(m_stock_shadow / denom)

    def summarize(self) -> dict[str, Any]:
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

        return {
            "algo": "iter1",
            "version": "1.1",
            "pid": os.getpid(),
            "total_steps": self.total_steps,
            "pure_decode_steps": self.pure_decode_steps,
            "mixed_prefill_steps": self.mixed_prefill_steps,
            "pure_zero_draft_steps": self.pure_zero_draft_steps,
            "mixed_zero_draft_steps": self.mixed_zero_draft_steps,
            "cg_bucket_snaps": self.cg_bucket_snaps,
            "rls_theta_0_fixed_ms": round(self.t_fixed_ms, 3),
            "rls_theta_1_slope_ms_per_tok": round(self.slope_corr_ms_per_tok, 5),
            "rls_updates": self.rls_updates,
            "lam_ema_tok_per_ms_final": round(self.lam_ema, 4) if self.lam_ema is not None else None,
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
                "zero_draft_frac": round(self.mixed_zero_draft_steps / max(1, self.mixed_prefill_steps), 4)
                if self.mixed_prefill_steps
                else None,
                "stock_shadow_mean_m_per_req": _mean(self.shadow_stock_mixed_m_per_req),
            },
            "profile_summary": self.profile_summary,
        }


_PATCH_STATE: dict[str, Any] = {
    "installed": False,
    "target_cls": None,
    "orig_batches_to_profile": None,
    "orig_set_initial_cost_curves": None,
    "orig_set_cost_curves": None,
    "orig_get_num_tokens": None,
    "cfg": Iter1Config(),
    "stats": Iter1Stats(),
    "stats_path": None,
    "atexit_registered": False,
}


def flush_iter1_stats(out_path: Path | str | None = None) -> dict[str, Any]:
    stats: Iter1Stats = _PATCH_STATE["stats"]
    summary = stats.summarize()
    target = out_path or _PATCH_STATE.get("stats_path") or os.environ.get("FLASHSPEC_AV_ITER1_STATS_PATH")
    if target and stats.total_steps > 0:
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    return summary


def get_iter1_stats() -> dict[str, Any]:
    return _PATCH_STATE["stats"].summarize()


def install_iter1_patch(
    av_cls: Any | None = None,
    *,
    cfg: Iter1Config | None = None,
    stats_path: str | Path | None = None,
) -> bool:
    if av_cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
                AdaptiveVerificationManager,
            )

            av_cls = AdaptiveVerificationManager
        except Exception:
            return False

    active_cfg = cfg or Iter1Config.from_env()

    if _PATCH_STATE["installed"] and _PATCH_STATE["target_cls"] is av_cls:
        _PATCH_STATE["cfg"] = active_cfg
        if stats_path is not None:
            _PATCH_STATE["stats_path"] = str(stats_path)
        return True

    if _PATCH_STATE["installed"]:
        uninstall_iter1_patch()

    orig_batches_to_profile = getattr(av_cls, "batches_to_profile", None)
    orig_set_initial_cost_curves = getattr(av_cls, "set_initial_cost_curves", None)
    orig_set_cost_curves = getattr(av_cls, "set_cost_curves", None)
    orig_get_num_tokens = av_cls.get_num_tokens

    stats = Iter1Stats(t_fixed_ms=active_cfg.t_fixed_init_ms)

    def _patched_batches_to_profile(self: Any, capture_sizes: list[int]) -> Iterator[dict[str, Any]]:
        caps = sorted(int(s) for s in capture_sizes)
        self._flashspec_capture_sizes = caps
        self._flashspec_probe_tags: list[str] = []

        if not active_cfg.enable_dual_profiling or orig_batches_to_profile is None:
            for item in orig_batches_to_profile(self, capture_sizes):
                self._flashspec_probe_tags.append("zero")
                yield item
            return


        ctx_len = 0
        for item in orig_batches_to_profile(self, capture_sizes):
            ctx_len = int(item.get("context_len", 0))
            self._flashspec_probe_tags.append("zero")
            yield item

        max_tok = int(getattr(self.req_states, "max_num_batched_tokens", 4096))
        cg_limit = caps[-1] if caps else 0


        probe_bs: list[int] = []
        for target in (1, 4, 8, 16, 32, 64, 128, 256):
            if target > max_tok:
                continue
            snapped = next((s for s in caps if s >= target), target) if (caps and target <= cg_limit) else target
            if snapped not in probe_bs:
                probe_bs.append(snapped)
        for b in probe_bs:
            for _ in range(3):
                self._flashspec_probe_tags.append("rand")
                yield {"num_tokens": b, "context_len": ctx_len, "randomize_inputs": True}


        q = int(getattr(self, "num_speculative_steps", 0)) + int(getattr(self, "num_bonus_tokens", 1))
        max_reqs = int(getattr(self.req_states, "max_num_reqs", 128))
        if q >= 2 and max_tok > cg_limit + q:
            start_b = max(cg_limit + 1, max_reqs + q)
            b_seq = ((start_b + q - 1) // q) * q
            if b_seq <= max_tok and (b_seq // q) <= max_reqs - 16:
                for _ in range(3):
                    self._flashspec_probe_tags.append("seq_hi")
                    yield {"num_tokens": b_seq, "context_len": ctx_len}
                for _ in range(3):
                    self._flashspec_probe_tags.append("seq_lo")
                    yield {"num_tokens": b_seq, "context_len": ctx_len, "uniform_decode": True}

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
        rand_samples = [s for s, tag in zip(samples, tags) if tag == "rand"]
        seq_hi_samples = [s for s, tag in zip(samples, tags) if tag == "seq_hi"]
        seq_lo_samples = [s for s, tag in zip(samples, tags) if tag == "seq_lo"]

        draft_curve = _median_curve(
            (s.num_reqs, s.drafter_ms) for s in zero_samples if s.full_cudagraph
        )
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
        full_cg_limit = max(full_cg_tokens) if full_cg_tokens else int(getattr(self, "_cudagraph_limit", 0))


        alpha_seq_raw_ms = 0.0
        if seq_hi_samples and seq_lo_samples:
            c_hi = float(np.median([s.num_reqs for s in seq_hi_samples]))
            t_hi = float(np.median([s.forward_ms for s in seq_hi_samples]))
            c_lo = float(np.median([s.num_reqs for s in seq_lo_samples]))
            t_lo = float(np.median([s.forward_ms for s in seq_lo_samples]))
            if c_hi - c_lo >= 8.0:
                alpha_seq_raw_ms = max(0.0, (t_hi - t_lo) / (c_hi - c_lo))

        self._flashspec_pending_meta = {
            "verify_curve_rand": verify_curve_rand,
            "profiled_reqs_by_b": profiled_reqs_by_b,
            "full_cg_limit": full_cg_limit,
            "alpha_seq_raw_ms": alpha_seq_raw_ms,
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
        cost_model = build_two_var_cost_model(
            draft_curve=draft_curve,
            verify_curve_zero=verify_curve,
            verify_curve_rand=meta.get("verify_curve_rand"),
            profiled_reqs_by_b=meta.get("profiled_reqs_by_b"),
            capture_sizes=caps,
            full_cg_limit=int(meta.get("full_cg_limit", getattr(self, "_cudagraph_limit", 0))),
            max_num_reqs=int(self.req_states.max_num_reqs),
            max_batch_tokens=int(self.req_states.max_num_batched_tokens),
            cudagraph_limit=int(getattr(self, "_cudagraph_limit", 0)),
            alpha_seq_raw_ms=float(meta.get("alpha_seq_raw_ms", 0.0)),
            cfg=active_cfg,
        )
        self._flashspec_cost_model = cost_model
        self._flashspec_lam_ema = None
        self._flashspec_rls = OnlineWallResidualRLS(
            theta_0=float(active_cfg.t_fixed_init_ms),
            theta_1=float(active_cfg.slope_corr_init_ms_per_tok),
        )
        self._flashspec_prev_step_ts = None
        self._flashspec_prev_step_info = None
        stats.profile_summary = cost_model.profile_summary

        print(
            f"[flashspec-qwen4:iter1 pid={os.getpid()}] Calibrated TwoVarCostModel: "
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
            cfg=active_cfg,
        )
        self._flashspec_cost_model = cm
        if not hasattr(self, "_flashspec_rls"):
            self._flashspec_rls = OnlineWallResidualRLS(
                theta_0=float(active_cfg.t_fixed_init_ms),
                theta_1=float(active_cfg.slope_corr_init_ms_per_tok),
            )
        return cm

    def _patched_get_num_tokens(
        self: Any,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
    ) -> int:
        assert self.cost_tables is not None
        now_ts = time.perf_counter()
        cm = _ensure_cost_model(self)
        rls: OnlineWallResidualRLS = getattr(self, "_flashspec_rls", None) or OnlineWallResidualRLS(
            theta_0=float(active_cfg.t_fixed_init_ms),
            theta_1=float(active_cfg.slope_corr_init_ms_per_tok),
        )
        self._flashspec_rls = rls


        prev_ts = getattr(self, "_flashspec_prev_step_ts", None)
        prev_info = getattr(self, "_flashspec_prev_step_info", None)
        if active_cfg.enable_online_rls and prev_ts is not None and prev_info is not None:
            dt_wall_ms = (now_ts - prev_ts) * 1000.0
            if (not prev_info["is_mixed"]) and (0.5 < dt_wall_ms < active_cfg.max_wall_dt_ms):
                residual = dt_wall_ms - prev_info["gpu_prof_ms_est"]
                rls.update(prev_info["b_pad_chosen"], residual, active_cfg)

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

        lam_ema = getattr(self, "_flashspec_lam_ema", None)
        draft_budget, new_lam, diag = choose_iter1_draft_budget(
            scores=scores,
            num_reqs=num_reqs,
            num_sampling_requests=num_sampling_requests,
            num_non_draft_tokens_total=num_non_draft_tokens_total,
            max_draft_budget=max_draft_budget,
            cost_model=cm,
            t_fixed_ms=rls.theta_0,
            lam_ema=lam_ema,
            cfg=active_cfg,
            slope_corr_ms_per_tok=rls.theta_1 if active_cfg.enable_online_rls else 0.0,
        )
        self._flashspec_lam_ema = new_lam

        m_stock_shadow: int | None = None
        if active_cfg.record_stock_shadow and max_draft_budget > 0:
            draft_tbl, verify_tbl = self.cost_tables
            b_end = num_non_draft_tokens_total + max_draft_budget + 1
            if b_end <= len(verify_tbl):
                est_tok = np.concatenate(([num_sampling_requests], num_sampling_requests + np.cumsum(scores)))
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
            "gpu_prof_ms_est": diag["gpu_prof_ms_est"],
            "b_pad_chosen": diag["b_pad_chosen"],
        }

        stats.record(
            num_reqs=num_reqs,
            b_base=num_non_draft_tokens_total,
            m_chosen=draft_budget,
            is_mixed=diag["is_mixed"],
            snapped_cg=diag["snapped_cg"],
            m_stock_shadow=m_stock_shadow,
            t_fixed_ms=rls.theta_0,
            slope_corr_ms_per_tok=rls.theta_1,
            rls_updates=rls.n_updates,
            lam_ema=new_lam,
        )
        if stats.total_steps % 100 == 0:
            flush_iter1_stats()

        return num_non_draft_tokens_total + draft_budget

    if orig_batches_to_profile is not None:
        av_cls.batches_to_profile = _patched_batches_to_profile
    if orig_set_initial_cost_curves is not None:
        av_cls.set_initial_cost_curves = _patched_set_initial_cost_curves
    if orig_set_cost_curves is not None:
        av_cls.set_cost_curves = _patched_set_cost_curves
    av_cls.get_num_tokens = _patched_get_num_tokens

    _PATCH_STATE.update(
        {
            "installed": True,
            "target_cls": av_cls,
            "orig_batches_to_profile": orig_batches_to_profile,
            "orig_set_initial_cost_curves": orig_set_initial_cost_curves,
            "orig_set_cost_curves": orig_set_cost_curves,
            "orig_get_num_tokens": orig_get_num_tokens,
            "cfg": active_cfg,
            "stats": stats,
            "stats_path": str(stats_path) if stats_path is not None else os.environ.get("FLASHSPEC_AV_ITER1_STATS_PATH"),
        }
    )
    if not _PATCH_STATE["atexit_registered"]:
        atexit.register(flush_iter1_stats)
        _PATCH_STATE["atexit_registered"] = True
    return True


def uninstall_iter1_patch() -> bool:
    if not _PATCH_STATE["installed"]:
        return False
    av_cls = _PATCH_STATE["target_cls"]
    if _PATCH_STATE["orig_batches_to_profile"] is not None:
        av_cls.batches_to_profile = _PATCH_STATE["orig_batches_to_profile"]
    if _PATCH_STATE["orig_set_initial_cost_curves"] is not None:
        av_cls.set_initial_cost_curves = _PATCH_STATE["orig_set_initial_cost_curves"]
    if _PATCH_STATE["orig_set_cost_curves"] is not None:
        av_cls.set_cost_curves = _PATCH_STATE["orig_set_cost_curves"]
    av_cls.get_num_tokens = _PATCH_STATE["orig_get_num_tokens"]
    _PATCH_STATE.update(
        {
            "installed": False,
            "target_cls": None,
            "orig_batches_to_profile": None,
            "orig_set_initial_cost_curves": None,
            "orig_set_cost_curves": None,
            "orig_get_num_tokens": None,
        }
    )
    return True
