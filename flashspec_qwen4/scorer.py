# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import math

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


def shifted_logit_probabilities(base, delta, residual, *, w_shift, w_req):
    prior_logit = (base + w_req * residual[:, None]).clamp(-24, 24)
    log_prior = torch.nn.functional.logsigmoid(prior_logit)
    log_post = torch.nn.functional.logsigmoid(
        prior_logit[:, :-1] + w_shift * delta.clamp(-6, 0)
    )
    return torch.cat(
        (log_prior[:, :1], log_prior[:, 1:] + log_post - log_prior[:, :-1]), dim=1
    ).exp()


def sampled_logit_delta(peak_odds, relative_logit):
    relative_logit = relative_logit.clamp_max(0)
    return (
        relative_logit - torch.log1p(-torch.expm1(relative_logit) * peak_odds.exp())
    ).clamp(-6, 0)


def calibrated_prefix_probabilities(q, slope, intercept):
    prefix = torch.cat((torch.ones_like(q[:, :1]), q[:, :-1]), dim=1).cumprod(1)
    feature = torch.logit(prefix, eps=1e-5)
    log_s = torch.nn.functional.logsigmoid(slope * feature + intercept)
    return torch.cat((log_s[:, :1], log_s[:, 1:] - log_s[:, :-1]), dim=1).exp(), feature


if triton is not None:

    @triton.jit
    def _logsigmoid(x):
        return tl.minimum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))

    @triton.jit
    def _logit(q):
        q = tl.minimum(tl.maximum(q, 1e-5), 1.0 - 1e-5)
        return tl.log(q) - tl.log(1.0 - q)

    @triton.jit
    def _shifted_odds(peak_odds, relative_logit):


        relative_logit = tl.minimum(relative_logit, 0.0)
        ratio = tl.exp(relative_logit)
        complement = tl.exp(-peak_odds)
        return tl.maximum(
            -6.0, relative_logit - tl.log(1.0 + (1.0 - ratio) / complement)
        )

    @triton.jit
    def _save_peak(
        partials, slots, steps, peaks, stride_p, stride_i, blocks,
        K: tl.constexpr, WIDTH: tl.constexpr, PER_TOKEN_STEP: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        req = tl.load(slots + token * stride_i).to(tl.int64)
        if req >= 0:
            step = tl.load(steps + token) if PER_TOKEN_STEP else tl.load(steps)
            cols = tl.arange(0, WIDTH)
            x = tl.load(partials + token * stride_p + cols, cols < blocks, float("-inf"))
            tl.store(peaks + req * K + step, tl.max(x, 0))

    @triton.jit
    def _score(
        confidence, features, indexes, prior_slope, prior_intercepts, history,
        predictions, cal_feature, cal_weights, values, rows, tokens, peaks, temp,
        stride_conf, stride_feature, stride_idx, stride_vr, stride_vk, stride_tok,
        vocab, w_req, w_shift,
        K: tl.constexpr, HAS_AE: tl.constexpr, TAP: tl.constexpr, CAL: tl.constexpr,
        SAMPLED: tl.constexpr, REMAP: tl.constexpr,
    ):
        batch = tl.program_id(0).to(tl.int64)
        req = tl.load(indexes + batch * stride_idx).to(tl.int64)
        if req < 0:
            return
        slope = tl.load(prior_slope) if HAS_AE else 1.0
        shift = 0.0
        log_s_prev = 0.0
        log_prior_prev = 0.0
        prefix = 1.0
        if CAL:
            alpha = tl.load(cal_weights)
            beta = tl.load(cal_weights + 1)
        else:
            residual = tl.load(history + req)
        if SAMPLED:
            row = tl.load(rows + req).to(tl.int64) if REMAP else req
            temperature = tl.load(temp + req)
        for k in tl.static_range(K):
            if HAS_AE:
                peak = tl.load(features + req * stride_feature + k)
            elif TAP:
                peak = _logit(tl.load(features + batch * stride_feature + k))
            else:
                peak = _logit(tl.load(confidence + batch * stride_conf + k))

            if CAL:
                x = _logit(prefix)
                log_s = _logsigmoid(alpha * x + beta)
                tl.store(cal_feature + req * K + k, x)
                tl.store(predictions + req * K + k, tl.exp(log_s))
                eff = tl.exp(log_s - log_s_prev)
                log_s_prev = log_s
            else:
                bias = tl.load(prior_intercepts + k) if HAS_AE else 0.0
                base = tl.minimum(tl.maximum(slope * peak + bias, -24.0), 24.0)
                logit = tl.minimum(tl.maximum(base + w_req * residual, -24.0), 24.0)
                log_prior = _logsigmoid(logit)
                eff = tl.exp(log_prior + shift - log_prior_prev)
                tl.store(predictions + req * K + k, tl.sigmoid(base))
                log_prior_prev = log_prior
            tl.store(confidence + batch * stride_conf + k, tl.minimum(1.0, eff))

            if k + 1 < K:
                relative_logit = 0.0
                if SAMPLED:
                    if temperature > 0 and row >= 0:
                        sampled = tl.load(tokens + batch * stride_tok + k).to(tl.int64)
                        if sampled >= 0 and sampled < vocab:
                            log_z = tl.load(values + row * stride_vr + k * stride_vk + sampled)
                            max_logit = tl.load(peaks + req * K + k)
                            relative_logit = tl.minimum(log_z.to(tl.float32) / temperature - max_logit, 0.0)
                            relative_logit = tl.where(relative_logit == relative_logit, relative_logit, 0.0)
                if CAL:
                    prefix *= tl.sigmoid(peak) * tl.exp(relative_logit)
                else:
                    shift = _logsigmoid(logit + w_shift * _shifted_odds(peak, relative_logit))

    @triton.jit
    def _observe_residual(
        idx, sampled, rejected, pred, errors, observations, residual,
        stride_idx, stride_sampled, stride_rejected,
        gamma, kappa, clip,
        K: tl.constexpr, WIDTH: tl.constexpr,
    ):
        b = tl.program_id(0)
        req = tl.load(idx + b * stride_idx).to(tl.int64)
        if req < 0:
            return
        got = tl.load(sampled + b * stride_sampled)
        rejected_count = tl.load(rejected + b * stride_rejected)
        accepted = tl.maximum(got - 1, 0)
        n = tl.minimum(K, accepted + (rejected_count > 0).to(tl.int32))
        if got > 0 and n > 0:
            k = tl.arange(0, WIDTH)
            p = tl.load(pred + req * K + k, k < n, 0.0)
            error = gamma * tl.load(errors + req) + accepted - tl.sum(p, 0)
            count = gamma * tl.load(observations + req) + n
            tl.store(errors + req, error)
            tl.store(observations + req, count)

            d = tl.minimum(tl.maximum(4.0 * error / (count + kappa), -clip), clip)
            tl.store(residual + req, d)

    @triton.jit
    def _observe_calibration(
        idx, sampled, rejected, pred, feature, weights, stride_idx, stride_sampled,
        stride_rejected, n, lr, K: tl.constexpr, WIDTH: tl.constexpr,
    ):
        entry = tl.arange(0, WIDTH)
        b, k = entry // K, entry % K
        req = tl.load(idx + b * stride_idx, b < n, -1).to(tl.int64)
        got = tl.load(sampled + b * stride_sampled, b < n, 0)
        rejected_count = tl.load(rejected + b * stride_rejected, b < n, 0)
        accepted = tl.maximum(got - 1, 0)
        valid = (req >= 0) & (got > 0) & (k < accepted + rejected_count)
        p = tl.load(pred + req * K + k, valid, 0.0)
        x = tl.load(feature + req * K + k, valid, 0.0)
        err = tl.where(valid, (k < accepted).to(tl.float32) - p, 0.0)
        denom = tl.sum(valid.to(tl.float32), 0) + 8.0
        a, b0 = tl.load(weights), tl.load(weights + 1)
        tl.store(weights, tl.minimum(4.0, tl.maximum(0.05, a + lr * tl.sum(x * err, 0) / denom)))
        tl.store(weights + 1, tl.minimum(6.0, tl.maximum(-8.0, b0 + lr * tl.sum(err, 0) / denom)))


class ShiftedLogitScorer:
    def __init__(self, max_num_reqs, num_steps, device, cfg):
        self.cfg, self.num_steps = cfg, num_steps
        self.calibrate_prefix = cfg.slot_scorer_mode == "shifted_dcut_cal"
        shape = (max_num_reqs, num_steps)
        self.predictions = torch.zeros(shape, device=device)
        self.features = torch.zeros_like(self.predictions)
        self.peak_logits = torch.zeros_like(self.predictions)
        self.qmax = torch.full_like(self.predictions, 0.5)
        self.errors = torch.zeros(max_num_reqs, device=device)
        self.counts = torch.zeros_like(self.errors)
        self.residual = torch.zeros_like(self.errors)
        self.weights = torch.tensor([0.7, -2.0], dtype=torch.float32, device=device)
        self.score_steps = self.observe_steps = self.qmax_steps = 0
        self.last_extractor = "none"
        self.tap_armed = False
        self.peak_armed = False

    def reset_request(self, req):
        self.errors[req: req + 1].zero_()
        self.counts[req: req + 1].zero_()
        self.residual[req: req + 1].zero_()
        self.predictions[req: req + 1].zero_()
        self.features[req: req + 1].zero_()

    def capture_greedy_qmax(self, logits):
        from flashspec_qwen4.av_budget import compute_greedy_qmax_from_logits

        if logits.shape[-1] > 1 and math.prod(logits.shape[:-1]) <= self.qmax.numel():
            compute_greedy_qmax_from_logits(logits, self.qmax)
            self.tap_armed = True

    def capture_peak_logits(self, estimator, logits, idx, step, confidence, temp):
        from vllm.v1.worker.gpu.spec_decode import acceptance_estimator as upstream

        n, vocab = logits.shape
        block = 4096
        blocks = triton.cdiv(vocab, block)
        local_max = torch.empty((n, blocks), dtype=torch.float32, device=logits.device)
        local_excl = torch.empty_like(local_max)
        upstream._local_max_sumexp_kernel[(n, blocks)](
            local_max, local_max.stride(0), local_excl, local_excl.stride(0),
            logits, logits.stride(0), idx, idx.stride(0), temp, n, vocab,
            BLOCK_SIZE=block,
        )
        per_token = step.dim() > 0
        width = triton.next_power_of_2(blocks)
        upstream._predict_kernel[(n,)](
            estimator.features, estimator.features.stride(0), estimator.predictions,
            estimator.predictions.stride(0), confidence, confidence.stride(0),
            estimator.slope, estimator.intercepts, local_max, local_max.stride(0),
            local_excl, local_excl.stride(0), idx, idx.stride(0), step, n, blocks,
            per_token_step=per_token, NUM_SPECULATIVE_STEPS=self.num_steps,
            MAX_LOG_ODDS=upstream._MAX_LOG_ODDS, PADDED_VOCAB_NUM_BLOCKS=width,
        )
        _save_peak[(n,)](
            local_max, idx, step, self.peak_logits, local_max.stride(0), idx.stride(0),
            blocks, K=self.num_steps, WIDTH=width, PER_TOKEN_STEP=per_token, num_warps=1,
        )
        self.peak_armed = True

    def observe_verification(self, idx, sampled, rejected):
        n = idx.numel()
        if not n or not self.score_steps or not self.cfg.enable_online_scorer_cal:
            return
        k = self.num_steps
        if idx.is_cuda:
            if self.calibrate_prefix:
                _observe_calibration[(1,)](
                    idx, sampled, rejected, self.predictions, self.features, self.weights,
                    idx.stride(0), sampled.stride(0), rejected.stride(0), n,
                    self.cfg.scorer_lr, K=k, WIDTH=triton.next_power_of_2(n * k),
                )
            elif self.cfg.enable_req_acc_ema:
                _observe_residual[(n,)](
                    idx, sampled, rejected, self.predictions, self.errors, self.counts,
                    self.residual, idx.stride(0), sampled.stride(0), rejected.stride(0),
                    self.cfg.req_ema_gamma, self.cfg.req_eb_kappa, self.cfg.req_delta_clip,
                    K=k, WIDTH=triton.next_power_of_2(k), num_warps=1,
                )
        self.observe_steps += 1

    def score_and_update_confidences(self, speculator, idx, tokens, confidence):
        n = idx.numel()
        if not n:
            return confidence
        estimator = getattr(speculator, "acceptance_estimator", None)
        ae = estimator is not None and getattr(estimator, "features", None) is not None
        tap = not ae and self.tap_armed
        feat = estimator.features if ae else self.qmax
        self.last_extractor = "ae_features" if ae else "greedy_qmax" if tap else "stock_confidence"
        self.qmax_steps += int(tap)
        cache = getattr(speculator, "draft_logits", None)
        values = getattr(cache, "values", None)
        rows = getattr(cache, "row_mapping", None)
        temp = getattr(speculator, "temperature", None)
        use_shift = self.calibrate_prefix or self.cfg.enable_shifted_logq
        sampled = bool(use_shift and ae and values is not None and self.peak_armed and temp is not None)
        w_req = self.cfg.w_req_init if self.cfg.enable_req_acc_ema else 0.0
        if confidence.is_cuda:
            _score[(n,)](
                confidence, feat, idx, estimator.slope if ae else feat,
                estimator.intercepts if ae else feat, self.residual, self.predictions,
                self.features, self.weights, values if sampled else feat,
                rows if rows is not None else idx, tokens, self.peak_logits,
                temp if sampled else feat, confidence.stride(0), feat.stride(0),
                idx.stride(0), values.stride(0) if sampled else 0,
                values.stride(1) if sampled else 0, tokens.stride(0),
                values.shape[-1] if sampled else 0, w_req, self.cfg.w_shift_init if use_shift else 0.,
                K=self.num_steps, HAS_AE=ae, TAP=tap, CAL=self.calibrate_prefix,
                SAMPLED=sampled, REMAP=rows is not None, num_warps=1,
            )
        else:
            slot = idx.clamp_min(0).long()
            q = feat[slot].sigmoid() if ae else feat[:n] if tap else confidence[:n]
            relative = torch.zeros_like(q)
            if use_shift and ae and values is not None and temp is not None:
                rows = slot if rows is None else rows[slot].long()
                z = tokens[:n].long()
                logits = values[rows.clamp_min(0)]
                picked = logits.gather(2, z.clamp(0, logits.shape[-1] - 1)[..., None]).squeeze(-1)
                t = temp[slot, None]
                peak_logit = logits.amax(2)
                valid = (t > 0) & (z >= 0) & (z < logits.shape[-1]) & (rows[:, None] >= 0)
                relative = torch.where(valid, (picked - peak_logit) / t.clamp_min(1e-8), 0.)
            if self.calibrate_prefix:
                q = q * relative.exp()
                eff, x = calibrated_prefix_probabilities(q, *self.weights)
                self.features[slot] = x
                self.predictions[slot] = eff.cumprod(1)
            else:
                base = estimator.slope * feat[slot] + estimator.intercepts if ae else torch.logit(q, eps=1e-5)
                delta = sampled_logit_delta(feat[slot, :-1], relative[:, :-1]) if ae else relative[:, :-1]
                eff = shifted_logit_probabilities(
                    base, delta, self.residual[slot], w_shift=self.cfg.w_shift_init, w_req=w_req
                )
                self.predictions[slot] = base.sigmoid()
            confidence[:n].copy_(torch.where(idx[:, None] >= 0, eff, confidence[:n]))
        if sampled:
            self.last_extractor += "+sampled_predecessor"
        self.score_steps += 1
        return confidence
