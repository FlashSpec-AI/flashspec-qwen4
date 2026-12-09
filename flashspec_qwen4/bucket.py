# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
import functools
import json
import os

import numpy as np


def bucket_solver(original):
    @functools.wraps(original)
    def solve(**kw):
        best, bucket, lam, diag = original(**kw)
        diag = dict(diag)
        cm, cfg = kw["cost_model"], kw["cfg"]
        actual = kw["num_non_draft_tokens_total"] + best
        paid = cm.pad_bucket(actual)
        bound = min(kw["max_draft_budget"], len(kw["scores"]))
        extra = 0

        if (
            not diag["is_mixed"]
            and cfg.enable_cg_bucket_fill
            and actual > 0
            and actual <= paid <= min(cm.cudagraph_limit, cm.full_cg_limit)
        ):
            while best + extra < bound and actual + extra < paid:
                if not np.isfinite(kw["scores"][best + extra]) or kw["scores"][best + extra] <= 0:
                    break
                extra += 1
        if extra:
            best += extra
            diag.update(
                snapped_cg=True,
                b_pad_chosen=paid,
                est_tokens_chosen=float(kw["num_sampling_requests"] + np.sum(kw["scores"][:best])),
            )
            verify = float(cm.verify_costs_range(kw["num_reqs"], actual + extra, 1)[0])
            diag["step_ms_est"] += verify - diag["verify_ms_est"]
            diag["verify_ms_est"] = verify
            print(
                "Round15 bucket="
                + json.dumps(
                    {
                        "actual_B": actual,
                        "filled_B": actual + extra,
                        "padded_B": paid,
                        "added_tokens": extra,
                        "cg_bucket_snaps": 1,
                    }
                ),
                flush=True,
            )
        diag["r15_refill_tokens"] = extra
        return best, bucket, lam, diag

    solve._r15_bucket = True
    return solve


def install():
    from flashspec_qwen4 import av_budget as av
    if not getattr(av.choose_iter2_draft_budget, "_r15_bucket", False):
        av.choose_iter2_draft_budget = bucket_solver(av.choose_iter2_draft_budget)
