# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from dataclasses import replace
from functools import wraps

PIN = "bf151b7eb"
UPSTREAM = {"59366": "1867da122d6e", "67590": "ca0dfb72e158"}
_EXTENSION = None
_OP = None
_COMMIT_CONTEXTS = {}
_MIXED_PREFILL_LOGGED = False

_UPSTREAM_MODULES = {
'vllm.model_executor.layers.mamba.ops.recoverssm': r'''
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-independent RecoverSSM Triton kernels shared by every recurrent-state
implementation.

RecoverSSM verifies a speculative window from a read-only checkpoint and, after
sampling, commits the accepted prefix once. The per-model parts (the KDA and GDN verify
kernels and their state reconstruction) live with their models; the kernels they share
are here:

- `prepare_commit_plan_kernel`: per request, the commit length and the destination
  state blocks (final and, in align mode, the block-boundary block) from the accepted
  counts and the block table;
- `compact_conv_state_kernel`: moves the accepted suffix of an extended short-conv
  window to the front of the destination block (and writes the boundary window in align
  mode)."""

from vllm.triton_utils import tl, triton


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None,
        "ALIGN_MODE": lambda args: args["block_table_ptr"] is not None,
    }
)
@triton.jit
def prepare_commit_plan_kernel(
    num_accepted_ptr,
    request_indices_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    num_computed_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    mamba_block_size,
    block_table_width,
    stride_num_accepted,
    stride_request_indices,
    stride_state_indices,
    stride_query_start_loc,
    stride_block_table_row,
    stride_block_table_col,
    stride_num_computed,
    SPEC_QUERY_LEN: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    spec_idx = tl.program_id(0)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(
        tl.int64
    )
    request_idx = spec_idx
    if HAS_REQUEST_INDICES:
        request_idx = tl.load(
            request_indices_ptr + spec_idx * stride_request_indices
        ).to(tl.int64)
    num_accepted = tl.load(num_accepted_ptr + request_idx * stride_num_accepted).to(
        tl.int32
    )
    bos = tl.load(query_start_loc_ptr + spec_idx * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (spec_idx + 1) * stride_query_start_loc).to(
        tl.int64
    )
    query_len = (eos - bos).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)

    final_state_idx = source_state_idx
    boundary_state_idx = null_block_id
    boundary_recovery_len = 0
    if ALIGN_MODE:
        num_computed = tl.load(num_computed_ptr + request_idx * stride_num_computed).to(
            tl.int32
        )
        final_num_computed = num_computed + commit_len
        # The committed state belongs to the block holding the last committed
        # token. A window ending exactly on a boundary stays in that block; the
        # next block may still be unallocated.
        final_state_col = tl.minimum(
            tl.maximum(final_num_computed - 1, 0) // mamba_block_size,
            block_table_width - 1,
        )
        final_state_idx = tl.load(
            block_table_ptr
            + request_idx * stride_block_table_row
            + final_state_col * stride_block_table_col
        ).to(tl.int64)
        next_boundary = (num_computed // mamba_block_size + 1) * mamba_block_size
        crosses_boundary = final_num_computed >= next_boundary
        boundary_recovery_len = next_boundary - num_computed
        boundary_state_idx = tl.load(
            block_table_ptr
            + request_idx * stride_block_table_row
            + (next_boundary // mamba_block_size - 1) * stride_block_table_col,
            mask=crosses_boundary,
            other=null_block_id,
        ).to(tl.int64)
    valid = (source_state_idx > null_block_id) & (commit_len > 0)
    tl.store(commit_lens_ptr + spec_idx, tl.where(valid, commit_len, 0))
    tl.store(
        final_state_indices_ptr + spec_idx,
        tl.where(valid, final_state_idx, null_block_id),
    )
    tl.store(
        boundary_state_indices_ptr + spec_idx,
        tl.where(valid, boundary_state_idx, null_block_id),
    )
    tl.store(
        boundary_recovery_lens_ptr + spec_idx,
        tl.where(valid, boundary_recovery_len, 0),
    )


@triton.jit
def compact_conv_state_kernel(
    conv_state_ref_ptr,
    conv_state_base_addrs_ptr,
    conv_state_block_strides_ptr,
    conv_state_dim_strides_ptr,
    conv_state_token_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    conv_dim,
    conv_history_len,
    stride_state_indices,
    BLOCK_D: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(
        tl.int64
    )
    if source_state_idx <= null_block_id:
        return

    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
    boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)

    if final_state_idx <= null_block_id:
        return

    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)
    block_stride = tl.load(conv_state_block_strides_ptr + pid_l)
    dim_stride = tl.load(conv_state_dim_strides_ptr + pid_l)
    token_stride = tl.load(conv_state_token_strides_ptr + pid_l)
    conv_state_ptr = base_addr.to(tl.pointer_type(conv_state_ref_ptr.dtype.element_ty))
    source_ptr = conv_state_ptr + source_state_idx * block_stride
    final_ptr = conv_state_ptr + final_state_idx * block_stride

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_h = tl.arange(0, BLOCK_HISTORY)
    mask = (offs_d[:, None] < conv_dim) & (offs_h[None, :] < conv_history_len)
    final_values = tl.load(
        source_ptr
        + offs_d[:, None] * dim_stride
        + (commit_len - 1 + offs_h[None, :]) * token_stride,
        mask=mask,
    )
    if ALIGN_MODE:
        boundary_values = tl.load(
            source_ptr
            + offs_d[:, None] * dim_stride
            + (boundary_recovery_len - 1 + offs_h[None, :]) * token_stride,
            mask=mask & (boundary_state_idx > null_block_id),
        )
        boundary_ptr = conv_state_ptr + boundary_state_idx * block_stride
        tl.store(
            boundary_ptr
            + offs_d[:, None] * dim_stride
            + offs_h[None, :] * token_stride,
            boundary_values,
            mask=mask & (boundary_state_idx > null_block_id),
        )
    tl.store(
        final_ptr + offs_d[:, None] * dim_stride + offs_h[None, :] * token_stride,
        final_values,
        mask=mask,
    )


__all__ = [
    "compact_conv_state_kernel",
    "prepare_commit_plan_kernel",
]

''',
'vllm.model_executor.layers.mamba.recoverssm_utils': r'''
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-independent RecoverSSM Python helpers: the activation predicate shared by
layers, models and backends, and argument validation that raises `ValueError`
before any raw-pointer kernel launch."""

import torch


def recoverssm_require(cond: bool, msg: str, component: str = "RecoverSSM") -> None:
    if not cond:
        raise ValueError(f"{component}: {msg}")


def uses_recoverssm(cache_config, num_speculative_tokens: int) -> bool:
    """True when this model instance runs RecoverSSM for its recurrent states.

    VllmConfig sets `cache_config.use_recoverssm` for every model whose recurrent
    states support it (Kimi-K3 KDA, Qwen GDN/PLE). Without speculative tokens there is
    nothing to recover, so the stock path runs."""
    return (
        bool(getattr(cache_config, "use_recoverssm", False))
        and num_speculative_tokens > 0
    )


def recoverssm_ptr_table(tensors, device) -> torch.Tensor:
    """int64 table of the tensors' data pointers, keeping each uint64 bit pattern.

    Device pointers with the top bit set (XPU) overflow a plain int64 conversion;
    the kernels only cast the value back to a pointer."""
    ptrs = [t.data_ptr() for t in tensors]
    ptrs = [p if p < (1 << 63) else p - (1 << 64) for p in ptrs]
    return torch.tensor(ptrs, dtype=torch.int64, device=device)


__all__ = ["recoverssm_ptr_table", "recoverssm_require", "uses_recoverssm"]

''',
'vllm.model_executor.layers.mamba.gdn.recoverssm_gdn': r'''
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RecoverSSM for Gated DeltaNet (Qwen-style GDN): speculative verify from one
checkpoint without per-draft state snapshots, and accepted-state recovery after
sampling.

GDN port of the Kimi-K3 KDA RecoverSSM path
(vllm/models/kimi_k3/nvidia/ops/recoverssm.py). Differences from KDA: the gate is a
scalar per value head (g = -exp(A_log) * softplus(a + dt_bias)), q/k heads are grouped
over value heads (HV // H), and q/k are L2-normalised inside the kernel when requested.
The verify step caches, per token, the delta-rule correction c_t = beta_t * (v_t - S'_t
k_t) (V floats), the normalised key (K floats) and the decay exp(g_t) (1 float) in one
fp32 "replay" record. Recovery folds the accepted prefix: S_n = exp(sum_t g_t) S_0 +
sum_t exp(sum_{s>t} g_s) c_t k_t^T and writes the checkpoint once (plus the
block-boundary state in align mode)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.layers.mamba.ops.recoverssm import (
    compact_conv_state_kernel,
    prepare_commit_plan_kernel,
)
from vllm.model_executor.layers.mamba.recoverssm_utils import (
    recoverssm_ptr_table,
    recoverssm_require,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def _require(cond: bool, msg: str) -> None:
    recoverssm_require(cond, msg, "GDN RecoverSSM")


@triton.jit
def _gdn_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    replay_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    scale,
    softplus_beta,
    softplus_threshold,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_a_token,
    stride_b_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_block,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_out_token,
    stride_qsl,
    stride_si,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_hv = tl.program_id(2)
    pid_h = pid_hv // (HV // H)
    bos = tl.load(query_start_loc_ptr + pid_b * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_qsl).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_si).to(tl.int64)
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    if state_idx <= null_block_id:
        for t in tl.static_range(SPEC_QUERY_LEN):
            tl.store(
                out_ptr + (bos + t) * stride_out_token + pid_hv * V + offs_v,
                tl.zeros([BV], dtype=tl.float32),
                mask=(t < query_len) & mask_v,
            )
        return
    state = tl.load(
        state_ptr
        + state_idx * stride_state_block
        + pid_hv * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k,
        mask=mask_state,
        other=0.0,
    ).to(tl.float32)
    neg_A = -tl.exp(tl.load(A_log_ptr + pid_hv).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_hv).to(tl.float32)
    rec_base = (
        replay_ptr + state_idx * stride_replay_block + pid_hv * stride_replay_head
    )
    for t in tl.static_range(SPEC_QUERY_LEN):
        valid = t < query_len
        tok = bos + t
        q = tl.load(
            q_ptr + tok * stride_q_token + pid_h * K + offs_k,
            mask=valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + tok * stride_k_token + pid_h * K + offs_k,
            mask=valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + tok * stride_v_token + pid_hv * V + offs_v,
            mask=valid & mask_v,
            other=0.0,
        ).to(tl.float32)
        x = (
            tl.load(a_ptr + tok * stride_a_token + pid_hv, mask=valid, other=0.0).to(
                tl.float32
            )
            + dt_bias
        )
        sp = tl.where(
            softplus_beta * x <= softplus_threshold,
            (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)),
            x,
        )
        g = neg_A * sp
        beta = tl.sigmoid(
            tl.load(b_ptr + tok * stride_b_token + pid_hv, mask=valid, other=0.0).to(
                tl.float32
            )
        )
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
        q = q * scale
        decay = tl.exp(g)
        new_state = state * decay
        corr = (v - tl.sum(new_state * k[None, :], 1)) * beta
        new_state = new_state + corr[:, None] * k[None, :]
        state = tl.where(valid, new_state, state)
        o = tl.sum(state * q[None, :], 1)
        tl.store(
            out_ptr + tok * stride_out_token + pid_hv * V + offs_v,
            o.to(out_ptr.dtype.element_ty),
            mask=valid & mask_v,
        )
        rec = rec_base + t * stride_replay_pos
        tl.store(rec + offs_v * stride_replay_dim, corr, mask=valid & mask_v)
        if pid_v == 0:
            tl.store(rec + (V + offs_k) * stride_replay_dim, k, mask=valid & mask_k)
            # the decay as multiplied here, so the commit replays this exact float
            tl.store(rec + (V + K) * stride_replay_dim, decay, mask=valid)


def gdn_recoverssm_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify a GDN speculative window against its checkpoint without modifying the
    checkpoint. q, k: [1, T, H, K]; v: [1, T, HV, V]; a, b: [T, HV] (or [1, T, HV]);
    checkpoint_state: [blocks, HV, V, K]; replay_cache: [blocks, HV, spec_query_len, V +
    K + 1] fp32. Returns out [1, T, HV, V]."""
    _require(
        q.ndim == 4 and q.shape[0] == 1, "q must have shape [1, tokens, heads, dim]"
    )
    _, total, H, K = q.shape
    _require(k.shape == q.shape, "q and k shapes differ")
    _require(
        v.ndim == 4 and tuple(v.shape[:2]) == (1, total),
        "v must have shape [1, tokens, value heads, dim]",
    )
    HV, V = v.shape[-2], v.shape[-1]
    _require(
        H > 0 and HV >= H and HV % H == 0,
        "value heads must be a positive multiple of the q/k heads",
    )
    _require(
        a.numel() == total * HV and b.numel() == total * HV,
        "gate or beta shape is incompatible",
    )
    a2 = a.reshape(total, HV)
    b2 = b.reshape(total, HV)
    _require(
        a2.stride(1) == 1 and b2.stride(1) == 1,
        "gate and beta heads must be contiguous",
    )
    _require(
        tuple(A_log.shape) == (HV,) and tuple(dt_bias.shape) == (HV,),
        "A_log or dt_bias shape is incompatible",
    )
    _require(
        all(t_.stride(-1) == 1 and t_.stride(-2) == K for t_ in (q, k)),
        "q and k heads must be contiguous",
    )
    _require(v.stride(-1) == 1 and v.stride(-2) == V, "v heads must be contiguous")
    _require(checkpoint_state.ndim == 4, "checkpoint must be four-dimensional")
    nb = checkpoint_state.shape[0]
    _require(
        tuple(checkpoint_state.shape[1:]) == (HV, V, K),
        "checkpoint shape is incompatible",
    )
    _rec = (nb, HV, spec_query_len, V + K + 1)
    _require(tuple(replay_cache.shape) == _rec, f"replay buffer needs shape {_rec}")
    _require(replay_cache.dtype == torch.float32, "replay buffer must use float32")
    _require(state_indices.ndim == 1, "state indices must be one-dimensional")
    _require(
        query_start_loc.ndim == 1
        and query_start_loc.shape[0] == state_indices.shape[0] + 1,
        "query metadata is incompatible",
    )
    _require(
        total <= state_indices.shape[0] * spec_query_len,
        "speculative decode input exceeds its activation capacity",
    )
    _dev = q.device
    _require(
        all(
            t_.device == _dev
            for t_ in (
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                checkpoint_state,
                replay_cache,
                query_start_loc,
                state_indices,
            )
            if t_ is not None
        )
        and (out is None or out.device == _dev),
        "inputs must be on the same device",
    )
    if scale is None:
        scale = K**-0.5
    if out is None:
        out = torch.empty(1, total, HV, V, dtype=v.dtype, device=v.device)
    _require(
        tuple(out.shape) == (1, total, HV, V) and out.stride()[2:] == (V, 1),
        "output shape or layout is incompatible",
    )
    batch = state_indices.shape[0]
    if total == 0 or batch == 0:
        return out
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), batch, HV)
    _gdn_recoverssm_verify_kernel[grid](
        q,
        k,
        v,
        a2,
        b2,
        A_log,
        dt_bias,
        checkpoint_state,
        replay_cache,
        out,
        query_start_loc,
        state_indices,
        scale,
        softplus_beta,
        softplus_threshold,
        NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a2.stride(0),
        b2.stride(0),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        replay_cache.stride(0),
        replay_cache.stride(1),
        replay_cache.stride(2),
        replay_cache.stride(3),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SPEC_QUERY_LEN=spec_query_len,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _commit_gdn_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_si,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    BOUNDARY: tl.constexpr,
):
    # Every program runs one fold and keeps one tile live. In align mode the
    # block-boundary state (the window's first boundary_len tokens) is folded by a
    # second launch (BOUNDARY): a crossing window's boundary state goes into its
    # source block, which the first launch's final-state fold must still read.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_lh = tl.program_id(2)
    pid_l = pid_lh // NUM_HEADS
    pid_h = pid_lh % NUM_HEADS
    src = tl.load(state_indices_ptr + pid_b * stride_si).to(tl.int64)
    if src <= null_block_id:
        return
    n = tl.load(commit_lens_ptr + pid_b)
    if n == 0:
        return
    final_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    if final_idx <= null_block_id:
        return
    dst_idx = final_idx
    if BOUNDARY:
        dst_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        # A window ending exactly on the boundary keeps its final state in that
        # block: the first launch already wrote it (and may have overwritten src).
        if dst_idx <= null_block_id or dst_idx == final_idx:
            return
        n = tl.load(boundary_recovery_lens_ptr + pid_b)
    state_ptr = tl.load(state_base_addrs_ptr + pid_l).to(
        tl.pointer_type(state_ref_ptr.dtype.element_ty)
    )
    sbs = tl.load(state_block_strides_ptr + pid_l)
    replay_ptr = tl.load(replay_base_addrs_ptr + pid_l).to(
        tl.pointer_type(replay_ref_ptr.dtype.element_ty)
    )
    rbs = tl.load(replay_block_strides_ptr + pid_l)
    rec_base = replay_ptr + src * rbs + pid_h * stride_replay_head
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    sp = offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k
    s0 = tl.load(
        state_ptr + src * sbs + pid_h * stride_state_head + sp,
        mask=mask_state,
        other=0.0,
    ).to(tl.float32)
    # Forward over the accepted tokens with the verify step's own update, so the
    # committed state is the per-token state bit for bit (the decay and corr stored
    # are the floats the verify kernel used).
    h = s0
    for t in range(n):
        rec = rec_base + t * stride_replay_pos
        c = tl.load(rec + offs_v * stride_replay_dim, mask=mask_v, other=0.0)
        kk = tl.load(rec + (V + offs_k) * stride_replay_dim, mask=mask_k, other=0.0)
        decay = tl.load(rec + (V + K) * stride_replay_dim)
        h = tl.fma(c[:, None], kk[None, :], h * decay)
    tl.store(
        state_ptr + dst_idx * sbs + pid_h * stride_state_head + sp,
        h.to(state_ref_ptr.dtype.element_ty),
        mask=mask_state,
    )


@dataclass
class GDNRecoverSSMCommitContext:
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    checkpoints: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    replays: tuple[torch.Tensor, ...]
    replay_base_addrs: torch.Tensor
    replay_block_strides: torch.Tensor
    commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    spec_query_len: int

    @classmethod
    def from_tensors(
        cls,
        conv_states: Sequence[torch.Tensor],
        checkpoints: Sequence[torch.Tensor],
        replays: Sequence[torch.Tensor],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        conv_dim_first: bool = True,
    ) -> "GDNRecoverSSMCommitContext":
        _require(len(checkpoints) > 0, "commit requires at least one layer")
        _require(
            len(conv_states) == len(checkpoints) == len(replays),
            "conv, state and replay lists differ",
        )
        if not conv_dim_first:
            conv_states = [s.transpose(-1, -2) for s in conv_states]
        ref = checkpoints[0]
        _require(ref.ndim == 4, "checkpoint must be four-dimensional")
        nb, HV, V, K = ref.shape
        _dev = ref.device
        for s in checkpoints:
            _require(
                s.shape == ref.shape
                and s.dtype == ref.dtype
                and s.stride()[1:] == ref.stride()[1:]
                and s.device == _dev,
                "layers need matching checkpoints",
            )
        _rec = (nb, HV, spec_query_len, V + K + 1)
        for r in replays:
            _require(
                tuple(r.shape) == _rec
                and r.dtype == torch.float32
                and r.stride()[1:] == replays[0].stride()[1:]
                and r.device == _dev,
                f"layers need matching float32 replay buffers of shape {_rec}",
            )
        conv_ref = conv_states[0]
        _require(
            conv_ref.ndim == 3 and conv_ref.shape[0] == nb,
            "conv state must be [blocks, dim, window] with the checkpoint's "
            "block count",
        )
        for c in conv_states:
            _require(
                c.shape == conv_ref.shape
                and c.dtype == conv_ref.dtype
                and c.stride()[1:] == conv_ref.stride()[1:]
                and c.device == _dev,
                "layers need matching conv states",
            )
        conv_dim, conv_len = conv_ref.shape[1:]
        hist = conv_len - spec_query_len + 1
        _require(hist > 0, "conv state is shorter than its window")
        dev = ref.device
        addr = lambda ts: recoverssm_ptr_table(ts, dev)
        bstr = lambda ts: torch.tensor(
            [t.stride(0) for t in ts], dtype=torch.int64, device=dev
        )
        z = lambda: torch.empty(max_num_reqs, dtype=torch.int32, device=dev)
        return cls(
            tuple(conv_states),
            addr(conv_states),
            bstr(conv_states),
            torch.tensor(
                [s.stride(1) for s in conv_states], dtype=torch.int64, device=dev
            ),
            torch.tensor(
                [s.stride(2) for s in conv_states], dtype=torch.int64, device=dev
            ),
            hist,
            tuple(checkpoints),
            addr(checkpoints),
            bstr(checkpoints),
            tuple(replays),
            addr(replays),
            bstr(replays),
            z(),
            z(),
            z(),
            z(),
            spec_query_len,
        )

    @classmethod
    def create(
        cls, layers: Sequence[Any], *, spec_query_len: int, max_num_reqs: int
    ) -> "GDNRecoverSSMCommitContext":
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        if any(len(layer.kv_cache) != 3 for layer in layers):
            raise ValueError("GDN RecoverSSM pages must contain conv, state and replay")
        return cls.from_tensors(
            [layer.kv_cache[0] for layer in layers],
            [layer.kv_cache[1] for layer in layers],
            [layer.kv_cache[2] for layer in layers],
            spec_query_len=spec_query_len,
            max_num_reqs=max_num_reqs,
            conv_dim_first=is_conv_state_dim_first(),
        )

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        commit_conv: bool = True,
    ) -> None:
        """Fold accepted GDN and convolution inputs into every layer's checkpoint."""
        batch = state_indices.shape[0]
        if batch == 0:
            return
        _require(state_indices.ndim == 1, "state indices must be one-dimensional")
        _require(
            batch <= self.commit_lens.shape[0], "commit batch exceeds its plan capacity"
        )
        _require(
            query_start_loc.ndim == 1 and query_start_loc.shape[0] == batch + 1,
            "commit metadata is incompatible",
        )
        _require(
            request_indices is None or request_indices.shape[0] >= batch,
            "request mapping is too short",
        )
        _require(
            num_accepted_tokens.ndim == 1
            and (request_indices is not None or num_accepted_tokens.shape[0] >= batch),
            "accepted-token counts are too short",
        )
        _align = (block_table, num_computed_tokens, mamba_block_size)
        _require(
            all(x is None for x in _align) or all(x is not None for x in _align),
            "align metadata is incomplete",
        )
        _require(
            mamba_block_size is None or mamba_block_size >= self.spec_query_len,
            "align block size must cover one speculative window",
        )
        _require(
            block_table is None or block_table.ndim == 2,
            "block table must be two-dimensional",
        )
        _dev = self.checkpoints[0].device
        _require(
            all(
                t_ is None or t_.device == _dev
                for t_ in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                    request_indices,
                    block_table,
                    num_computed_tokens,
                )
            ),
            "commit inputs must be on the same device",
        )
        bt_stride = (0, 0) if block_table is None else block_table.stride()
        prepare_commit_plan_kernel[(batch,)](
            num_accepted_tokens,
            request_indices,
            state_indices,
            query_start_loc,
            block_table,
            num_computed_tokens,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            mamba_block_size or 1,
            block_table.shape[1] if block_table is not None else 1,
            num_accepted_tokens.stride(0),
            request_indices.stride(0) if request_indices is not None else 0,
            state_indices.stride(0),
            query_start_loc.stride(0),
            bt_stride[0],
            bt_stride[1],
            0 if num_computed_tokens is None else num_computed_tokens.stride(0),
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        num_layers = len(self.checkpoints)
        if commit_conv:
            conv_ref = self.conv_states[0]
            conv_dim = conv_ref.shape[1]
            compact_conv_state_kernel[(triton.cdiv(conv_dim, 256), batch, num_layers)](
                conv_ref,
                self.conv_state_base_addrs,
                self.conv_state_block_strides,
                self.conv_state_dim_strides,
                self.conv_state_token_strides,
                state_indices,
                self.commit_lens,
                self.final_state_indices,
                self.boundary_state_indices,
                self.boundary_recovery_lens,
                NULL_BLOCK_ID,
                conv_dim,
                self.conv_history_len,
                state_indices.stride(0),
                BLOCK_D=256,
                BLOCK_HISTORY=triton.next_power_of_2(self.conv_history_len),
                ALIGN_MODE=block_table is not None,
                num_warps=4,
            )
        ref = self.checkpoints[0]
        _, HV, V, K = ref.shape
        BK = triton.next_power_of_2(K)
        # 16-row tiles: the commit streams each state once, and smaller tiles
        # keep more of them in flight (about 13% more bandwidth than 32 on H200).
        BV = min(triton.next_power_of_2(V), 16)
        rr = self.replays[0]
        align = block_table is not None
        args = (
            ref,
            self.state_base_addrs,
            self.state_block_strides,
            rr,
            self.replay_base_addrs,
            self.replay_block_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            ref.stride(1),
            ref.stride(2),
            ref.stride(3),
            rr.stride(1),
            rr.stride(2),
            rr.stride(3),
            state_indices.stride(0),
        )
        grid = (triton.cdiv(V, BV), batch, num_layers * HV)
        # Final states first: a boundary state can land in the window's source
        # slot, which the final-state fold reads (stream order separates them).
        for boundary in (False, True) if align else (False,):
            _commit_gdn_state_kernel[grid](
                *args,
                K=K,
                V=V,
                BK=BK,
                BV=BV,
                NUM_HEADS=HV,
                BOUNDARY=boundary,
                num_warps=4,
                num_stages=2,
            )


__all__ = ["GDNRecoverSSMCommitContext", "gdn_recoverssm_verify"]

''',
'vllm.v1.attention.backends.gdn_recoverssm': r'''
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN attention metadata for RecoverSSM speculative decode (Qwen-style Gated DeltaNet).

Wraps the generic GDN builder: every active decode row runs through the spec path (a
draft-less step is a T=1 window), the spec state indices keep only the checkpoint
column, num_accepted_tokens is always 1 (the checkpoint and the compacted conv window
already hold the accepted state), and the metadata carries what the post-sampling commit
needs. Mirrors the Kimi-K3 KDA builder's RecoverSSM handling."""

from dataclasses import dataclass, field, fields
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
    recoverssm_request_indices,
    recoverssm_spec_rows,
)

logger = init_logger(__name__)


@dataclass
class GDNRecoverSSMCommitMetadata:
    state_indices: torch.Tensor  # [num_spec_decodes, 1]
    query_start_loc: torch.Tensor  # [num_spec_decodes + 1]
    request_indices: (
        torch.Tensor | None
    )  # batch rows of the spec requests (None: rows 0..n-1)
    block_table: torch.Tensor | None  # align mode
    num_computed_tokens: torch.Tensor | None
    block_size: int | None


@dataclass
class GDNRecoverSSMMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
    recoverssm_commit: GDNRecoverSSMCommitMetadata | None = None
    recoverssm_context: Any = field(default=None, repr=False, compare=False)

    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
        c = self.recoverssm_commit
        if c is None:
            return None
        n = self.num_spec_decodes
        self.recoverssm_context.commit(
            num_accepted_tokens,
            c.state_indices[:n, 0],
            c.query_start_loc[: n + 1],
            request_indices=c.request_indices,
            block_table=c.block_table,
            num_computed_tokens=c.num_computed_tokens,
            mamba_block_size=c.block_size,
        )
        if c.block_table is None:
            return None
        assert c.block_size is not None and c.num_computed_tokens is not None
        return RecoverSSMPostprocessMetadata(
            num_spec_decodes=n,
            request_indices=c.request_indices,
            block_table=c.block_table,
            num_computed_tokens=c.num_computed_tokens,
            block_size=c.block_size,
        )


class GDNRecoverSSMMetadataBuilder(GDNAttentionMetadataBuilder):
    # Uniform spec-decode batches replay as FULL graphs: the base builder stages the
    # state indices, query offsets and accepted counts into persistent buffers and pads
    # the batch with null-state, zero-length rows, which the verify kernel skips. The
    # commit runs after sampling, outside the graph, on the staged tensors.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        self._ones = torch.ones(max_reqs, dtype=torch.int32, device=device)
        self._context: Any = None
        self._logged = False
        self._capturing = False

    def _get_context(self):
        if self._context is None:
            from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import (
                GDNRecoverSSMCommitContext,
            )

            fc = self.vllm_config.compilation_config.static_forward_context
            layers = [fc[name] for name in self.layer_names]
            self._context = GDNRecoverSSMCommitContext.create(
                layers,
                spec_query_len=1 + self.num_spec,
                max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
            )
            logger.info(
                "GDN RecoverSSM commit context: %d layers, spec_query_len %d",
                len(layers),
                1 + self.num_spec,
            )
        return self._context

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> "GDNRecoverSSMMetadata":
        m = common_attn_metadata
        rows = None
        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            if self._capturing and m.is_prefilling is None:
                # CUDA graph capture: dummy decode batches, every row a spec window.
                m = m.replace(is_prefilling=torch.zeros(m.num_reqs, dtype=torch.bool))
            if m.is_prefilling is None or m.is_prefilling.device.type != "cpu":
                raise ValueError("GDN RecoverSSM needs the CPU is_prefilling mask")
            # Positive counts only defeat the base builder's "no drafts -> regular
            # decode" shortcut: RecoverSSM keeps every post-prefill row on the spec path
            # (extended conv window).
            num_decode_draft_tokens_cpu, rows = recoverssm_spec_rows(
                m.is_prefilling,
                m.query_start_loc_cpu,
                num_decode_draft_tokens_cpu,
                m.num_reqs,
            )
        meta = super().build(
            common_prefix_len,
            m,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
        )
        base = {f.name: getattr(meta, f.name) for f in fields(meta)}
        commit = None
        if meta.num_spec_decodes > 0:
            n = meta.num_spec_decodes
            assert meta.spec_state_indices_tensor is not None
            base["spec_state_indices_tensor"] = meta.spec_state_indices_tensor[:, :1]
            # One accepted token per row: the checkpoint already holds the accepted
            # state. Sized like the (possibly graph-padded) state indices.
            base["num_accepted_tokens"] = self._ones[
                : base["spec_state_indices_tensor"].shape[0]
            ]
            if rows is None:
                raise ValueError("GDN RecoverSSM: spec rows without draft counts")
            request_indices = recoverssm_request_indices(
                rows, n, m.query_start_loc.device
            )
            align = self.vllm_config.cache_config.enable_prefix_caching
            commit = GDNRecoverSSMCommitMetadata(
                state_indices=base["spec_state_indices_tensor"],
                query_start_loc=meta.spec_query_start_loc,
                request_indices=request_indices,
                block_table=m.block_table_tensor if align else None,
                num_computed_tokens=m.compute_num_computed_tokens() if align else None,
                block_size=self.kv_cache_spec.block_size if align else None,
            )
            if not self._logged:
                self._logged = True
                logger.info(
                    "GDN RecoverSSM path taken: %d spec rows, align=%s", n, align
                )
        return GDNRecoverSSMMetadata(
            **base,
            recoverssm_commit=commit,
            recoverssm_context=self._get_context() if commit is not None else None,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        self._capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._capturing = False


class GDNRecoverSSMAttentionBackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_RECOVERSSM"

    @staticmethod
    def get_builder_cls() -> type[GDNRecoverSSMMetadataBuilder]:
        return GDNRecoverSSMMetadataBuilder

''',
'vllm.v1.attention.backends.recoverssm_metadata_helpers': r'''
def recoverssm_spec_rows(
    is_prefilling_cpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    num_decode_draft_tokens_cpu: torch.Tensor,
    num_reqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which batch rows take the RecoverSSM spec path, shared by the RecoverSSM metadata
    builders (GDN, PLE).

    Every active decode row does (a draft-less step is a window of one token), plus
    every row that has drafts. Only the first `num_reqs` rows are real; padding rows
    never take the spec path. Returns the draft-count vector to hand to the base builder
    (1 for spec rows, -1 otherwise, padding included) and the spec rows in batch order,
    which is also the order of the base builder's spec state indices."""
    query_lens = query_start_loc_cpu[: num_reqs + 1].diff()
    active_decode = (~is_prefilling_cpu[:num_reqs]) & (query_lens > 0)
    spec_mask = (num_decode_draft_tokens_cpu[:num_reqs] >= 0) | active_decode
    drafts = torch.full_like(num_decode_draft_tokens_cpu, -1)
    drafts[:num_reqs] = torch.where(spec_mask, 1, -1).to(drafts.dtype)
    return drafts, spec_mask.nonzero().flatten()


def recoverssm_request_indices(
    rows: torch.Tensor, num_spec_decodes: int, device: torch.device
) -> torch.Tensor | None:
    """None when the spec rows are exactly 0..n-1, else their batch rows (the commit
    plan's request mapping). Raises if the base builder counted a different number of
    spec rows than the classification above."""
    if rows.numel() != num_spec_decodes:
        raise ValueError(
            f"RecoverSSM: {rows.numel()} spec rows classified, but the builder "
            f"produced {num_spec_decodes}"
        )
    if num_spec_decodes == 0 or int(rows[-1]) == num_spec_decodes - 1:
        return None
    return rows.to(torch.int32).to(device, non_blocking=True)

''',
}
_CONV_FORWARD = 'def _forward_core_decode_spec_fused_norm(\n        self,\n        mixed_qkv: torch.Tensor,\n        b: torch.Tensor,\n        a: torch.Tensor,\n        output_gate: torch.Tensor,\n        core_attn_out: torch.Tensor,\n        attn_metadata: GDNAttentionMetadata,\n    ) -> None:\n        state_indices = attn_metadata.spec_state_indices_tensor\n        cu_seqlens = attn_metadata.spec_query_start_loc\n        num_accepted_tokens = attn_metadata.num_accepted_tokens\n        assert state_indices is not None\n        assert cu_seqlens is not None\n        assert num_accepted_tokens is not None\n\n        num_requests = attn_metadata.num_spec_decodes\n        num_actual_tokens = attn_metadata.num_actual_tokens\n        conv_state = (\n            self.kv_cache[0]\n            if is_conv_state_dim_first()\n            else self.kv_cache[0].transpose(-1, -2)\n        )\n        conv_weights = self.conv1d.weight.view(\n            self.conv1d.weight.size(0), self.conv1d.weight.size(2)\n        )\n        mixed_qkv = causal_conv1d_update(\n            mixed_qkv[:num_actual_tokens],\n            conv_state,\n            conv_weights,\n            self.conv1d.bias,\n            self.activation,\n            conv_state_indices=state_indices[:num_requests, 0],\n            num_accepted_tokens=num_accepted_tokens[:num_requests],\n            query_start_loc=cu_seqlens[: num_requests + 1],\n            # RecoverSSM keeps only the checkpoint column\n            max_query_len=(\n                self.num_spec + 1\n                if getattr(self, "use_gdn_recoverssm", False)\n                else state_indices.size(1)\n            ),\n            validate_data=False,\n        )\n        self._forward_core_decode_spec_post_conv_fused_norm(\n            mixed_qkv=mixed_qkv,\n            b=b[:num_actual_tokens],\n            a=a[:num_actual_tokens],\n            output_gate=output_gate[:num_actual_tokens],\n            core_attn_out=core_attn_out[:num_actual_tokens],\n            attn_metadata=attn_metadata,\n        )'


def source_digest():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in (Path(__file__), root / 'csrc/gdn_recoverssm_ext.cu', root / 'gate_recover.py'):
        h.update(path.read_bytes())
    return h.hexdigest()


def capacity(k=7, groups=6, ple_blocks=4):
    if not 1 <= k <= 8 or groups != 6 or ple_blocks != 4:
        raise ValueError('Round7B contract: K=1..8, six GDN groups, four PLE blocks')
    return dict(snapshot_blocks=groups * (k + 1) + ple_blocks,
                checkpoint_blocks=groups + ple_blocks,
                released_blocks=groups * k)


def records_bytes(slots, positions=8, layers=36):
    if slots < 1 or not 1 <= positions <= 9 or layers < 1:
        raise ValueError('invalid records dimensions')
    return slots * layers * 48 * positions * 257 * 4


def require_full(mode):

    if str(mode).split('.')[-1] != 'FULL':
        raise RuntimeError(f'Round7B graph mode={mode}; FULL required, refusing PIECEWISE')


def runtime_batch_info(state, batch, mode):
    compilation = state.vllm_config.compilation_config
    maximum = compilation.max_cudagraph_capture_size or 0
    return dict(actual_B=batch.num_tokens, padded_B=batch.num_tokens_after_padding,
                running=batch.num_reqs, has_prefill=bool(batch.is_prefilling_np.any()),
                max_capture_tokens=maximum, graph_mode=str(mode),
                graphs_ready=bool(getattr(state, '_r7b_graphs_ready', False)))


def require_runtime_full(info):
    eligible = info['graphs_ready'] and not info['has_prefill'] and 0 < info['actual_B'] <= info['max_capture_tokens']
    # NONE is eager execution: the lazy wrapper flushes before this prepare.
    # Only graph replays require FULL; retain the PIECEWISE rejection below.
    if str(info['graph_mode']).split('.')[-1] == 'NONE':
        return False
    if eligible:
        require_full(info['graph_mode'])
    return eligible


def non_inference_run(original, *, capture=False):
    @wraps(original)
    def call(runner, *args, **kwargs):
        state = runner.model_state
        depth = getattr(state, '_r7b_dummy_depth', 0)
        state._r7b_dummy_depth = depth + 1
        state._r7b_pending = ()
        try:
            result = original(runner, *args, **kwargs)
            if capture and not kwargs.get('profile_only', False):
                state._r7b_graphs_ready = True
            return result
        finally:
            state._r7b_pending = ()
            state._r7b_dummy_depth = depth
    return call


def single_checkpoint_config(config):
    manager = config.manager_config
    return replace(config, manager_config=replace(
        manager, params=replace(manager.params, num_speculative_blocks=0)))


def validate_config(cfg):
    if 'Qwen4' not in cfg.model_config.architecture:
        raise ValueError('Round7B requires Qwen4Exp')
    if cfg.parallel_config.tensor_parallel_size != 1 or cfg.parallel_config.pipeline_parallel_size != 1:
        raise ValueError('Round7B requires TP1/PP1')
    if cfg.cache_config.enable_prefix_caching or cfg.cache_config.use_replayssm:
        raise ValueError('Round7B requires prefix caching off and generic use_replayssm off')
    if not 1 <= cfg.num_speculative_tokens <= 8:
        raise ValueError('Round7B requires K=1..8')
    if os.environ.get('FLASHSPEC_QWEN4EXP_PLE_1BLOCK') != '1':
        raise ValueError('Round7B requires PLE_1BLOCK')
    if cfg.mamba_config.enable_stochastic_rounding:
        raise ValueError('Round7B requires deterministic FP32 state')


def load_extension():
    global _EXTENSION
    if _EXTENSION is None:
        import torch
        from torch.utils.cpp_extension import load
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('Round7B JIT requires SM120 CUDA; no CPU substitute')
        cache = Path(os.environ.get('R7B_JIT_CACHE', str(Path.home() / '.cache/flashspec-qwen4/r7b')))

        key = hashlib.sha256((torch.__version__ + str(torch.version.cuda) + source_digest()).encode()).hexdigest()[:16]
        build = cache / key
        build.mkdir(parents=True, exist_ok=True)
        os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'
        _EXTENSION = load(name='flashspec_gdn_r7b_' + key,
                          sources=[str(Path(__file__).parent / 'csrc/gdn_recoverssm_ext.cu')],
                          build_directory=str(build), extra_cflags=['-O3', '-std=c++20'],
                          extra_cuda_cflags=['-O3', '-std=c++20', '-arch=sm_120', '--use_fast_math'],
                          verbose=True)
    return _EXTENSION


def register_op():
    global _OP
    if _OP is not None:
        return _OP
    import torch
    globals()['torch'] = torch
    extension = load_extension()

    @torch.library.custom_op('flashspec_r7b::verify', mutates_args=('replay', 'out'))
    def verify(mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
               A_log: torch.Tensor, dt_bias: torch.Tensor, state_indices: torch.Tensor,
               cu_seqlens: torch.Tensor, state: torch.Tensor, replay: torch.Tensor,
               output_gate: torch.Tensor, norm_weight: torch.Tensor, out: torch.Tensor,
               scale: float, norm_eps: float, output_gate_activation: str) -> None:
        extension.verify(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
                         state, replay, output_gate, norm_weight, out, scale, norm_eps,
                         output_gate_activation)

    @verify.register_fake
    def fake(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
             state, replay, output_gate, norm_weight, out, scale, norm_eps,
             output_gate_activation):
        return None
    _OP = verify
    return verify


def upstream_modules():
    import importlib
    import sys
    import types
    import torch
    cache = Path(os.environ.get('R7B_JIT_CACHE', str(Path.home() / '.cache/flashspec-qwen4/r7b')))
    vdir = cache / 'vendored' / source_digest()[:16]
    vdir.mkdir(parents=True, exist_ok=True)

    def _materialize(name: str, source: str) -> str:
        dst = vdir / (name + '.py')
        if not dst.is_file():
            tmp = vdir / f'.{name}.{os.getpid()}.tmp'
            tmp.write_text(source, encoding='utf-8')
            os.replace(tmp, dst)
        return str(dst)

    metadata = importlib.import_module('vllm.v1.attention.backends.recoverssm_metadata')
    helper_name = 'vllm.v1.attention.backends.recoverssm_metadata_helpers'
    helper = _UPSTREAM_MODULES[helper_name]
    helper_path = _materialize(helper_name, helper)
    exec(compile(helper, helper_path, 'exec'), metadata.__dict__)
    for name, source in _UPSTREAM_MODULES.items():
        if name.endswith('_helpers'):
            continue
        if name in sys.modules and getattr(sys.modules[name], '_r7b', False):
            continue
        py_path = _materialize(name, source)
        module = types.ModuleType(name)
        module.__file__ = py_path
        module.__package__ = name.rpartition('.')[0]
        sys.modules[name] = module
        exec(compile(source, py_path, 'exec'), module.__dict__)
        module._r7b = True
    from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import GDNRecoverSSMCommitContext
    return GDNRecoverSSMCommitContext


def require_receipt(path):
    receipt = json.loads(Path(path).read_text())
    if receipt.get('source_digest') != source_digest() or receipt.get('passed') is not True:
        raise RuntimeError('Round7B strict GPU receipt missing, failed or stale')
    return receipt


def install():
    if os.environ.get('QWEN4EXP_R7B_RECOVERSSM') != '1':
        return {}
    import torch
    import vllm
    if PIN not in vllm.__version__:
        raise RuntimeError('Round7B supports only vLLM ' + PIN)
    receipt = require_receipt(os.environ['R7B_GATE_RECEIPT'])
    if receipt.get('torch') != torch.__version__ or receipt.get('reference') != vllm.__version__:
        raise RuntimeError('Round7B gate ABI differs from serving ABI')
    commit_context = upstream_modules()
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
    from vllm.v1.attention.backends.gdn_recoverssm import GDNRecoverSSMMetadataBuilder, GDNRecoverSSMAttentionBackend
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    cls = q.QwenGatedDeltaNetAttention
    if getattr(cls, '_r7b', False):
        return {'recoverssm': True}

    original_init = cls.__init__
    @wraps(original_init)
    def init(self, config, vllm_config, prefix='', **kwargs):
        validate_config(vllm_config)
        original_init(self, config, vllm_config, prefix=prefix, **kwargs)
        if (self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim) != (16, 48, 128, 128):
            raise ValueError('Round7B requires H16/HV48/K128/V128')
        if self.get_state_dtype()[1] != torch.float32 or self.norm.activation != 'sigmoid':
            raise ValueError('Round7B requires FP32 checkpoint and sigmoid gate')
        self.use_gdn_recoverssm = True
        self.enable_packed_recurrent_decode = False
    cls.__init__ = init

    get_config = cls.get_kv_cache_config
    def config(self, cfg):
        validate_config(cfg)
        result = single_checkpoint_config(get_config(self, cfg))
        spec = result.spec
        spec = replace(spec, shapes=(*spec.shapes, (48, self.num_spec + 1, 257)),
                       dtypes=(*spec.dtypes, torch.float32))
        result = replace(result, spec=spec)
        print('Round7B GDN manager=' + repr(result.manager_config), flush=True)
        return result
    cls.get_kv_cache_config = config
    cls.get_attn_backend = lambda self: GDNRecoverSSMAttentionBackend


    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
    shape_contract = Qwen4ExpForCausalLM.get_gdn_mamba_state_shape_from_config
    dtype_contract = Qwen4ExpForCausalLM.get_gdn_mamba_state_dtype_from_config
    Qwen4ExpForCausalLM.get_gdn_mamba_state_shape_from_config = classmethod(
        lambda c, cfg: (*shape_contract(cfg), (48, cfg.num_speculative_tokens + 1, 257)))
    Qwen4ExpForCausalLM.get_gdn_mamba_state_dtype_from_config = classmethod(
        lambda c, cfg: (*dtype_contract(cfg), torch.float32))

    def bind_cache(self, cache):
        from math import prod
        from vllm.utils.math_utils import round_up
        pages = cache.squeeze(dim=(1, 2))
        shapes = (*self.get_state_shape(), (48, self.num_spec + 1, 257))
        dtypes = (*self.get_state_dtype(), torch.float32)
        states, offset = [], 0
        for shape, dtype in zip(shapes, dtypes):
            size = prod(shape) * torch.empty((), dtype=dtype).element_size()
            states.append(pages[:, offset:offset+size].view(dtype).view(-1, *shape))
            offset += round_up(size, self.state_alignment)
        self.kv_cache = tuple(states)
        replay = states[2]
        print(f'Round7B records layer={self.prefix} bytes={replay.numel()*4} '
              f'cuda_peak={torch.cuda.max_memory_allocated()}', flush=True)
    cls.bind_kv_cache = bind_cache


    builder_init = GDNRecoverSSMMetadataBuilder.__init__
    def builder(self, *args, **kwargs):
        builder_init(self, *args, **kwargs)
        self.num_speculative_blocks = 0
        self.spec_state_indices_tensor = self.spec_state_indices_tensor[:, :1].contiguous()
    GDNRecoverSSMMetadataBuilder.__init__ = builder
    def get_context(self):
        fc = self.vllm_config.compilation_config.static_forward_context
        key = tuple(sorted(id(fc[name]) for name in self.layer_names))
        if key not in _COMMIT_CONTEXTS:
            raise RuntimeError('Round7B commit context must be allocated in initialize_kv_cache before capture')
        self._context = _COMMIT_CONTEXTS[key]
        return self._context
    GDNRecoverSSMMetadataBuilder._get_context = get_context

    scope = dict(q.__dict__)
    exec(compile(_CONV_FORWARD, '<r7b-conv-window>', 'exec'), scope)
    cls._forward_core_decode_spec_fused_norm = scope['_forward_core_decode_spec_fused_norm']
    def post_conv(self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata):
        n = attn_metadata.num_spec_decodes
        _OP(mixed_qkv, a, b, self.A_log, self.dt_bias,
            attn_metadata.spec_state_indices_tensor[:n, :1],
            attn_metadata.spec_query_start_loc[:n+1], self.kv_cache[1], self.kv_cache[2],
            output_gate, self.norm.weight, core_attn_out,
            self.head_k_dim**-0.5, self.layer_norm_epsilon, self.norm.activation)
    cls._forward_core_decode_spec_post_conv_fused_norm = post_conv


    original_forward = cls._forward_core_fused_norm
    def forward(self, mixed_qkv, b, a, output_gate, core_attn_out):
        global _MIXED_PREFILL_LOGGED
        fc = q.get_forward_context()
        m = fc.attn_metadata.get(self.prefix) if isinstance(fc.attn_metadata, dict) else None
        if m is None or m.num_spec_decodes == 0:
            return original_forward(self, mixed_qkv, b, a, output_gate, core_attn_out)
        if m.num_prefills == 0 and m.num_decodes == 0:
            return self._forward_core_decode_spec_fused_norm(mixed_qkv, b, a, output_gate, core_attn_out, m)
        if m.num_decodes:
            raise RuntimeError('Round7B builder must classify every decode row as spec')
        if not _MIXED_PREFILL_LOGGED:
            print('Round7B mixed_prefill single_checkpoint=1', flush=True)
            _MIXED_PREFILL_LOGGED = True
        si, ni = m.spec_token_indx, m.non_spec_token_indx
        if si is None or ni is None:
            raise RuntimeError('Round7B mixed token mappings missing')
        sm = replace(m, num_prefills=0, num_prefill_tokens=0, num_actual_tokens=m.num_spec_decode_tokens)
        out_s = torch.empty((si.numel(), *core_attn_out.shape[1:]), device=core_attn_out.device, dtype=core_attn_out.dtype)
        self._forward_core_decode_spec_fused_norm(mixed_qkv[si], b[si], a[si], output_gate[si], out_s, sm)
        pm = replace(m, num_spec_decodes=0, num_spec_decode_tokens=0,
                     num_actual_tokens=m.num_prefill_tokens, spec_sequence_masks=None,
                     spec_sequence_masks_cpu=None, spec_token_indx=None,
                     non_spec_token_indx=None, spec_state_indices_tensor=None)
        out_p = torch.empty((ni.numel(), *core_attn_out.shape[1:]), device=core_attn_out.device, dtype=core_attn_out.dtype)
        prior = fc.attn_metadata[self.prefix]
        fc.attn_metadata[self.prefix] = pm
        try:
            original_forward(self, mixed_qkv[ni], b[ni], a[ni], output_gate[ni], out_p)
        finally:
            fc.attn_metadata[self.prefix] = prior
        core_attn_out.index_copy_(0, si, out_s)
        core_attn_out.index_copy_(0, ni, out_p)
    cls._forward_core_fused_norm = forward

    initialize_cache = mh.MambaHybridModelState.initialize_kv_cache
    def initialize_kv_cache(self, kv_cache_config, block_tables):
        self._r7b_graphs_ready = False

        register_op()
        fc = self.vllm_config.compilation_config.static_forward_context
        groups, ple_groups, managers = [], [], []
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            count = group.manager_cls.max_num_blocks_per_req(
                group.manager_config, group.block_size, group.dcp_sharded,
                self.vllm_config, 1024)
            managers.append(dict(group=gid, manager=group.manager_cls.__name__,
                params=repr(group.manager_config.params), block_size=group.block_size,
                short_request_blocks=count, page_bytes=group.page_size_bytes))
            names = group.layer_names
            gdn = [name for name in names if isinstance(fc.get(name), cls)]
            if gdn:
                if len(gdn) != 6:
                    raise RuntimeError(f'Round7B expected six layers per GDN group: {gdn}')
                if count != 1:
                    raise RuntimeError(f'Round7B GDN group {gid} needs one checkpoint, got {count}')
                groups.append(dict(group=gid, layers=gdn, blocks_per_request=count))
            ple = [name for name in names if isinstance(fc.get(name), Qwen4ExpPLELayer)]
            if ple:
                if count != 1:
                    raise RuntimeError(f'Round7B PLE group {gid} needs one block, got {count}')
                ple_groups.append(dict(group=gid, layers=ple, blocks_per_request=count))
        if len(groups) != 6:
            raise RuntimeError(f'Round7B expected six GDN groups, got {len(groups)}')
        if not ple_groups:
            raise RuntimeError('Round7B PLE group missing')
        result = initialize_cache(self, kv_cache_config, block_tables)


        _COMMIT_CONTEXTS.clear()
        for group in groups:
            layers = [fc[name] for name in group['layers']]
            key = tuple(sorted(id(layer) for layer in layers))
            _COMMIT_CONTEXTS[key] = commit_context.create(
                layers, spec_query_len=self.vllm_config.num_speculative_tokens + 1,
                max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs)
        self._r7b_pending = ()
        print('Round7B topology=' + json.dumps(dict(groups=groups,
              physical_blocks=kv_cache_config.num_blocks, ple_groups=ple_groups,
              gdn_blocks_per_request=6,
              gdn_released_blocks=6 * self.vllm_config.num_speculative_tokens,
              managers=managers, short_request_max_tokens=1024,
              graph_policy=str(self.vllm_config.compilation_config.cudagraph_mode))), flush=True)
        return result
    mh.MambaHybridModelState.initialize_kv_cache = initialize_kv_cache
    remove_request = mh.MambaHybridModelState.remove_request
    def remove(self, *args, **kwargs):
        if getattr(self, '_r7b_pending', None):
            raise RuntimeError('Round7B slot release before commit')
        return remove_request(self, *args, **kwargs)
    mh.MambaHybridModelState.remove_request = remove

    prepare = mh.MambaHybridModelState.prepare_attn
    postprocess = mh.MambaHybridModelState.postprocess_state
    def prepare_attn(self, *args, **kwargs):
        mode = kwargs.get('cudagraph_mode', args[1] if len(args) > 1 else None)
        capture = kwargs.get('for_capture', args[6] if len(args) > 6 else False)
        dummy = bool(getattr(self, '_r7b_dummy_depth', 0))
        real_step = not (capture or dummy)
        if not real_step:
            self._r7b_pending = ()
        if real_step and getattr(self, '_r7b_pending', None):
            raise RuntimeError('Round7B previous verify uncommitted before next prepare/slot reuse')
        info = None
        if real_step:
            batch = kwargs.get('input_batch', args[0] if args else None)
            info = runtime_batch_info(self, batch, mode)
            require_runtime_full(info)
        metadata = prepare(self, *args, **kwargs)
        if info is not None and os.environ.get('R7B_TELEMETRY') == '1':
            print('Round7B batch=' + json.dumps(info), flush=True)
        contexts = {}
        from vllm.v1.attention.backends.gdn_recoverssm import GDNRecoverSSMMetadata
        for m in metadata.values():
            if isinstance(m, GDNRecoverSSMMetadata) and m.recoverssm_commit is not None:
                contexts[id(m.recoverssm_context)] = m
        if real_step:
            self._r7b_pending = tuple(contexts.values())
        return metadata
    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        pending = getattr(self, '_r7b_pending', ())
        if pending and isinstance(num_sampled, int):
            raise RuntimeError('Round7B spec commit needs actual per-request accepted counts')
        for m in pending:
            m.commit_recoverssm_state(num_sampled)
        self._r7b_pending = ()


        return postprocess(self, idx_mapping, num_sampled, num_computed_tokens)
    mh.MambaHybridModelState.prepare_attn = prepare_attn
    mh.MambaHybridModelState.postprocess_state = postprocess_state
    GPUModelRunner._dummy_run = non_inference_run(GPUModelRunner._dummy_run)
    GPUModelRunner.capture_model = non_inference_run(GPUModelRunner.capture_model, capture=True)
    cls._r7b = True
    return {'recoverssm': True, 'capacity': capacity()}
