# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
from functools import wraps
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace


def ring_capacity(k, ratio=4):
    if k < 0 or ratio < 1:
        raise ValueError("invalid QSA span")
    return 1 << (ratio + k - 1).bit_length()


def patch_qsa():


    from . import compat


    import_module("vllm.models.qwen4_exp.nvidia.model")
    compat._patch_qsa_ring_and_varlen()
    from vllm.config import get_current_vllm_config_or_none, get_layers_from_vllm_config
    from vllm.models.qwen4_exp.common import qsa_indexer as q
    from vllm.v1.attention.backend import AttentionBackend, MultipleOf
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    q._QSAIndexerCache.get_block_size_alignment = lambda self, cfg: self.compress_ratio
    q.QSARawKeyCache.get_block_size_alignment = lambda self, cfg: ring_capacity(
        cfg.num_speculative_tokens, self.compress_ratio
    )

    def config(self, cfg):
        capacity = self.get_block_size_alignment(cfg)
        if self.cache_config.block_size % capacity:
            raise ValueError(
                f"R18 effective page {self.cache_config.block_size} not divisible by ring {capacity}"
            )
        return CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=capacity,
                num_kv_heads=1,
                head_size=self.head_size,
                head_size_v=0,
                dtype=self.dtype,
            )
        )

    def sizes(cls, kv_cache_spec=None):
        cfg = get_current_vllm_config_or_none()
        if kv_cache_spec is not None or cfg is None:
            return AttentionBackend.get_supported_kernel_block_sizes(kv_cache_spec)
        caches = get_layers_from_vllm_config(cfg, q._QSAIndexerCache)
        return [MultipleOf(math.lcm(*(c.get_block_size_alignment(cfg) for c in caches.values())))]

    q.QSARawKeyCache.get_kv_cache_config = config
    q.QSAIndexerBackend.get_supported_kernel_block_sizes = classmethod(sizes)


def longk_dummy_prepare(original):

    @wraps(original)
    def prepare(state, input_batch, *args, **kwargs):
        if not getattr(state, "_r7b_dummy_depth", 0):
            return original(state, input_batch, *args, **kwargs)
        p = state.vllm_config.num_speculative_tokens + 1
        oversized = (~input_batch.is_prefilling_np) & (input_batch.num_scheduled_tokens > p)
        if not oversized.any():
            return original(state, input_batch, *args, **kwargs)
        mode = kwargs.get("cudagraph_mode", args[0] if args else None)
        if str(mode).split(".")[-1] == "FULL":
            raise RuntimeError("R18 oversized dummy cannot replay a FULL spec graph")
        previous_mask, previous_has_prefill = input_batch.is_prefilling_np, input_batch.has_prefill
        input_batch.is_prefilling_np = previous_mask | oversized
        input_batch.has_prefill = True
        if not getattr(state, "_r18_tail_logged", False):
            print(
                "R18 dummy tail uses prefill: "
                + json.dumps(
                    {
                        "P": p,
                        "query_lengths": input_batch.num_scheduled_tokens.tolist(),
                        "graph_mode": str(mode),
                    }
                ),
                flush=True,
            )
            state._r18_tail_logged = True
        try:
            return original(state, input_batch, *args, **kwargs)
        finally:
            input_batch.is_prefilling_np = previous_mask
            input_batch.has_prefill = previous_has_prefill

    return prepare


