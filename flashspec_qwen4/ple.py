# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import os
from dataclasses import replace
from functools import wraps


def fast_component(name):
    return enabled('FLASHSPEC_QWEN4EXP_FAST_AV') and os.environ.get(
        'FLASHSPEC_QWEN4EXP_' + name, '1') == '1'


def single_uniform_shape(num_reqs, num_tokens, query_len):


    return num_reqs == 1 and num_tokens == query_len and query_len > 0


def install_ple_one_block():
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    cls = Qwen4ExpPLELayer
    if getattr(cls, '_flashspec_one_block', False):
        return False
    original = cls.get_kv_cache_config

    @wraps(original)
    def get_config(layer, cfg):
        config = original(layer, cfg)
        if not cfg.cache_config.enable_prefix_caching and cfg.num_speculative_tokens > 0:


            manager = config.manager_config
            config = replace(config, manager_config=replace(
                manager, params=replace(manager.params, num_speculative_blocks=0)))
        return config

    cls.get_kv_cache_config = get_config
    cls._flashspec_one_block = True
    return True


def enabled(name):
    return os.environ.get(name, "0") == "1"
