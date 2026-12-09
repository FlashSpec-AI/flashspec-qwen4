# SPDX-License-Identifier: Apache-2.0
"""CPU-safe Gate 0 and process-local FP8 overlay. Never edits installed sources."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

MODEL = 'Qwen/Qwen4-35B-A3B-FP8'
BACKENDS = ('triton', 'humming')
FORBIDDEN = ('requant_weight_ue8m0_inplace', 'fp8moebackend.deepgemm',
             'fp8moebackend.batched_deepgemm')


def validate(env=None, backend='triton', log=''):
    env = os.environ if env is None else env
    if env.get('VLLM_USE_DEEP_GEMM') != '0':
        raise ValueError('VLLM_USE_DEEP_GEMM must explicitly equal 0')
    if env.get('VLLM_MOE_USE_DEEP_GEMM','0') != '0':
        raise ValueError('VLLM_MOE_USE_DEEP_GEMM must equal 0')
    if backend.lower() not in BACKENDS:
        raise ValueError(f'forbidden FP8 moe backend: {backend}')
    for key in ('Q35_DET', 'Q35_EXT_ROUTE'):
        if env.get(key, '0') != '0':
            raise ValueError(f'{key} is not supported by the official FP8 profile')
    if any(word in log.lower() for word in FORBIDDEN):
        raise ValueError('forbidden UE8M0/DeepGEMM path observed')
    return True


def configuration(stack=False, backend='triton', offload=True):
    on = str(int(stack))
    env = dict(VLLM_USE_DEEP_GEMM='0', VLLM_MOE_USE_DEEP_GEMM='0', VLLM_HUMMING_USE_F16_ACCUM='0',
               Q35_DET='0', Q35_EXT_ROUTE='0', Q35_RADIX_AUX_CAPTURE='sglang',
               QWEN35_R5=on, Q35_RECOVER=on, Q35_LAZY=on, Q35_HC=on,
               Q35_BUCKET=on, Q35_R7_UNLOCK_AV_CAP=on,
               Q35_R5_PARTIAL_PREFILL_FLUSH=on, Q35_R5_SPARSE_VERIFY=on,
               Q35_R5D_BREAKABLE=on, VLLM_USE_BREAKABLE_CUDAGRAPH=on,
               Q35_R6_FAST_TOPK_TOPP='0', Q35_R6_SM120_SKINNY_BF16='0',
               QWEN4EXP_B12X_RETAIN='0', QWEN4EXP_SM120_SKINNY_GEMM='0',
               QWEN4EXP_DRAFT_BODY_QUANT='fp8_all' if stack else 'bf16',
               QWEN4EXP_DRAFT_LM_HEAD_QUANT='fp8' if stack else 'bf16',
               VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD='4096',
               VLLM_DISABLE_COMPILE_CACHE='1', VLLM_USE_V2_MODEL_RUNNER='1',
               Q35_FP8_BACKEND=backend, Q35_FP8_STACK=on,
               Q35_R4_COALESCE=on, Q35_R4_QUIET=on, Q35_R4_SINGLE_BYPASS=on,
               Q35_R4_CALIBRATE_AV=on, Q35_R4_BATCH_FLUSH='0',
               Q35_CANDIDATE_TEST='1', Q35_R7_MAX_LOGITS_MIB='4096')
    args = ['--quantization', 'fp8', '--moe-backend', backend,
            '--mamba-ssm-cache-dtype', 'float32', '--kv-cache-dtype', 'fp8',
            '--engram-config', json.dumps(dict(cpu_offload=offload, disk_offload=False,
                                              dp_shared_memory=False))]
    return env, args


def quantization_route(data):
    q = data.get('quantization_config', {})
    if q.get('quant_method') != 'fp8' or q.get('weight_block_size') != [128, 128]:
        raise ValueError('official serialized fp8 block [128,128] required')
    return 'fp8'



def install():
    validate(backend=os.environ['Q35_FP8_BACKEND'])
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    def forbidden(*args, **kwargs):
        raise RuntimeError('UE8M0 requantization forbidden')
    fp8_utils.requant_weight_ue8m0_inplace = forbidden
    from . import (gdn_projection, scheduling, verification, graphs, av_limits,
                   bf16_gemm, shared_gate, sampler, hc_pad, streamk,
                   moe_route, conv_small, async_commit, moe_epilogue, humming_c1,
                   cutlass_streamk, ple_green_ctx, hc_vec128, moe_tail, balanced_humming)
    gdn_projection.prepare()
    scheduling.install()
    verification.install()
    graphs.install()
    av_limits.install()
    gdn_projection.install()
    bf16_gemm.install()
    shared_gate.install()
    sampler.install_fast_sampler()
    hc_pad.install_hc_pad264()
    streamk.install_streamk()
    cutlass_streamk.install()
    hc_vec128.install()
    moe_route.install()
    conv_small.install()
    async_commit.install()
    ple_green_ctx.install()
    moe_epilogue.install()
    humming_c1.install()
    moe_tail.install()
    balanced_humming.install()
