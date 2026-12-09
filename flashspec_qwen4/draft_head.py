# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
import logging
import os
from functools import wraps

logger = logging.getLogger(__name__)


def draft_quantization():
    mode = os.environ.get('QWEN4EXP_DRAFT_LM_HEAD_QUANT', 'bf16')
    if mode not in ('bf16', 'fp8'):
        raise ValueError(f'Invalid QWEN4EXP_DRAFT_LM_HEAD_QUANT: {mode}')
    return mode


def bind_private_head(draft, target_head, mode, copy_head, memory_allocated):
    if mode == 'bf16':
        return draft
    if mode not in ('fp8',):
        raise ValueError(mode)
    if draft.lm_head is not target_head:
        raise ValueError('DFlash2 must share the target head before private quantization')
    weight, method = target_head.weight, target_head.quant_method
    version = None if weight.is_inference() else weight._version
    before = memory_allocated()
    old_draft_id = id(draft.lm_head)
    private = copy_head(target_head, mode)
    assert private is not target_head
    assert target_head.weight is weight and target_head.quant_method is method
    assert (None if weight.is_inference() else weight._version) == version
    draft.lm_head = private
    logger.info('Round4 draft head mode=%s target_id_before=%s target_id_after=%s '
                'draft_id_before=%s draft_id_after=%s memory_delta_bytes=%s '
                'target_dtype=%s target_quant_method=%s draft_dtype=%s draft_quant_method=%s',
                mode, id(target_head), id(target_head), old_draft_id, id(private),
                memory_allocated() - before, weight.dtype, type(method).__name__,
                getattr(getattr(private, 'weight', None), 'dtype', None),
                type(private.quant_method).__name__)
    return draft


def install():
    mode = draft_quantization()
    if mode == 'bf16':
        return {'round4_private_head': False}

    from vllm.v1.worker.gpu.spec_decode.dflash import speculator, utils
    if getattr(speculator.load_dflash_model, '_flashspec_r4', False):
        return {'round4_private_head': False}
    original = speculator.load_dflash_model

    @wraps(original)
    def load(target_model, vllm_config):
        import torch
        from vllm.model_executor.layers.quantization.online.lm_head import quantized_lm_head_copy
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
        language = target_model.get_language_model() if hasattr(target_model, 'get_language_model') else target_model
        head = get_target_lm_head(target_model, language)
        draft = original(target_model, vllm_config)

        result = bind_private_head(draft, head, draft_quantization(), quantized_lm_head_copy,
                                   lambda: torch.cuda.memory_allocated(head.weight.device))
        assert get_target_lm_head(target_model, language) is head
        return result

    load._flashspec_r4 = True
    speculator.load_dflash_model = utils.load_dflash_model = load
    return {'round4_private_head': True}
