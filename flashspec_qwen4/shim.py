# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
import argparse
import copy
import json
import math
import os
import re
import types
import urllib.request
from dataclasses import replace
from functools import wraps
from pathlib import Path

PIN = "bf151b7eb"
TAPS = [19, 23, 27, 31, 35]
SHAPE = {
    "hidden_size": 2048,
    "hc_lowrank": 256,
    "num_hidden_layers": 40,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "linear_num_value_heads": 32,
    "linear_num_key_heads": 16,
}
_INSTALLED = False


def normalize_target(data):
    data = copy.deepcopy(data)
    if data.get("model_type") == "qwen4_moe":
        data["model_type"] = "qwen4_exp"
        for section in ("text", "vision"):
            if section + "_config" in data:
                data[section + "_config"]["model_type"] = "qwen4_exp_" + section
    return data


def validate_target(data):
    text = data.get("text_config", data)
    for key, expected in SHAPE.items():
        if text.get(key) != expected:
            raise ValueError(f"Qwen4-35B shape mismatch {key}: {text.get(key)} != {expected}")
    if text.get("mamba_ssm_dtype", "float32") != "float32":
        raise ValueError("FP32 GDN state required")
    return text


def validate_draft(data):
    dc = data["dflash_config"]
    if (
        data["hidden_size"] != 2048
        or dc["target_layer_ids"] != TAPS
        or data.get("is_causal") is not True
        or dc["block_size"] != 8
        or dc["mask_token_id"] != 248077
    ):
        raise ValueError("incompatible RadixArk DFlash2 export")

    if dc.get("num_target_layers") not in (None, 5):
        raise ValueError("inconsistent target tap count")
    return tuple(i + 1 for i in dc["target_layer_ids"])


def specforge_key(name):
    return name.removeprefix("model.") if not name.startswith("lm_head.") else name


def quantization_route(data):
    q=data.get("quantization_config", {})
    if q.get("quant_method")!="fp8" or q.get("weight_block_size")!=[128,128]:
        raise ValueError("official blockwise FP8 checkpoint required")
    return "fp8"


def register_aliases(auto, registry, exp, text, vision):
    class Moe(exp):
        model_type = "qwen4_moe"

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            return exp.from_dict(normalize_target(config_dict), **kwargs)

    class MoeText(text):
        model_type = "qwen4_moe_text"

    class MoeVision(vision):
        model_type = "qwen4_moe_vision"

    for cls in (Moe, MoeText, MoeVision):
        auto.register(cls.model_type, cls, exist_ok=True)
    for arch in ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"):
        implementation = arch.replace("Qwen4Moe", "Qwen4Exp")
        registry.register_model(arch, "vllm.models.qwen4_exp:" + implementation)


def install_native_chat(hf):
    original = hf.safe_apply_chat_template
    if getattr(original, "_qwen35", False):
        return

    def is_qwen(config):
        return "Qwen4MoeForConditionalGeneration" in config.hf_config.architectures

    @wraps(original)
    def apply(
        model_config,
        tokenizer,
        conversation,
        *,
        tools=None,
        chat_template=None,
        tokenize=True,
        **kwargs,
    ):
        if not is_qwen(model_config):
            return original(
                model_config,
                tokenizer,
                conversation,
                tools=tools,
                chat_template=chat_template,
                tokenize=tokenize,
                **kwargs,
            )
        if chat_template or kwargs.pop("continue_final_message", False):
            raise ValueError("Qwen4 native encoding forbids Jinja/continuation overrides")
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        kwargs.pop("return_dict", None)


        kwargs.pop("cohere_format", None)
        return tokenizer.apply_chat_template(
            conversation, tools=tools, tokenize=tokenize, return_dict=False, **kwargs
        )

    apply._qwen35 = True
    hf.safe_apply_chat_template = apply
    content_format = hf.HfRenderer._resolve_content_format

    def resolve(self, params):
        return "string" if is_qwen(self.model_config) else content_format(self, params)

    hf.HfRenderer._resolve_content_format = resolve


def install_aux_capture(patches=None):
    if patches is None:
        from flashspec_qwen4 import compat as patches
    return {
        "aux": patches._patch_qwen4_eagle3_aux_capture(),
        "hc_guard": patches._patch_speculator_hc_and_mtp_guard(),
    }


def install_radix_hc_capture(model_cls, lm_cls):
    if getattr(model_cls, "_q35_radix_capture", False):
        return
    init, forward = model_cls.__init__, model_cls.forward
    set_aux = lm_cls.set_aux_hidden_state_layers
    aux_ids = tuple(i + 1 for i in TAPS)

    def eligible(model):
        return (
            model.config.hidden_size == 2048
            and model.config.num_hidden_layers == 40
            and tuple(model.aux_hidden_state_layers) == aux_ids
        )

    @wraps(init)
    def create(self, *args, **kwargs):
        init(self, *args, **kwargs)
        cfg = kwargs.get("vllm_config") if "vllm_config" in kwargs else args[0]
        self._q35_aux_max_tokens = cfg.scheduler_config.max_num_batched_tokens

    @wraps(set_aux)
    def layers(self, ids):
        set_aux(self, ids)
        model = self.model
        if not eligible(model):
            return
        mode = os.environ.get("Q35_RADIX_AUX_CAPTURE", "sglang")
        if mode == "legacy_mean":
            return
        if mode != "sglang":
            raise ValueError("Q35_RADIX_AUX_CAPTURE must be sglang or legacy_mean")
        if model.use_hc_sequence_parallel:
            raise ValueError("Q35 Radix aux capture requires HC sequence parallel off")
        if hasattr(model, "_q35_radix_buffers"):
            return


        model._q35_radix_buffers = []
        model._q35_radix_recording = False
        for idx in aux_ids:
            mixer = model.layers[idx].attn_hyper_connection
            buffer = mixer.hc_norm.weight.new_empty(model._q35_aux_max_tokens, 2048)
            original = mixer._up_gate_mix

            def mix(self, *a, _original=original, _buffer=buffer, **kw):
                result = _original(*a, **kw)
                if model._q35_radix_recording:
                    _buffer[: result.shape[0]].copy_(result)
                return result

            mixer._up_gate_mix = types.MethodType(mix, mixer)
            model._q35_radix_buffers.append(buffer)
        print(
            "Q35 Radix aux: layer_inputs=" + str(aux_ids) + " source=post_attn_hc_mix", flush=True
        )

    @wraps(forward)
    def run(self, *args, **kwargs):
        if not eligible(self) or not hasattr(self, "_q35_radix_buffers"):
            return forward(self, *args, **kwargs)
        ids = self.aux_hidden_state_layers


        self.aux_hidden_state_layers = ()
        self._q35_radix_recording = True
        try:
            hidden = forward(self, *args, **kwargs)
        finally:
            self.aux_hidden_state_layers = ids
            self._q35_radix_recording = False
        return hidden, [b[: hidden.shape[0]] for b in self._q35_radix_buffers]

    model_cls.__init__, model_cls.forward = create, run
    lm_cls.set_aux_hidden_state_layers = layers
    model_cls._q35_radix_capture = True


def install_qsa_alignment(backend, raw_cache, current_config, layers, multiple_of):
    if getattr(backend, "_qwen35_alignment", False):
        return
    original = backend.get_supported_kernel_block_sizes

    def sizes(cls, kv_cache_spec=None):
        cfg = current_config()
        if kv_cache_spec is not None or cfg is None:
            return original(kv_cache_spec)
        rings = [
            math.ceil((c.compress_ratio + cfg.num_speculative_tokens) / c.compress_ratio)
            * c.compress_ratio
            for c in layers(cfg, raw_cache).values()
        ]
        return [multiple_of(math.lcm(*rings))] if rings else original(kv_cache_spec)

    backend.get_supported_kernel_block_sizes = classmethod(sizes)
    backend._qwen35_alignment = True


def draft_uses_packed_layout(cfg):


    layout = getattr(cfg.cache_config, "kv_cache_layout", None) or os.environ.get(
        "VLLM_KV_CACHE_LAYOUT"
    )
    if layout is not None:
        return layout in ("BLNHC", "BLHNC", "BHLNC")
    hf = getattr(getattr(cfg, "model_config", None), "hf_config", None)
    return getattr(hf, "model_type", None) in ("qwen4_exp", "qwen4_moe")


def install_draft_swa_packing(attention):
    original = attention.get_kv_cache_config
    if getattr(original, "_qwen35_swa_packing", False):
        return

    @wraps(original)
    def config(self, cfg):
        result = original(self, cfg)
        if (
            result is not None
            and self.is_draft_layer
            and self.sliding_window is not None
            and draft_uses_packed_layout(cfg)
        ):
            primary = cfg.cache_config.block_size
            if primary % result.spec.block_size:
                raise ValueError("Qwen35 packed draft SWA block must divide primary block")
            result = replace(result, spec=replace(result.spec, block_size=primary))
        return result

    config._qwen35_swa_packing = True
    attention.get_kv_cache_config = config


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    import vllm
    from transformers import AutoConfig, Qwen4ExpConfig, Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from vllm.model_executor.models import ModelRegistry

    if PIN not in vllm.__version__:
        raise RuntimeError("shim requires vllm@bf151b7eb")
    register_aliases(
        AutoConfig, ModelRegistry, Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
    )
    from vllm.config.engram import _NGRAM_LAYER_FIELDS

    _NGRAM_LAYER_FIELDS.update(
        {
            "Qwen4MoeForConditionalGeneration": "ple_layer_ids",
            "Qwen4MoeForCausalLM": "ple_layer_ids",
        }
    )
    from vllm.renderers import hf

    install_native_chat(hf)
    install_aux_capture()
    from vllm.models.qwen4_exp.nvidia import model as q4_model

    install_radix_hc_capture(q4_model.Qwen4ExpModel, q4_model.Qwen4ExpForCausalLM)
    from vllm.config import get_current_vllm_config_or_none, get_layers_from_vllm_config
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerBackend, QSARawKeyCache
    from vllm.v1.attention.backend import MultipleOf

    install_qsa_alignment(
        QSAIndexerBackend,
        QSARawKeyCache,
        get_current_vllm_config_or_none,
        get_layers_from_vllm_config,
        MultipleOf,
    )
    from vllm.model_executor.layers.attention import Attention

    install_draft_swa_packing(Attention)


    if os.environ.get("QWEN35_R5") == "1":
        from flashspec_qwen4 import draft_head, draft_body

        os.environ["QWEN4EXP_DRAFT_LM_HEAD_QUANT"] = "fp8"
        os.environ["QWEN4EXP_DRAFT_BODY_QUANT"] = "fp8_all"
        draft_head.install()
        draft_body.install()
    _INSTALLED = True
    print(
        "Qwen35 shim installed: FP32 GDN; native causal DFlash2; skinny=stock_shape_fallback",
        flush=True,
    )


