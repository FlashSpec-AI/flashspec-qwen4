# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False


def resolve_qsa_ring_capacity(
    compress_ratio: int,
    num_speculative_tokens: int,
    block_size: int,
) -> int:
    if compress_ratio <= 0 or block_size <= 0:
        raise ValueError("compress_ratio and block_size must be positive")
    if block_size % compress_ratio != 0:
        raise ValueError(
            f"block_size ({block_size}) must be divisible by compress_ratio ({compress_ratio})"
        )
    span = compress_ratio + max(0, int(num_speculative_tokens))
    cap = ((span + compress_ratio - 1) // compress_ratio) * compress_ratio
    while cap <= block_size:
        if block_size % cap == 0:
            return cap
        cap += compress_ratio
    raise ValueError(
        f"No QSA ring capacity in [{span}, {block_size}] is a multiple of "
        f"{compress_ratio} and divides block_size={block_size}. Increase --block-size."
    )


def collapse_hc_streams_mean(
    hidden_states: Any,
    hc_count: int,
    hidden_size: int,
) -> Any:
    if hidden_states.shape[-1] != hc_count * hidden_size:
        raise ValueError(
            f"Expected last dim {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
        )
    return hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)


def should_use_varlen_qsa_decode(
    *,
    num_decodes: int,
    decode_query_len: int,
    num_decode_tokens: int,
    adaptive_verification_enabled: bool,
) -> bool:
    if num_decode_tokens <= 0:
        return False
    if adaptive_verification_enabled:

        return True
    if decode_query_len <= 0:
        return True
    return num_decodes * decode_query_len != num_decode_tokens


def compute_varlen_qsa_overrides(
    *,
    block_table: Any,
    query_start_loc: Any,
    compressed_key_cache_page_size: int,
    compress_ratio: int,
    current_max_seq_len: int,
) -> tuple[Any, int]:
    num_reqs = int(query_start_loc.shape[0]) - 1
    aligned_bt = block_table[:num_reqs] if int(block_table.shape[0]) != num_reqs else block_table
    max_columns = int(aligned_bt.shape[1]) * int(compressed_key_cache_page_size)
    full_max_seq_len = max(int(current_max_seq_len), max_columns * int(compress_ratio))
    return aligned_bt, full_max_seq_len


def _patch_qwen4_config() -> bool:
    from vllm.model_executor.models import config as model_cfg

    cls = getattr(model_cfg, "Qwen4ExpForConditionalGenerationConfig", None)
    if cls is None or getattr(cls, "_flashspec_dflash_patched", False):
        return False

    orig_verify = cls.verify_and_update_config

    @staticmethod
    def _patched_verify(vllm_config: Any) -> None:
        spec_config = vllm_config.speculative_config
        saved_method = None
        if spec_config is not None and spec_config.method in ("dflash", "dspark"):
            saved_method = spec_config.method
            spec_config.method = "mtp"
        try:
            orig_verify(vllm_config)
        finally:
            if saved_method is not None and spec_config is not None:
                spec_config.method = saved_method

    cls.verify_and_update_config = _patched_verify
    cls._flashspec_dflash_patched = True
    return True


def _patch_qwen4_eagle3_aux_capture() -> bool:
    from itertools import islice
    import torch
    from vllm.distributed import get_pp_group
    from vllm.forward_context import get_forward_context, is_forward_context_available
    import vllm.envs as envs
    from vllm.models.qwen4_exp.nvidia import model as q4_mod

    model_cls = getattr(q4_mod, "Qwen4ExpModel", None)
    lm_cls = getattr(q4_mod, "Qwen4ExpForCausalLM", None)
    if model_cls is None or lm_cls is None:
        return False
    if getattr(model_cls, "_flashspec_aux_patched", False):
        return False

    orig_model_init = model_cls.__init__
    orig_model_forward = model_cls.forward

    def _patched_model_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_model_init(self, *args, **kwargs)
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def _patched_model_forward(
        self: Any,
        input_ids: Any,
        positions: Any,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
        query_start_loc: Any = None,
        ngram_context: Any = None,
        deepstack_input_embeds: Any = None,
    ) -> Any:
        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        if not aux_layers:
            return orig_model_forward(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = q4_mod.sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = q4_mod.sp_shard(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []
        aux_set = set(aux_layers)

        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )

        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = q4_mod.sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed


            if (layer_idx + 1) in aux_set:
                if block_output is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                aux_h = collapse_hc_streams_mean(
                    hidden_states, self.config.hc_count, self.config.hidden_size
                )
                if self.use_hc_sequence_parallel:
                    aux_h = q4_mod.sp_all_gather(aux_h)[:full_num_tokens]
                aux_hidden_states.append(aux_h)

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return q4_mod.IntermediateTensors({"hidden_states": hidden_states})

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            sample_hidden_states = q4_mod.sp_all_gather(sample_hidden_states)[
                :full_num_tokens
            ]
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states, aux_hidden_states

    model_cls.__init__ = _patched_model_init
    model_cls.forward = _patched_model_forward
    model_cls._flashspec_aux_patched = True


    def _lm_set_aux(self: Any, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = tuple(int(x) for x in layers)

    def _lm_default_aux(self: Any) -> tuple[int, ...]:
        n = int(self.config.num_hidden_layers)
        return (2, n // 2, n - 3)

    lm_cls.has_own_lm_head = False
    lm_cls.has_own_embed_tokens = False
    lm_cls.supports_eagle3 = True
    lm_cls.set_aux_hidden_state_layers = _lm_set_aux
    lm_cls.get_eagle3_default_aux_hidden_state_layers = _lm_default_aux
    lm_cls.get_eagle3_aux_hidden_state_layers = _lm_default_aux

    vl_cls = getattr(q4_mod, "Qwen4ExpForConditionalGeneration", None)
    if vl_cls is not None:
        def _vl_set_aux(self: Any, layers: tuple[int, ...]) -> None:
            self.language_model.set_aux_hidden_state_layers(layers)

        def _vl_default_aux(self: Any) -> tuple[int, ...]:
            return self.language_model.get_eagle3_default_aux_hidden_state_layers()

        vl_cls.has_own_lm_head = False
        vl_cls.has_own_embed_tokens = False
        vl_cls.supports_eagle3 = True
        vl_cls.set_aux_hidden_state_layers = _vl_set_aux
        vl_cls.get_eagle3_default_aux_hidden_state_layers = _vl_default_aux
        vl_cls.get_eagle3_aux_hidden_state_layers = _vl_default_aux

    return True


def _patch_qsa_ring_and_varlen() -> bool:
    import torch
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
    from vllm.models.qwen4_exp.common import qsa as common_qsa
    from vllm.models.qwen4_exp.common import qsa_indexer as common_qsa_idx
    from vllm.models.qwen4_exp.nvidia import qsa as nv_qsa
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as nv_qsa_idx

    if getattr(common_qsa_idx.QSAIndexerMetadataBuilder, "_flashspec_varlen_patched", False):
        return False


    def _patched_ring_kv_config(self: Any, vllm_config: Any) -> Any:
        capacity = resolve_qsa_ring_capacity(
            self.compress_ratio,
            vllm_config.num_speculative_tokens,
            self.cache_config.block_size,
        )
        spec = AttentionSpec(
            block_size=capacity,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
        )
        return CircularBufferManager.layer_config(spec)

    common_qsa_idx.QSARawKeyCache.get_kv_cache_config = _patched_ring_kv_config


    common_qsa_idx.QSAIndexerBackend.supports_device_cpu_query_lens_mismatch = classmethod(
        lambda cls: True
    )
    nv_qsa.Qwen4ExpQSABackend.supports_device_cpu_query_lens_mismatch = classmethod(
        lambda cls: True
    )
    common_qsa.Qwen4ExpQSAMetadataBuilder._cudagraph_support = AttentionCGSupport.ALWAYS
    common_qsa_idx.QSAIndexerMetadataBuilder._cudagraph_support = AttentionCGSupport.ALWAYS


    builder_cls = common_qsa_idx.QSAIndexerMetadataBuilder

    def _patched_indexer_build(
        self: Any,
        common_prefix_len: int,
        common_attn_metadata: Any,
        fast_build: bool = False,
    ) -> Any:
        del common_prefix_len, fast_build
        num_tokens = common_attn_metadata.num_actual_tokens
        decode_threshold = self.reorder_batch_threshold
        assert decode_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=decode_threshold,
                require_uniform=False,
            )
        )
        spec_cfg = getattr(self.vllm_config, "speculative_config", None)
        av_on = bool(spec_cfg and getattr(spec_cfg, "enable_adaptive_verification", False))
        decode_query_len = 0
        from .ple import fast_component, single_uniform_shape
        structural_uniform = fast_component("QSA_UNIFORM") and single_uniform_shape(
            common_attn_metadata.num_reqs, num_tokens, decode_threshold
        )
        if num_decodes > 0 and (not av_on or structural_uniform):
            query_lens_cpu = torch.diff(
                common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            )
            nonzero = query_lens_cpu[query_lens_cpu > 0]
            if nonzero.numel() > 0:
                first = int(nonzero[0].item())
                if bool(torch.all(nonzero == first).item()) and (
                    num_decodes * first == num_decode_tokens
                ):
                    decode_query_len = first

        build_k_work = not self.is_circular_buffer and self.compress_ratio != 1
        k_work_metadata = self.k_work_metadata_buffer
        request_capacity = None
        if build_k_work:
            num_requests = common_attn_metadata.query_start_loc.shape[0] - 1
            request_capacity = self.request_capacity
            max_num_work = (
                num_tokens + (self.compress_ratio - 1) * num_requests
            ) // self.compress_ratio
            k_work_metadata = self.k_work_metadata_buffer[:max_num_work]

        token_to_req, logical_positions, visible_blocks, slot_mapping = (
            common_qsa_idx.build_qsa_metadata(
                common_attn_metadata,
                self.token_to_req_buffer,
                self.logical_positions_buffer,
                self.visible_blocks_buffer,
                self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=(
                    self.kv_cache_spec.block_size if self.is_circular_buffer else 0
                ),
                k_work_metadata_buffer=k_work_metadata if build_k_work else None,
                request_capacity=request_capacity,
            )
        )
        return common_qsa_idx.QSAIndexerMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=slot_mapping,
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc=common_attn_metadata.query_start_loc,
            token_to_req=token_to_req,
            logical_positions=logical_positions,
            visible_blocks=visible_blocks,
            k_work_metadata=k_work_metadata,
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            decode_query_len=decode_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            storage_block_size=self.storage_block_size,
            compress_ratio=self.compress_ratio,
        )

    builder_cls.build = _patched_indexer_build
    builder_cls._flashspec_varlen_patched = True


    indexer_cls = nv_qsa_idx.QSAIndexer
    orig_fwd = indexer_cls.forward

    def _patched_indexer_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        md = self._metadata()
        if md is not None:
            _, comp_md = md
            use_varlen = should_use_varlen_qsa_decode(
                num_decodes=comp_md.num_decodes,
                decode_query_len=comp_md.decode_query_len,
                num_decode_tokens=comp_md.num_decode_tokens,
                adaptive_verification_enabled=(comp_md.decode_query_len == 0),
            )
            if use_varlen and comp_md.num_decode_tokens > 0:
                comp_cache = self.compressed_key_cache.kv_cache
                aligned_bt, full_max_seq_len = compute_varlen_qsa_overrides(
                    block_table=comp_md.block_table,
                    query_start_loc=comp_md.query_start_loc,
                    compressed_key_cache_page_size=int(comp_cache.shape[1]),
                    compress_ratio=int(comp_md.compress_ratio),
                    current_max_seq_len=int(comp_md.max_seq_len),
                )
                saved = (
                    comp_md.num_decodes,
                    comp_md.num_decode_tokens,
                    comp_md.block_table,
                    comp_md.max_seq_len,
                )
                comp_md.num_decodes = 0
                comp_md.num_decode_tokens = 0
                comp_md.block_table = aligned_bt
                comp_md.max_seq_len = full_max_seq_len
                try:
                    return orig_fwd(self, *args, **kwargs)
                finally:
                    (
                        comp_md.num_decodes,
                        comp_md.num_decode_tokens,
                        comp_md.block_table,
                        comp_md.max_seq_len,
                    ) = saved
        return orig_fwd(self, *args, **kwargs)

    indexer_cls.forward = _patched_indexer_forward
    return True


def _patch_ple_short_conv_av() -> bool:
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends import short_conv_attn

    backend = getattr(short_conv_attn, "PleShortConvAttentionBackend", None)
    builder = getattr(short_conv_attn, "PleShortConvAttentionMetadataBuilder", None)
    if backend is None or builder is None:
        return False
    if getattr(backend, "_flashspec_av_patched", False):
        return False

    backend.supports_device_cpu_query_lens_mismatch = classmethod(lambda cls: True)
    builder._cudagraph_support = AttentionCGSupport.ALWAYS
    base_backend = getattr(short_conv_attn, "ShortConvAttentionBackend", None)
    if base_backend is not None:
        base_backend.supports_device_cpu_query_lens_mismatch = classmethod(lambda cls: True)
    backend._flashspec_av_patched = True
    return True


def _patch_speculator_hc_and_mtp_guard() -> bool:
    patched = False


    try:
        from vllm.v1.worker.gpu.spec_decode import speculator as spec_mod

        orig_feeds = getattr(spec_mod, "_target_feeds_hc_residual", None)
        if orig_feeds is not None and not getattr(spec_mod, "_flashspec_hc_guard_patched", False):
            def _patched_feeds_hc(vllm_config: Any) -> bool:
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                if spec_cfg is not None and spec_cfg.method in ("dflash", "dspark"):
                    return False
                return bool(orig_feeds(vllm_config))

            spec_mod._target_feeds_hc_residual = _patched_feeds_hc
            spec_mod._flashspec_hc_guard_patched = True
            patched = True
    except Exception:
        pass


    try:
        from vllm.v1.worker.gpu.spec_decode import utils as sd_utils

        if hasattr(sd_utils, "get_drafter_hidden_states") and not getattr(
            sd_utils, "_flashspec_mtp_none_patched", False
        ):
            def _safe_get_drafter_hidden_states(model: Any, hidden_states: Any) -> Any:
                getter = getattr(model, "get_mtp_target_hidden_states", None)
                if getter is None:
                    return hidden_states
                target_h = getter()
                if target_h is None:
                    return hidden_states
                return target_h[: hidden_states.shape[0]]

            sd_utils.get_drafter_hidden_states = _safe_get_drafter_hidden_states
            sd_utils._flashspec_mtp_none_patched = True
            patched = True
    except Exception:
        pass

    return patched


def _patch_marlin_mxfp8_ptx_guard() -> bool:
    try:
        from vllm.model_executor.kernels.linear.mxfp8.marlin import (
            MarlinMxfp8LinearKernel,
        )
    except Exception:
        return False
    if getattr(MarlinMxfp8LinearKernel, "_flashspec_ptx_guard", False):
        return False

    driver_major: int | None = None
    try:
        import re

        with open("/proc/driver/nvidia/version", encoding="utf-8") as fh:
            text = fh.read()
        m = re.search(r"Module\s+(\d+)\.", text)
        if m:
            driver_major = int(m.group(1))
    except Exception:
        driver_major = None
    if driver_major is None:
        try:
            import subprocess

            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=3.0,
            ).strip()
            driver_major = int(out.splitlines()[0].split(".")[0])
        except Exception:
            driver_major = None

    force_disable = os.environ.get("FLASHSPEC_DISABLE_MARLIN_MXFP8", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not force_disable and (driver_major is None or driver_major >= 595):
        return False

    MarlinMxfp8LinearKernel.is_supported = classmethod(
        lambda cls, compute_capability=None: (
            False,
            f"Marlin MXFP8 disabled by flashspec-qwen4 PTX guard (driver_major={driver_major}); using B12xMxfp8LinearKernel",
        )
    )
    MarlinMxfp8LinearKernel._flashspec_ptx_guard = True
    return True


