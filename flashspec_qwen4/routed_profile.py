# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations

import json
import os
import random
import sys
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace


_dispatch = ContextVar("flashspec_profile_dispatch", default=None)

_active = ContextVar("flashspec_routed_profile", default=None)


def is_moe_runner(runner):
    return bool(getattr(runner.model_config, "is_moe", False))


def profile_token_ids(corpus, c, b, vocab_size, seed):
    rng = random.Random(seed)
    spans = [tuple(t for t in span if 0 < t < vocab_size) for span in corpus]
    spans = [span for span in spans if span]
    sizes = [b // c + (i >= c - b % c) for i in range(c)]
    result = []
    for width in sizes:
        if not spans:
            result.extend(rng.randrange(1, vocab_size) for _ in range(width))
            continue
        span = rng.choice(spans)
        start = rng.randrange(max(1, len(span) - width + 1))
        result.extend(span[(start + j) % len(span)] for j in range(width))
    return result


def _read_corpus(runner):
    source = os.environ.get("FLASHSPEC_AV_ROUTE_CORPUS")
    if not source:
        return []
    from vllm.tokenizers import cached_tokenizer_from_config

    tokenizer = cached_tokenizer_from_config(runner.model_config)
    corpus = []
    with Path(source).open() as stream:
        for line in stream:
            row = json.loads(line)
            text = row.get("prompt") or row.get("text") or row.get("messages")
            if isinstance(text, list):
                text = "\n".join(message["content"] for message in text)
            if isinstance(text, str):
                corpus.append(tokenizer.encode(text, add_special_tokens=False))
    return corpus


def install_routed_profile(runner_cls=None, batch_cls=None):
    import numpy as np
    import torch

    if runner_cls is None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as runner_cls
    if batch_cls is None:
        from vllm.v1.worker.gpu.input_batch import InputBatch as batch_cls

    capture_model = runner_cls.capture_model
    dummy_run = runner_cls._dummy_run
    execute_model = runner_cls.execute_model
    prepare_attn = runner_cls.prepare_dummy_attn
    runner_module = sys.modules[runner_cls.__module__]
    set_context = getattr(runner_module, "set_dummy_context", None)
    make_dummy = batch_cls.make_dummy.__func__

    def capture(self, *args, **kwargs):
        manager = self.adaptive_verification
        if manager is not None:
            manager._flashspec_route_profile = is_moe_runner(self)
        return capture_model(self, *args, **kwargs)

    def profiled_run(
        self, num_tokens, *args, flashspec_num_reqs=None, flashspec_zero_tokens=False, flashspec_seed=None, flashspec_repeat_idx=None,
        flashspec_is_warmup=False, **kwargs
    ):
        if flashspec_num_reqs is None:
            if os.environ.get('QWEN4EXP_R4_PROFILE_FIX') == '1':
                av = self.adaptive_verification
                if av is not None:
                    av._flashspec_profile_shapes = getattr(av, '_flashspec_profile_shapes', [])
                    record = dict(seed=None, repeat_idx=None, is_warmup=False)
                    av._flashspec_profile_shapes.append(record)
                    token = _dispatch.set(record)
                    try:
                        return dummy_run(self, num_tokens, *args, **kwargs)
                    finally:
                        _dispatch.reset(token)
            return dummy_run(self, num_tokens, *args, **kwargs)
        if not hasattr(self, "_flashspec_route_corpus"):
            self._flashspec_route_corpus = _read_corpus(self)
        repeat = getattr(self, "_flashspec_route_repeat", 0)
        self._flashspec_route_repeat = repeat + 1
        c = flashspec_num_reqs
        seed = 9041 + repeat if flashspec_seed is None else flashspec_seed
        record = dict(seed=seed, repeat_idx=repeat if flashspec_repeat_idx is None else flashspec_repeat_idx,
                      is_warmup=flashspec_is_warmup)
        av = self.adaptive_verification
        if av is not None:
            av._flashspec_profile_shapes = getattr(av, '_flashspec_profile_shapes', [])
            av._flashspec_profile_shapes.append(record)
        ids = (
            [0] * num_tokens
            if flashspec_zero_tokens
            else profile_token_ids(
                self._flashspec_route_corpus, c, num_tokens, self.vocab_size, seed
            )
        )
        ctx = _active.set(SimpleNamespace(runner=self, c=c, b=num_tokens, ids=ids, batch=None, record=record))
        try:
            sync = os.environ.get('QWEN4EXP_ROUTE_DIAG_MODE', '') in ('fixed_seed_sync', 'varying_seed_sync_reverse')
            if sync:
                torch.cuda.synchronize()
            result = dummy_run(self, num_tokens, *args, randomize_inputs=True, **kwargs)
            if sync:
                torch.cuda.synchronize()
            return result
        finally:
            _active.reset(ctx)

    def profiled_execute(self, scheduler_output, *args, **kwargs):
        profile = _active.get()
        if profile is not None and profile.runner is self and kwargs.get("dummy_run"):
            c, b = profile.c, profile.b
            scheduler_output.total_num_scheduled_tokens = b
            scheduler_output.num_scheduled_tokens = {
                f"_dummy_req_{i}": b // c + (i >= c - b % c) for i in range(c)
            }
        return execute_model(self, scheduler_output, *args, **kwargs)

    def profiled_batch(cls, num_reqs, num_tokens, input_buffers, max_query_len=None,
                       is_padding=True):
        profile = _active.get()
        if profile is None or profile.batch is not None:
            batch = make_dummy(cls, num_reqs, num_tokens, input_buffers, max_query_len, is_padding)
            record = _dispatch.get()
            if record is not None and not record.get('padded_tokens'):
                record.update(num_reqs=num_reqs, actual_tokens=num_tokens,
                              padded_tokens=num_tokens, padded_num_reqs=num_reqs)
            return batch
        batch = make_dummy(cls, profile.c, profile.b, input_buffers, max_query_len, False)
        batch.num_reqs_after_padding = num_reqs
        batch.num_tokens_after_padding = num_tokens
        if num_reqs > profile.c:
            extra = num_reqs - profile.c
            batch.query_start_loc = input_buffers.query_start_loc[:num_reqs + 1]
            batch.query_start_loc_np = np.pad(
                batch.query_start_loc_np, (0, extra), constant_values=profile.b
            )
            batch.seq_lens = input_buffers.seq_lens[:num_reqs]
            batch.seq_lens_cpu_upper_bound = torch.nn.functional.pad(
                batch.seq_lens_cpu_upper_bound, (0, extra)
            )
        batch.input_ids = input_buffers.input_ids[:num_tokens]
        batch.positions = input_buffers.positions[:num_tokens]
        batch.is_padding = input_buffers.is_padding[:num_tokens]
        batch.is_padding[profile.b:].fill_(True)
        batch.positions[profile.b:].zero_()
        profile.record.update(num_reqs=profile.c, actual_tokens=profile.b,
                              padded_tokens=num_tokens, padded_num_reqs=num_reqs)
        profile.batch = batch
        return batch

    def profiled_attn(self, input_batch, valid_state_slots=False):
        profile = _active.get()
        if profile is None or profile.batch is not input_batch:
            return prepare_attn(self, input_batch, valid_state_slots)
        b = profile.b
        input_batch.input_ids[:b].copy_(
            torch.tensor(profile.ids, device=self.device, dtype=input_batch.input_ids.dtype)
        )
        input_batch.input_ids[b:].zero_()
        input_batch.num_reqs = input_batch.num_reqs_after_padding
        input_batch.num_tokens = input_batch.num_tokens_after_padding
        try:
            return prepare_attn(self, input_batch, valid_state_slots)
        finally:
            input_batch.num_reqs, input_batch.num_tokens = profile.c, profile.b

    def profiled_context(input_batch, *args, **kwargs):
        profile = _active.get()
        if profile is None or profile.batch is not input_batch:
            return set_context(input_batch, *args, **kwargs)
        views = {
            "positions": profile.b,
            "query_start_loc_np": profile.c + 1,
            "seq_lens": profile.c,
            "seq_lens_cpu_upper_bound": profile.c,
        }
        original = {name: getattr(input_batch, name) for name in views}
        for name, length in views.items():
            setattr(input_batch, name, original[name][:length])
        try:
            return set_context(input_batch, *args, **kwargs)
        finally:
            for name, value in original.items():
                setattr(input_batch, name, value)

    runner_cls.capture_model = capture
    runner_cls._dummy_run = profiled_run
    runner_cls.execute_model = profiled_execute
    runner_cls.prepare_dummy_attn = profiled_attn
    batch_cls.make_dummy = classmethod(profiled_batch)
    if set_context is not None:
        runner_module.set_dummy_context = profiled_context

    def restore():
        runner_cls.capture_model = capture_model
        runner_cls._dummy_run = dummy_run
        runner_cls.execute_model = execute_model
        runner_cls.prepare_dummy_attn = prepare_attn
        batch_cls.make_dummy = classmethod(make_dummy)
        if set_context is not None:
            runner_module.set_dummy_context = set_context

    return restore


def routed_profile_shapes(max_reqs, max_tokens, stride):
    from flashspec_qwen4.moe_cost_curve import speculative_profile_shapes
    if os.environ.get("FLASHSPEC_ROUTED_FULL_WIDTHS") != "1":
        return speculative_profile_shapes(max_reqs, max_tokens, stride)
    requests = sorted({max_reqs, *(2**i for i in range(max_reqs.bit_length()))})
    widths = range(1, stride + 1) if stride <= 5 else sorted({1, 2, 3, 4, 6, stride})
    return [(c, c*w) for c in requests for w in widths if w <= stride and c*w <= max_tokens]


def legal_profile_requests(tokens, stride, max_reqs):
    return min(max_reqs, (tokens + stride - 1) // stride)


def profile_sample_diagnostics(samples, tags, shapes):
    aligned = len(shapes) == len(samples)
    if os.environ.get('QWEN4EXP_R4_PROFILE_FIX') == '1' and (not aligned or len(tags) != len(samples)):
        raise RuntimeError('Round4 sample/tag/dispatch count mismatch; refusing shape dictionary fallback')
    padding = {(p.get('num_reqs'), p.get('actual_tokens')): p for p in shapes}
    rows = []
    for index, (sample, tag) in enumerate(zip(samples, tags)):
        dispatched = shapes[index] if aligned else padding.get((sample.num_reqs, sample.num_target_tokens), {})
        rows.append(dict(dispatched, tag=tag, num_reqs=sample.num_reqs,
            actual_tokens=sample.num_target_tokens,
            padded_tokens=dispatched.get('padded_tokens'),
            padded_num_reqs=dispatched.get('padded_num_reqs'),
            forward_ms=sample.forward_ms, drafter_ms=sample.drafter_ms,
            full_cudagraph=sample.full_cudagraph))
    if aligned:
        for shape, row in zip(shapes, rows):
            shape.update(row)
    return rows


def route_repeats():
    fixed = os.environ.get('QWEN4EXP_R4_PROFILE_FIX') == '1'
    warmup = int(os.environ.get('QWEN4EXP_ROUTE_WARMUP', '3')) if fixed else 1
    if warmup < 0:
        raise ValueError('QWEN4EXP_ROUTE_WARMUP must be nonnegative')
    for repeat in range(warmup + 3):
        warm = repeat < warmup
        options = {} if not fixed else dict(flashspec_seed=9041 if warm or 'fixed_seed' in os.environ.get('QWEN4EXP_ROUTE_DIAG_MODE', '') else 19041 + repeat - warmup,
            flashspec_repeat_idx=repeat, flashspec_is_warmup=warm)
        yield ('route_warmup' if warm else 'route'), options


def profile_warnings(rows):
    import logging
    import statistics
    grouped = {}
    for row in rows:
        if row['tag'] == 'route':
            grouped.setdefault((row['num_reqs'], row['actual_tokens']), []).append(row['forward_ms'])
    messages, previous = [], {}
    for (c, b), values in sorted(grouped.items()):
        median = statistics.median(values)
        if min(values) > 0 and max(values) / min(values) > 1.35:
            messages.append(f'repeat split c={c} B={b}: {values}')
        if c in previous and median < previous[c]:
            messages.append(f'nonmonotonic profile c={c} B={b}: {median} < {previous[c]}')
        previous[c] = median
    for message in messages:
        logging.getLogger(__name__).warning(message)
    return messages
