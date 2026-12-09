# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
from . import recover as r7


def bitwise(actual, expected, label):
    import torch
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(label + ': shape/dtype mismatch')
    kind = torch.int32 if actual.element_size() == 4 else torch.int16
    if not torch.equal(actual.contiguous().view(kind), expected.contiguous().view(kind)):
        raise AssertionError(label + ': bitwise mismatch (fail closed)')


def case_layout(batch, positions, padding):
    lengths = [1 + (i % positions) for i in range(batch)]
    lengths[0] = positions
    ids = list(range(1, batch + 1))
    if padding:
        lengths += [0, positions]
        ids += [0, 0]
    return lengths, ids


def run_case(batch, positions, accepted, graph=False, rounds=3, padding=True):
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import GDNRecoverSSMCommitContext
    torch.manual_seed(713 + batch + positions)

    lengths, slots = case_layout(batch, positions, padding)
    n = len(lengths)
    cu = torch.tensor([0] + list(__import__('itertools').accumulate(lengths)), device='cuda', dtype=torch.int32)
    ids = torch.tensor(slots, device='cuda', dtype=torch.int32)[:, None]
    snapshot_ids = torch.zeros(n, positions, dtype=torch.int32, device='cuda')
    for i in range(batch):
        snapshot_ids[i] = torch.arange(1+i*positions, 1+(i+1)*positions, device='cuda', dtype=torch.int32)
    initial = torch.randn(batch+1, 48, 128, 128, device='cuda', dtype=torch.float32) * .05
    base = initial.clone()
    old = torch.zeros(1+batch*positions, 48, 128, 128, device='cuda', dtype=torch.float32)
    replay = torch.full((batch+1, 48, positions, 257), float('nan'), device='cuda')
    untouched_null = replay[0].clone()
    conv = torch.randn(batch+1, 10240, positions+2, device='cuda', dtype=torch.bfloat16)
    conv_initial = conv.clone()
    old_conv = conv.clone()
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    conv_weights = torch.randn(10240, 4, device='cuda', dtype=torch.bfloat16) * .05
    ctx = GDNRecoverSSMCommitContext.from_tensors([conv], [base], [replay],
               spec_query_len=positions, max_num_reqs=n)
    total = sum(lengths)
    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)
    x, a, b = rand(total, 10240), rand(total, 48), rand(total, 48)
    gate = rand(total, 48, 128)
    A = torch.randn(48, device='cuda', dtype=torch.float32)
    bias, weight = rand(48), rand(128)
    output, reference = torch.zeros_like(gate), torch.zeros_like(gate)
    ones = torch.ones(n, dtype=torch.int32, device='cuda')
    counts = torch.tensor([min(accepted, t) for t in lengths], device='cuda', dtype=torch.int32)
    verify = r7.register_op()
    def new_verify():
        verify(x, a, b, A, bias, ids, cu, base, replay, gate, weight, output,
               128**-.5, 1e-6, 'sigmoid')
    def commit():
        ctx.commit(counts, ids[:, 0], cu)
    def old_verify():
        ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=x, a=a, b=b, A_log=A, dt_bias=bias, state_indices=snapshot_ids,
            cu_seqlens=cu, num_accepted_tokens=ones, state=old,
            output_gate=gate, norm_weight=weight, out=reference,
            scale=128**-.5, norm_eps=1e-6, output_gate_activation='sigmoid')

    new_verify(); commit()
    base.copy_(initial); conv.copy_(conv_initial)
    if graph and batch == 1 and positions == 8:


        compiled = torch.compile(new_verify, fullgraph=True)
        new_verify()
        eager = output.clone()
        compiled()
        bitwise(output, eager, 'torch.compile/fullgraph output')
        bitwise(base, initial, 'torch.compile modified checkpoint')
    graphs = None
    if graph:
        gv, gc = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gv):
            new_verify()
        with torch.cuda.graph(gc):
            commit()
        graphs = gv, gc
        base.copy_(initial); conv.copy_(conv_initial)
    previous_counts = ones.clone()
    for step in range(rounds):
        before = base.clone()

        raw = rand(total, 10240)
        old_x = causal_conv1d_update(raw.clone(), old_conv, conv_weights, None, 'silu',
            conv_state_indices=ids[:, 0], num_accepted_tokens=previous_counts,
            query_start_loc=cu, max_query_len=positions, validate_data=False)
        new_x = causal_conv1d_update(raw.clone(), conv, conv_weights, None, 'silu',
            conv_state_indices=ids[:, 0], num_accepted_tokens=ones,
            query_start_loc=cu, max_query_len=positions, validate_data=False)
        bitwise(new_x, old_x, 'conv accepted-offset vs compacted checkpoint')
        x.copy_(new_x)
        conv_before_commit = conv.clone()
        for i in range(batch):
            old[1+i*positions].copy_(base[1+i])
        old_verify()
        (graphs[0].replay if graphs else new_verify)()
        bitwise(output, reference, f'outputs step={step} graph={graph}')
        bitwise(base, before, 'verify modified checkpoint')
        bitwise(replay[0], untouched_null, 'null records changed')

        if graph:
            eager_output = output.clone()
            new_verify()
            bitwise(output, eager_output, 'graph/eager output')
        (graphs[1].replay if graphs else commit)()
        for i, length in enumerate(lengths[:batch]):
            take = min(accepted, length)
            bitwise(base[i+1], old[1+i*positions+take-1], 'committed prefix incl anchor')
            bitwise(conv[i+1, :, :3], conv_before_commit[i+1, :, take-1:take+2], 'accepted conv window')
        bitwise(base[0], initial[0], 'null checkpoint changed')
        previous_counts.copy_(counts.clamp_min(1))
    return dict(batch=batch, request_rows=n, padding=padding, positions=positions,
                accepted=accepted, graph=graph, steps=rounds)


