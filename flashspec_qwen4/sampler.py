# SPDX-License-Identifier: Apache-2.0
"""Zero-sync sparse target rejection with device-side masked native completion."""
from __future__ import annotations

from functools import wraps
import os

K_PAD = 32
FLAG = "Q35_FP8_FAST_SAMPLER"
MIN_ROWS = "Q35_FP8_FAST_SAMPLER_MIN_ROWS"


def min_rows(env=None):
    env = os.environ if env is None else env
    n = int(env.get(MIN_ROWS, "32"))
    if n < 1:
        raise ValueError("positive sampler minimum rows required")
    return n


def mode(env=None):
    value = (os.environ if env is None else env).get(FLAG, "0").lower()
    if value in ("0", ""):
        return None
    if value in ("1", "c3"):
        return "c3"
    raise ValueError(f"invalid {FLAG}: {value!r}")


def _eligible(sampler, idx):
    """Pinned V2 native processors have explicit CPU request-active flags."""
    import numpy as np
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState

    if type(sampler) is not Sampler or sampler.compute_nans or sampler.trace_replay_state is not None:
        return False
    # The pinned Sampler always installs these three processors, even for
    # requests with no penalties, biases or bad words. Never use list truthiness.
    processors = sampler.logits_processors
    if tuple(map(type, processors)) != (LogitBiasState, PenaltiesState, BadWordsState):
        return False
    bias, penalty, bad = processors
    thinking = sampler.thinking_budget_state
    # These are the same CPU per-request flags checked by native apply().
    # Only current request slots matter; unrelated stale slots are ignored.
    if (np.any(bias.use_logit_bias[idx]) or np.any(penalty.use_penalty[idx])
            or np.any(bad.num_bad_words.np[idx])
            or (thinking.enabled and np.any(thinking.use_thinking_budget[idx]))):
        return False
    states = sampler.sampling_states
    k, p, t = states.top_k.np[idx], states.top_p.np[idx], states.temperature.np[idx]
    return bool(len(idx) and np.all((k > 0) & (k <= K_PAD))
                and np.all(np.isfinite(t) & (t > 0))
                and np.all(np.isfinite(p) & (p > 0) & (p <= 1))
                and not np.any(states.min_p.np[idx]))


def install_fast_sampler():
    """Install AFTER fp8_guard.install (and therefore R5D). Off by default."""
    selected = mode()
    if selected is None:
        return None
    import torch
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
    from . import verification as r5d

    minimum = min_rows()
    install_mode = "c3_async"
    original = rs.RejectionSampler._verify
    if getattr(original, "_r5_fast_mode", None) == install_mode:
        return selected
    if getattr(original, "_r5_fast_mode", None):
        raise RuntimeError("R5 sampler mode cannot change after installation")
    # Fail closed on source drift; no global kernel monkey patches.
    import inspect
    expected = ("self", "logits", "draft_logits", "draft_sampled", "pos",
                "cu_num_logits", "idx_mapping", "idx_mapping_np",
                "expanded_idx_mapping", "expanded_local_pos", "seq_lens_upper_bound_np")
    if tuple(inspect.signature(original).parameters) != expected:
        raise RuntimeError("R5 unsupported RejectionSampler._verify signature")

    @wraps(original)
    def verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
               idx_mapping, idx_mapping_np, expanded_idx_mapping, expanded_local_pos,
               seq_lens_upper_bound_np):
        def native():
            return original(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                            idx_mapping, idx_mapping_np, expanded_idx_mapping,
                            expanded_local_pos, seq_lens_upper_bound_np)

        sampler = self.sampler
        if (not logits.is_cuda or logits.dtype != torch.bfloat16
                or logits.ndim != 2 or not logits.is_contiguous()
                or logits.shape[0] < minimum or logits.shape[1] < K_PAD
                or self.watermark_key is not None or self.synthetic_conditional_rates is not None
                or self.fly_window_size or not _eligible(sampler, idx_mapping_np)):
            return native()
        sidecar = None
        if selected == "c3":
            # C3 cannot expose the compact representation to dense consumers.
            if sampler.return_sampling_mask or sampler.get_logprobs_dims(idx_mapping_np) is not None:
                return native()
            if draft_logits is not None:
                sidecar = r5d._CACHE.get(draft_logits)
                if (sidecar is None or draft_logits.row_mapping is not None
                        or draft_logits.values.dtype != torch.float32
                        or draft_logits.values.shape[-1] != logits.shape[-1]
                        or draft_logits.values.stride(-1) != 1
                        or sidecar[0].ndim != 3 or not sidecar[0].is_contiguous()
                        or sidecar[0].shape[:2] != draft_logits.values.shape[:2]):
                    return native()
        states = sampler.sampling_states
        sampled, counts = async_rejection(
            logits, states.top_k.gpu, states.top_p.gpu, states.temperature.gpu,
            expanded_idx_mapping, expanded_local_pos, draft_logits, sidecar,
            draft_sampled, cu_num_logits, pos, idx_mapping, states.seeds.gpu,
            self.num_speculative_steps, block=self.use_block_verification,
            fp64=sampler.use_fp64_gumbel)
        return logits, sampled, counts

    verify._r5_fast_mode = install_mode
    rs.RejectionSampler._verify = verify
    print(f"Q35 FP8 fast sampler installed: {install_mode}", flush=True)
    return selected


# Lazy GPU definitions keep the module importable without CUDA/Triton.
from functools import lru_cache


@lru_cache(None)
def _kernels():
    import triton
    import triton.language as tl
    from vllm.triton_utils import tldevice
    from vllm.v1.worker.gpu.sample.gumbel import (
        gumbel_noised_argmax, spec_step_seed, tl_rand32,
    )

    @triton.jit
    def target_row(I, L, M, S, row):
        lane = tl.arange(0, 32)
        ids = tl.load(I + row * 32 + lane)
        logits = tl.load(L + row * 32 + lane)
        lse = tl.load(M + row) + tl.log(tl.load(S + row))
        return ids, logits, lse

    @triton.jit
    def draft_row(D, DI, req, step, temp, DS0: tl.constexpr, DS1: tl.constexpr,
                  DK: tl.constexpr, DB: tl.constexpr, STEPS: tl.constexpr):
        lane = tl.arange(0, DB)
        ids = tl.load(DI + (req * STEPS + step) * DK + lane, lane < DK, 0)
        q = tl.load(D + req * DS0 + step * DS1 + ids, lane < DK, float("-inf")).to(tl.float32) / temp
        m = tl.max(q, 0)
        return m + tl.log(tl.sum(tl.exp(q - m), 0))

    @triton.jit
    def register_rows(V, I, K, P, req, start, end, temp, R: tl.constexpr):
        # All speculative rows of ONE request, resident in warp registers.
        rr = tl.arange(0, R)
        lane = tl.arange(0, 32)
        valid = start + rr < end
        k = tl.load(K + req)
        p = tl.load(P + req)
        offset = (start + rr[:, None]) * 32 + lane[None, :]
        raw = tl.load(V + offset, valid[:, None], float("-inf")).to(tl.float32)
        ids = tl.load(I + offset, valid[:, None], 0).to(tl.uint32)
        raw = tl.where(raw == 0, 0.0, raw)
        bits = raw.to(tl.uint32, bitcast=True)
        sortable = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
        packed = (sortable.to(tl.uint64) << 32) | ids.to(tl.uint64)
        packed = tl.sort(packed, descending=False)
        ids = packed.to(tl.uint32)
        sortable = (packed >> 32).to(tl.uint32)
        bits = tl.where((sortable >> 31) != 0, sortable ^ 0x80000000, ~sortable)
        raw = bits.to(tl.float32, bitcast=True)
        x = tl.div_rn(raw, temp)
        prev_index = tl.broadcast_to(tl.maximum(lane[None,:]-1,0),(R,32))
        previous = tl.gather(raw,prev_index,1)
        collapsed = (lane[None,:] > 0) & (raw != previous) & (x == tl.div_rn(previous,temp))
        kth = tl.sum(tl.where(lane[None,:] == 32-tl.minimum(tl.maximum(k,1),32),x,0.0),1)
        low, high = tl.min(x,1), tl.max(x,1)
        bad = ((k <= 0) | (k > 32) | (p <= 0) | (p > 1) | (temp <= 0)
               | (temp != temp) | (temp == float("inf")) | (p != p)
               | (high != high) | (high == float("inf")) | (high == float("-inf"))
               | (kth == low) | (low == float("-inf")) | (kth == float("-inf"))
               | (tl.sum(((x != x) | collapsed).to(tl.int32),1)>0))
        keep = x >= kth[:,None]
        z = tl.where(keep,tl.exp(x-high[:,None]),0.0)
        cdf = tl.cumsum(z/tl.sum(z,1)[:,None],1)
        bad |= (p < 1) & (tl.sum((keep & (lane[None,:]!=31)
                   & (tl.abs(cdf-(1.0-p))<=2e-6)).to(tl.int32),1)>0)
        y = tl.where(keep & ((p==1)|(cdf>1.0-p)|(lane[None,:]==31)),x,float("-inf"))
        m=tl.max(y,1)
        lse=m+tl.log(tl.sum(tl.exp(y-m[:,None]),1))
        packed=(ids.to(tl.uint64)<<32)|y.to(tl.uint32,bitcast=True).to(tl.uint64)
        packed=tl.sort(packed,descending=False)
        ids=(packed>>32).to(tl.int64)
        logits=packed.to(tl.uint32).to(tl.float32,bitcast=True)
        return ids,logits,lse,tl.sum((bad & valid).to(tl.int32),0)>0

    @triton.jit
    def register_row(ids, logits, lse, index, R: tl.constexpr):
        selected=tl.arange(0,R)==index
        return (tl.sum(tl.where(selected[:,None],ids,0),0),
                tl.sum(tl.where(selected[:,None],logits,0.0),0),
                tl.sum(tl.where(selected,lse,0.0),0))

    @triton.jit
    def verify_kernel(I, L, M, S, F, K, P, D, DI, Tokens, Cu, Positions, Req, Temp, Seed,
                      Out, Count, WIDTH: tl.constexpr, DS0: tl.constexpr,
                      DS1: tl.constexpr, DK: tl.constexpr, DB: tl.constexpr,
                      STEPS: tl.constexpr, HAS_Q: tl.constexpr,
                      BLOCK: tl.constexpr, FP64: tl.constexpr, CHECK_FALLBACK: tl.constexpr, FUSED: tl.constexpr, R: tl.constexpr):
        r = tl.program_id(0)
        req = tl.load(Req + r).to(tl.int64)
        start = tl.load(Cu + r).to(tl.int64)
        end = tl.load(Cu + r + 1).to(tl.int64)
        temp = tl.load(Temp + req)
        if FUSED:
            ri,rl,rs,bad=register_rows(L,I,K,P,req,start,end,temp,R)
            if bad:
                tl.store(Count+r,-1)
                return
        elif CHECK_FALLBACK:
            bad = tl.full((), False, tl.int1)
            for i in range(start, end):
                bad |= tl.load(F + i)
            if bad:
                tl.store(Count + r, -1)
                return
        seed = tl.load(Seed + req)
        accepted = tl.full((), 0, tl.int64)
        active = True
        prefix = tl.full((), 0.0, tl.float32)
        accepted_prefix = tl.full((), 0.0, tl.float32)
        for step in range(end - start - 1):
            row = start + step
            token = tl.load(Tokens + row + 1)
            if active & (token >= 0):
                if FUSED:
                    ids, logits, lse = register_row(ri,rl,rs,row-start,R)
                else:
                    ids, logits, lse = target_row(I, L, M, S, row)
                lp = tl.max(tl.where(ids == token, logits, float("-inf")), 0) - lse
                lq = tl.full((), 0.0, tl.float32)
                if HAS_Q:
                    qlse = draft_row(D, DI, req, step, temp, DS0, DS1, DK, DB, STEPS)
                    lq = tl.load(D + req * DS0 + step * DS1 + token).to(tl.float32) / temp - qlse
                position = tl.load(Positions + row)
                if BLOCK:
                    prefix = tl.minimum(prefix + (lp - lq), 0.0)
                    h = tl.exp(prefix)
                    if step < end - start - 2:
                        nxt = tl.load(Tokens + row + 2)
                        if nxt >= 0:
                            if FUSED:
                                ni,nl,nls=register_row(ri,rl,rs,row+1-start,R)
                            else:
                                ni, nl, nls = target_row(I, L, M, S, row + 1)
                            if HAS_Q:
                                nq_lse = draft_row(D, DI, req, step + 1, temp, DS0, DS1, DK, DB, STEPS)
                                nq = tl.load(D + req * DS0 + (step + 1) * DS1 + ni).to(tl.float32) / temp
                                mass = tl.sum(tl.maximum(h * tl.exp(nl - nls)
                                                        - tl.exp(nq - nq_lse), 0.0), 0)
                            else:
                                mass = h * (1.0 - tl.sum(tl.where(ni == nxt, tl.exp(nl - nls), 0.0), 0))
                            denom = mass + 1.0 - h
                            h = tl.where(denom > 0, mass / denom, 1.0)
                    u = tl_rand32(spec_step_seed(seed, step), position, includes_zero=False)
                    if u <= h:
                        accepted = step + 1
                        accepted_prefix = prefix
                    tl.store(Out + r * WIDTH + step, token)
                else:
                    u = tl_rand32(seed, position, includes_zero=False)
                    active = lp > tl.log(u) + lq
                    if active:
                        accepted = step + 1
                        tl.store(Out + r * WIDTH + step, token)
            else:
                active = False
        row = start + accepted
        if FUSED:
            ids, logits, lse = register_row(ri,rl,rs,row-start,R)
        else:
            ids, logits, lse = target_row(I, L, M, S, row)
        bonus = row == end - 1
        rejected = tl.load(Tokens + row + 1, not bonus, -1)
        residual = logits
        if (not bonus) & (rejected >= 0):
            if HAS_Q:
                qlse = draft_row(D, DI, req, accepted, temp, DS0, DS1, DK, DB, STEPS)
                q = tl.load(D + req * DS0 + accepted * DS1 + ids).to(tl.float32) / temp
                a = logits - lse
                if BLOCK:
                    a += accepted_prefix
                ratio = tl.exp(q - qlse - a)
                residual = tl.where(ratio < 1.0, a + tldevice.log1p(-ratio), float("-inf"))
            else:
                residual = tl.where(ids != rejected, logits, float("-inf"))
        # Native RNG keys are original token IDs, NOT positions in top-k.
        # Sort inputs by token ID on the host-side compact stage for ties.
        _, lane = gumbel_noised_argmax(residual, ids, residual > float("-inf"),
                                      seed, tl.load(Positions + row), temp,
                                      IS_DRAFTING=False, USE_FP64=FP64,
                                      APPLY_TEMPERATURE=False)
        token = tl.sum(tl.where(tl.arange(0, 32) == lane, ids, 0), 0)
        tl.store(Out + r * WIDTH + accepted, token)
        tl.store(Count + r, tl.where(tl.max(residual, 0) > float("-inf"), (accepted + 1).to(tl.int32), -1))

    return None, verify_kernel


@lru_cache(None)
def _async_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def mark(Counts, Req, Slots, BadCounts, Cu, BadReq, BadRows, R: tl.constexpr):
        r = tl.program_id(0)
        bad = tl.load(Counts + r) < 0
        tl.store(Slots + tl.load(Req + r), bad)
        if bad:
            q = tl.atomic_add(BadCounts, 1, sem="relaxed")
            tl.store(BadReq + q, r)
            start = tl.load(Cu + r)
            end = tl.load(Cu + r + 1)
            n = end - start
            offset = tl.atomic_add(BadCounts + 1, n, sem="relaxed")
            lane = tl.arange(0, R)
            tl.store(BadRows + offset + lane, start + lane, lane < n)

    @triton.jit
    def prepare_dense(X, Y, Map, Temp, Slots, BadCounts, BadRows,
                      V: tl.constexpr, B: tl.constexpr, NB: tl.constexpr):
        # One wave at most, NOT rows * vocab blocks. No work if all counts valid.
        if tl.load(BadCounts) == 0:
            return
        jobs = tl.load(BadCounts + 1) * NB
        for task in range(tl.program_id(0), jobs, tl.num_programs(0)):
            row = tl.load(BadRows + task // NB).to(tl.int64)
            req = tl.load(Map + row)
            if tl.load(Slots + req):
                col = (task % NB) * B + tl.arange(0, B)
                x = tl.load(X + row * V + col, col < V, 0).to(tl.float32)
                t = tl.load(Temp + req)
                tl.store(Y + row * V + col, tl.where((t == 0.0) | (t == 1.0), x, x / t), col < V)

    @triton.jit
    def merge(Out, Count, NativeOut, NativeCount, W: tl.constexpr, B: tl.constexpr):
        r = tl.program_id(0)
        if tl.load(Count + r) < 0:
            lane = tl.arange(0, B)
            n = tl.load(NativeCount + r)
            x = tl.load(NativeOut + r * W + lane, lane < n, 0)
            tl.store(Out + r * W + lane, x, lane < n)
            tl.store(Count + r, n)

    return None, mark, prepare_dense, merge


def _masked_source(source, marker, guard, *, loop=False):
    """Inject only a device-side early guard into a pinned native JIT body."""
    import textwrap
    source = textwrap.dedent(source)
    start = source.index("def ")
    open_params = source.index("(", start)
    source = source[:open_params+1] + "\n    R6_SLOTS, R6_COUNTS, R6_ANY, R6_MAP," + source[open_params+1:]
    if source.count(marker) != 1:
        raise RuntimeError("R6 native kernel source drift: " + marker)
    if loop:
        if "tl.load(K + row_id)" not in source or "tl.load(P + row_id)" not in source:
            raise RuntimeError("R6 topk parameter indexing drift")
        source = source.replace("tl.load(K + row_id)", "tl.load(K + tl.load(R6_MAP + row_id))")
        source = source.replace("tl.load(P + row_id)", "tl.load(P + tl.load(R6_MAP + row_id))")
        before, body = source.split(marker, 1)
        source = before + "    if tl.load(R6_ANY) == 0:\n        return\n" + marker + "\n        if tl.load(R6_ANY) != 0 and tl.load(R6_SLOTS + tl.load(R6_MAP + row_id)):\n"
        source += textwrap.indent(body.lstrip("\n"), "    ")
    else:
        source = source.replace(marker, marker + "\n    if tl.load(R6_ANY) == 0:\n        return\n    if not (" + guard + "):\n        return")
    return source


def _persistent_source(source, guard):
    """Convert native 1D/2D grids into a fixed one-wave GPU work queue.

    Lift top-level early returns into nested if/else before placing the native
    body in a loop. This avoids Triton return/continue inside dynamic loops.
    Source drift fails closed; native math and per-task store addresses stay.
    """
    import ast
    import textwrap
    tree=ast.parse(textwrap.dedent(source))
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise RuntimeError("R7 fallback kernel source drift")
    fn=tree.body[0]
    def lower(body):
        for i,node in enumerate(body):
            if isinstance(node,ast.Return):
                if node.value is not None:raise RuntimeError("unexpected native return value")
                return body[:i]
            if isinstance(node,ast.If) and node.body and isinstance(node.body[-1],ast.Return):
                if node.orelse or node.body[-1].value is not None:
                    raise RuntimeError("unsupported native early return")
                rest=lower(body[i+1:])
                if len(node.body)==1:
                    return body[:i]+([ast.If(test=ast.UnaryOp(op=ast.Not(),operand=node.test),body=rest,orelse=[])] if rest else [])
                node.body=node.body[:-1]
                node.orelse=rest
                return body[:i]+[node]
        return body
    body=lower(fn.body)
    if any(isinstance(n,ast.Return) for stmt in body for n in ast.walk(stmt)):
        raise RuntimeError("unhandled native early return")
    class VirtualPID(ast.NodeTransformer):
        def visit_Call(self,node):
            if ast.unparse(node.func)=="tl.program_id":
                if len(node.args)!=1 or not isinstance(node.args[0],ast.Constant) or node.args[0].value not in (0,1):
                    raise RuntimeError("unsupported native program_id")
                return ast.Name(id=("R7_ROW","R7_BLOCK")[node.args[0].value],ctx=ast.Load())
            if ast.unparse(node.func)=="tl.num_programs":
                raise RuntimeError("native program count dependency")
            return self.generic_visit(node)
    body=[VirtualPID().visit(n) for n in body]
    extras=ast.parse("def f(R6_SLOTS,R6_COUNTS,R6_ANY,R6_MAP,R7_LIST,R7_N,R7_BLOCKS:tl.constexpr): pass").body[0].args.args
    fn.args.args=extras+fn.args.args
    # First operation is zero-work return, before touching any vocabulary data.
    head=ast.parse("""if tl.load(R6_ANY)==0:
    return
jobs=tl.load(R7_N)*R7_BLOCKS
for R7_TASK in range(tl.program_id(0),jobs,tl.num_programs(0)):
    R7_ROW=tl.load(R7_LIST+R7_TASK//R7_BLOCKS)
    R7_BLOCK=R7_TASK%R7_BLOCKS
    if PLACEHOLDER:
        pass
""").body
    head[-1].body[-1].test=ast.parse(guard,mode="eval").body
    head[-1].body[-1].body=body
    fn.body=head
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+"\n"


def native_rejection_original(fn):
    # R5D installs a @wraps closure whose inner clone has OLD kernel globals.
    # Cloning that outer wrapper only changes unused globals. Unwrap first.
    import inspect
    original=inspect.unwrap(fn)
    if original.__name__!="rejection_sample" or "_compute_local_logits_stats_kernel" not in original.__code__.co_names:
        raise RuntimeError("R7 expected native rejection_sample body")
    return original


@lru_cache(None)
def _masked_native():
    """Private JIT clones. No global vLLM monkeypatch or host decisions."""
    import inspect
    import linecache
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu
    from vllm.v1.sample.ops import topk_topp_triton as top

    def clone(kernel, marker, guard, loop=False):
        src = (_masked_source(inspect.getsource(kernel.fn), marker, guard, loop=True) if loop
               else _persistent_source(inspect.getsource(kernel.fn), guard))
        name = kernel.fn.__name__
        filename = "<q35-r6-" + name + ">"
        linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
        scope = dict(kernel.fn.__globals__)
        exec(compile(src, filename, "exec"), scope)
        result = scope[name]
        # inspect.getsource(jit.fn) may omit decorators; restore JIT explicitly.
        if not hasattr(result, "fn"):
            result = scope["triton"].jit(result)
        return result

    row = "    logit_idx = tl.program_id(0).to(tl.int64)"
    req = "    req_idx = tl.program_id(0)"
    kernels = {}
    for name in ("_compute_local_logits_stats_kernel", "_compute_local_residual_mass_kernel"):
        kernels[name] = clone(getattr(rsu, name), row, "tl.load(R6_SLOTS + tl.load(R6_MAP + R7_ROW))")
    for name in ("_compute_cumulative_log_p_kernel", "_rejection_kernel", "_resample_kernel", "_insert_resampled_kernel"):
        kernels[name] = clone(getattr(rsu, name), req, "tl.load(R6_COUNTS + R7_ROW) < 0")
    tk = clone(top._topk_topp_kernel, "    for row_id in tl.range(pid, BATCH_SIZE, num_programs):", "", True)
    return native_rejection_original(rsu.rejection_sample), kernels, tk, top


# Eager verifier calls are sequential on a single runner stream. Keep one
# fixed-size FP32 backing per (device, stream, vocab); never grow it on bucket
# changes. Captured graphs retain private allocations, so unrelated graphs
# cannot alias scratch when replayed on distinct streams.
_DENSE_SCRATCH = {}


def dense_scratch(logits):
    import torch
    rows,vocab=logits.shape
    limit=int(os.getenv("Q35_FP8_C3_SCRATCH_ROWS","0"))
    if (not logits.is_cuda or vocab!=248320 or limit<=0 or rows>limit
            or torch.cuda.is_current_stream_capturing()):
        return torch.empty((rows,vocab),device=logits.device,dtype=torch.float32)
    stream=torch.cuda.current_stream(logits.device)
    key=(logits.device,stream.cuda_stream,vocab,limit)
    if key not in _DENSE_SCRATCH:
        try:
            _DENSE_SCRATCH[key]=torch.empty((limit,vocab),device=logits.device,dtype=torch.float32)
        except torch.OutOfMemoryError:
            # Do not introduce a new fatal OOM merely because the configured
            # reserve is larger than available memory. Disable reservation
            # for this stream; the original exact-size path remains available.
            _DENSE_SCRATCH[key]=None
    scratch=_DENSE_SCRATCH[key]
    if scratch is None:
        return torch.empty((rows,vocab),device=logits.device,dtype=torch.float32)
    return scratch[:rows]


def masked_native_rejection(logits, k, p, temperature, mapping, local, draft,
                            tokens, cu, pos, req, seed, steps, out, counts,
                            *, block, fp64):
    import torch
    import triton
    import types
    native, kernels, topk, top = _masked_native()
    rows, vocab = logits.shape
    slots = torch.empty_like(temperature, dtype=torch.bool)
    any_bad = torch.zeros(2, device=logits.device, dtype=torch.int32)
    bad_req = torch.empty(req.numel(),device=logits.device,dtype=torch.int32)
    bad_rows = torch.empty(rows,device=logits.device,dtype=torch.int32)
    _async_kernels()[1][(req.numel(),)](counts, req, slots, any_bad, cu, bad_req,bad_rows,
                                        triton.next_power_of_2(steps+1),num_warps=1)
    dense = dense_scratch(logits)
    sms=torch.cuda.get_device_properties(logits.device).multi_processor_count
    blocks=triton.cdiv(vocab,8192)
    _async_kernels()[2][(min(sms,rows*blocks),)](logits,dense,mapping,temperature,slots,
                    any_bad,bad_rows,vocab,8192,blocks)
    # Use native tables and exact same pivot logic; normal rows never read dense.
    # Table copies are initialization only (same cache as native).
    device = logits.device
    tables = top._TRITON_TABLE_CACHE.get(device)
    if tables is None:
        tables = tuple(torch.tensor(values, dtype=torch.float32, pin_memory=True).to(device, non_blocking=True)
                       for values in (top._NORMAL_CDF_TO_SIGMA_TABLE, top._PERCENTILE_TO_STD_TABLE))
        top._TRITON_TABLE_CACHE[device] = tables
    normal, percentile = tables
    programs = min(sms, rows)
    buf_key = (device, dense.dtype, vocab)
    buffer = top._TRITON_BUFFER_CACHE.get(buf_key)
    if buffer is None or buffer.shape[0] < programs:
        buffer = dense.new_empty((programs, vocab))
        top._TRITON_BUFFER_CACHE[buf_key] = buffer
    topk[(programs,)](slots, counts, any_bad, mapping, dense, vocab, buffer,
                      percentile, normal, k, p, rows,
                      VOCAB_SIZE=vocab, MASK_VALUE=float("-inf"), BLOCK_SIZE=8192,
                      BLOCK_SIZE_TRUNC=4096, TOPK_ENABLED=True, TOPP_ENABLED=True,
                      SPLIT_COVERS_PONLY=False, num_warps=8)
    class Launch:
        def __init__(self, name,kernel):
            self.kernel=kernel
            self.row=name in ("_compute_local_logits_stats_kernel","_compute_local_residual_mass_kernel")
        def __getitem__(self, grid):
            blocks=grid[1] if len(grid)>1 else 1
            launch=self.kernel[(min(sms,grid[0]*blocks),)]
            jobs=bad_rows if self.row else bad_req
            size=any_bad[1:] if self.row else any_bad
            return lambda *a,**kw: launch(slots,counts,any_bad,mapping,jobs,size,blocks,*a,**kw)
    scope = dict(native.__globals__, **{name: Launch(name,kernel) for name, kernel in kernels.items()})
    private = types.FunctionType(native.__code__, scope, native.__name__, native.__defaults__, native.__closure__)
    private.__kwdefaults__ = native.__kwdefaults__
    backup, nbackup = private(dense, draft, tokens, cu, pos, req, mapping, local,
                               temperature, seed, steps, None, use_fp64=fp64,
                               use_block_verification=block, skip_masked_vocab_blocks=True)
    _async_kernels()[3][(req.numel(),)](out, counts, backup, nbackup, steps+1,
                                      triton.next_power_of_2(steps+1), num_warps=1)
    return out, counts


def fused_sparse_rejection(logits,k,p,draft,sidecar,tokens,cu,pos,req,temp,seed,steps,*,block,fp64):
    import flashinfer
    import triton
    import torch
    vals,ids=flashinfer.top_k(logits,K_PAD,sorted=False)
    vals,ids=vals.contiguous(),ids.contiguous()
    out=tokens.new_empty((req.numel(),steps+1),dtype=torch.int64)
    count=tokens.new_empty(req.numel(),dtype=torch.int32)
    q=draft.values if draft is not None else None
    qi=sidecar[0] if sidecar is not None else None
    dk=qi.shape[-1] if qi is not None else 1
    _kernels()[1][(req.numel(),)](
        ids,vals,None,None,None,k,p,q,qi,tokens.contiguous(),cu.contiguous(),
        pos.contiguous(),req.contiguous(),temp.contiguous(),seed.contiguous(),out,count,
        WIDTH=steps+1,DS0=q.stride(0) if q is not None else 0,
        DS1=q.stride(1) if q is not None else 0,DK=dk,DB=triton.next_power_of_2(dk),
        STEPS=qi.shape[1] if qi is not None else steps,HAS_Q=q is not None,
        BLOCK=block,FP64=fp64,CHECK_FALLBACK=True,FUSED=True,R=triton.next_power_of_2(steps+1),num_warps=1)
    return out,count


def async_rejection(logits, k, p, temperature, mapping, local, draft, sidecar,
                    tokens, cu, pos, req, seed, steps, *, block, fp64=False):
    """No data-dependent CPU dispatch: sparse first, masked native completion."""
    out,counts=fused_sparse_rejection(logits,k,p,draft,sidecar,tokens,cu,pos,req,
                                       temperature,seed,steps,block=block,fp64=fp64)
    return masked_native_rejection(logits, k, p, temperature, mapping, local, draft,
                                    tokens, cu, pos, req, seed, steps, out, counts,
                                    block=block, fp64=fp64)
