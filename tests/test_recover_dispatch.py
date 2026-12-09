"""Exercise actual lazy prepare control flow without importing GPU runtime types."""
import ast
import copy
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from flashspec_qwen4 import lazy, runtime


@pytest.mark.parametrize('prefill', [False, True])
@pytest.mark.parametrize('mode', ['NONE', 'CUDAGraphMode.NONE'])
def test_dynk_eager_flushes_then_prepares_without_lazy(prefill, mode):
    recover = runtime.module('recover')
    state = NS(_r7b_graphs_ready=True,
               vllm_config=NS(compilation_config=NS(max_cudagraph_capture_size=256)))
    batch = NS(req_ids=[f'r{i}' for i in range(16)], idx_mapping_np=np.arange(16),
               is_prefilling_np=np.array([prefill] + [False]*15),
               num_tokens=192, num_tokens_after_padding=192, num_reqs=16)
    events = []
    group = NS(lazy_step=True, pending=True)

    def flush_all():
        events.append('flush')
        group.pending = False

    def prepare(state, batch, mode):
        assert not group.pending and group.lazy_step is False
        assert recover.require_runtime_full(recover.runtime_batch_info(state, batch, mode)) is False
        events.append('eager prepare')
        return 'native metadata'

    # Run the installed lazy wrapper's real body, retaining its call order.
    tree = ast.parse(inspect.getsource(lazy.install))
    node = next(n for n in tree.body[0].body if isinstance(n, ast.FunctionDef) and n.name=='prepare_attn')
    scope = dict(mode='lazy', lazy_step=lazy.lazy_step, groups={0:group}, requests={},
                 flush_all=flush_all, prepare=prepare)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)], type_ignores=[])),
                 '<lazy-prepare-cpu>', 'exec'), scope)
    assert scope['prepare_attn'](state, batch, mode) == 'native metadata'
    assert events == ['flush', 'eager prepare']


@pytest.mark.parametrize('mode', ['PIECEWISE', 'CUDAGraphMode.PIECEWISE', 'FULL_AND_PIECEWISE', 'UNKNOWN'])
def test_decode_replay_still_rejects_non_full_modes(mode):
    recover = runtime.module('recover')
    info = dict(graphs_ready=True, has_prefill=False, actual_B=192,
                max_capture_tokens=256, graph_mode=mode)
    with pytest.raises(RuntimeError, match='FULL required'):
        recover.require_runtime_full(info)
    # The strict graph helper itself is unchanged, even for NONE.
    with pytest.raises(RuntimeError, match='FULL required'):
        recover.require_full('NONE')
    assert recover.require_runtime_full(dict(info, graph_mode='FULL')) is True
