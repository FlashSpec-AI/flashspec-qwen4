import io
import json
from types import SimpleNamespace

import pytest

from flashspec_qwen4 import bench


class Response(io.BytesIO):
    status = 200


def test_streamed_usage_and_sampling(monkeypatch):
    def request(req, timeout):
        payload=json.loads(req.data)
        assert payload['temperature']==1.0 and payload['top_k']==20
        assert payload['top_p']==0.95 and payload['stream']
        return Response(b'data: {"choices":[]}\n\ndata: {"usage":{"completion_tokens":12}}\n\ndata: [DONE]\n')
    monkeypatch.setattr(bench,'urlopen',request)
    assert bench.complete('http://test','hello')==12


def test_missing_usage_and_errors_fail(monkeypatch):
    for event in ({'choices':[]},{'error':{'message':'failed'}}):
        monkeypatch.setattr(bench,'urlopen',lambda *a,**kw:Response(b'data: '+json.dumps(event).encode()+b'\n'))
        with pytest.raises(RuntimeError):bench.complete('http://test','hello')


def test_invalid_bench():
    with pytest.raises(ValueError):bench.run(SimpleNamespace(concurrency=0,duration=30))
