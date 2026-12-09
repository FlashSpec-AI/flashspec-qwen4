import ast

import functools

import json

import subprocess

import sys

from pathlib import Path

from types import SimpleNamespace as NS

from typing import Any

import pytest

from flashspec_qwen4 import graphs as d

def cfg(mode=0, breakable=True, graph="FULL_AND_PIECEWISE"):
    return NS(
        compilation_config=NS(
            mode=mode, use_breakable_cudagraph=breakable, cudagraph_mode=NS(name=graph)
        ),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
    )

@pytest.mark.parametrize(
    "mode,enabled,graph",
    [
        (0, True, "FULL_AND_PIECEWISE"),
        (3, True, "FULL_AND_PIECEWISE"),
        (0, False, "FULL_AND_PIECEWISE"),
        (0, True, "FULL_DECODE_ONLY"),
    ],
)
def test_resolved_config_fail_closed(mode, enabled, graph):
    if mode == 0 and enabled and graph == "FULL_AND_PIECEWISE":
        assert d.validate(cfg(mode, enabled, graph))["mode"] == 0
    else:
        with pytest.raises(RuntimeError, match="D4 requires"):
            d.validate(cfg(mode, enabled, graph))

def test_audit(monkeypatch):
    def show(command, **kw):
        assert command[0] == "git" and command[3] == "show"
        path = command[4].split(":", 1)[1]
        return "\n".join(needle for part, needle in d.CHECKS.values() if d.FILES[part] == path)

    monkeypatch.setattr(d.subprocess, "check_output", show)
    result = d.audit("/read-only")
    assert not result["gpu_validated"] and set(result["checks"]) == set(d.CHECKS)
    assert "NONE" in result["compilation"]
    monkeypatch.setattr(d.subprocess, "check_output", lambda *a, **kw: "changed")
    with pytest.raises(RuntimeError, match="pinned interface changed"):
        d.audit("/read-only")
