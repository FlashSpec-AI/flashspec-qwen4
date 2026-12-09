"""CPU contracts for the new profile, portable plans and graph arenas."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from flashspec_qwen4 import (cli, gate, hc_pad, cutlass_streamk as sk,
    hc_vec128 as hc, ple_green_ctx as ple, moe_tail, balanced_humming as h)


@pytest.mark.parametrize("profile", ["balanced","c16"])
@pytest.mark.parametrize("fixed", [False,True])
def test_balanced_profile(profile,fixed,tmp_path):
    a=SimpleNamespace(profile=profile,concurrency=None,green_ctx_sms=None,fixed_k=fixed,
                      receipts_dir=tmp_path,host="127.0.0.1",port=8000)
    cmd,env=cli.plan(a)
    spec=json.loads(cmd[cmd.index("--speculative-config")+1])
    engram=json.loads(cmd[cmd.index("--engram-config")+1])
    assert spec["num_speculative_tokens"]==7 and spec["enable_adaptive_verification"]==(not fixed)
    assert cmd[cmd.index("--moe-backend")+1]=="humming" and not engram["cpu_offload"]
    assert env["Q35_FP8_R8_GREEN_CTX_SMS"]=="48"
    assert env["Q35_FP8_R8_ASYNC_MIN_REQS"]=="16"
    assert env["Q35_FP8_HC_PAD264_MIN_ROWS"]=="64"
    assert env["Q35_FP8_FAST_SAMPLER_MIN_ROWS"]=="16"
    assert env["Q35_FP8_GDN_DEFER_W"]=="2"
    assert env["Q35_FP8_R13_C16_HUMMING"]=="1"
    assert cmd[cmd.index("--max-num-seqs")+1]=="24"
    assert env["Q35_FP8_R14_HC_UP_C16"]=="1"
    assert env["Q35_FP8_GDN_SPLITV_FIX"]=="1"
    assert env["Q35_FP8_R11B_PLE_GREEN_CTX"]==env["Q35_FP8_R11B_CUTLASS_STREAMK"]=="0"
    assert env["Q35_FP8_R12_HC_VEC128"]==env["Q35_FP8_R12_MOE_TAIL"]=="0"
    assert env["Q35_R4_CALIBRATE_AV"]==str(int(not fixed))
    assert all(Path(env[k]).name==v for k,v in cli.BALANCED.items())
    a.green_ctx_sms=80
    with pytest.raises(ValueError):cli.plan(a)


@pytest.mark.parametrize("profile,active",[
    ("low-latency",("Q35_FP8_R12_HC_VEC128","Q35_FP8_R12_MOE_TAIL")),
    ("high-throughput",("Q35_FP8_R11B_CUTLASS_STREAMK","Q35_FP8_R11B_PLE_GREEN_CTX"))])
def test_advanced_switches_and_receipts(profile,active,tmp_path):
    a=SimpleNamespace(profile=profile,concurrency=None,green_ctx_sms=None,
                      receipts_dir=tmp_path,host="localhost",port=8000)
    _,env=cli.plan(a)
    assert all(env[k]=="1" for k in active)
    assert env["Q35_FP8_R14_HC_UP_C16"]=="0"
    assert Path(env["Q35_FP8_BF16_GEMM_CACHE"]).name=="bf16.json"
    assert env["Q35_FP8_R11B_PLE_GREEN_CTX_SMS"]=="16"
    for k,v in {**cli.RECEIPTS,**(cli.LOW if profile=="low-latency" else cli.HIGH)}.items():
        assert Path(env[k]).name==v
        Path(env[k]).write_text('{"passed":true}')
    cli.require_receipts(env)
    path=tmp_path/("hc_vec128.json" if profile=="low-latency" else "cutlass_streamk.json")
    path.write_text('{"kind":"candidate-plans-not-receipt"}')
    with pytest.raises(ValueError,match="GPU receipt"):cli.require_receipts(env)


def test_rebuild_plans_order(monkeypatch,tmp_path):
    calls=[]
    def run(cmd,env,check):
        name,path=cmd[-2:]
        assert env["VLLM_USE_DEEP_GEMM"]=="0" and check
        calls.append(name)
        Path(path).write_text('{"passed":true}')
    monkeypatch.setattr(gate.subprocess,"run",run)
    gate.rebuild(tmp_path)
    assert len(calls)==len(set(calls))==17
    assert calls.index("cutlass_streamk")>calls.index("streamk")>calls.index("bf16")
    assert calls.index("bf16_balanced")>calls.index("bf16")
    assert "ple_green_ctx" in calls and "c1_pdl_chain" in calls
    calls.clear();gate.rebuild(tmp_path,"c16")
    assert tuple(calls)==gate.COMMON+gate.BALANCED


def test_candidates_and_exact_coverage():
    for name in ("cutlass_plans","hc_vec128_plans","moe_tail_plans","hc_balanced",
                 "humming_balanced","balanced_round14"):
        d=gate.seeds(name)
        assert d["kind"]=="candidate-plans-not-receipt" and "passed" not in d and "digest" not in d
    plans=gate.seeds("cutlass_plans")["plans"]
    assert len(plans)==318 and all(sk.geometry(*map(int,k.split("x"))) for k in plans)
    assert all(0<=v["tile"]<len(sk.TILES) for v in plans.values())
    assert (128,128,64,4) not in sk.TILES
    certified={key:dict(p,passed=True) for key,p in plans.items()}
    key=next(iter(certified));m,n,k=map(int,key.split("x"))
    assert sk.choose(certified,m,n,k)==certified[key]
    assert sk.choose({},m,n,k) is None and sk.choose(certified,1296,n,k) is None
    assert hc_pad.pad_min_rows({"Q35_FP8_HC_PAD264_MIN_ROWS":"64"})==64
    assert hc_pad.pad_rows_eligible(64,64) and not hc_pad.pad_rows_eligible(63,64)
    assert hc_pad.balanced_coverage(dict(passed=True,certified=["64:272"]),64,272)
    assert not hc_pad.balanced_coverage(dict(passed=True,certified=["64:272"]),64,260)
    assert gate.seeds("balanced_round14")["gdn_split_v"]==1


def test_graph_arenas_no_capture_wait(monkeypatch):
    stream=SimpleNamespace(cuda_stream=1,synchronize=Mock(),wait_event=Mock(side_effect=AssertionError))
    cuda=SimpleNamespace(current_stream=lambda d:stream,is_current_stream_capturing=lambda:False)
    fake=SimpleNamespace(cuda=cuda,device=lambda d:d,uint8="byte",float32="float",int32="int",
                         empty=lambda *a,**k:object(),zeros=lambda *a,**k:object())
    monkeypatch.setitem(sys.modules,"torch",fake)
    arena=sk.Arena(512,2,"cuda")
    scratch=hc.Scratch("cuda",2)
    assert stream.synchronize.call_count==2
    cuda.is_current_stream_capturing=lambda:True
    a,b=arena.acquire("cuda"),scratch.acquire("cuda")
    stream.cuda_stream=2
    c,d=arena.acquire("cuda"),scratch.acquire("cuda")
    assert a is not c and b is not d
    stream.cuda_stream=3
    assert arena.acquire("cuda") is None and scratch.acquire("cuda") is None
    stream.cuda_stream=1
    assert arena.acquire("cuda") is a and scratch.acquire("cuda") is b
    assert stream.synchronize.call_count==2 and stream.wait_event.call_count==0


@pytest.mark.parametrize("row_bytes", [128,256,512])
def test_ple_row_width_and_handle_lifetime(row_bytes):
    fallback=object();green=object();ctx=object();raw=object()
    fake=SimpleNamespace(cuda=SimpleNamespace(Stream=lambda device:fallback,
        get_device_capability=lambda device:(12,0),
        get_device_properties=lambda device:SimpleNamespace(multi_processor_count=188)))
    owner=SimpleNamespace(_uva_weight=SimpleNamespace(device="cuda"),
        embedding_dim=row_bytes,weight=SimpleNamespace(element_size=lambda:1),
        tp_size=1,etp_data_parallel_size=1)
    creator=lambda *a:(green,ctx,raw,16)
    result=ple.make_stream(owner,fake,creator=creator)
    if row_bytes in (128,256):
        assert result is green and owner._r11b_ple_green_handles==(ctx,raw,green)
    else:assert result is fallback


def test_humming_alignment_transaction():
    ex=SimpleNamespace(w13_tuning_config="old1",w2_tuning_config="old2",
                       w13_tuning_config_str="str1",w2_tuning_config_str="str2")
    with pytest.raises(RuntimeError),h.configured(ex,128,[{"bm":8},{"bm":16}]):
        assert ex.w13_tuning_config==[[0,1024,{"bm":8}]]
        assert ex.w2_tuning_config==[[0,1024,{"bm":16}]]
        raise RuntimeError("native fallback")
    assert ex.w13_tuning_config=="old1" and ex.w2_tuning_config_str=="str2"


def test_hc_ownership_and_tail_patch():
    for cfg in range(len(hc.CONFIGS)):
        assert sorted(k for chunk in hc.ownership(cfg) for k in chunk)==list(range(8192//hc.CONFIGS[cfg][2]))
    src="def forward(self):\n    if shared_output is not None:\n        result = shared_output + fused_output\n    else:\n        result = fused_output\n"
    assert "_r12_sum_result(shared_output, fused_output)" in moe_tail.patch_forward(src)


def test_balanced_r14_exact_candidates_and_receipt(monkeypatch,tmp_path):
    from flashspec_qwen4 import bf16_gemm,gdn_projection
    frozen=gate.seeds("balanced_round14")
    plans=frozen["bf16_plans"]
    assert len(plans)==10
    assert plans["72x12352x2048"]["config"]==[64,64,64,4]
    assert plans["88x12352x2048"]["config"]==[64,128,64,4]
    assert plans["64x2048x512"]=={"backend":"lt","algo":3}
    assert frozen["max_num_seqs"]==24
    assert gdn_projection.choose_split_v(16,24)==1
    up=frozen["hc_up_plans"]
    assert len(up)==8 and "64x8192x256" not in up
    assert up["96x8192x256"]["config"]==[64,64,64,4]
    assert up["128x8192x256"]["config"]==[128,64,64,4]
    fingerprint={"test":"local"}
    monkeypatch.setattr(bf16_gemm,"fingerprint",lambda:fingerprint)
    base=tmp_path/"bf16.json"
    base.write_text(json.dumps(dict(passed=True,fingerprint=fingerprint,
        plans={"64x2048x512":{"backend":"native","passed":True,"faster_than_native":False}})))
    def gpu_stub(stream=False,plans=None,balanced=False):
        assert balanced
        return dict(plans={k:dict(p,passed=True,faster_than_native=k!="64x2048x512")
                          for k,p in plans.items()},rows=[])
    monkeypatch.setattr(gate,"gemm_gate",gpu_stub)
    receipt=gate.balanced_bf16_gate(base)
    assert receipt["plans"]["64x2048x512"]["backend"]=="native"
    assert bf16_gemm.select(receipt,72,12352,2048)["config"]==[64,64,64,4]
    assert hc_pad.balanced_up_config(receipt,128)==(128,64,64,4)
    assert hc_pad.balanced_up_config(receipt,64) is None
    assert hc_pad.balanced_up_config(receipt,129) is None
    assert hc_pad.balanced_up_config(frozen,128) is None
