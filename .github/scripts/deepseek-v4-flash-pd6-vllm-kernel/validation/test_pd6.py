# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline contracts for the optional vLLM integration, with no Ascend imports."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from v41_pd import config, source
from v41_pd.decode import protocol
from v41_pd.handoff import validate_handoff
from v41_pd.prefill.placement import inverses, reorder


def test_optional_imports():
    code = """
import sys
import v41_pd.prefill
import v41_pd.decode
import v41_pd.handoff
assert not set(sys.modules).intersection({"pypto_serving","vllm","vllm_ascend","torch_npu","torch","dspark_kernel"})
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize("length", [1, 255, 256, 257, 131072])
def test_snapshot_and_bounds(length):
    items = [0] * (length - 1) + [protocol.VOCAB - 1]
    for factory in (list, tuple, iter):
        value = factory(items)
        saved = protocol.checked_ids(value)
        assert saved == items and saved is not value
        for invalid in [True, -1, protocol.VOCAB, 1 << 150, None, 1.0]:
            with pytest.raises(ValueError):
                protocol.checked_ids(factory([0] * (length - 1) + [invalid]))


def test_one_shot_and_invalid_prompts():
    for tokens in [[], iter([]), [True], (1, -1), [protocol.VOCAB], iter([1, 2.0])]:
        with pytest.raises(ValueError):
            protocol.checked_ids(tokens)


@pytest.mark.parametrize("k", ["3", "5"])
def test_width_is_selected_before_import(k):
    code = """
from v41_pd.config import check_decode_runtime
check_decode_runtime()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        timeout=60,
        env=dict(
            os.environ, PYPTO_V41_DSPARK_K=k, PYPTO_V41_DECODE_BATCH="10", TORCH_DEVICE_BACKEND_AUTOLOAD="0"
        ),
        text=True,
        capture_output=True,
    )
    if k == "5":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and "Select DSpark K5" in result.stderr


def test_reject_synthetic_acceptance(monkeypatch):
    ns = SimpleNamespace
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.speculative_mode",
        ns(SpeculativeMode=ns(DSPARK=1), classify_speculative_mode=lambda _: 1),
    )
    cfg = ns(speculative_config=ns(num_speculative_tokens=5, rejection_sample_method="synthetic"))
    with pytest.raises(ValueError, match="real DSpark"):
        config.check_config(cfg, False, ns(enable_engram=False, enable_engram_offload=False))


def test_prefill_placement():
    path = Path(__file__).resolve().parents[1] / "placement.json"
    doc = json.loads(path.read_bytes())
    mapping = inverses(doc)
    for layer, rows in enumerate(doc["layout"]):
        table = mapping.get(layer, list(range(384)))
        assert [table[e] for row in rows for e in row] == list(range(384))
    doc["layout"][0][0][0] = doc["layout"][0][0][1]
    with pytest.raises(ValueError):
        inverses(doc)
    with pytest.raises(ValueError, match="Incomplete"):
        list(reorder([], mapping))


def export():
    layout = dict(
        layout_version=1,
        group_id=2,
        physical_block_size=128,
        window_size=128,
        in_flight_tokens=6,
        blocks_per_allocation=2,
        pool_type="private",
        allocation_handle=0,
        valid_length=129,
        confirmed_length=129,
        window_start=1,
        first_page_offset=1,
        last_page_valid_length=1,
        page_order=[1, 2],
    )
    return dict(
        remote_host="localhost",
        remote_engine_id="p",
        remote_request_id="rid",
        remote_port=8000,
        remote_ptp_size=1,
        remote_multi_nodes_meta_mapping={},
        do_remote_prefill=True,
        do_remote_decode=False,
        last_token_id=0,
        num_prompt_blocks=9,
        remote_block_ids=[[3, 4], [5], [1, 2], [1, 2]],
        private_circle_layout=layout,
    )


def test_consumer_validates_private_order_and_prompt():
    params = export()
    validate_handoff(params)
    validate_handoff(params, 130)
    with pytest.raises(ValueError, match="length"):
        validate_handoff(params, 128)
    params["remote_block_ids"][2].reverse()
    with pytest.raises(ValueError, match="order"):
        validate_handoff(params, 130)


@pytest.mark.parametrize(
    "field,value",
    [
        ("remote_port", True),
        ("remote_ptp_size", 2),
        ("num_prompt_blocks", 8),
        ("last_token_id", 129280),
        ("do_remote_decode", True),
    ],
)
def test_handoff_rejects_invalid_metadata(field, value):
    with pytest.raises(ValueError):
        validate_handoff(dict(export(), **{field: value}), 130)


def test_first_sampling_keeps_full_support_and_slot_order():
    import torch
    from v41_pd.decode import first_sample

    logits = torch.zeros((1, 4096))
    probs = first_sample.distribution(logits, torch.tensor([0.3]), torch.tensor([0.95]))
    assert torch.count_nonzero(probs) == 4096
    assert torch.equal(first_sample.draw(probs, 17), first_sample.draw(probs, 17))
    values = {
        k: torch.full((12, 2), -1, dtype=torch.int32)
        for k in ("state_tokens", "anchor_ids", "last_sampled", "accepted_ids", "target_sampled_ids")
    }
    values["sample_logits_buf"] = logits.expand(12, -1)
    first_sample.finalize(values, [(1, 4, 0, 17)])
    assert values["state_tokens"][4, 0] == 0 and values["state_tokens"][1, 0] == -1
    assert values["accepted_ids"][1, 0] == 0 and values["target_sampled_ids"][6, 0] == 0


def test_source_manifest_fails_closed(monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(b"{}")
    monkeypatch.setenv("PYPTO_VLLM_DECODE_MANIFEST", str(path))
    monkeypatch.setenv("PYPTO_VLLM_DECODE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="manifest"):
        source.verify(True)


def test_qli_first_match_restores_lookup(monkeypatch):
    from v41_pd.prefill import warmup

    cache = {}
    events = []

    def lookup(*args):
        return cache.setdefault(warmup.specialization(args), object())

    ops = SimpleNamespace(_get_compiled_fused_runner=lookup, _COMPILED_KERNEL=cache, __file__="fake_qli")
    monkeypatch.setitem(sys.modules, "ops", SimpleNamespace(quant_lightning_indexer=ops))
    warmup.prime_qli(0, lambda event, **fields: events.append((event, fields)))
    cold = ops._get_compiled_fused_runner
    with pytest.raises(RuntimeError, match="Duplicate"):
        warmup.prime_qli(0, None)
    assert cold(7) is lookup(7)
    cold(*warmup.TEMPLATES["regular"])
    cold(*warmup.TEMPLATES["regular"])
    cold(*warmup.TEMPLATES["candidate"])
    assert ops._get_compiled_fused_runner is cold
    assert cold(*warmup.CONFIG) is lookup(*warmup.CONFIG)
    assert ops._get_compiled_fused_runner is lookup
    assert events[-1][1]["same_handle"]
    assert [row["template"] for event, row in events if event == "qli_first_use"] == [
        "regular",
        "candidate",
        "streaming",
    ]
    warmup.prime_qli(0, lambda *args, **kwargs: None)
    cache.clear()
    with pytest.raises(RuntimeError, match="first-use"):
        ops._get_compiled_fused_runner(*warmup.CONFIG)


def test_epilogue_primes_all_native_shapes(monkeypatch):
    from v41_pd.prefill import warmup

    entries = []
    monkeypatch.setitem(
        sys.modules,
        "ops.attn_epilogue",
        SimpleNamespace(_compile=SimpleNamespace(cache_info=lambda: SimpleNamespace(_asdict=lambda: {}))),
    )
    monkeypatch.setattr(warmup, "resolve", lambda device, t: entries.append(t))
    warmup.prime_epilogue(None)
    assert entries == list(range(5, 81, 5))


@pytest.mark.parametrize("decode,window", [(False, False), (False, True), (True, False), (True, True)])
def test_image_manifest_enforces_role(monkeypatch, decode, window):
    import hashlib

    role = "decode" if decode else "prefill"
    path = Path(__file__).resolve().parents[1] / f"{role}.manifest.json"
    data = json.loads(path.read_bytes())
    prefix = "PYPTO_VLLM_" + role.upper()
    monkeypatch.setenv(prefix + "_MANIFEST", str(path))
    monkeypatch.setenv(prefix + "_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(source.md, "version", lambda name: data["vllm" if name == "vllm" else "ascend"])
    root = Path("/virtual").resolve()
    plugin = root / "vllm_ascend"
    core = root / "vllm"
    monkeypatch.setattr(source, "paths", lambda: (plugin, core))
    monkeypatch.setattr(source, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(Path, "glob", lambda p, pattern: iter([p / data["binding"]]))
    hashes = {plugin / k: v for k, v in (data["plugin"] | data["python_files"]).items()}
    hashes.update({core / k: v for k, v in data["core"].items()})
    if decode:
        for group, base_dir in [("PLUGIN", plugin), ("VLLM", core)]:
            hashes.update({base_dir / k: v for k, v in data["prefix_pins"][group].items()})
    monkeypatch.setattr(source, "sha", lambda p: hashes[p])
    original = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda p, strict=False: original(p))
    monkeypatch.delenv("PD_D5_RECEIVE_WINDOW", raising=False)
    monkeypatch.setenv("PD_RECEIVE_WINDOW", str(int(window)))
    if decode and window:
        with pytest.raises(RuntimeError, match="scheduler.py"):
            source.verify(decode)
        hashes[core / "v1/core/sched/scheduler.py"] = data["receive_window_scheduler"]
    assert source.verify(decode)["binding"] == data["binding"]
    hashes[plugin / source.REPLAY_PATH] = "wrong"
    with pytest.raises(RuntimeError, match="Unexpected Ascend source"):
        source.verify(decode)


def test_tie_break_is_bounded_by_load_and_ttl(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    path = Path(__file__).resolve().parents[1] / "pd_proxy.py"
    spec = importlib.util.spec_from_file_location("pd_example_proxy", path)
    proxy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, proxy)
    spec.loader.exec_module(proxy)
    monkeypatch.setattr(proxy, "_HINT_ENABLED", True)
    data = {"model": "v41", "messages": [{"role": "user", "content": "hello"}]}
    hints = proxy._d_hints(data)
    assert hints and hints != proxy._d_hints(dict(data, cache_salt="other"))
    a, b = [SimpleNamespace(active_tokens=3, d_prefix_history={}, ordinal=i) for i in range(2)]
    pool = SimpleNamespace(servers={"a": a, "b": b}, tainted=set())
    proxy._remember_d(b, hints, 10)
    assert proxy._d_tie(pool, "a", hints, 11) == "b"
    b.active_tokens = 4
    assert proxy._d_tie(pool, "a", hints, 11) == "a"
    b.active_tokens = 3
    assert proxy._d_tie(pool, "a", hints, 10 + proxy._HINT_SECONDS) == "a"
    pool.tainted.add("b")
    assert proxy._d_tie(pool, "a", hints, 11) == "a"


def test_prefill_worker_boundaries():
    # The fake modules must not affect other tests or optional backend detection.
    program = """
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

class Native:
    def load_model(self):
        return "native-loaded"
    def execute_model(self,batch):
        return ("executed",batch)
    def sample_tokens(self,grammar):
        return ("sampled",grammar)

sys.modules["vllm_ascend.worker.worker"] = NS(NPUWorker=Native)
from v41_pd.prefill import worker
from v41_pd.prefill import warmup
assert "v41_rank" not in sys.modules and "dspark_kernel" not in sys.modules
cache = NS(hits=2,misses=1)
sys.modules["ops.attn_epilogue"] = NS(_compile=NS(cache_info=lambda:cache))
v = worker.WarmPrefillWorker()
v.device = "cpu:0"
v.vllm_config = NS(parallel_config=NS(data_parallel_rank=3))
with patch.dict("os.environ", {"AX_EP_PRIME":"1"}, clear=True):
    with patch.object(warmup,"prime_qli") as qli, patch.object(warmup,"prime_epilogue",return_value={}) as ep:
        assert v.load_model()=="native-loaded"
        qli.assert_called_once_with(3,worker.audit)
        ep.assert_called_once()
    batch=NS(num_scheduled_tokens={"first":3},total_num_scheduled_tokens=3)
    assert v.execute_model(batch)==("executed",batch)
    assert v.sample_tokens("grammar")==("sampled","grammar")
    assert v.capture is None
"""
    subprocess.run([sys.executable, "-B", "-c", program], check=True, timeout=90)


def test_checkpoint_load_failure_restores_filter():
    from v41_pd.prefill.placement import during_load

    class Model:
        def load_weights(self, weights):
            raise ValueError("load failed")

    parallel = SimpleNamespace(enable_ep_weight_filter=True)
    original = Model.load_weights
    with pytest.raises(ValueError, match="load failed"):
        with during_load(Model, parallel, {}):
            assert not parallel.enable_ep_weight_filter
            Model().load_weights([])
    assert Model.load_weights is original
    assert parallel.enable_ep_weight_filter


def checked_limits(history, target, prompts, lengths, rows, native_count, private_count):
    """Offline validator for CPU snapshots taken while all allocations are held."""
    import torch

    if (
        rows not in (64, 128)
        or not prompts
        or len(prompts) != len(lengths)
        or any(
            t.ndim != 2
            or len(t) != len(prompts)
            or t.dtype != torch.int32
            or t.device.type != "cpu"
            or not t.is_contiguous()
            for t in (history, target)
        )
    ):
        raise ValueError("Invalid table contract")
    private = set()
    limits = []
    for h, t, prompt, length in zip(history, target, prompts, lengths, strict=True):
        if type(prompt) is not int or type(length) is not int or prompt < 1 or length < prompt * rows // 128:
            raise ValueError("Invalid prompt or visible length")
        full = prompt // 128
        pages = (length + rows - 1) // rows
        src = h[:full].tolist()
        dst = t[:pages].tolist()
        if (
            full > h.numel()
            or len(set(src)) != full
            or any(not 0 < x < native_count for x in src)
            or pages > t.numel()
            or len(set(dst)) != pages
            or any(not 0 <= x < private_count for x in dst)
            or not private.isdisjoint(dst)
        ):
            raise ValueError("Invalid page reference or private page conflict")
        private.update(dst)
        limits.append(full)
    return torch.tensor(limits, dtype=torch.int32)


@pytest.mark.parametrize("rows", [64, 128])
def test_page_snapshot_rejects_aliases_and_overflow(rows):
    import torch

    history = torch.tensor([[1, 2], [2, 1]], dtype=torch.int32)
    target = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    args = ([256, 256], [2 * rows, 2 * rows], rows, 3, 4)
    assert checked_limits(history, target, *args).tolist() == [2, 2]
    for name, index, value in (("history", 1, 1), ("history", 0, 3), ("target", 2, 1), ("target", 3, 4)):
        h, t = history.clone(), target.clone()
        (h if name == "history" else t).view(-1)[index] = value
        with pytest.raises(ValueError, match="Invalid page reference"):
            checked_limits(h, t, *args)


@pytest.mark.parametrize(
    "opts",
    [
        {"temperature": True},
        {"temperature": -0.1},
        {"top_p": 0},
        {"seed": 1 << 63},
        {"top_k": 8},
        {"min_p": 0.1},
        {"n": 2},
        {"logit_bias": {"1": 1}},
    ],
)
def test_sampling_rejected_by_wire_and_worker(opts):
    data = dict({"temperature": 0.7, "max_tokens": 8}, **opts)
    assert config.sampling_error(data.get)
    with pytest.raises(ValueError):
        protocol.check_sample(SimpleNamespace(**data))


def test_greedy_wire_limits_before_normalization():
    data = dict(temperature=0, top_k=1, max_tokens=8)
    assert config.sampling_error(data.get) is None
    protocol.check_sample(SimpleNamespace(**data))
    assert config.sampling_error({**data, "top_k": -2}.get)


def test_acceptance_uses_only_the_live_prefix():
    req = SimpleNamespace(ready=True, remaining=1, rid="r", slot=0, generation=1)
    ledger = object.__new__(protocol.Ledger)
    ledger.live, ledger.epochs = {"r": req}, [1]
    assert ledger.preview(req, 2, [1, 2, -1]) == [1]
    for count, ids in [(True, [1]), (0, []), (7, [1] * 7), (2, [1])]:
        with pytest.raises(RuntimeError, match="Invalid DSpark completion"):
            ledger.preview(req, count, ids)
    for ids in ([1, -1], [True], [protocol.VOCAB]):
        with pytest.raises(ValueError, match="token IDs"):
            ledger.preview(req, len(ids), ids)
    req.ready = False
    with pytest.raises(RuntimeError, match="First position"):
        ledger.preview(req, 2, [1, 2])


def test_full_decode_requires_one_verification_window_per_slot(monkeypatch):
    ns = SimpleNamespace
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.speculative_mode",
        ns(SpeculativeMode=ns(DSPARK=1), classify_speculative_mode=lambda _: 1),
    )
    cfg = ns(
        speculative_config=ns(num_speculative_tokens=5),
        parallel_config=ns(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=8,
            enable_expert_parallel=True,
        ),
        cache_config=ns(block_size=128, enable_prefix_caching=True),
        scheduler_config=ns(
            max_num_seqs=config.CAPACITY,
            async_scheduling=True,
            max_num_batched_tokens=config.CAPACITY * config.WIDTH - 1,
        ),
    )
    with pytest.raises(ValueError, match="token budget"):
        config.check_config(cfg, True, ns(enable_engram=False, enable_engram_offload=False))
