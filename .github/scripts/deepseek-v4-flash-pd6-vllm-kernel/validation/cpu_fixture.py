# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host fixture. Real Worker, rank, BatchState, native routes, source conversion, readback."""

import contextlib
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from v1_fixture import KVConnectorOutput, request
from v1_fixture import ModelRunnerOutput as Output
from v41_pd.decode.protocol import Ledger

FAMILIES = ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool")


def native(length, value):
    blocks = [3, 1, 4, 2][: (length + 127) // 128]
    pages = {}

    def add(key, rows, width):
        buf = torch.zeros((5, rows, 1, width), dtype=torch.uint8)
        for n, block in enumerate(blocks):
            buf[block, :, :, 0] = value + n
        if width in (320, 544):
            off = 256 if width == 320 else 512
            buf[:, :, :, off:].view(torch.bfloat16).fill_(1.0)
        pages[key] = (buf, blocks.copy())

    for kind, num in (("window", 40), ("draft", 3)):
        for layer in range(num):
            add((kind, layer), 128, 544)
    for layer in (2, 8, 14, 20):
        for kind, width in zip(FAMILIES, (320, 64, 4)):
            add((kind, layer), 128 if layer == 20 else 64, width)
        if layer != 20:
            ring = torch.arange(32, dtype=torch.float32).view(1, 32, 1, 1).expand(5, 32, 1, 1024)
            pages["state_cache_pool", layer] = (ring, [3])
    return pages


def worker_for(src):
    modules, groups, blocks = {}, [], []
    for (family, idx), (tensor, pages) in src.items():
        if family == "index_cache_scale_pool":
            continue
        prefix = "mtp" if family == "draft" else "layers"
        suffix = {
            "compressed_cache_pool": "long_kv_cache",
            "index_cache_pool": "indexer.k_cache",
            "state_cache_pool": "compressor.state_cache",
        }.get(family, "swa_cache")
        name = f"model.{prefix}.{idx}.self_attn.{suffix}"
        if family == "index_cache_pool":
            tensor = (tensor, src["index_cache_scale_pool", idx][0])
        modules[name] = NS(kv_cache=tensor)
        groups.append(NS(layer_names=[name]))
        blocks.append(pages)
    return NS(
        model_runner=NS(kv_cache_config=NS(kv_cache_groups=groups)),
        vllm_config=NS(compilation_config=NS(static_forward_context=modules)),
    ), tuple(blocks)


LAYERS = (2, 8, 14, 20)


def inputs(n, count):
    src = native(n, 9)
    for layer in LAYERS:
        rows = 128 if layer == 20 else 64
        width = 58368 if rows == 128 else 65536
        raw = torch.full((count * width + 128,), 211, dtype=torch.uint8)[64:-64].view(count, width)
        for name, size, start in zip(FAMILIES, (320, 64, 4), (0, 320, 384), strict=True):
            x = raw[:, rows * start : rows * (start + size)].view(count, rows, 1, size)
            x.fill_(13)
            if size == 320:
                x[..., 256:].view(torch.bfloat16).fill_(1.0)
            elif size == 4:
                x.fill_(127)
            src[name, layer] = x, []
    return src


class Native:
    def execute_model(self, b):
        assert not b.total_num_scheduled_tokens and not b.num_scheduled_tokens
        self.receipt = KVConnectorOutput(finished_recving={"receipt"}, invalid_block_ids=set())
        return Output([], {}, [], kv_connector_output=self.receipt)

    def sample_tokens(self, *a):
        self.phase.append("sample")
        raise AssertionError

    def execute_dummy_batch(self):
        self.phase.append("dummy")
        raise AssertionError


with patch.dict(
    sys.modules,
    {"vllm.v1.outputs": NS(AsyncModelRunnerOutput=object), "vllm_ascend.worker.worker": NS(NPUWorker=Native)},
):
    from v41_pd.decode.worker import OnlineWorker
from v41_pd.decode.buffers import BatchState
from v41_pd.decode.rank import OnlineRank, Readback


class Routing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        from prepare_v41 import specialize

        specialize("native_w13")

    def setUp(self):
        text = dict(
            model_type="deepseek_v41_text",
            num_hidden_layers=40,
            n_routed_experts=16,
            vocab_size=129280,
            hidden_size=5120,
            num_attention_heads=128,
            max_position_embeddings=1048576,
            head_dim=512,
            index_head_dim=128,
            hc_mult=4,
            rms_norm_eps=1e-6,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer_id=20,
            compress_ratios=[0] * 40,
        )
        for i in text["index_source_layer_ids"]:
            text["compress_ratios"][i] = 2 if i < 20 else 1
        with tempfile.TemporaryDirectory() as model:
            (Path(model) / "config.json").write_text(
                json.dumps(dict(model_type="deepseek_v41", text_config=text))
            )
            self.state = BatchState(model, None, 0, "cpu", {}, 512)
        self.src = inputs(512, 64)
        provider, _ = worker_for(self.src)
        self.cursor = 1
        self.stream = NS(synchronize=self.wait)
        self.syncs = 0
        self.submit_failed = self.fail_sync = False
        self.enterContext(patch.object(torch, "npu", NS(current_stream=lambda: self.stream), create=True))
        self.enterContext(patch("dspark_kernel.rank_local_stage", self.stage))
        w = self.w = OnlineWorker()
        w.ledger = Ledger(512)
        w.model_runner, w.vllm_config = provider.model_runner, provider.vllm_config
        w.phase, w.group, w._status, w._result_group, w._result_status = [], None, None, None, None
        w._lock, w._gate_counts = threading.Lock(), {}
        rank = w.online = OnlineRank.__new__(OnlineRank)
        # The simulated graph supplies token IDs directly, not a language head.
        self.enterContext(patch("v41_pd.decode.first_sample.finalize"))
        rank.request = self.state
        rank.rank = 0
        rank.stream = self.stream
        rank.capture = False
        rank.allow_requantize = False
        rank.slots = [self.ticket(), self.ticket()]
        rank.next_slot = 0
        rank.verify = lambda: None
        rank.kernel = NS(submit=None)
        rank.kv_ready = True
        self.state.routes.attach(w, self.state.ptrs)

    def ticket(self):
        t = Readback.__new__(Readback)
        t.counts = torch.zeros_like(self.state.values["accepted_counts"])
        t.tokens = torch.zeros_like(self.state.values["accepted_ids"])
        t.done = NS(synchronize=lambda: None, record=lambda stream: None)
        t.size = None
        return t

    @contextlib.contextmanager
    def stage(self, *a, **kw):
        yield

    def wait(self):
        self.syncs += 1
        if self.fail_sync:
            raise RuntimeError("sync failed")

    def new(self, rid, n=257, limit=24):
        r = request(rid, limit)
        r.prompt_token_ids = [9] * n
        r.num_computed_tokens = n - 1
        stop = self.cursor + (n + 127) // 128
        assert stop <= 64
        ids = list(range(self.cursor, stop))
        self.cursor = stop
        for layer in LAYERS:
            for family in FAMILIES:
                t, _ = self.src[family, layer]
                self.src[family, layer] = t, ids
        _, r.block_ids = worker_for(self.src)
        return r
