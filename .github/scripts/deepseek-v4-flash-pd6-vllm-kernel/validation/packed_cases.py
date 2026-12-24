# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU only. Exercise real conversion, scheduler metadata, and slot reuse."""

import hashlib
import json
import math
import sys
import time
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from cpu_fixture import FAMILIES, Routing, inputs
from first_tests import simulate
from v1_fixture import schedule
from v41_pd.decode import transfer_four as tf
from v41_pd.decode.packed_prefix import (
    FIELD,
    PackedHistory,
    PageVersions,
    describe,
)


class Base:
    def schedule(self):
        return self.batch

    def add_request(self, req):
        self.requests[req.request_id] = req

    def _update_from_kv_xfer_finished(self, out):
        self.finished_recving_kv_req_ids.update(out.finished_recving)

    def _update_waiting_for_remote_kv(self, req):
        return True


with patch.dict(
    sys.modules,
    {"vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=Base), "vllm.v1.request": NS(Request=object)},
):
    from v41_pd.decode.prefix_policy import ReceivedPrefix
    from v41_pd.decode.prefix_scheduler import PrefixScheduler

report = {}


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Routing.setUpClass()

    def setUp(self):
        self.ctx = c = Routing()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.calls = []
        c.w.online.allow_requantize = True
        c.w.online.kernel.submit = lambda v: simulate(c, v)

    def test_bridge(self):
        c = self.ctx
        page = NS(block_id=1, is_null=False, ref_cnt=1, block_hash=b"k" + bytes(4), block_hash_num_tokens=128)
        s = PrefixScheduler.__new__(PrefixScheduler)
        s.kv_cache_manager = NS(get_blocks=lambda rid: NS(blocks=([page], [], [], [])))
        s.requests = {}
        s._versions = PageVersions()
        s._closed_receives = OrderedDict()
        s.finished_recving_kv_req_ids = set()
        s.waiting, s.skipped_waiting, s.running = [], [], []
        s.max_num_running_reqs = 5
        events = []
        p = s.received = ReceivedPrefix.__new__(ReceivedPrefix)
        p.validate = lambda sched, req: 255
        p.publish_native = lambda req, n: self.assertEqual(n, 128)
        p.event = lambda name, req, **kw: events.append((name, kw))
        stats = []

        def wave(rid, old=None):
            c.cursor = 1
            b = s.batch = schedule([c.new(rid, 256)], finished=[old] if old else [])
            b.private_circle_metadata = {
                rid: dict(
                    confirmed_length=255,
                    draft_write_start=255,
                    pool_type="private",
                    allocation_handle=0,
                    layout_version=1,
                    physical_block_size=128,
                    window_size=128,
                    blocks_per_allocation=2,
                    num_allocations=2,
                    private_num_blocks=5,
                    in_flight_tokens=0,
                    draft_ring_dirty=True,
                )
            }
            req = NS(request_id=rid, block_hashes=[b"k"])
            s.add_request(req)
            req._d_prefix_start = time.monotonic_ns()
            req._d_transfer = (None, (1,) if old else (), 0)
            s.running = [0] * 5
            s._update_from_kv_xfer_finished(NS(finished_recving={rid}))
            s.running = []
            self.assertTrue(s._update_waiting_for_remote_kv(req))
            self.assertEqual(events[-1][0], "admission_time")
            self.assertTrue(events[-1][1]["full_at_receipt"])
            self.assertGreaterEqual(events[-1][1]["receipt_to_admit_us"], 0)
            self.assertIs(s.schedule(), b)
            self.assertIn(FIELD, b.private_circle_metadata[rid])
            c.w.execute_model(b)
            self.assertEqual(c.w.sample_tokens(None).sampled_token_ids, [[42]])
            stats.append(c.state.packed_stats)
            return req

        # An exactly nonrepresentable scale requires a repair under the D policy.
        src = c.src[FAMILIES[0], 2][0]
        src[1, 0, 0, 256:].view(torch.bfloat16)[0] = 2.0**-10
        wave("a")
        req = wave("b", "a")
        self.assertEqual(stats[-1]["packed_repaired_groups"], 1)
        page.block_hash = bytes(bytearray(page.block_hash))
        wave("c", "b")
        self.assertEqual([r["packed_pages"] for r in stats], [0, 1, 0])
        for k, v in [
            ("ref_cnt", 0),
            ("block_hash", None),
            ("block_hash", b"z" + bytes(4)),
            ("block_hash_num_tokens", 127),
            ("is_null", True),
            ("block_id", 2),
        ]:
            with patch.object(page, k, v):
                self.assertIsNone(describe(s.kv_cache_manager, req, (1,), 255, s._versions))
        c.state.reuse_packed = False
        wave("d", "c")
        self.assertEqual(stats[-1], {})
        self.assertIsNone(c.state.packed.entries[0])
        report["bridge"] = stats

    def test_large(self):
        c = self.ctx
        src = inputs(512, 1026)
        for (family, i), (t, _) in src.items():
            if family in FAMILIES:
                src[family, i] = t, list(range(1, 1025))
                if family == FAMILIES[0]:
                    t[..., 0] = torch.arange(1026, dtype=torch.int32).to(torch.uint8).view(-1, 1, 1)
            elif family in ("window", "draft"):
                src[family, i] = t, [1 + j % 3 for j in range(1024)]
        length = 131071
        shapes = {
            name: [(2048, r, 1, w) for r in (64, 64, 64, 128)] for name, w in zip(FAMILIES, (288, 64, 4))
        }
        plan = NS(
            request_slots=2,
            source_shapes=lambda n: shapes[n] if n in shapes else c.state.plan.source_shapes(n),
        )
        vals = c.state.values.copy()
        for name in FAMILIES:
            vals[name] = torch.zeros(sum(map(math.prod, shapes[name])), dtype=torch.uint8)
        names = (*FAMILIES, "window_cache_pool", "draft_window_cache", "state_cache_pool")

        def snapshot():
            return {
                n: hashlib.sha256(vals[n].contiguous().view(torch.uint8).numpy()).hexdigest() for n in names
            }

        cache = PackedHistory(2)
        ids = tuple(range(1, 1024))
        report["large"] = cases = {}

        def run(name, slot, hint, expected):
            args = (src, vals, plan, c.state.layers, slot, length, 131072)
            kwargs = dict(allow_requantize=True, draft_start=length)
            records = []
            encoded = []
            old = tf.encode_compressed

            def count(raw):
                encoded.append(len(raw))
                return old(raw)

            errors = []
            with patch.object(tf, "encode_compressed", count):
                changed, _ = tf.transfer(
                    *args, **kwargs, metrics=errors, packed=cache, hint=hint, decisions=records
                )
            (selection,) = records
            self.assertEqual(selection.pages, expected)
            self.assertEqual(changed, len(errors))
            self.assertEqual(sum(encoded), 327676 - 320 * expected)
            cache.publish(slot, selection, errors + list(selection.errors))
            actual = snapshot()
            full = []
            with patch.object(tf, "encode_compressed", count):
                tf.transfer(*args, **kwargs, metrics=full)
            self.assertEqual(sum(encoded), 327676 * 2 - 320 * expected)
            self.assertEqual(actual, snapshot())
            self.assertCountEqual(errors + list(selection.errors), full)
            cases[name] = dict(
                **selection.stats(slot, length),
                sha256=actual,
                baseline_rows=327676,
                matched=True,
                repair_count=len(full),
            )

        plane = src[FAMILIES[0], 2][0]
        plane[2, 0, 0, 256:].view(torch.bfloat16)[0] = 2.0**-10
        run("cold", 0, (0, ids, ids), 0)
        plane[1024, 0, 0, 0] = 91
        run("same", 0, (1023, ids, ids), 1023)
        plane[1024, 0, 0, 0] = 23
        run("other", 1, (1023, ids, ids), 1023)
        plane[513, 0, 0, 0] = 111
        keys = ids[:512] + tuple(range(2000, 2511))
        run("changed", 1, (1023, ids, keys), 512)
        run("limited", 1, (10, ids, keys), 10)
        run("different_id", 0, (1023, ids[::-1], keys), 0)
        run("absent", 0, None, 0)
        self.assertIsNone(cache.entries[0])
        self.assertIsNotNone(cache.entries[1])
        with patch.object(tf, "encode_compressed", side_effect=RuntimeError("bad import")):
            with self.assertRaisesRegex(RuntimeError, "bad import"):
                tf.transfer(
                    src,
                    vals,
                    plan,
                    c.state.layers,
                    1,
                    length,
                    131072,
                    allow_requantize=True,
                    draft_start=length,
                    packed=cache,
                    hint=(1023, ids, keys),
                    decisions=[],
                )
        self.assertIsNone(cache.entries[1])


def run_padded():
    """Run the same bridge case with a six-row scheduler reservation."""
    from v41_pd.decode.protocol import VOCAB, checked_ids

    assert checked_ids(iter([0, VOCAB - 1])) == [0, VOCAB - 1]
    original = schedule

    def padded(new, **kw):
        batch = original(new, **kw)
        for req in new:
            rid = req.req_id
            assert batch.num_scheduled_tokens[rid] == 1
            batch.num_scheduled_tokens[rid] = 6
            batch.scheduled_spec_decode_tokens[rid] = [-1] * 5
        batch.total_num_scheduled_tokens = sum(batch.num_scheduled_tokens.values())
        return batch

    with patch.object(sys.modules[__name__], "schedule", padded):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([Cases("test_bridge")]))
    assert result.wasSuccessful() and not result.skipped
    assert "torch_npu" not in sys.modules
    print("COMBINED_PADDED_REUSE_OK", report)


if __name__ == "__main__":
    import argparse
    import os

    assert not os.getenv("TASK_DEVICE") and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "-1" and __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--padded", action="store_true")
    if parser.parse_args().padded:
        run_padded()
    else:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Cases)
        )
        if not result.wasSuccessful():
            sys.exit(1)
        Path("packed.json").write_text(json.dumps(report, indent=2))
        print("PASS packed history CPU, 128K and scheduler-to-Worker fixture")
