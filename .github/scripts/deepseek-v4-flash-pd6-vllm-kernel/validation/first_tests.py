# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""First-position Worker regression with the real pool, upload and readback adapters."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cpu_fixture as test_pages
import torch
from cpu_fixture import Native
from v1_fixture import schedule
from v41_pd.decode.buffers import FIRST_TARGET_ONLY


def simulate(ctx, v):
    if ctx.submit_failed:
        raise RuntimeError("partial submission")
    widths = []
    for i, key in enumerate(ctx.state.routes.active):
        rid, slot, gen = key
        r = ctx.w.ledger.live[rid]
        h = v["state_meta"][slot]
        t = v["state_tokens"][slot]
        assert h[:2].tolist() == [1, gen] and r.key == key
        assert v["slot_ids"][i] == slot and v["generations"][i] == gen
        assert v["native_complete"][i] == (len(r.prompt) - 1) // 128
        first = not r.bound
        if first:
            assert h[2:5].tolist() == [len(r.prompt) - 1, len(r.prompt) - 1, FIRST_TARGET_ONLY]
            assert int(h[9]) == len(r.prompt) - 1 and t[0] == r.prompt[-1]
            assert r.blocks and ctx.state.owners[slot] == key
        else:
            assert h[4] == 0 and h[2] >= len(r.prompt) and h[2] == h[3]
        widths.append(1 if first or h[2] + 5 >= h[5] else 6)
        count = 1 if first else getattr(ctx, "old_count", 1)
        assert count <= widths[-1]
        h[2:4] += count
        h[4] = 0
        t[0] = 42 if first else 55
        v["accepted_counts"][i] = count
        v["accepted_ids"][i].fill_(int(t[0]))
    ctx.calls.append(widths)


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_pages.Routing.setUpClass()

    def setUp(self):
        c = self.c = test_pages.Routing()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.w = c.w
        c.calls = []
        self.polls = []
        self.w.online.kernel.submit = lambda v: simulate(c, v)
        before = Native.execute_model

        def checked(w, b):
            assert not b.num_scheduled_tokens and not b.total_num_scheduled_tokens
            assert not b.scheduled_cached_reqs.req_ids and not b.scheduled_new_reqs
            self.polls.append(b)
            return before(w, b)

        self.enterContext(patch.object(Native, "execute_model", checked))
        for name in ("sample_tokens", "execute_dummy_batch"):
            self.enterContext(
                patch.object(Native, name, side_effect=AssertionError("native model forbidden"))
            )

    def wave(self, *args, **kw):
        b = schedule(*args, **kw)
        for rid in b.scheduled_cached_reqs.req_ids:
            r = self.w.ledger.live[rid]
            b.scheduled_cached_reqs.num_computed_tokens[b.scheduled_cached_reqs.req_ids.index(rid)] = len(
                r.prompt
            )
        out = self.w.execute_model(b)
        if b.total_num_scheduled_tokens:
            self.assertIsNone(out)
            out = self.w.sample_tokens(None)
            if hasattr(out, "get_output"):
                out = out.get_output()
        self.assertIs(out.kv_connector_output, self.w.receipt)
        self.assertIs(b.kv_connector_metadata, self.polls[-1].kv_connector_metadata)
        self.assertEqual(list(b.num_scheduled_tokens), out.req_ids)
        self.assertFalse(self.w.phase)
        self.assertFalse(self.c.state.routes.reads)
        return out.sampled_token_ids

    def test_positions(self):
        for i, n in enumerate((1, 2, 8, 127, 128, 129, 255, 256, 257, 385, 509)):
            rid = str(i)
            r = self.c.new(rid, n, limit=2)
            r.prompt_token_ids[-1] = n
            self.assertEqual(self.wave([r], finished=[str(i - 1)] if i else []), [[42]])
            req = self.w.ledger.live[rid]
            self.assertEqual(req.generation, i + 1)
            self.assertEqual(req.remaining, 1)
            self.assertEqual(self.wave(cached=[rid]), [[55]])
            self.assertEqual(req.remaining, 0)
        self.assertEqual(len(self.c.calls), 22)

    def test_mix_and_reorder(self):
        self.wave([self.c.new("a", 128), self.c.new("b", 129)])
        self.c.old_count = 4
        self.assertEqual(self.wave([self.c.new("c", 255)], cached=["b", "a"]), [[42], [55] * 4, [55] * 4])
        self.assertEqual(self.c.calls, [[1, 1], [1, 6, 6]])
        self.assertEqual(self.wave(cached=["a", "c", "b"]), [[55] * 4] * 3)
        self.assertEqual(self.c.calls[-1], [6, 6, 6])

    def test_worker_to_model_and_back(self):
        from meta_cpu import run

        widths = []

        def graph(v):
            # Bind the actual CPU views used by BatchState and Readback.
            x = run(
                *(
                    v[k].numpy()
                    for k in (
                        "slot_ids",
                        "generations",
                        "state_tokens",
                        "state_meta",
                        "target_window_table",
                        "target_c2a_table",
                        "target_c1a_table",
                        "draft_table",
                    )
                ),
                512,
                accept=3,
            )
            v["accepted_counts"].copy_(torch.from_numpy(x.counts))
            v["accepted_ids"].copy_(torch.from_numpy(x.accepted))
            widths.append(x.widths[: len(self.c.state.routes.active)].tolist())

        self.w.online.kernel.submit = graph
        self.assertEqual(self.wave([self.c.new("old", 128)]), [[42]])
        self.assertEqual(self.wave([self.c.new("new", 129)], cached=["old"]), [[42], [65, 66, 50]])
        self.assertEqual(self.wave(cached=["old", "new"]), [[60, 61, 44], [65, 66, 50]])
        self.assertEqual(widths, [[1], [1, 6], [6, 6]])
        self.assertEqual(self.c.state.values["state_meta"][:2, 2:5].tolist(), [[134, 134, 0], [132, 132, 0]])

    def test_private_ring_boundary(self):
        # Two physical live pages for the 128-token window, plus null page.
        r = self.c.new("ring", 256)
        b = schedule([r])
        b.private_circle_metadata = {
            "ring": dict(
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
        self.w.execute_model(b)
        self.assertEqual(self.w.sample_tokens(None).sampled_token_ids, [[42]])
        req = self.w.ledger.live["ring"]
        self.assertFalse(req.unsafe_draft(req.private))
        v = self.c.state.values
        self.assertFalse(v["draft_window_cache"][:, :3].view(torch.uint8).any())
        win = v["window_cache_pool"].view(40, -1, 128, 528)
        self.assertTrue(win[0, 1, 126].any())
        self.assertFalse(win[0, 1, 127].any())
        self.assertEqual(v["native_complete"][0].item(), 1)
        self.assertEqual(v["native_history_20"][0, :2].tolist(), [1, 0])

    def test_stale_binding_and_reuse(self):
        self.wave([self.c.new("a", 129)])
        old = self.w.ledger.live["a"]
        self.wave([self.c.new("b", 1)], finished=["a"])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.c.state.bind([old])
        self.assertFalse(self.c.state.values["native_history_20"][0].any())
        self.assertFalse(self.c.state.values["state_cache_pool"].view(3, -1, 8, 1024)[:, 0].any())

    def test_partial_result_failure(self):
        def bad(v):
            simulate(self.c, v)
            v["accepted_ids"][0, 0] = -1

        self.w.online.kernel.submit = bad
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.wave([self.c.new("a")])
        self.assertIsNone(self.w.pending)
        self.assertTrue(self.c.state.routes.failed)

    def test_sampling_and_first_eos(self):
        a = self.c.new("eos", 127, limit=1)
        a.sampling_params.temperature = 0.75
        a.sampling_params.top_p = 0.875
        a.sampling_params.seed = 917
        a.sampling_params.ignore_eos = False
        a.sampling_params.eos_token_id = 42
        self.assertEqual(self.wave([a]), [[42]])
        v = self.c.state.values
        self.assertEqual(
            [v[k][0].item() for k in ("sampling_temperatures", "sampling_top_ps", "sampling_seeds")],
            [0.75, 0.875, 917],
        )
        self.assertEqual(self.w.ledger.live["eos"].remaining, 0)
        self.assertEqual(self.wave(finished=["eos"]), [])
        self.assertFalse(self.c.state.routes.live)
        self.assertEqual(self.c.calls, [[1]])

    def test_early_stop_and_cancel(self):
        a = self.c.new("end")
        a.sampling_params.ignore_eos = False
        a.sampling_params.eos_token_id = 42
        self.wave([a, self.c.new("cancel")])
        self.wave([self.c.new("fresh")], finished=["end", "cancel"])
        self.assertEqual(self.c.calls, [[1, 1], [1]])
        self.assertEqual(set(self.w.ledger.live), {"fresh"})

    def test_idle(self):
        self.w.execute_dummy_batch()
        self.assertEqual(self.c.calls, [[]])
        self.assertFalse(self.w.phase)
        self.assertFalse(self.polls)

    def test_invalid_width(self):
        r = self.c.new("bad", 128)
        r.num_computed_tokens = 126
        with self.assertRaisesRegex(RuntimeError, "last input"):
            self.wave([r])
        self.assertFalse(self.c.calls or self.polls)
        self.assertTrue(self.c.state.routes.failed)

    def test_invalid_sample(self):
        def bad(v):
            simulate(self.c, v)
            v["accepted_counts"][1] = 2

        self.w.online.kernel.submit = bad
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            self.wave([self.c.new("a"), self.c.new("b")])
        self.assertTrue(self.c.state.routes.failed)
        self.assertFalse(any(r.ready for r in self.w.ledger.live.values()))

    def test_upload_failure(self):
        self.c.fail_sync = True
        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            self.wave([self.c.new("a")])
        self.assertFalse(self.c.calls)
        self.assertTrue(self.c.state.routes.failed)

    def test_receipt_only(self):
        self.assertEqual(self.wave(), [])
        self.assertFalse(self.c.calls)

    def test_zero_poll_preserves_cache_events(self):
        b = schedule([self.c.new("new", 128)])
        b.new_block_ids_to_zero = [55]
        b.kv_cache_block_copies = [type("Copy", (), dict(dst_block_id=56))()]
        self.w.execute_model(b)
        self.assertEqual(self.w.sample_tokens(None).sampled_token_ids, [[42]])
        self.assertEqual(self.polls[0].new_block_ids_to_zero, [55])
        self.assertIs(self.polls[0].kv_cache_block_copies, b.kv_cache_block_copies)
        self.assertEqual(b.total_num_scheduled_tokens, 1)
        self.assertEqual(self.polls[0].total_num_scheduled_tokens, 0)

    def test_async_successor_and_stable_overlap(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from types import SimpleNamespace

        w = self.w
        w._pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        w.online.capture = True
        w.online.graphs = {
            i: SimpleNamespace(replay=lambda: simulate(self.c, self.c.state.values)) for i in range(6)
        }
        a = self.c.new("a", 127, limit=40)
        a.sampling_params.ignore_eos = True
        w.execute_model(schedule([a]))
        first = w.sample_tokens(None)
        # Dispatch the successor before the engine consumes the first Future.
        waited = Event()
        proceed = Event()

        def stall():
            waited.set()
            if not proceed.wait(10):
                raise AssertionError("prior replay was drained before enqueue")

        w.online.slots[1].done.synchronize = stall
        b = schedule(cached=["a"])
        b.scheduled_cached_reqs.num_computed_tokens = [127]
        # Drain the first locally before installing a simulated delayed readback.
        w._drain()
        w.execute_model(b)
        old = w.sample_tokens(None)
        self.assertTrue(waited.wait(5))
        try:

            def next_graph():
                self.assertEqual(len(self.c.state.routes.reads), 2)
                simulate(self.c, self.c.state.values)
                proceed.set()

            w.online.graphs[1].replay = next_graph
            w.execute_model(b)
        finally:
            proceed.set()
        next_out = w.sample_tokens(None)
        self.assertEqual(first.get_output().sampled_token_ids, [[42]])
        self.assertEqual(old.get_output().sampled_token_ids, [[55]])
        self.assertEqual(next_out.get_output().sampled_token_ids, [[55]])
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            first.get_output()
        self.assertEqual(w.ledger.live["a"].remaining, 37)
        self.assertFalse(self.c.state.routes.reads)

    def test_first_readback_not_required_to_submit_successor(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from types import SimpleNamespace

        w = self.w
        w._pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        w.online.capture = True
        wait, release = Event(), Event()

        def stalled():
            wait.set()
            if not release.wait(6):
                raise AssertionError("successor did not launch before first result")

        w.online.slots[0].done.synchronize = stalled

        def launch():
            r = w.ledger.live["a"]
            if self.c.calls:
                self.assertTrue(r.first_queued and not r.ready)
                self.assertEqual(r.remaining, 40)
                self.assertEqual(len(self.c.state.routes.reads), 2)
                self.assertEqual(int(self.c.state.values["state_tokens"][r.slot, 0]), 42)
            simulate(self.c, self.c.state.values)
            if len(self.c.calls) == 2:
                release.set()

        w.online.graphs = {1: SimpleNamespace(replay=launch)}
        a = self.c.new("a", 127, limit=40)
        a.sampling_params.ignore_eos = True
        try:
            w.execute_model(schedule([a]))
            first = w.sample_tokens(None)
            self.assertTrue(wait.wait(5))
            b = schedule(cached=["a"])
            b.scheduled_cached_reqs.num_computed_tokens = [127]
            w.execute_model(b)
        finally:
            release.set()
        second = w.sample_tokens(None)
        self.assertEqual(first.get_output().sampled_token_ids, [[42]])
        self.assertEqual(second.get_output().sampled_token_ids, [[55]])
        self.assertEqual(w.ledger.live["a"].remaining, 38)
        self.assertFalse(w.ledger.live["a"].first_queued)
        self.assertFalse(self.c.state.routes.reads)

    def test_wrong_width_cannot_fallback(self):
        b = schedule([self.c.new("a", 128)])
        b.scheduled_spec_decode_tokens = {"a": [-1] * 5}
        with self.assertRaisesRegex(RuntimeError, "last input"):
            self.w.execute_model(b)
        self.assertFalse(self.polls or self.c.calls)

    def test_invalid_receive(self):
        before = Native.execute_model

        def fault(w, b):
            out = before(w, b)
            out.kv_connector_output.invalid_block_ids = {1}
            return out

        with patch.object(Native, "execute_model", fault), self.assertRaisesRegex(RuntimeError, "Invalid KV"):
            self.wave([self.c.new("a")])
        self.assertFalse(self.c.calls)
        self.assertTrue(self.c.state.routes.failed)

    def test_bad_private(self):
        b = schedule([self.c.new("a", 128)])
        b.private_circle_metadata = {"a": {"confirmed_length": 127, "draft_write_start": 128}}
        with self.assertRaisesRegex(RuntimeError, "draft boundary"):
            self.w.execute_model(b)
        self.assertFalse(self.c.calls)

    def test_preempt_and_resume(self):
        r = self.c.new("a", 128)
        self.wave([r])
        old = self.w.ledger.live["a"]
        self.wave(preempted=["a"])
        b = schedule(cached=["a"], width=1)
        cache = b.scheduled_cached_reqs
        cache.resumed_req_ids = {"a"}
        cache.all_token_ids = {"a": r.prompt_token_ids + [42]}
        cache.new_block_ids = [r.block_ids]
        cache.num_computed_tokens = [128]
        b.scheduled_spec_decode_tokens = {}
        self.w.execute_model(b)
        self.assertEqual(self.w.sample_tokens(None).sampled_token_ids, [[42]])
        self.assertEqual(self.w.ledger.live["a"].remaining, 22)
        self.assertNotEqual(self.w.ledger.live["a"].key, old.key)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Cases)
    r = unittest.TextTestRunner(verbosity=2).run(suite)
    assert r.wasSuccessful() and not r.skipped and "torch_npu" not in sys.modules
    Path("first.json").write_text(json.dumps(dict(tests=r.testsRun, native_forward=0, device=False)))
