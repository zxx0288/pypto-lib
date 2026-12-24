# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import first_tests as ft
from v41_pd.decode import worker as wk


class Empty(ft.Cases):
    def enable(self):
        w = self.w
        w._pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        w.online.capture = True
        w.online.graphs = {
            i: SimpleNamespace(replay=lambda: ft.simulate(self.c, self.c.state.values)) for i in range(6)
        }
        return w

    def test_empty_poll(self):
        w = self.enable()
        release = Event()
        started = Event()

        def stall():
            started.set()
            if not release.wait(5):
                raise AssertionError("blocked on idle ticket")

        w.online.slots[0].done.synchronize = stall
        try:
            w.execute_dummy_batch()
            assert started.wait(2)
            old = w._flight
            assert w._empty_poll_safe(ft.schedule())
            for i in range(5):
                w.execute_model(ft.schedule())
                assert old is w._flight and not old.done()
            assert len(self.polls) == 5 and len(self.c.state.routes.reads) == 1

            def submit():
                assert not old.done()
                ft.simulate(self.c, self.c.state.values)
                release.set()

            w.online.graphs[0].replay = submit
            w.execute_dummy_batch()
            assert old.done()
        finally:
            release.set()
        w._drain()
        assert not self.c.state.routes.reads
        a = self.c.new("next", 128, limit=21)
        a.sampling_params.ignore_eos = True
        w.execute_model(ft.schedule([a]))
        assert not w._empty_poll_safe(ft.schedule())
        assert w.sample_tokens(None).get_output().sampled_token_ids == [[42]]
        assert not w._empty_poll_safe(ft.schedule())
        w._drain()

    def test_no_skip_after_error(self):
        w = self.enable()
        w._flight = Future()
        w._issued_keys = ()
        w._flight.set_exception(ValueError("peer failed"))
        with self.assertRaisesRegex(ValueError, "peer failed"):
            w.execute_model(ft.schedule())
        assert not self.polls
        w._flight = None

    def test_guards(self):
        w = self.enable()
        w._flight = Future()
        w._issued_keys = ()
        try:
            assert w._empty_poll_safe(ft.schedule())
            with patch.object(wk, "_EMPTY_POLL", False):
                assert not w._empty_poll_safe(ft.schedule())
            for batch in (
                ft.schedule(finished={"a"}),
                ft.schedule(preempted={"a"}),
                ft.schedule(cached=["a"]),
            ):
                assert not w._empty_poll_safe(batch)
            for field, val in [
                ("kv_cache_block_copies", [1]),
                ("new_block_ids_to_zero", [1]),
                ("scheduled_encoder_inputs", {"a": [1]}),
                ("scheduled_spec_decode_tokens", {"a": [-1]}),
            ]:
                batch = ft.schedule()
                setattr(batch, field, val)
                assert not w._empty_poll_safe(batch)
            w._issued_keys = (("a",),)
            assert not w._empty_poll_safe(ft.schedule())
        finally:
            w._flight = None


suite = unittest.defaultTestLoader.loadTestsFromTestCase(Empty)
assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
