# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise receive credits and page protection without importing vLLM."""

import unittest
from types import SimpleNamespace as N

import pytest

from v41_pd.config import receive_window_enabled
from v41_pd.decode.receive_window import ReceiveWindow
from v41_pd.decode.decode_budget import install


def test_window_configuration(monkeypatch):
    monkeypatch.delenv("PD_RECEIVE_WINDOW", raising=False)
    monkeypatch.delenv("PD_D5_RECEIVE_WINDOW", raising=False)
    assert not receive_window_enabled()
    monkeypatch.setenv("PD_D5_RECEIVE_WINDOW", "1")
    assert receive_window_enabled()
    monkeypatch.setenv("PD_RECEIVE_WINDOW", "0")
    with pytest.raises(ValueError, match="Conflicting"):
        receive_window_enabled()
    monkeypatch.delenv("PD_D5_RECEIVE_WINDOW")
    monkeypatch.setenv("PD_RECEIVE_WINDOW", "bad")
    with pytest.raises(ValueError, match="0 or 1"):
        receive_window_enabled()


def make(slots, capacity=1000):
    req = N(
        status=N(name="WAITING"),
        request_id="new",
        num_computed_tokens=0,
        num_preemptions=0,
        num_stale_output_tokens=0,
        _d_checked=True,
        kv_transfer_params={"do_remote_prefill": True},
        has_encoder_inputs=False,
        resumable=False,
        num_prompt_tokens=1280,
        max_tokens=128,
    )
    pool = N(num_gpu_blocks=capacity, free=capacity)
    pool.get_num_free_blocks = lambda: pool.free
    table = N(block_size=128, req_to_blocks={})
    ring = N(free_allocations=2)
    manager = N(
        block_pool=pool,
        max_model_len=1048576,
        coordinator=N(private_circle_pool=ring, single_type_managers=[table]),
    )
    manager.allocate_slots = (
        lambda req, *a, **kw: kw if kw.get("reserved_blocks", 0) + 10 <= pool.free else None
    )
    sched = N(
        max_num_running_reqs=slots,
        policy=N(name="FCFS"),
        connector=True,
        is_encoder_decoder=False,
        lora_config=None,
        waiting=N(peek_request=lambda: req),
        kv_cache_manager=manager,
        current_step=1,
        num_waiting_for_streaming_input=0,
        _inflight_prefills=[],
        requests={},
    )
    return req, sched, manager, table, pool, ring


class Budget(unittest.TestCase):
    def test_matrix(self):
        for n in range(1, 9):
            req, s, m, t, p, r = make(n)
            win = ReceiveWindow(s)
            for occupied in range(n + 1):
                for pending in range(n + 2):
                    for private in (0, 1, 2):
                        r.free_allocations = private
                        s._inflight_prefills = [N(status=N(name="WAITING_FOR_REMOTE_KVS"))] * pending
                        free = n - occupied
                        self.assertEqual(
                            win(req, occupied), pending < free or (pending == free and private > 1)
                        )
            s._inflight_prefills = []
            self.assertFalse(win(req, n + 1))
            req.resumable = True
            self.assertFalse(win(req, n))
            self.assertTrue(win(req, n - 1))
        for slots in (0, 9, 16, True):
            with self.assertRaises(ValueError):
                ReceiveWindow(make(slots)[1])
        for attr, val in (
            ("lora_config", True),
            ("connector", None),
            ("policy", N(name="PRIORITY")),
            ("is_encoder_decoder", True),
        ):
            s = make(5)[1]
            setattr(s, attr, val)
            with self.assertRaises(RuntimeError):
                ReceiveWindow(s)

    def test_retry(self):
        req, s, m, t, p, r = make(5)
        w = ReceiveWindow(s)
        w.declined(req)
        self.assertFalse(w(req, 5))
        self.assertTrue(w(req, 4))
        self.assertTrue(w(req, 5))
        w.declined(req)
        p.free += 1
        self.assertTrue(w(req, 5))
        w.declined(req)
        req.request_id = "next"
        self.assertTrue(w(req, 5))
        for i in range(12):
            w.declined(req)
            self.assertLessEqual(w.retry[3], 128 // 6)
            s.current_step += w.retry[3]
            self.assertTrue(w(req, 5))
        del p.num_gpu_blocks
        w = ReceiveWindow(s)
        self.assertFalse(w(req, 5))
        self.assertTrue(w(req, 4))

    def test_guard(self):
        for n in range(1, 9):
            req, s, m, t, p, r = make(n)
            w = s._pd_receive_window = ReceiveWindow(s)
            events = []
            install(s, N(event=lambda op, req, **kw: events.append((op, kw))))
            for i in range(n):
                s.requests[i] = N(num_prompt_tokens=1280, max_tokens=128, is_finished=lambda: False)
                t.req_to_blocks[i] = [1] * 10

            def run():
                return m.allocate_slots(
                    req, delay_cache_blocks=True, num_external_computed_tokens=1280, reserved_blocks=13
                )

            expected = 13 + 2 * (n + 1) + 10
            self.assertEqual(run()["reserved_blocks"], expected)
            self.assertEqual(w.standby_reserve(10**6, n), 999 // (n + 1))
            p.free = expected + 9
            self.assertIsNone(run())
            self.assertEqual(events[-1][0], "d_budget_defer")
            self.assertEqual(m.allocate_slots(req, reserved_blocks=4)["reserved_blocks"], 4)
            t.req_to_blocks.pop(0)
            self.assertEqual(run()["reserved_blocks"], 13 + 2 * n)
            self.assertEqual(events[-1][1]["spare"], 0)


@pytest.mark.parametrize("reserve", [False, True])
@pytest.mark.parametrize("retry", [False, True])
def test_independent_standby_policies(reserve, retry):
    req, scheduler, _, _, pool, _ = make(5)
    window = ReceiveWindow(scheduler, dynamic_reserve=reserve, dynamic_retry=retry)
    assert window.standby_reserve(50, 5) == (10 if reserve else 512)
    for delay in (1, 2, 4, 8, 16, 21):
        window.declined(req)
        assert window.retry[3] == (delay if retry else 8)
        assert not window(req, 5)
        scheduler.current_step = window.retry[2]
        assert window(req, 5)
    window.declined(req)
    pool.free += 1
    assert window(req, 5)
    window.declined(req)
    assert window(req, 4)
