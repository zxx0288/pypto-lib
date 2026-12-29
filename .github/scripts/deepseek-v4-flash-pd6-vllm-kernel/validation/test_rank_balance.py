# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test balanced decoder reservations without contacting a backend."""

import json

import pytest

import pd_proxy as proxy
from v41_pd.experiments import resolve


def test_reservations(monkeypatch):
    monkeypatch.setattr(proxy, "_BALANCE", "1")
    monkeypatch.setattr(proxy, "_OPTIONS", resolve("proxy", {"AX_D_BALANCE": "1", "AX_D_SOFT_PAGES": "10"}))
    sched = proxy.SharedProxyScheduler([], [("localhost", 1), ("localhost", 2)])
    first = sched.pick_decoder(5)
    second = sched.pick_decoder(7)
    assert first["key"] != second["key"]
    key = first["key"]
    pressure = sched.decoders[key].pressure
    sched.release_decoder(key, first["lease"])
    third = sched.pick_decoder(9)
    assert third["key"] == key and pressure.pages == 9
    sched.release_decoder(key, first["lease"])
    assert pressure.pages == 9 and pressure.count == 1
    sched.finish_request(None, 0, key, third["lease"], False)
    assert not pressure.pages and not pressure.count
    pool = sched._pool(proxy.ServerRole.DECODE)
    pool.tainted.add(key)
    assert sched.pick_decoder(1)["key"] == second["key"]
    pool.tainted.add(second["key"])
    with pytest.raises(RuntimeError, match="healthy decoder"):
        sched.pick_decoder(1)


def test_normalized_work():
    text = "\u4e2d" * 1000
    req = {"messages": [{"role": "user", "content": text}]}
    meter = proxy.WorkMeter()
    a, b = [meter.measure(json.loads(json.dumps(req, ensure_ascii=x))) for x in (True, False)]
    assert a == b
    assert proxy.calculate_prefill_score(a.tokens) == proxy.calculate_prefill_score(b.tokens)
    meter.observe(a, {"usage": {"prompt_tokens": 501}}, {"private_circle_layout": {"valid_length": 500}})
    assert meter.measure(req).tokens == 501
    assert meter.measure({"prompt": "abcd"}).tokens == 1
    assert (
        meter.measure({"prompt": [1] * 128}).tokens == meter.measure({"prompt": [129279] * 128}).tokens == 128
    )


def test_long_history(monkeypatch):
    monkeypatch.setattr(proxy, "_HINT_ENABLED", True)
    monkeypatch.setattr(proxy, "_OPTIONS", resolve("proxy", {"AX_D_PREFIX_TIE": "1"}))
    messages = [{"role": "user", "content": "same"}] * 6

    def hints(text):
        return proxy._d_hints({"messages": messages + [{"role": "user", "content": text}]})

    assert hints("one") != hints("two")
    assert hints("a" * 65537)
    assert hints("a" * 4096) != hints("a" * 2048 + "b" + "a" * 2047)
    assert len(proxy._d_hints({"messages": messages * 10})) == 8
    assert proxy._d_hints({"prompt": [1] * 32770}) != proxy._d_hints({"prompt": [1] * 32767 + [2] * 3})


@pytest.mark.parametrize("slots", [1, 4, 5, 6, 8])
def test_automatic_pressure(monkeypatch, slots):
    monkeypatch.setattr(proxy, "_BALANCE", "1")
    monkeypatch.setattr(proxy, "CAPACITY", slots)
    monkeypatch.setattr(proxy, "_OPTIONS", resolve("proxy", {"AX_D_BALANCE": "1"}))
    sched = proxy.SharedProxyScheduler([], [("localhost", 1)])
    items = [sched.pick_decoder(100) for _ in range(slots + 1)]
    assert not items[-2]["pressure"][3]
    assert items[-1]["pressure"][3]
    for item in items:
        sched.release_decoder(item["key"], item["lease"])
    assert sched.decoders[items[0]["key"]].pressure.pages == 0
