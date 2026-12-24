# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test balanced decoder reservations without contacting a backend."""

import pytest

import pd_proxy as proxy


def test_reservations(monkeypatch):
    monkeypatch.setattr(proxy, "_BALANCE", "1")
    monkeypatch.setenv("AX_D_SOFT_PAGES", "10")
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
