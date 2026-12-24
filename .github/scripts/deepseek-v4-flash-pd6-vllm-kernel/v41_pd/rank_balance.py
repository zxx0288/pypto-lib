# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""D routing only. Caller holds SharedProxyScheduler._lock across choice + charge."""

from dataclasses import dataclass, field
from time import monotonic


@dataclass
class Pressure:
    leases: dict[int, int] = field(default_factory=dict)
    pages: int = 0
    last_pick: int = 0

    @property
    def count(self):
        return len(self.leases)


class RankBalance:
    def __init__(self, slots: int, soft_pages: int):
        if slots <= 0 or soft_pages <= 0:
            raise ValueError("invalid D geometry")
        self.slots = slots
        self.soft_pages = soft_pages
        self.seq = 0

    def pick(self, pool, pages: int, hints=()):
        # The full exported prompt is a conservative demand proxy, not free
        # memory. Includes unscheduled requests; never veto a healthy rank.
        if type(pages) is not int or pages < 1:
            raise ValueError("expected positive D page count")
        now = monotonic()
        best = None
        low = None
        for key, entry in pool.servers.items():
            if key in pool.tainted:
                continue
            p = entry.pressure
            n = p.count
            low = n if low is None else min(low, n)
            over = p.pages + pages > self.soft_pages
            # Prefer still-open ranks. Once full, a soft page warning may
            # trade at most ONE queue position for a less crowded page pool.
            loss = int(over and n >= self.slots)
            locality = max(
                (j for j, h in enumerate(hints, 1) if entry.d_prefix_history.get(h, 0) > now), default=0
            )
            score = (n + loss, over, n, -locality, p.pages, p.last_pick, entry.ordinal)
            if best is None or score < best[0]:
                best = score, key
        if best is None:
            raise RuntimeError("No healthy decoder for prefix routing")
        score, key = best
        entry = pool.servers[key]
        p = entry.pressure
        before = (p.count, low, p.pages, int(score[1]), -score[3])
        self.seq += 1
        p.last_pick = self.seq
        p.leases[self.seq] = pages
        p.pages += pages
        return dict(
            key=key, host=entry.host, port=entry.port, ordinal=entry.ordinal, pressure=before, lease=self.seq
        )

    @staticmethod
    def release(entry, lease):
        p = entry.pressure
        # Cancellation, retry and late completion may refer to a closed route.
        # Never debit another request, even on a reused host:port.
        p.pages -= p.leases.pop(lease, 0)
