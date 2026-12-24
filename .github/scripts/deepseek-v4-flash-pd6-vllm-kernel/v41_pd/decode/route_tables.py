# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU routes from ordered active rows and leased native index history."""

from dataclasses import dataclass, replace
from itertools import chain

Pages = tuple[int, ...]
Ranges = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class RoutePlan:
    """Zero-padded int32 values and half-open upload intervals."""

    tables: tuple[tuple[Pages, ...], ...]  # Three C2A layers, then one C1A.
    complete: tuple[int, ...]
    lookup: Pages  # Private physical page -> native C1A page, 0 selects private.
    row_ranges: Ranges
    lookup_ranges: Ranges


@dataclass(frozen=True, eq=False)
class _Slot:
    owner: tuple[str, int, int]
    prompt: int
    history: tuple[Pages, ...]
    epoch: int
    padded: tuple[Pages, ...]


def _ranges(intervals):
    """Coalesce consecutive changes in ascending order."""
    result = []
    for start, stop in intervals:
        if start == stop:
            continue
        if result and result[-1][1] == start:
            result[-1] = result[-1][0], stop
        else:
            result.append((start, stop))
    return tuple(result)


def _positive(value):
    return type(value) is int and value > 0


class RoutePlanner:
    """One serialized publisher per BatchState.

    The caller owns the leases, verifies allocator identity, and drains in-flight
    users before updating device inputs. Reuse immutable layer tuples on steady
    waves. If upload fails, call invalidate() before retrying publication.
    """

    def __init__(self, context, capacity=5, native_counts=None):
        if not _positive(context) or not _positive(capacity):
            raise ValueError("Expected positive context and capacity")
        counts = (1 << 31,) * 4 if native_counts is None else tuple(native_counts)
        if len(counts) != 4 or any(not _positive(n) or n > 1 << 31 for n in counts):
            raise ValueError("Expected four native pool sizes in int32 page range")
        self.native_counts = counts
        self.context = context
        self.capacity = capacity
        self.span = (context + 127) // 128
        self._blank = (0,) * self.span
        self._empty = _Slot(("", -1, 0), 0, ((),) * 4, 0, (self._blank,) * 4)
        self.invalidate()

    def invalidate(self):
        """Force a complete publication, including inactive rows, on next update."""
        self._rows = self._slots = (self._empty,) * self.capacity
        self._clean = None

    def _resolve(self, owner, prompt, history, epoch):
        if (
            type(prompt) is not int
            or not 0 <= prompt <= self.context
            or not _positive(epoch)
            or type(history) is not tuple
            or len(history) != 4
        ):
            raise ValueError("Invalid prompt, allocation epoch or history")
        old = self._slots[owner[1]]
        same = old.owner == owner and old.prompt == prompt and old.epoch == epoch
        if same and (history is old.history or all(h is prev for h, prev in zip(history, old.history))):
            return old
        full = prompt // 128
        for pages, limit in zip(history, self.native_counts):
            if (
                type(pages) is not tuple
                or len(pages) != full
                or any(not _positive(p) or p >= limit for p in pages)
                or len(set(pages)) != full
            ):
                raise ValueError("Expected one valid native ID per complete history page")
        if same and history == old.history:
            return old
        padding = self._blank[full:]
        return _Slot(owner, prompt, history, epoch, tuple(pages + padding for pages in history))

    def update(self, rows):
        """Rows contain ((rid, slot, generation), prompt_length, history, allocation_epoch)."""
        ordered = [self._empty] * self.capacity
        slots = ordered.copy()
        seen = set()
        for i, (owner, prompt, history, epoch) in enumerate(rows):
            if type(owner) is not tuple or len(owner) != 3:
                raise ValueError("Expected a request owner tuple")
            rid, slot, generation = owner
            if (
                i >= self.capacity
                or not isinstance(rid, str)
                or not rid
                or rid in seen
                or type(slot) is not int
                or not 0 <= slot < self.capacity
                or slots[slot] is not self._empty
                or not _positive(generation)
            ):
                raise ValueError("Invalid or duplicate active request or slot")
            seen.add(rid)
            ordered[i] = slots[slot] = self._resolve(owner, prompt, history, epoch)

        if self._clean is None:
            row_ranges = ((0, self.capacity),)
            lookup_ranges = ((0, self.capacity * self.span),)
        else:
            row_ranges = _ranges((i, i + 1) for i, item in enumerate(ordered) if item is not self._rows[i])
            if not row_ranges:
                return self._clean
            lookup_ranges = _ranges(
                (i * self.span, i * self.span + max(item.prompt, old.prompt) // 128)
                for i, (item, old) in enumerate(zip(slots, self._slots))
                if item is not old
            )
        tables = tuple(tuple(item.padded[k] for item in ordered) for k in range(4))
        complete = tuple(item.prompt // 128 for item in ordered)
        lookup = (
            tuple(chain.from_iterable(item.padded[3] for item in slots))
            if lookup_ranges
            else self._clean.lookup
        )
        plan = RoutePlan(tables, complete, lookup, row_ranges, lookup_ranges)
        self._clean = replace(plan, row_ranges=(), lookup_ranges=())
        self._slots, self._rows = tuple(slots), tuple(ordered)
        return plan
