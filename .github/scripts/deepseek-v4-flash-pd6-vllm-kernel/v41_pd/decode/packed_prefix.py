# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse complete converted KV pages only for confirmed local vLLM prefix hits.

The payload remains in the existing compressed pool. The worker has one record
per slot. No native address is retained by the record and no allocation is
pinned by it. Reuse never forwards a writable table to another generation.
"""

from dataclasses import dataclass

PAGE = 128
FIELD = "pd_packed_history_v1"


class PageVersions:
    """Hold the last immutable group hash object per physical block.

    vLLM 0.27 creates a new bytes object on every publication. Retaining
    the previous object also prevents address recycling from looking like
    a hit. Neither the native block nor its refcount is held here.
    """

    def __init__(self):
        self.latest = {}
        self.serial = 0

    def version(self, page_id, published):
        old = self.latest.get(page_id)
        if old is None or old[0] is not published:
            self.serial += 1
            self.latest[page_id] = (published, self.serial)
        return self.latest[page_id][1]


def describe(manager, request, preserved, length, versions):
    """Scheduler side, only after confirmed publication. Fail closed on unknown layouts."""
    full = length // PAGE
    if not full or not getattr(request, "_d_imported", False):
        return None
    pages = manager.get_blocks(request.request_id).blocks[0]
    hashes = getattr(request, "block_hashes", ())
    if not hashes or min(len(pages), len(hashes)) < full or len(preserved) > full:
        return None
    ids, serials = [], []
    for i, (page, digest) in enumerate(zip(pages[:full], hashes[:full], strict=True)):
        published = page.block_hash
        if (
            page.is_null
            or page.ref_cnt <= 0
            or type(page.block_id) is not int
            or page.block_id <= 0
            or not isinstance(digest, bytes)
            or not digest
            or published != digest + b"\0\0\0\0"
            or page.block_hash_num_tokens != (i + 1) * PAGE
            or (i < len(preserved) and page.block_id != preserved[i])
        ):
            return None
        ids.append(page.block_id)
        serials.append(versions.version(page.block_id, published))
    if len(set(ids)) != full:
        return None
    # The content key is vLLM's chained token/salt hash. A physical ID
    # without a matching content key is never sufficient for reuse.
    return (len(preserved), tuple(ids), tuple(serials))


@dataclass(frozen=True)
class Selection:
    source: int
    pages: int
    record: tuple | None
    errors: tuple = ()

    def stats(self, slot, length):
        kept = self.pages * (3 * 64 + 128)
        total = 3 * (length // 2) + length
        return dict(
            packed_pages=self.pages,
            encoded_rows=total - kept,
            packed_same_slot=self.source == slot and self.pages > 0,
            packed_copy_bytes=kept * 288 if self.source != slot else 0,
        )


class PackedHistory:
    """Owned by one BatchState, immutable graph pointers, serialized import stream."""

    def __init__(self, slots):
        self.entries = [None] * slots

    def select(self, slot, length, hint, bindings, allow_requantize):
        miss = Selection(slot, 0, None)
        if not isinstance(hint, (tuple, list)) or len(hint) != 3:
            return miss
        hit, ids, keys = hint
        full = length // PAGE
        if (
            not full
            or type(hit) is not int
            or not 0 <= hit <= full
            or not isinstance(ids, (tuple, list))
            or not isinstance(keys, (tuple, list))
            or len(ids) != full
            or len(keys) != full
            or any(type(k) is not int or k < 1 for k in keys)
            or any(type(i) is not int or i < 1 for i in ids)
            or set(bindings) != {2, 8, 14, 20}
        ):
            return miss
        ids, keys = tuple(ids), tuple(keys)
        if any(count != full or ids != tuple(physical[:full]) for _, physical, count in bindings.values()):
            return miss
        best, donor = 0, slot
        if hit:
            # Prefer this slot on ties. Its converted bytes are already at
            # the exact address the new graph will read.
            for other in [slot] + [i for i in range(len(self.entries)) if i != slot]:
                old = self.entries[other]
                if old is None:
                    continue
                prev_ids, prev_keys, mode, _ = old
                if mode != allow_requantize:
                    continue
                n = min(hit, len(prev_ids))
                if n <= best:
                    continue
                if ids[:n] != prev_ids[:n] or keys[:n] != prev_keys[:n]:
                    n = next(i for i in range(n) if ids[i] != prev_ids[i] or keys[i] != prev_keys[i])
                if n > best:
                    best, donor = n, other
                if best == hit:
                    break
        errors = ()
        if best:
            errors = tuple(
                e for e in self.entries[donor][3] if e["row"] < best * (128 if e["layer"] == 20 else 64)
            )
        return Selection(donor, best, (ids, keys, allow_requantize), errors)

    def publish(self, slot, selection, errors):
        if selection.record is not None and len(errors) <= 4096:
            self.entries[slot] = (*selection.record, tuple(errors))
