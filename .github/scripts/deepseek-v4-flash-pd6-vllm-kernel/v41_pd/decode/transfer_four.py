# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bridge native local pages into owned DSpark pools on the current device stream."""

from functools import lru_cache

import torch
from v41_kv import _source_view, pack_rows

from ..experiments import settings
from .binding import sources_for_read
from .device_pack import encode_compressed, repair_compressed

PAGE = 128
FAMILIES = ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool")


@lru_cache(maxsize=None)
def _window_lut(device):
    """Signed BF16 bits biased by 32768 to exact UE8M0 bytes, 255 denotes a CPU check."""
    table = torch.full((65536,), 255, dtype=torch.int32, device="cpu")
    table[32768 + 64] = 0  # 2**-127 is subnormal in BF16.
    table[32768 + 128 : 32768 + 255 * 128 : 128] = torch.arange(1, 255, dtype=torch.int32, device="cpu")
    return table.to(device)


def _encode_window(raw):
    """Preserve FP8 payload bytes. Check zero scales and malformed rows with the reference."""
    bits = raw[:, 512:].view(torch.int16).to(torch.int32)
    indices = bits.reshape(-1).add_(32768)
    codes = _window_lut(raw.device).index_select(0, indices).view(-1, 16)
    packed = torch.cat((raw[:, :512], codes.to(torch.uint8)), dim=1)
    return packed, (codes == 255).any(dim=1)


def _repair_window(raw, packed, flags):
    bad = flags.nonzero().flatten()
    if len(bad):
        selected = raw.index_select(0, bad.to(device=raw.device, dtype=torch.int32))
        repaired, _ = pack_rows(selected.cpu())
        packed.index_copy_(0, bad.to(raw.device), repaired.to(raw.device))
    return packed


_batch_window = settings("decode")["PD_BATCH_WINDOW"]


def _read_window(item, first, count, start, length):
    """Retain the native views under the existing source lease until cat completes."""
    t, blocks = item
    live = blocks[first:count]
    if (
        not live
        or len(live) != count - first
        or len(set(live)) != len(live)
        or min(live) <= 0
        or max(live) >= t.shape[0]
    ):
        raise ValueError("Missing, aliased or invalid live KV block")
    source = t.detach()
    chunks = []
    for block, physical in enumerate(live, first):
        page = source[physical].contiguous().view(torch.uint8).view(PAGE, 544)
        chunks.append(page[max(0, start - block * PAGE) : min(PAGE, length - block * PAGE)])
    return chunks


def _write_window(staged, destinations, length):
    """Assemble each slot once, including the zero padding and modulo-three wrap."""
    ring = 3 * PAGE
    n = min(PAGE, length)
    rows = staged.view(len(destinations), n, 528)
    first = (length - n) % ring
    zeros = staged.new_zeros((len(destinations), ring - n, 528))
    if first + n > ring:
        cut = ring - first
        slots = torch.cat((rows[:, cut:], zeros, rows[:, :cut]), dim=1)
    elif first == 0:
        slots = torch.cat((rows, zeros), dim=1)
    elif first + n == ring:
        slots = torch.cat((zeros, rows), dim=1)
    else:
        slots = torch.cat((zeros[:, :first], rows, zeros[:, first:]), dim=1)
    for layer, target in enumerate(destinations):
        target.copy_(slots[layer].view_as(target))


def device_gather(item, start, stop, page_ids):
    tensor, blocks = item
    indices = blocks[start:stop]
    if (
        not indices
        or len(indices) != stop - start
        or len(set(indices)) != len(indices)
        or min(indices) <= 0
        or max(indices) >= tensor.shape[0]
    ):
        raise ValueError("Missing, aliased or invalid live KV block")
    if len(indices) == 1:
        return tensor.detach().narrow(0, indices[0], 1).contiguous()
    key = (tensor.device, tuple(indices))
    ids = page_ids.get(key)
    if ids is None:
        ids = torch.tensor(indices, dtype=torch.int32, device=tensor.device)
        page_ids[key] = ids
    return tensor.detach().index_select(0, ids).contiguous()


def _finish_compressed(checks, bad, src, page_ids, allow_requantize, metrics):
    """Validate the private slot before the caller can stage its native routes."""
    if not checks or not bad.numpy().any():
        return 0
    flags = [item[0] for item in checks]
    # Keep only flags and views alive across chunks. Native sources remain
    # leased and immutable until return. Reuse the exact repair/diagnostic path.
    changed = 0
    chunks = bad.split([len(mask) for mask in flags])
    for invalid, (_, layer, start, stop, rows, target) in zip(chunks, checks, strict=True):
        rows_to_fix = invalid.nonzero().flatten()
        if not len(rows_to_fix):
            continue
        chunk = device_gather(src["compressed_cache_pool", layer], start, stop, page_ids)
        raw = chunk.view(torch.uint8).view(-1, 320)[: len(invalid)]
        changed += repair_compressed(
            raw,
            target,
            rows_to_fix,
            allow_requantize=allow_requantize,
            metrics=metrics,
            layer=layer,
            start_row=start * rows,
            page_rows=rows,
        )
    return changed


def _copy_ring(ring, dest, length):
    """Move the last eight positions directly between the native and target rings."""
    if ring.dtype != torch.float32 or tuple(ring.shape) not in ((1, 16, 1, 1024), (1, 32, 1, 1024)):
        raise ValueError("Invalid native C2A ring")
    source = ring.view(-1, 1024)
    split = length % 8
    base = (length - split) % len(source)
    if split:
        dest[:split].copy_(source[base : base + split])
    if length < 8:
        dest[split:].zero_()
    else:
        previous = (base - 8) % len(source)
        dest[split:].copy_(source[previous + split : previous + 8])


def transfer(
    src,
    values,
    plan,
    layers,
    slot,
    length,
    context,
    *,
    allow_requantize=False,
    draft_start=0,
    metrics=None,
    packed=None,
    hint=None,
    decisions=None,
):
    if not (0 <= slot < plan.request_slots and 0 <= length <= context):
        raise ValueError("Invalid KV destination")
    if type(draft_start) is not int or not 0 <= draft_start <= length:
        raise ValueError("Invalid first local draft position")
    count = (length + PAGE - 1) // PAGE
    span = (context + PAGE - 1) // PAGE
    sources = [l.layer_id for l in layers if l.kv_source == l.layer_id]
    rings = [l.layer_id for l in layers if l.mode == "c2a_full"]
    keys = (
        {("window", i) for i in range(len(layers))}
        | {("draft", i) for i in range(3)}
        | {("state_cache_pool", i) for i in rings}
        | {(f, i) for f in FAMILIES for i in sources}
    )
    if src.keys() != keys:
        raise ValueError(f"Wrong KV source set {sorted(src.keys() ^ keys)[:6]}")

    def pool(name, index):
        return _source_view(values[name], plan.source_shapes(name), index)

    bindings = sources_for_read(src, layers, length)
    skip = 0
    donor = slot
    if packed is not None:
        if decisions is None:
            raise ValueError("Packed history requires a completion record")
        selection = packed.select(slot, length, hint, bindings, allow_requantize)
        # Invalidate before the very first write. A failed partial import
        # must never advertise the previous content at this destination.
        packed.entries[slot] = None
        decisions.append(selection)
        skip, donor = selection.pages, selection.source
    page_ids = {}
    for j, layer in enumerate(rings):
        if not length:
            pool("state_cache_pool", j)[slot].zero_()
            continue
        ring = device_gather(src["state_cache_pool", layer], 0, 1, page_ids)
        _copy_ring(ring, pool("state_cache_pool", j)[slot], length)

    # Only native target pages are live at a fresh handoff. Preserve the
    # generic path for a retained draft history or an empty prompt.
    group_windows = _batch_window and length > 0 and draft_start == length
    destinations = []
    pieces = []
    views = []
    for family, depth in (("window", len(layers)), ("draft", 3)):
        valid_start = max(length - PAGE, draft_start if family == "draft" else 0)
        first = valid_start // PAGE
        for i in range(depth):
            dest = pool("window_cache_pool", i) if family == "window" else values["draft_window_cache"][i]
            if group_windows and family == "window":
                destinations.append(dest[slot * 3 : slot * 3 + 3])
                pieces.extend(_read_window(src[family, i], first, count, valid_start, length))
                continue
            dest[slot * 3 : slot * 3 + 3].zero_()
            if valid_start == length:
                continue
            pages = (
                device_gather(src[family, i], first, count, page_ids).view(torch.uint8).view(-1, PAGE, 544)
            )
            for idx, block in enumerate(range(first, count)):
                start = max(0, valid_start - block * PAGE)
                stop = min(PAGE, length - block * PAGE)
                pieces.append(pages[idx, start:stop])
                views.append(dest[slot * 3 + block % 3, start:stop])
    flags = []
    if pieces:
        window_raw = torch.cat(pieces)
        staged, mask = _encode_window(window_raw)
        flags.append(mask)
    checks = []
    for j, layer in enumerate(sources):
        for name, width in zip(FAMILIES, (320, 64, 4), strict=True):
            target = pool(name, j)
            rows = target.shape[1]
            live = length * rows // PAGE
            if rows not in (64, 128) or len(target) < plan.request_slots * span:
                raise ValueError("Incompatible compressed page geometry")
            dest = target[slot * span : (slot + 1) * span].view(torch.uint8).view(span * rows, -1)
            # Only the immutable complete prefix can survive a slot change.
            # The previous partial page and generated suffix are never reused.
            if name == "compressed_cache_pool":
                if skip and donor != slot:
                    # Copy already packed bytes on the same stream. No alias
                    # between slots and no second history allocation.
                    original = target[donor * span : donor * span + skip].view(torch.uint8)
                    dest[: skip * rows].copy_(original.view(skip * rows, dest.shape[1]))
                dest[live:].zero_()
            else:
                dest.zero_()
            required = (live + rows - 1) // rows
            if required > 0:
                blocks = src[name, layer][1][:required]
                if len(set(blocks)) != required:
                    raise ValueError("Missing or aliased long-cache block")

            if layer in bindings and name != "compressed_cache_pool":
                # The full prefix is read from the original native source. The tail
                # is exclusively owned and may be extended through an ordinary append.
                _, ids, complete = bindings[layer]
                if rows != src[name, layer][0].size(1):
                    raise ValueError("Invalid private index layout")
                tail = live - complete * rows
                if tail:
                    plane = src[name, layer][0].view(torch.uint8)
                    part = plane[ids[complete], :tail]
                    dest[complete * rows : live].copy_(part.view(tail, width))
                continue

            begin = skip if name == "compressed_cache_pool" else 0
            for start in range(begin, required, 1024):
                stop = min(start + 1024, required)
                chunk = device_gather(src[name, layer], start, stop, page_ids)
                if chunk.numel() * chunk.element_size() != (stop - start) * rows * width:
                    raise ValueError("Incompatible native KV width")
                a, b = start * rows, min(stop * rows, live)
                raw = chunk.view(torch.uint8).view(-1, width)[: b - a]
                if name == "compressed_cache_pool":
                    raw, mask = encode_compressed(raw)
                    flags.append(mask)
                    checks.append((mask, layer, start, stop, rows, dest[a:b]))
                dest[a:b].copy_(raw.view_as(dest[a:b]))
    # One host fence per request. The private slot cannot be published until
    # both the window and compressed rows have passed their exact repairs.
    if not flags:
        return 0, bindings
    bad = (torch.cat(flags) if len(flags) > 1 else flags[0]).cpu()
    if pieces:
        split = len(window_raw)
        _repair_window(window_raw, staged, bad[:split])
        bad = bad[split:]
        if group_windows:
            _write_window(staged, destinations, length)
        offset = 0
        for view in views:
            end = offset + len(view)
            view.copy_(staged[offset:end].view_as(view))
            offset = end
    changed = _finish_compressed(checks, bad, src, page_ids, allow_requantize, metrics)
    return changed, bindings
