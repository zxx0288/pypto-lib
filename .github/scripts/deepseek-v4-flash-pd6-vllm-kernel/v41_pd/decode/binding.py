# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate native KV views, ring ownership and C1A/C2A bindings before decode."""

import torch


def cache_planes(module):
    cache = getattr(module, "kv_cache", None)
    if isinstance(cache, list) and len(cache) == 1:
        cache = cache[0]
    return cache if isinstance(cache, (list, tuple)) else (cache,)


def raw_pages(compressed, keys, scales):
    """Return an alias of the whole source slot. Require the actual start plane."""
    kv, k, s = (x.view(torch.uint8) for x in (compressed, keys, scales))
    if k.ndim != 4 or k.size(1) not in (64, 128) or k.size(0) < 1:
        raise ValueError("Invalid index geometry")
    count, rows = k.shape[:2]
    stride = 65536 if rows == 64 else 58368
    origin = kv.storage_offset()
    if origin % 32:
        raise ValueError("Unaligned source slot")
    for plane, width, offset in ((kv, 320, 0), (k, 64, 320), (s, 4, 384)):
        if (
            plane.device != kv.device
            or plane.shape != (count, rows, 1, width)
            or plane.stride() != (stride, width, width, 1)
            or plane.untyped_storage().data_ptr() != kv.untyped_storage().data_ptr()
            or plane.storage_offset() != origin + rows * offset
        ):
            raise ValueError("Source planes do not match the token-indexed native slot")
    if origin + count * stride > kv.untyped_storage().nbytes():
        raise ValueError("Truncated slot")
    return kv.as_strided((count, stride), (stride, 1), origin)


def private_pages(info, length, nblocks):
    from v41_kv import PAGE_SIZE

    if (
        info["pool_type"] != "private"
        or info["layout_version"] != 1
        or info["physical_block_size"] != PAGE_SIZE
        or info["window_size"] != PAGE_SIZE
    ):
        raise ValueError("Incompatible private window contract")
    handle, width = info["allocation_handle"], info["blocks_per_allocation"]
    if (
        not 0 <= handle < info["num_allocations"]
        or width < 2
        or 1 + width * info["num_allocations"] != nblocks
        or nblocks != info["private_num_blocks"]
    ):
        raise ValueError("Invalid private window ownership")
    # Slot zero is the null block. Window pages wrap within one request's ring.
    return [1 + handle * width + i % width for i in range((length + PAGE_SIZE - 1) // PAGE_SIZE)]


def producers(worker, req):
    from v41_kv import _source

    modules = worker.vllm_config.compilation_config.static_forward_context
    groups = worker.model_runner.kv_cache_config.kv_cache_groups
    result = {}
    # Compute the private ring once, preserving independent per-layer block lists.
    window_pages = None
    for group, blocks in zip(groups, req.blocks, strict=True):
        for name in group.layer_names:
            for part, t in enumerate(cache_planes(modules.get(name))):
                key = _source(name, part)
                if key is None:
                    continue
                if key in result or not isinstance(t, torch.Tensor):
                    raise ValueError(f"Duplicate or missing KV producer {key}")
                physical = blocks
                if key[0] in ("window", "draft") and req.private is not None:
                    if window_pages is None:
                        window_pages = private_pages(req.private, len(req.prompt), t.shape[0])
                    elif t.shape[0] != req.private["private_num_blocks"]:
                        raise ValueError("Invalid private window ownership")
                    physical = window_pages.copy()
                result[key] = (t, physical)
    return result


def sources_for_read(src, layers, length):
    """The caller holds the corresponding native pages until its last read drains."""
    allowed = {
        layer.layer_id: 64 if layer.mode == "c2a_full" else 128
        for layer in layers
        if layer.mode in ("c2a_full", "c1a_full")
    }
    for layer in layers:
        if layer.kv_source in allowed and layer.mode not in (
            "c2a_full",
            "c2a_reuse",
            "c1a_full",
            "c1a_reindex",
            "c1a_reuse",
        ):
            raise ValueError("An uncovered consumer would read the private history")
    bindings = {}
    for layer in sorted(allowed):
        planes = tuple(
            src[name, layer]
            for name in ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool")
        )
        raw = raw_pages(*(pair[0] for pair in planes))
        if planes[1][0].size(1) != allowed[layer]:
            raise ValueError("Unexpected token layout")
        required = (length + 127) // 128
        ids = tuple(planes[0][1][:required])
        if (
            len(ids) != required
            or len(set(ids)) != required
            or any(type(i) is not int or not 0 < i < len(raw) for i in ids)
            or any(tuple(pair[1][:required]) != ids for pair in planes[1:])
        ):
            raise ValueError("Inconsistent native block ownership")
        bindings[layer] = (raw, ids, length // 128)
    return bindings
