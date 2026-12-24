# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Inspect compressed KV re-encoding in host memory, without retaining any KV payload."""

import json
import logging
import math

import torch

from ..handoff import request_tag


def decode_group(row, group, scale):
    chunk = row[group * 8 : (group + 1) * 8].tolist()
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    return [math.copysign(levels[n & 7] * scale, -1 if n & 8 else 1) for b in chunk for n in (b & 15, b >> 4)]


def compare_groups(source, packed, expected, layer, first_row, rows_per_page):
    if (
        source.device.type != "cpu"
        or packed.device.type != "cpu"
        or source.dtype != torch.uint8
        or packed.dtype != torch.uint8
        or source.ndim != 2
        or source.shape[1] != 320
        or packed.shape != (source.shape[0], 288)
    ):
        raise ValueError("Unexpected host-side compressed KV layout")
    old = source[:, 256:].contiguous().view(torch.bfloat16).float()
    new = packed[:, 256:].contiguous().view(torch.float8_e4m3fn).float()
    missing = (old != old.to(torch.float8_e4m3fn).float()).nonzero().tolist()
    if len(missing) != expected or not torch.isfinite(new).all():
        raise RuntimeError("Unexpected compressed KV conversion count or scales")
    results = []
    for row, group in missing:
        before, after = float(old[row, group]), float(new[row, group])
        raw = decode_group(source[row], group, before)
        restored = decode_group(packed[row], group, after)
        error = [abs(x - y) for x, y in zip(raw, restored)]
        results.append(
            dict(
                layer=layer,
                row=first_row + row,
                group=group,
                ratio=128 // rows_per_page,
                source_scale=before,
                packed_scale=after,
                changed_values=sum(x != 0 for x in error),
                max_abs=max(error),
                sse=math.fsum(x * x for x in error),
                energy=math.fsum(x * x for x in raw),
            )
        )
    return results


def emit(request_id, stats):
    if stats:
        key = request_tag(request_id)
        logging.getLogger("v41_pd.decode").info(
            "V41_KV_ERROR %s", json.dumps({"key": key, "groups": stats}, separators=(",", ":"))
        )
