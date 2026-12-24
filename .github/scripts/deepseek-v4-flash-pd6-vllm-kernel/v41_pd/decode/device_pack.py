# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pack the exact BF16 scales on device and re-encode only exceptional rows on CPU."""

from functools import lru_cache

_MISSING = 255
_BIAS = 1 << 15


def _build_lut():
    """Map signed int16 BF16 bit patterns, offset by 32768, to E4M3FN bytes."""
    lut = [_MISSING] * 65536
    lut[0] = 128  # Negative zero is valid and retains its sign.
    lut[_BIAS] = 0
    for code in range(1, 127):
        exponent, fraction = divmod(code, 8)
        if exponent:
            bits = ((exponent - 7 + 127) << 7) | (fraction << 4)
        else:
            # An E4M3 subnormal is fraction * 2**-9, normal in BF16.
            leading = fraction.bit_length() - 1
            bits = ((leading - 9 + 127) << 7) | ((fraction << (7 - leading)) & 127)
        lut[_BIAS + bits] = code
    return lut


@lru_cache(maxsize=None)
def prepare(device):
    """Prime the lookup table for a concrete rank-local device."""
    import torch

    return torch.tensor(_build_lut(), dtype=torch.int32, device="cpu").to(device)


def encode_compressed(raw):
    """Provisional rows and one on-device flag per row. Validate before publication."""
    import torch

    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] != 320 or not raw.is_contiguous():
        raise ValueError("Expected contiguous UINT8 compressed KV rows of width 320")
    if not len(raw):
        return raw.new_empty((0, 288)), raw.new_empty((0,), dtype=torch.bool)

    scales = raw[:, 256:]
    if scales.storage_offset() % 2:
        scales = scales.clone()
    bits = scales.view(torch.int16).to(torch.int32)
    indices = bits.reshape(-1).add_(_BIAS)
    codes = prepare(raw.device).index_select(0, indices).view(-1, 32)
    packed = torch.cat((raw[:, :256], codes.to(torch.uint8)), dim=1)

    return packed, (codes == _MISSING).any(dim=1)


def repair_compressed(raw, packed, bad, *, allow_requantize, metrics, layer, start_row, page_rows):
    """Repair exactly the flagged rows in a contiguous, unpublished destination."""
    import torch

    if not len(bad):
        return 0

    from v41_kv import pack_rows

    selected = bad.to(device=raw.device, dtype=torch.int32)
    source = raw.index_select(0, selected).cpu()
    repaired, changed = pack_rows(source, compressed=True, allow_requantize=allow_requantize)
    packed.index_copy_(0, bad.to(raw.device), repaired.to(raw.device))
    if changed and metrics is not None:
        from .kv_error import compare_groups

        groups = compare_groups(source, repaired, changed, layer, 0, page_rows)
        rows = bad.tolist()
        for group in groups:
            group["row"] = start_row + rows[group["row"]]
        metrics.extend(groups)
    return changed
