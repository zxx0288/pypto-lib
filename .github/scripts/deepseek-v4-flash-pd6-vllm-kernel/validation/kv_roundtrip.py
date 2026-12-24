# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the compressed KV conversion against Lib on CPU."""

import torch
from v41_pd.decode.kv_error import compare_groups


def verify():
    from v41_kv import pack_rows

    examples = [
        (2.0**-9, [0, 1, 2, 3, 4, 5, 6, 7], 0, 0.0),
        (2.0**-10, [0, 2, 4, 5, 6, 7], 1, 0.0),
        (2.0**-10, [1, 2, 4, 5, 6, 7], 1, 2.0**-22),
        (512.0, [6], 1, 4096.0),
    ]
    for scale, codes, expected, loss in examples:
        source = torch.zeros((2, 320), dtype=torch.uint8)
        source[:, 256:].view(torch.bfloat16).fill_(1)
        source[1, 256:].view(torch.bfloat16)[3] = scale
        for i, code in enumerate(codes):
            source[1, 24 + i // 2] |= (code | (8 if i % 2 else 0)) << (4 * (i % 2))
        original = source.clone()
        if expected:
            try:
                pack_rows(source, compressed=True, allow_requantize=False)
            except ValueError as exc:
                assert "requantization" in str(exc)
            else:
                raise AssertionError("Strict path should reject this scale")
        packed, count = pack_rows(source, compressed=True, allow_requantize=True)
        assert count == expected and torch.equal(original, source)
        saved = packed.clone()
        stats = compare_groups(source, packed, count, 8, 64, 64)
        assert torch.equal(saved, packed) and torch.equal(original, source)
        assert sum(x["sse"] for x in stats) == loss
        if stats:
            assert stats[0]["row"] == 65 and stats[0]["group"] == 3
        print("CASE", scale, count, sum(x["changed_values"] for x in stats), loss)
    print("KV_ERROR_TEST_OK", len(examples))


if __name__ == "__main__":
    verify()
