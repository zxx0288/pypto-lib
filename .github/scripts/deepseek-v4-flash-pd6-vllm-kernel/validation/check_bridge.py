# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the PD6 consumer in a fresh CPU interpreter before any device job."""

import importlib.util
import os
import sys
from pathlib import Path

from v41_pd.config import CAPACITY, VOCAB, WIDTH, check_decode_runtime
from v41_pd.source import load_manifest


def main():
    assert __debug__ and not os.environ.get("TASK_DEVICE")
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "-1"
    for name, key in [
        ("v41_rank", "PD_DECODER"),
        ("v41_state", "PD_DECODER"),
        ("dspark_kernel", "PD_DECODER"),
        ("v41_kv", "PD_DECODER"),
        ("prepare_v41", "PD_DECODER"),
        ("decode_metadata", "PD_MODEL"),
        ("decode_fwd", "PD_MODEL"),
        ("config", "PD_MODEL"),
    ]:
        origin = Path(importlib.util.find_spec(name).origin).resolve()
        if origin.parent != Path(os.environ[key]).resolve():
            raise RuntimeError(f"Unexpected {name} at {origin}")
    load_manifest(decode=True)
    from v41_kv import PAGE_SIZE
    from v41_state import ROWS, _profile_view
    from v41_state import VOCAB as LIB_VOCAB

    assert (WIDTH, VOCAB, PAGE_SIZE) == (ROWS, LIB_VOCAB, 128)
    check_decode_runtime()
    from prepare_v41 import specialize

    specialize("native_w13")
    from config import DECODE_BATCH, DECODE_SEQ
    from decode_metadata import STATE_DRAFT_WRITE_START
    from pypto_serving.model.deepseek_v41.dspark_resources import DSparkResourceLayout

    import torch

    layout = DSparkResourceLayout(8, 131072, vocab_size=VOCAB, draft_tokens=WIDTH - 1)
    assert CAPACITY in (5, 8)
    assert (WIDTH, DECODE_BATCH, DECODE_SEQ, STATE_DRAFT_WRITE_START) == (6, 10, 6, 9)
    for name, cols in (("state_meta", 16), ("state_tokens", WIDTH)):
        t = torch.empty(layout.state_shapes[name], device="meta")
        assert _profile_view(name, t[0]).shape == (DECODE_BATCH, cols)
    assert "torch_npu" not in sys.modules
    print(f"PD6 CPU bridge OK: {CAPACITY} active slots, graph batch 10, width 6, draft offset 9")


if __name__ == "__main__":
    main()
