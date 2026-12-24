# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prime the native QLI and attention epilogue specializations for V4.1 prefill."""

import time
from functools import wraps
from threading import Lock

# In the deployed wheel optional metadata flags [5:9] do not specialize QLI.
CONFIG = (512, False, 1, 3, 2, True, False, True, True, 64, 8, 32, 6, True, False)


TEMPLATES = {
    "regular": CONFIG[:-2] + (False, False),
    "streaming": CONFIG,
    "candidate": (512, True, 2048, 3, 1, True, False, True, True, 128, 8, 32, 6, False, False),
}


def specialization(args):
    return tuple(args[:5]) + tuple(args[9:])


def prime_qli(rank, audit):
    from ops import quant_lightning_indexer as qli

    lookup = qli._get_compiled_fused_runner
    if getattr(lookup, "_v41_primed", False):
        raise RuntimeError("Duplicate QLI preload")
    cache = qli._COMPILED_KERNEL
    pending = {}
    lock = Lock()
    for name, config in TEMPLATES.items():
        key = specialization(config)
        cold = key not in cache
        start = time.perf_counter_ns()
        handle = lookup(*config)
        elapsed = time.perf_counter_ns() - start
        if handle is None or cache.get(key) is not handle or any(h is handle for _, h in pending.values()):
            raise RuntimeError("QLI preload cache mismatch")
        pending[key] = name, handle
        audit("qli_preload", rank=rank, template=name, cold=cold, host_us=elapsed // 1000, key=key)
    if any(cache.get(key) is not handle for key, (_, handle) in pending.items()):
        raise RuntimeError("QLI handle evicted during preload")

    @wraps(lookup)
    def first_use(*args, **kwargs):
        # Always delegate to the native lookup. Only audit known positional specializations.
        if kwargs or len(args) != len(CONFIG):
            return lookup(*args, **kwargs)
        key = specialization(args)
        if key not in pending:
            return lookup(*args)
        start = time.perf_counter_ns()
        result = lookup(*args)
        elapsed = time.perf_counter_ns() - start
        with lock:
            if key in pending:
                name, handle = pending[key]
                same = result is handle and cache.get(key) is handle
                audit("qli_first_use", rank=rank, template=name, same_handle=same, host_us=elapsed // 1000)
                if not same:
                    raise RuntimeError("QLI first-use cache mismatch")
                del pending[key]
                if not pending and qli._get_compiled_fused_runner is first_use:
                    qli._get_compiled_fused_runner = lookup
        return result

    first_use._v41_primed = True
    qli._get_compiled_fused_runner = first_use


def resolve(device, t):
    import torch
    import torch_npu
    from ops.attn_epilogue import _compile

    nd, nz = torch_npu.Format.ND, torch_npu.Format.FRACTAL_NZ
    fp8, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    return _compile(
        ((t, 64, 512), (8, 4096, 1024), (8192, 5120), (8, 64, 1024, 2), (128, 5120, 2), (t, 64), (t, 64)),
        (torch.bfloat16, fp8, fp8, e8, e8, torch.float32, torch.float32),
        (nd, nz, nz, nd, nd, nd, nd),
        device=device,
        block_num=32,
    )


def prime_epilogue(device):
    from ops.attn_epilogue import _compile

    times = {}
    for t in range(5, 81, 5):
        tic = time.perf_counter()
        resolve(device, t)
        times[t] = round((time.perf_counter() - tic) * 1000, 3)
    return dict(prepare_ms=times, cache=_compile.cache_info()._asdict())
