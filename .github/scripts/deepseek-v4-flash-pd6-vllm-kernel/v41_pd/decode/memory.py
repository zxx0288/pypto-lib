# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device memory accounting for one rank during startup."""

from dataclasses import dataclass

import torch


def unique_storage(values, borrowed=()):
    seen = set(borrowed)
    total = 0
    for tensor in values:
        if not torch.is_tensor(tensor) or tensor.numel() == 0:
            continue
        storage = tensor.untyped_storage()
        key = tensor.device, storage.data_ptr()
        if key not in seen:
            total += storage.nbytes()
            seen.add(key)
    return total, seen


def snapshot(rank, stage, **fields):
    from .worker import audit

    if stage == "before_runtime":
        fields["device_mapping"] = device_mapping(torch.npu.current_device())
    audit(
        "memory",
        rank=rank,
        stage=stage,
        free=torch.npu.mem_get_info()[0],
        allocated=torch.npu.memory_allocated(),
        reserved=torch.npu.memory_reserved(),
        peak_allocated=torch.npu.max_memory_allocated(),
        **fields,
    )


def device_mapping(torch_device, acl=None):
    """Read an already loaded CANN runtime. Do not set or remap the current device."""
    import ctypes
    import os

    info = dict(pid=os.getpid(), visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), torch_device=torch_device)
    try:
        if acl is None:
            acl = ctypes.CDLL("libascendcl.so", mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        device, physical = ctypes.c_int(-1), ctypes.c_int(-1)
        status = acl.aclrtGetDevice(ctypes.byref(device))
        info.update(acl_status=status, acl_device=device.value)
        if status == 0 and device.value >= 0:
            lookup = acl.aclrtGetPhyDevIdByUserDevId(device, ctypes.byref(physical))
            info.update(map_status=lookup, physical=physical.value)
    except (OSError, AttributeError) as exc:
        info["mapping_error"] = str(exc)
    return info


MIB = 1 << 20
# Old DP8/1M captures used ~45 MiB beyond the configured 6 GiB ring.
# Keep extra headroom. This is an engineering allowance, not a measured peak.
HEADROOM = 256 * MIB


@dataclass(frozen=True)
class Budget:
    resident: int
    deferred: int
    native: int


def remaining(available, resident, ring_bytes):
    """Call only before any rank recording or submission has materialized the HBG ring."""
    if any(type(v) is not int or v < 0 for v in (available, resident, ring_bytes)):
        raise ValueError("Expected nonnegative byte counts")
    if ring_bytes != (6 << 30):
        raise ValueError("Unmeasured HBG heap geometry")
    deferred = ring_bytes + HEADROOM
    native = available - resident - deferred
    if native <= 0:
        raise MemoryError("Insufficient native KV budget after delayed graph reservation")
    return Budget(resident, deferred, native)
