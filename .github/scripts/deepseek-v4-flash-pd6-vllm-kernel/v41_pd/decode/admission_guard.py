# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reject incomplete D handoffs at the EngineCore request preprocessing boundary."""

import hashlib
import json
from functools import wraps

from ..handoff import validate_handoff


def transfer_signature(req):
    # Store a fixed-size commitment to the producer export, never the tokens.
    # Typed JSON also distinguishes true from 1 in nested page lists.
    payload = (req.num_prompt_tokens, req.kv_transfer_params)
    wire = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).digest()


def check_current_export(req):
    stamp = transfer_signature(req)
    if not getattr(req, "_d_checked", False):
        validate_handoff(req.kv_transfer_params, req.num_prompt_tokens)
        req._d_export = stamp
        req._d_checked = True
    elif getattr(req, "_d_export", None) != stamp:
        raise ValueError("P export changed after admission")


def install_request_check(cls):
    # Instantiated only by the dedicated D engine's configured scheduler.
    # EngineCore catches errors in from_engine_core_request per request.
    original = cls.from_engine_core_request.__func__
    if getattr(original, "_verified_d_input", False):
        return

    @wraps(original)
    def checked(owner, request, block_hasher):
        req = original(owner, request, block_hasher)
        check_current_export(req)
        return req

    checked._verified_d_input = True
    cls.from_engine_core_request = classmethod(checked)
