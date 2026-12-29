# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reserve shared V1 blocks before a D-side import. Does not allocate or change token counts."""

from functools import wraps
from ..config import WIDTH


def install(scheduler, prefix):
    manager = scheduler.kv_cache_manager
    table = manager.coordinator.single_type_managers[0]
    page = table.block_size
    limit = manager.max_model_len
    if page != 128 or WIDTH != 6 or limit <= 0:
        raise RuntimeError("Unexpected K5 receive geometry")
    original = manager.allocate_slots

    def pages(n):
        return (n + page - 1) // page

    def needed(req):
        # Speculative lookahead plus a submitted but not yet reconciled step.
        return pages(min(limit, req.num_prompt_tokens + req.max_tokens + 2 * WIDTH))

    @wraps(original)
    def allocate(request, *args, **kwargs):
        # The native running path has no remote tokens. Never block its progress.
        if not (kwargs.get("delay_cache_blocks") or kwargs.get("num_external_computed_tokens", 0) > 0):
            return original(request, *args, **kwargs)
        # The native allocator accounts for prefix hits, local refs, state and
        # incoming prompt pages. Reserve only the subsequent table growth.
        imported = kwargs.get("num_new_computed_tokens", 0) + kwargs.get("num_external_computed_tokens", 0)
        incoming = max(0, needed(request) - pages(imported))
        hold = 0
        count = 0
        prompt_pages = 0
        for rid, blocks in table.req_to_blocks.items():
            if rid == request.request_id or not blocks:
                continue
            other = scheduler.requests.get(rid)
            if other is None or other.is_finished():
                continue
            # Includes WAITING_FOR_REMOTE_KV and ready-but-not-yet-admitted imports.
            hold += max(0, needed(other) - len(blocks))
            count += 1
            prompt_pages += pages(other.num_prompt_tokens)
        existing = kwargs.get("reserved_blocks", 0)
        # Real openings never pay the standby margin. Avoid double counting
        # the prompt: native allocation already accounts for shared prefix hits.
        window = getattr(scheduler, "_pd_receive_window", None)
        spare = 0
        if window is not None and count >= scheduler.max_num_running_reqs:
            spare = window.standby_reserve(prompt_pages, count)
        kwargs["reserved_blocks"] = existing + hold + incoming + spare
        result = original(request, *args, **kwargs)
        if result is None:
            marker = (count, hold // 16, incoming)
            if getattr(request, "_d_budget_defer", None) != marker:
                request._d_budget_defer = marker
                prefix.event(
                    "d_budget_defer",
                    request,
                    owners=count,
                    own=incoming,
                    other=hold,
                    native=existing,
                    spare=spare,
                    free=manager.block_pool.get_num_free_blocks(),
                )
        else:
            prefix.event(
                "d_budget_admit",
                request,
                owners=count,
                running=len(getattr(scheduler, "running", ())),
                own=incoming,
                other=hold,
                native=existing,
                spare=spare,
                free=manager.block_pool.get_num_free_blocks(),
            )
        return result

    manager.allocate_slots = allocate
