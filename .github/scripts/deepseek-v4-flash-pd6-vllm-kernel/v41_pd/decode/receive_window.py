# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Limit asynchronous imports independently of running K5 rows (D consumer only)."""

from ..config import WIDTH, validate_slots


class ReceiveWindow:
    """One standby KV owner, plus at most one import for each vacant slot.

    No side queue: cancellation, errors, completion and block lifetimes remain
    owned by vLLM. Only the fresh FCFS head can consume the extra credit.
    """

    def __init__(self, scheduler, *, dynamic_reserve=True, dynamic_retry=True):
        self.dynamic_reserve = dynamic_reserve
        self.dynamic_retry = dynamic_retry
        self.slots = validate_slots(scheduler.max_num_running_reqs)
        if (
            scheduler.policy.name != "FCFS"
            or scheduler.connector is None
            or scheduler.is_encoder_decoder
            or scheduler.lora_config
        ):
            raise RuntimeError("receive window requires a compatible FCFS D consumer")
        self.scheduler = scheduler
        self.retry = None
        manager = scheduler.kv_cache_manager
        table = manager.coordinator.single_type_managers[0]
        self.page = table.block_size
        self.capacity = getattr(manager.block_pool, "num_gpu_blocks", 0)
        # A missing pool size must never open an extra credit.
        self.can_stage = (
            self.page == 128 and WIDTH == 6 and type(self.capacity) is int and self.capacity > self.slots + 1
        )

    def standby_reserve(self, prompt_pages, owners):
        # Native admission and all generation reservations remain additive.
        # Protect one typical prompt up to an equal share of the usable pool.
        # A live owner must retain at least one page of headroom.
        if not self.can_stage:
            return self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() + 1
        if not self.dynamic_reserve:
            return 512
        typical = (prompt_pages + owners - 1) // owners
        share = (self.capacity - 1) // (self.slots + 1)
        return max(owners, min(typical, share))

    def __call__(self, req, occupied):
        s = self.scheduler
        free = self.slots - occupied
        if s.max_num_running_reqs != self.slots or occupied < 0 or free < 0:
            return False
        # Preserve native handling of ready, failed, streaming, preempted,
        # and previously allocated requests. Never promote one at full load.
        if (
            req.status.name != "WAITING"
            or req.num_computed_tokens
            or req.num_preemptions
            or req.num_stale_output_tokens
            or not getattr(req, "_d_checked", False)
            or getattr(req, "_d_imported", False)
            or getattr(req, "_d_prefix_start", None) is not None
            or not (req.kv_transfer_params or {}).get("do_remote_prefill")
            or req.has_encoder_inputs
            or req.resumable
        ):
            return free > 0
        if free == 0 and (
            s.num_waiting_for_streaming_input or not s.waiting or req is not s.waiting.peek_request()
        ):
            return False

        # The set includes requests temporarily taken out of skipped_waiting
        # by this very scheduling pass. It is pruned by native finish/cancel.
        outstanding = sum(r.status.name == "WAITING_FOR_REMOTE_KVS" for r in s._inflight_prefills)
        if outstanding >= free + 1:
            return False
        if outstanding < free:
            self.retry = None
            return True
        if not self.can_stage:
            return False
        # Speculative staging may not consume the last private ring lease.
        pool = s.kv_cache_manager.coordinator.private_circle_pool
        if pool.free_allocations <= 1:
            return False
        # When the native allocator rejected standby, avoid rescanning a long
        # prefix on every decode step. A real opening immediately bypasses this.
        if self.retry is not None:
            rid, previous_free, resume, _ = self.retry
            if rid != req.request_id or s.kv_cache_manager.block_pool.get_num_free_blocks() > previous_free:
                self.retry = None
            elif s.current_step < resume:
                return False
        return True

    def declined(self, req):
        s = self.scheduler
        # Back off only repeated refusals on the same head. The next
        # opening or returned page bypasses this delay, even at full load.
        delay = 1 if self.dynamic_retry else 8
        if self.dynamic_retry and self.retry is not None and self.retry[0] == req.request_id:
            delay = min(self.retry[3] * 2, max(1, self.page // WIDTH))
        self.retry = (
            req.request_id,
            s.kv_cache_manager.block_pool.get_num_free_blocks(),
            s.current_step + delay,
            delay,
        )
