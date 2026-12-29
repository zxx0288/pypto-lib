# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Schedule consumer requests with confirmed, versioned prefix reuse."""

import time
from collections import OrderedDict
from copy import copy
from hashlib import sha256

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request

from ..experiments import report, settings
from .admission_guard import install_request_check
from .packed_prefix import FIELD, PageVersions, describe
from .prefix_policy import ReceivedPrefix
from .receive_error import evidence


class PrefixScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.received = ReceivedPrefix(self)
        options = settings("decode")
        if options["PD_RECEIVE_WINDOW"]:
            from .decode_budget import install
            from .receive_window import ReceiveWindow

            if not hasattr(AsyncScheduler, "_pd_receive_window"):
                raise RuntimeError("Missing D receive-only scheduler patch")
            self._pd_receive_window = ReceiveWindow(
                self, dynamic_reserve=options["PD_DYNAMIC_RESERVE"], dynamic_retry=options["PD_DYNAMIC_RETRY"]
            )
            install(self, self.received)
        self._versions = PageVersions() if options["PD_REUSE_PACKED"] else None
        window = getattr(self, "_pd_receive_window", None)
        report("decode", phase="scheduler", rank=self.received.rank,
               standby_capable=window is not None and window.can_stage)
        install_request_check(Request)
        self._failures = ()
        self._closed_receives = OrderedDict()

    def update_from_output(self, scheduler_output, model_runner_output):
        # Keep provenance scoped to this exact output. The native scheduler
        # calls _handle_invalid_blocks before it processes finished_recving.
        output = model_runner_output.kv_connector_output
        if output and output.invalid_block_ids:
            pulls = evidence(output)
            if pulls and {i for p in pulls for i in p.groups[0]} == output.invalid_block_ids:
                # Suppress an exact repeat before BOTH error eviction and
                # Connector.update_connector_output see recycled page IDs.
                # An owner absent from V1 has already drained. Its proven
                # failed pull cannot describe a current allocation, even
                # after the bounded duplicate history has rolled over.
                current = tuple(
                    p
                    for p in pulls
                    if p.request_id in self.requests
                    and self._closed_receives.get(p.request_id) != sha256(repr(p).encode()).digest()
                )
                if len(current) != len(pulls):
                    model_runner_output = copy(model_runner_output)
                    model_runner_output.kv_connector_output = output = copy(output)
                    output.invalid_block_ids = {i for p in current for i in p.groups[0]}
                self._failures = current
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self._failures = ()

    def _handle_invalid_blocks(self, invalid_block_ids, num_scheduled_tokens):
        pulls = self._failures
        affected = self.received.proven_destinations(self, invalid_block_ids, num_scheduled_tokens, pulls)
        if affected is None:
            return super()._handle_invalid_blocks(invalid_block_ids, num_scheduled_tokens)
        self.kv_cache_manager.evict_blocks(set(invalid_block_ids))
        for p in pulls:
            req = self.requests[p.request_id]
            req._d_failure_key = sha256(repr(p).encode()).digest()
            if not getattr(req, "_d_failed", False):
                req._d_failed = True
                self.received.event(
                    "prefix_failed",
                    req,
                    failed_pages=len(p.groups[0]),
                    preserved_pages=len(req._d_transfer[1]),
                )
        # Let V1 finish_requests(FINISHED_ERROR), not the cache policy, own
        # termination and the usual deferred release of shared/private pages.
        return affected

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        ids = kv_connector_output.finished_recving
        if not ids:
            return super()._update_from_kv_xfer_finished(kv_connector_output)
        current = {
            rid
            for rid in ids
            if rid in self.requests
            and rid not in self._closed_receives
            and rid not in self.finished_recving_kv_req_ids
            and not getattr(self.requests[rid], "_d_imported", False)
        }
        closed = {rid: getattr(self.requests[rid], "_d_failure_key", None) for rid in current}
        if current != set(ids):
            kv_connector_output = copy(kv_connector_output)
            kv_connector_output.finished_recving = current
        result = super()._update_from_kv_xfer_finished(kv_connector_output)
        for rid in current:
            req = self.requests.get(rid)
            if req is not None and rid in self.finished_recving_kv_req_ids:
                req._pd_received_ns = time.monotonic_ns()
                req._pd_received_full = len(self.running) >= self.max_num_running_reqs
        self._closed_receives.update(closed)
        while len(self._closed_receives) > 4096:
            self._closed_receives.popitem(last=False)
        return result

    def add_request(self, request):
        # V1 uses unique request IDs. Never treat a new request as the
        # completion of a previously closed transfer.
        self._closed_receives.pop(request.request_id, None)
        request._pd_arrival_ns = time.monotonic_ns()
        return super().add_request(request)

    def schedule(self, *args, **kwargs):
        result = super().schedule(*args, **kwargs)
        private = getattr(result, "private_circle_metadata", None)
        if private:
            for row in result.scheduled_new_reqs:
                req = self.requests.get(row.req_id)
                packet = private.get(row.req_id)
                hint = getattr(req, "_pd_packed", None)
                if hint is not None and packet is not None:
                    if row.prompt_token_ids and row.num_computed_tokens == len(row.prompt_token_ids) - 1:
                        packet[FIELD] = hint
                    req._pd_packed = None
        return result

    def _update_waiting_for_remote_kv(self, request):
        target = self.received.validate(self, request)
        result = super()._update_waiting_for_remote_kv(request)
        start = getattr(request, "_d_prefix_start", None)
        transfer = getattr(request, "_d_transfer", None)
        self.received.finish(request, target)
        request._pd_packed = None
        if target and transfer is not None and self._versions is not None:
            request._pd_packed = describe(self.kv_cache_manager, request, transfer[1], target, self._versions)
        if start is not None:
            now = time.monotonic_ns()
            arrival = getattr(request, "_pd_arrival_ns", None)
            receipt = getattr(request, "_pd_received_ns", None)
            self.received.event(
                "admission_time",
                request,
                queue_us=(start - arrival) // 1000 if arrival is not None else None,
                plan_to_receipt_us=(receipt - start) // 1000 if receipt is not None else None,
                receipt_to_admit_us=(now - receipt) // 1000 if receipt is not None else None,
                full_at_receipt=getattr(request, "_pd_received_full", None),
                running=len(self.running),
                waiting=len(self.waiting),
                deferred=len(self.skipped_waiting),
            )
        return result
