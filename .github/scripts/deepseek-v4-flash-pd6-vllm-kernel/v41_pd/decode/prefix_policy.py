# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""D-only native prefix reuse. No side cache, private slots or device imports."""

import json
import logging
import time

from ..handoff import request_tag
from .admission_guard import check_current_export
from .receive_error import Pull

PAGE = 128
LOG = logging.getLogger("v41_pd.decode")


def imported_tokens(request):
    n = request.num_prompt_tokens
    if n <= 0 or len(request.prompt_token_ids) != n:
        raise RuntimeError("Invalid Mooncake prompt length")
    return n - 1 if n > 1 else n


def _no_publish(request, num_computed_tokens):
    # Both allocate_slots and AsyncScheduler publish optimistically in V1.
    # D K5 appends to a different pool. Only _update_waiting_for_remote_kv
    # may call the original coordinator publisher on the received prefix.
    return None


class ReceivedPrefix:
    def __init__(self, scheduler):
        self.manager = manager = scheduler.kv_cache_manager
        self.rank = scheduler.parallel_config.data_parallel_rank
        c = manager.coordinator
        if (
            scheduler.block_size != PAGE
            or not manager.enable_caching
            or c.scheduler_block_size != PAGE
            or c.lcm_block_size != PAGE
            or c.hash_block_size != PAGE
            or c.enable_partial_hash_hits
            or c.private_circle_scheduler_replay
            or len(c.single_type_managers) != 4
            or set(c.private_circle_group_ids) != {2, 3}
            or c.single_type_managers[0].block_size != PAGE
            or [list(g.group_ids) for g in c.attention_groups] != [[0]]
            or c.private_circle_pool is None
        ):
            raise RuntimeError("Unexpected D prefix group layout or replay policy")
        self.window = c.private_circle_pool.config.window_size
        self.lookup_native = manager.get_computed_blocks_for_connector
        self.publish_native = c.cache_blocks
        self.after_alloc = scheduler.connector.update_state_after_alloc
        self.primary = scheduler.connector._connectors[0].connector_scheduler
        if self.publish_native is _no_publish:
            raise RuntimeError("Prefix policy already installed")
        manager.get_computed_blocks_for_connector = self.lookup
        c.cache_blocks = _no_publish
        scheduler.connector.update_state_after_alloc = self.plan
        LOG.info(
            "V41_D_PREFIX rank=%d group=0 page=%d window=%d eagle=%s",
            self.rank,
            PAGE,
            self.window,
            c.attention_groups[0].use_eagle,
        )

    def event(self, name, request, **values):
        LOG.info(
            "V41_PD %s",
            json.dumps(
                dict(event=name, rank=self.rank, key=request_tag(request.request_id), **values),
                separators=(",", ":"),
            ),
        )

    def lookup(self, request):
        params = request.kv_transfer_params or {}
        if getattr(request, "_d_prefix_start", None) is not None:
            raise RuntimeError("Repeated lookup during D transfer")
        check_current_export(request)
        if params.get("do_remote_prefill") is not True:
            raise ValueError("Missing current P handoff")
        if (
            request.private_circle_hit_length is not None
            or request.private_circle_hit_blocks is not None
            or request.private_circle_store_plan is not None
        ):
            raise RuntimeError("Unexpected consumer replay or stale prefix")
        blocks, hit, boundary, diverged = self.lookup_native(request)
        groups = blocks.blocks
        if (
            hit < 0
            or hit % PAGE
            or len(groups) != 4
            or len(groups[0]) != hit // PAGE
            or any(groups[1:])
            or boundary
            or diverged
        ):
            raise RuntimeError("D prefix must be a contiguous native full-group hit")
        # If the entire exported prefix hit, count=0 would bypass the state
        # and both private rings. Leave the last page in the transfer.
        limit = (imported_tokens(request) - 1) // PAGE * PAGE
        if hit > limit:
            hit = limit
            blocks = self.manager.create_kv_cache_blocks((groups[0][: hit // PAGE], *groups[1:]))
        return blocks, hit, 0, False

    def plan(self, request, blocks, num_external_tokens):
        params = request.kv_transfer_params or {}
        if not params.get("do_remote_prefill"):
            if num_external_tokens or not getattr(request, "_d_imported", False):
                raise RuntimeError("Unverified D admission without a fresh remote transfer")
            return self.after_alloc(request, blocks, num_external_tokens)
        try:
            check_current_export(request)
        except ValueError as error:
            raise RuntimeError("Changed P export before KV allocation") from error
        if not self._owns_ring(request, request.private_circle_allocation):
            raise RuntimeError("Unowned D private ring before transfer")
        expected = imported_tokens(request)
        local = request.private_circle_remote_local_hit
        remote = params["remote_block_ids"]
        ring = list(params["private_circle_layout"]["page_order"])
        count = (expected + PAGE - 1) // PAGE
        full, state, _, _ = blocks.blocks
        if (
            local is None
            or local < 0
            or local % PAGE
            or num_external_tokens <= 0
            or local + num_external_tokens != expected
            or len(remote) != 4
            or len(remote[0]) != count
            or len(remote[1]) != 1
            or not ring
            or list(remote[2]) != ring
            or list(remote[3]) != ring
            or len(full) != count
            or len(state) != 1
            or state[0].is_null
            or state[0].block_hash is not None
        ):
            raise RuntimeError("Inconsistent D remote prefix plan")
        keep = local // PAGE
        if any(b.is_null or (b.block_hash is not None) != (i < keep) for i, b in enumerate(full)):
            raise RuntimeError("Non-contiguous D prefix or unsafe remote destination")
        shared_ids = tuple(b.block_id for b in full)
        if (
            len(set(shared_ids)) != len(full)
            or state[0].block_id in shared_ids
            or state[0].ref_cnt != 1
            or any(b.ref_cnt != 1 for b in full[keep:])
        ):
            raise RuntimeError("D receive destinations are not exclusively owned")
        result = self.after_alloc(request, blocks, num_external_tokens)
        # Validate the actual group selected by the MultiConnector before it
        # dispatches reads. Hash-bearing pages can never be destinations.
        if (
            request.private_circle_transfer_state != "receiving"
            or request.private_circle_transfer_shared_block_ids != frozenset(b.block_id for b in full[keep:])
        ):
            raise RuntimeError("D transfer does not cover the exact missing shared suffix")
        pending, groups, count_external = self.primary._reqs_need_recv[request.request_id]
        target = Pull.capture(request.request_id, params["remote_request_id"], groups)
        if (
            pending is not request
            or count_external != num_external_tokens
            or target.groups[0] != shared_ids[keep:]
            or target.groups[1] != (state[0].block_id,)
            or target.groups[2] != target.groups[3]
            or not target.groups[2]
        ):
            raise RuntimeError("Unexpected D connector destinations")
        request._d_transfer = (target, shared_ids[:keep], request.private_circle_allocation)
        request._d_prefix_start = time.monotonic_ns()
        self.event(
            "prefix_plan",
            request,
            prompt=request.num_prompt_tokens,
            remote_key=request_tag(params["remote_request_id"]),
            local=local,
            external=num_external_tokens,
            shared_reads=count - keep,
            shared_pages=count,
            state_pages=1,
            ring_pages=[len(remote[2]), len(remote[3])],
        )
        return result

    def _owns_ring(self, request, handle):
        pool = self.manager.coordinator.private_circle_pool
        return (
            type(handle) is int
            and handle >= 0
            and request.private_circle_allocation == handle
            and pool.get_allocation(request.request_id) == handle
        )

    def validate(self, scheduler, request):
        rid = request.request_id
        if rid in scheduler.failed_recving_kv_req_ids or getattr(request, "_d_failed", False):
            return 0
        started = getattr(request, "_d_prefix_start", None)
        if started is None:
            raise RuntimeError("Missing or repeated D completion")
        target = imported_tokens(request)
        if (
            request.status.name != "WAITING_FOR_REMOTE_KVS"
            or rid not in scheduler.finished_recving_kv_req_ids
            or request.private_circle_transfer_state != "ready"
            or request.num_computed_tokens != target
            or request.private_circle_allocation is None
            or not getattr(request, "_d_transfer", None)
            or not self._owns_ring(request, request._d_transfer[2])
            or not 0 <= request.private_circle_imported_window_start <= max(0, target - self.window + 1)
            or request.private_circle_imported_valid_length < target
        ):
            raise RuntimeError("Unconfirmed D shared prefix or incomplete private window")
        return target

    def finish(self, request, target):
        start = getattr(request, "_d_prefix_start", None)
        request._d_prefix_start = None
        request._d_transfer = None
        request._d_export = None
        request._d_imported = target > 0
        if start is None:
            return
        confirmed = target // PAGE * PAGE
        if confirmed:
            self.publish_native(request, confirmed)
        self.event(
            "prefix_ready" if target else "prefix_failed",
            request,
            reusable_limit=confirmed,
            wait_us=(time.monotonic_ns() - start) // 1000,
        )

    def proven_destinations(self, scheduler, invalid, scheduled, pulls):
        """A partial or ambiguous match always falls back to Ascend's handler."""
        if (
            not pulls
            or not invalid
            or scheduler.recompute_kv_load_failures
            or {i for p in pulls for i in p.groups[0]} != invalid
        ):
            return None
        claims = {}
        ids = set()
        for pull in pulls:
            rid = pull.request_id
            req = scheduler.requests.get(rid)
            plan = getattr(req, "_d_transfer", None)
            if (
                not plan
                or plan[0] != pull
                or rid in ids
                or rid in scheduled
                or getattr(req, "_d_prefix_start", None) is None
                or req.status.name not in {"WAITING_FOR_REMOTE_KVS", "FINISHED_ABORTED", "FINISHED_ERROR"}
                or req.private_circle_transfer_state != "receiving"
                or req.private_circle_store_plan is not None
                or not self._owns_ring(req, plan[2])
                or req.private_circle_transfer_shared_block_ids != frozenset(pull.groups[0])
                or self.primary._private_circle_receiving_requests.get(rid) is not req
            ):
                return None
            prefix = plan[1]
            if set(prefix).intersection(invalid):
                return None
            full, state, _, _ = self.manager.get_blocks(rid).blocks
            if (
                tuple(b.block_id for b in full) != prefix + pull.groups[0]
                or tuple(b.block_id for b in state) != pull.groups[1]
                or any(b.is_null or b.block_hash is None for b in full[: len(prefix)])
                or any(
                    b.is_null or b.block_hash is not None or b.ref_cnt != 1
                    for b in (*full[len(prefix) :], *state)
                )
            ):
                return None
            for block in pull.groups[0]:
                if block in claims:
                    return None
                claims[block] = rid
            ids.add(rid)
        # Shared pools and ring pools use different namespaces. Check both
        # shared groups for accidental ownership by another active request.
        for rid in scheduler.requests:
            for group in self.manager.get_block_ids(rid)[:2]:
                if any(b in claims and claims[b] != rid for b in group):
                    return None
        return ids
