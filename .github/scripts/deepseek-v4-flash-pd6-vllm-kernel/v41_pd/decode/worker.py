# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Online 0.27 Worker extension. Imported only in the appropriate vLLM worker process."""

import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
from vllm.v1.outputs import AsyncModelRunnerOutput

from ..experiments import report, settings
from ..base_worker import BaseWorker, audit, tag
from .protocol import WIDTH, Ledger, merge_output, verify_receipt

_EMPTY_POLL = settings("decode")["PD_EMPTY_POLL"]
_ASYNC_TAIL = settings("decode")["PD_ASYNC_TAIL"]
_WINDOW_TIMES = settings("decode")["PD_WINDOW_TIMES"]

log = logging.getLogger("v41_pd.decode")


def inspect_receipt(out, journal=None):
    receipt = getattr(out, "kv_connector_output", None)
    if receipt is not None:
        for rid in receipt.finished_recving or ():
            audit("received", key=tag(rid))
        if receipt.invalid_block_ids:
            audit("invalid", blocks=len(receipt.invalid_block_ids))
            if journal is not None and journal.attach(receipt):
                return receipt
    verify_receipt(receipt)
    return receipt


def deliver(result, wave):
    for rid, ids in zip(result.req_ids, result.sampled_token_ids, strict=True):
        audit(
            "delivered",
            key=tag(rid),
            count=len(ids),
            wave=wave,
            chunk_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        )
    return result


class DeferredTokens(AsyncModelRunnerOutput):
    def __init__(self, future, wave):
        self.future, self.wave = future, wave

    def get_output(self):
        future, self.future = self.future, None
        if future is None:
            raise RuntimeError("Duplicate K5 result delivery")
        return deliver(future.result(), self.wave)


class OnlineWorker(BaseWorker):
    decode = True
    online = None
    pending = None
    _flight = None
    _pool = None
    _result_group = None
    _copy_stream = None
    _wave_id = 0

    def initialize_from_config(self, kv_cache_config):
        if self.online is None or self.online.kv_ready:
            raise RuntimeError("Unexpected KV initialization order")
        try:
            result = super().initialize_from_config(kv_cache_config)
            with torch.inference_mode(False):
                self.online.attach_pools(self)
            return result
        except BaseException:
            try:
                self._close_pipeline()
            finally:
                self.online.close()
                self.online = None
            raise

    def determine_available_memory(self):
        from vllm.distributed import get_dp_group

        from .rank import OnlineRank

        if self.online is not None:
            raise RuntimeError("Unexpected second memory profile")
        available = super().determine_available_memory()
        self.group = get_dp_group().cpu_group
        self.ledger = Ledger(self.vllm_config.model_config.max_model_len)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        before = torch.npu.mem_get_info()[0]
        allocated = torch.npu.memory_allocated()
        reserved = torch.npu.memory_reserved()
        with torch.inference_mode(False):
            self.online = OnlineRank(self.group, self)
            from dspark_kernel import rank_local_stage

            from .device_pack import prepare
            from .transfer_four import _window_lut

            with rank_local_stage(self.group, "prepare KV tables"):
                prepare(self.device)
                _window_lut(self.device)
        torch.npu.synchronize()
        report("decode", phase="graph_loaded", rank=self.online.rank,
               graph_manifest_sha256=os.environ["DSPARK_V41_SHA256"])
        used = max(0, before - torch.npu.mem_get_info()[0])
        from dspark_kernel import dspark_ring_heap, rank_local_stage

        from .memory import remaining

        with rank_local_stage(self.group, "reserve deferred K5 graph memory"):
            if self.online.kv_ready or self.online.graphs or self.online.request.routes.raw is not None:
                raise RuntimeError("Cannot account deferred graph memory after capture")
            budget = remaining(available, used, dspark_ring_heap("host_build_graph"))
            self.available_kv_cache_memory_bytes = budget.native
        audit(
            "resident",
            rank=self.online.rank,
            device_bytes=used,
            initial_budget=available,
            deferred_graph_bytes=budget.deferred,
            native_budget=budget.native,
            allocated_delta=torch.npu.memory_allocated() - allocated,
            reserved_delta=torch.npu.memory_reserved() - reserved,
            peak_allocated=torch.npu.max_memory_allocated(),
        )
        self._start_pipeline(self.group, self._bind_result_thread)
        return self.available_kv_cache_memory_bytes

    def _bind_result_thread(self):
        torch.npu.set_device(self.device)
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("K5 result thread bound to the wrong device")

    def _start_pipeline(self, group, bind_thread):
        from dspark_kernel import rank_local_stage

        self._lock = threading.Lock()
        self._gate_counts = {}
        self._result_group = dist.new_group(ranks=dist.get_process_group_ranks(group), backend="gloo")
        with torch.inference_mode(False), rank_local_stage(group, "initialize K5 output thread"):
            self._status = torch.zeros(1, dtype=torch.int32, device="cpu")
            self._result_status = torch.zeros_like(self._status)
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online-k5")
            self._pool.submit(bind_thread).result()

    def _drain(self):
        if self._flight is not None:
            self._flight.result()
            self._flight = None

    def _check_flight(self):
        # Propagate a known failure inside a rank vote without stalling a live replay.
        if self._flight is not None and self._flight.done():
            self._flight.result()

    def _close_pipeline(self):
        try:
            self._drain()
        finally:
            self._flight = None
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
            if self._result_group is not None:
                dist.destroy_process_group(self._result_group)
                self._result_group = None

    def _copy(self, req, anchor):
        from .transfer_four import transfer as impl

        mode = "native_index"
        if self.online.stream != torch.npu.current_stream():
            raise RuntimeError("KV handoff stream changed")
        self._copy_stream = self.online.stream
        begin_ns = time.perf_counter_ns()
        n = self.online.request.initialize(
            self, req, anchor, self.online.allow_requantize, impl=impl, staged=True
        )
        elapsed_us = (time.perf_counter_ns() - begin_ns) / 1e3
        return dict(
            stage_us=round(elapsed_us, 3), variant=mode, converted=n, **self.online.request.packed_stats
        )

    def _poll(self, batch):
        # Keep allocator events, zeroing and Mooncake receipts. The native
        # runner receives no model rows, including on mixed steps.
        if (
            batch.total_num_scheduled_tokens
            or batch.num_scheduled_tokens
            or batch.scheduled_new_reqs
            or batch.scheduled_cached_reqs.req_ids
        ):
            raise RuntimeError("Nonempty native dispatch forbidden on D")
        result = super().execute_model(batch)
        if result is None:
            raise RuntimeError("Missing connector result")
        out = result.get_output() if hasattr(result, "get_output") else result
        inspect_receipt(out, getattr(self, "_d_failures", None))
        if out.req_ids or out.sampled_token_ids:
            raise RuntimeError("Unexpected native samples on D")
        return out

    def _bind_rows(self, rows):
        # The stream orders all copies before replay. Publish to the local
        # binding only. Any upload or peer error quarantines the entire route
        # set before issue, so failed ownership is never reused.
        try:
            for req in rows:
                if not req.bound:
                    stats = self._copy(req, req.prompt[-1])
                    self.online.request.routes.publish(req.key)
                    self.online.request.owners[req.slot] = req.key
                    audit(
                        "first_input",
                        key=tag(req.rid),
                        slot=req.slot,
                        generation=req.generation,
                        position=req.computed,
                        rank=self.online.rank,
                        **stats,
                    )
            return self.online.bind(rows, wait=self._copy_stream is None)
        finally:
            stream, self._copy_stream = self._copy_stream, None
            if stream is not None:
                self.online.request.wait_upload(stream)

    def _note_gate(self, n, blocker, defer):
        bucket = f"{n}/{blocker or ('defer' if defer else 'peer')}"
        self._gate_counts[bucket] = self._gate_counts.get(bucket, 0) + 1
        if self._wave_id % 64 == 0:
            log.info(
                "V41_GATE %s",
                json.dumps(
                    dict(rank=self.online.rank, wave=self._wave_id, counts=self._gate_counts),
                    separators=(",", ":"),
                ),
            )
            self._gate_counts.clear()

    def _plan(self, batch):
        """Retire exactly the generations removed by the native scheduler."""
        self.online.request.routes.check_writes(batch)
        if not (batch.finished_req_ids or batch.preempted_req_ids):
            return self.ledger.plan(batch)
        if self._flight is not None:
            raise RuntimeError("Cannot retire a slot with an outstanding decode")
        self.online.request.routes.require_drained()
        retiring = batch.finished_req_ids | (batch.preempted_req_ids or set())
        keys = [self.ledger.live[rid].key for rid in retiring if rid in self.ledger.live]
        result = self.ledger.plan(batch)
        for key in keys:
            slot = key[1]
            owners = self.online.request.owners
            self.online.request.routes.retire(key)
            if owners[slot] == key:
                owners[slot] = None
        return result

    def _wave(self, batch):
        try:
            return self._wave_with_routes(batch)
        except BaseException:
            # A peer may fail after the local rank enqueued a read or a partial write.
            self.online.request.routes.quarantine()
            raise

    def _wave_with_routes(self, batch):
        started = time.perf_counter_ns()
        from dspark_kernel import rank_local_stage

        # Every DP participant (including an idle one) runs precisely one
        # PyPTO call. Only the local binding determines whether its previous
        # readback must finish. Never wait while holding the result lock.
        with rank_local_stage(self.group, "prepare PyPTO replay", status=self._status):
            if self.pending is not None:
                raise RuntimeError("Prior scheduler result has not been collected")
            self._check_flight()
            with self._lock:
                if batch is None:
                    blocker = "idle_live" if self.ledger.live else None
                else:
                    blocker = self.ledger.pipeline_blocker(batch, terminal=True)
                    if getattr(batch, "kv_cache_block_copies", None):
                        blocker = "native_page_copy"
                if blocker is None and self._flight is not None:
                    keys = (
                        ()
                        if batch is None
                        else tuple(self.ledger.live[rid].replay_key for rid in batch.num_scheduled_tokens)
                    )
                    if keys != self._issued_keys:
                        blocker = "binding_changed"
            if blocker is not None:
                self._drain()
            rows, out, order = [], None, None
            with self._lock:
                if batch is not None:
                    if blocker in ("finished", "binding_changed") and self.online.capture:
                        blocker = self.ledger.pipeline_blocker(batch, terminal=True, drained=True)
                    poll, rows = self._plan(batch)
                    order = list(batch.num_scheduled_tokens)
                blocker = blocker or (
                    "not_captured"
                    if not self.online.capture
                    else self.ledger.defer_blocker(rows, terminal=True)
                )
            planned = time.perf_counter_ns()
            # Defer delivery only. This does not authorize another graph on
            # the same generation. The next remaining/finish guard still
            # drains before plan(), including an already exhausted request.
            tail = (
                _ASYNC_TAIL
                and blocker == "remaining"
                and self._flight is None
                and self.online.capture
                and len(rows) == 1
                and rows[0].ready
                and rows[0].fixed_length
                and rows[0].allow_lookahead
                and 0 < rows[0].remaining <= WIDTH
            )
            first = sum(not req.bound for req in rows)
            defer = self._pool is not None and (blocker is None or first > 0 or tail)
            if not defer:
                self._drain()
            if batch is not None:
                out = self._poll(poll)
            self._check_flight()
            polled = time.perf_counter_ns()
            bound = self._bind_rows(rows)
            bound_ns = time.perf_counter_ns()
            self._wave_id += 1
            wave = self._wave_id
            self._note_gate(len(rows), blocker, defer)
            if self._wave_id <= 3 or blocker or getattr(self, "_trace_next", 0):
                audit(
                    "pipeline_gate",
                    wave=wave,
                    rank=self.online.rank,
                    reason=blocker,
                    defer=defer,
                    previous_live=bool(self._flight and not self._flight.done()),
                )
            self._trace_next = 2 if blocker else max(0, getattr(self, "_trace_next", 0) - 1)
        voted = time.perf_counter_ns()
        overlap = defer and self._flight is not None and not self._flight.done()
        with rank_local_stage(self.group, "enqueue K5 and readback", status=self._status):
            ticket = self.online.issue(bound)
        if _WINDOW_TIMES and (
            first or blocker or wave % 256 == 0 or (rows and not overlap and voted - started > 4_000_000)
        ):
            audit(
                "wave_timing",
                wave=wave,
                rank=self.online.rank,
                rows=len(rows),
                first=first,
                reason=blocker,
                deferred=defer,
                tail=tail,
                plan_us=(planned - started) // 1000,
                poll_us=(polled - planned) // 1000,
                bind_us=(bound_ns - polled) // 1000,
                vote_us=(voted - bound_ns) // 1000,
                issue_us=(time.perf_counter_ns() - voted) // 1000,
                overlap=overlap,
            )
        answers = {}
        if first:
            audit(
                "first_step",
                wave=wave,
                rank=self.online.rank,
                first=first,
                continuing=len(rows) - first,
                native_tokens=0,
            )
        if defer:
            try:
                self._drain()
            except BaseException:
                ticket.collect()
                raise
            # issue() has ordered first-token sampling, state and the readback
            # on one stream. A same-generation successor can now be submitted.
            with self._lock:
                for req in rows:
                    if not req.bound:
                        self.ledger.mark_first_queued(req)
            self._issued_keys = tuple(req.replay_key for req in rows)
            self._flight = self._pool.submit(
                self._complete, ticket, tuple(rows), answers, order, out, wave, True, overlap
            )
            if order is not None:
                self.pending = DeferredTokens(self._flight, wave)
        else:
            self.pending = self._complete(ticket, rows, answers, order, out, wave, False, False)

    def _complete(self, *args):
        try:
            return self._validated_output(*args)
        except BaseException:
            self.online.request.routes.quarantine()
            raise

    def _validated_output(self, ticket, rows, answers, order, out, wave, deferred, overlap):
        from dspark_kernel import rank_local_stage

        merged = None
        with rank_local_stage(
            self._result_group, "validate K5 output before delivery", status=self._result_status
        ):
            results = ticket.collect() if ticket is not None else []
            with self._lock:
                for req, (count, ids) in zip(rows, results, strict=True):
                    tokens = self.ledger.preview(req, count, ids)
                    answers[req.rid] = tokens
                if order is not None:
                    for rid in order:
                        if rid not in answers and self.ledger.live[rid].remaining:
                            raise RuntimeError("Missing request result")
            for req, (count, _) in zip(rows, results, strict=True):
                audit(
                    "verified",
                    key=tag(req.rid),
                    slot=req.slot,
                    generation=req.generation,
                    wave=wave,
                    deferred=deferred,
                    overlap=overlap,
                    accepted=count,
                    emitted=len(answers[req.rid]),
                    capture=self.online.capture,
                )
            if order is not None:
                merged = merge_output(out, order, answers)
        # First-step budget and ownership become visible only after all
        # rows and peer completions have validated successfully.
        with self._lock:
            for req in rows:
                self.ledger.commit(req, answers[req.rid])
        return merged

    def _empty_poll_safe(self, batch):
        # Only the previous empty EP participation may be outstanding. It
        # owns no request, native prefix, or sampled rows. Keep its ticket
        # alive: the next dummy still drains it after issue. A real arrival
        # or a binding change drains it before plan as usual.
        if (
            not _EMPTY_POLL
            or self._flight is None
            or self.pending is not None
            or getattr(self, "_issued_keys", None) != ()
            or self.ledger.live
            or self.online.request.routes.active
        ):
            return False
        return not (
            batch.total_num_scheduled_tokens
            or batch.num_scheduled_tokens
            or batch.scheduled_new_reqs
            or batch.scheduled_cached_reqs.req_ids
            or batch.finished_req_ids
            or batch.preempted_req_ids
            or batch.scheduled_encoder_inputs
            or batch.scheduled_spec_decode_tokens
            or getattr(batch, "new_block_ids_to_zero", None)
            or getattr(batch, "kv_cache_block_copies", None)
            or getattr(batch, "has_structured_output_requests", False)
        )

    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        if not scheduler_output.total_num_scheduled_tokens:
            try:
                poll_live = self._flight is not None and not self._flight.done()
                skip = self._empty_poll_safe(scheduler_output)
                if skip:
                    self._check_flight()
                else:
                    self._drain()
                poll, rows = self._plan(scheduler_output)
                if rows:
                    raise RuntimeError("Model rows in a connector-only step")
                output = self._poll(poll)
                if skip:
                    self._check_flight()
                if _WINDOW_TIMES and poll_live and (self._wave_id % 8 == 0 or not skip):
                    audit(
                        "connector_poll",
                        rank=self.online.rank,
                        after_wave=self._wave_id,
                        idle_skip=skip,
                        still_live=bool(self._flight and not self._flight.done()),
                    )
                return output
            except BaseException:
                self.online.request.routes.quarantine()
                raise
        self._wave(scheduler_output)
        return None

    @torch.inference_mode()
    def execute_dummy_batch(self):
        if self.online is None:
            return super().execute_dummy_batch()
        self._wave(None)

    def sample_tokens(self, grammar_output):
        if grammar_output is not None or self.pending is None:
            raise RuntimeError("Unexpected grammar or missing result")
        result, self.pending = self.pending, None
        return result if isinstance(result, DeferredTokens) else deliver(result, self._wave_id)

    def take_draft_token_ids(self):
        # AsyncScheduler already reserves K5 placeholders. Drafts stay inside the graph.
        return None

    def shutdown(self):
        try:
            try:
                self._close_pipeline()
            finally:
                if self.online is not None:
                    self.online.close()
                    self.online = None
        finally:
            super().shutdown()
