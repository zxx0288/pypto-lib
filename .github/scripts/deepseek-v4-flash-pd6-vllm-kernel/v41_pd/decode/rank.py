# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import torch
from dspark_kernel import rank_local_stage
from v41_rank import DecodeRank

from .buffers import BatchState
from .memory import snapshot, unique_storage
from .protocol import CAPACITY


class Readback:
    """One pinned output slot. A ticket is consumed before this slot is reused."""

    def __init__(self, values):
        self.counts, self.tokens = [
            torch.empty_like(values[name], device="cpu", pin_memory=True)
            for name in ("accepted_counts", "accepted_ids")
        ]
        self.done = torch.npu.Event()
        self.size = None

    def collect(self):
        if self.size is None:
            raise RuntimeError("K5 result slot is empty")
        try:
            self.done.synchronize()
        except BaseException:
            self.read.tracker.quarantine()
            raise
        self.read.confirm()
        self.read = None
        n = self.size
        counts = self.counts[:n].tolist()
        tokens = self.tokens[:n].tolist()
        self.size = None
        return list(zip(counts, tokens, strict=True))


class OnlineRank(DecodeRank):
    def __init__(self, group, worker):
        self.context = worker.vllm_config.model_config.max_model_len
        self.graphs = {}
        snapshot(worker.vllm_config.parallel_config.data_parallel_rank, "before_runtime")
        super().__init__(group, worker)
        try:
            with rank_local_stage(group, "allocate K5 readback slots"):
                self.stream = torch.npu.current_stream()
                self.slots = [Readback(self.request.values) for _ in range(2)]
                self.next_slot = 0
            self.kv_ready = False
            self._prepared = None
        except BaseException:
            self.close()
            raise

    def attach_pools(self, worker):
        with rank_local_stage(self.group, "attach native index pools"):
            if self.kv_ready or self.graphs or self.graph is not None:
                raise RuntimeError("Cannot replace recorded pools")
            if torch.npu.current_stream() != self.stream:
                raise RuntimeError("K5 stream changed before recording")
            self.request.routes.attach(worker, self.request.ptrs)
            if self.kernel.inputs != self.request.values.keys():
                raise ValueError("Incomplete rank inputs after attaching native pools")
            self.request.verify()
            # Validate actual storage, dtype and alias contracts on all ranks
            # before any rank enters recording. No launch or retained frame.
            self.request.size(0)
            with torch.inference_mode():
                self.kernel._prepare(self.request.values)
            routes = self.request.routes
            snapshot(
                self.rank,
                "native_bound",
                native_pages=len(routes.raw[0]),
                native_strides=[t.stride(0) for t in routes.raw],
                history_upload_bytes=sum(t.nbytes for t in routes.upload.host.values()),
            )
        if self.capture:
            for n in range(CAPACITY + 1):
                self.request.size(n)
                self.record()
                self.graphs[n], self.graph = self.graph, None
                snapshot(self.rank, "captured", rows=n)
            self.request.size(0)
        self.kv_ready = True

    def make_state(self, checkpoint, kernel, rank, device, weights):
        _, native = unique_storage(self.language_model.parameters())
        added, assigned = unique_storage(weights.values(), native)
        snapshot(rank, "weights_bound", extra_weight_storage=added)
        state = BatchState(checkpoint, kernel, rank, device, weights, self.context)
        pools, assigned = unique_storage((state.values[b.name] for b in state.plan.buffers), assigned)
        workspace, _ = unique_storage(state.values.values(), assigned)
        snapshot(rank, "buffers_bound", cache_storage=pools, other_state_storage=workspace)
        return state

    def bind(self, rows, *, wait=True):
        """Validate the stream, readback slot and inputs before any rank starts replay."""
        self._prepared = None
        if not self.kv_ready:
            raise RuntimeError("Native KV pool binding is incomplete")
        n = len(rows)
        slot = self.slots[self.next_slot]
        if self.stream != torch.npu.current_stream() or slot.size is not None:
            raise RuntimeError("K5 stream changed or readback slot still in use")
        self.verify()
        if self.request.bind(rows) and wait:
            self.request.wait_upload(self.stream)
        self._first_rows = [
            (i, req.slot, req.temperature, req.seed) for i, req in enumerate(rows) if not req.bound
        ]
        self._prepared = (n, slot, self.graphs[n] if self.capture else None, self.request.routes.generation)
        return self._prepared

    def issue(self, bound):
        if bound is not self._prepared or bound is None:
            raise RuntimeError("Stale replay binding")
        self._prepared = None
        if torch.npu.current_stream() != self.stream:
            raise RuntimeError("K5 stream changed before submission")
        n, slot, graph, generation = bound
        if slot is not self.slots[self.next_slot] or slot.size is not None:
            raise RuntimeError("Stale readback slot")
        slot.read = self.request.routes.reserve(n, generation)
        try:
            return self._launch(n, slot, graph)
        except BaseException:
            self.request.routes.quarantine()
            raise

    def _launch(self, n, slot, graph):
        if self.capture:
            graph.replay()
        else:
            self.kernel.submit(self.request.values)
        if torch.npu.current_stream() != self.stream:
            raise RuntimeError("K5 stream changed during submission")
        v = self.request.values
        if self._first_rows:
            from .first_sample import finalize

            finalize(v, self._first_rows)
        if n:
            slot.counts[:n].copy_(v["accepted_counts"][:n], non_blocking=True)
            slot.tokens[:n].copy_(v["accepted_ids"][:n], non_blocking=True)
        if torch.npu.current_stream() != self.stream:
            raise RuntimeError("K5 stream changed during readback")
        slot.done.record(self.stream)
        slot.size = n
        self.next_slot ^= 1
        return slot

    def close(self):
        if self.graphs or getattr(self, "slots", None):
            self.request.routes.close(lambda: torch.npu.synchronize(self.device))
            for graph in self.graphs.values():
                graph.reset()
            self.graphs.clear()
            self.slots = []
        super().close()
