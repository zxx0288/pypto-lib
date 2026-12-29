# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""D-side immutable history descriptors and event-backed read tracking.

This adapter expects scheduler-owned full pages. A worker never updates allocator
refcounts. The CPU integration harness replays the scheduler's deferred-free fence.
"""

from dataclasses import dataclass
from threading import Lock

import torch

from ..experiments import settings
from .binding import cache_planes, raw_pages
from .route_tables import RoutePlanner

LAYERS = (2, 8, 14, 20)
EXTRA = frozenset(
    [f"native_{plane}_{n}" for n in LAYERS for plane in ("raw", "history")]
    + ["native_complete", "native_c1a_lookup"]
)
TABLES = tuple(sorted(k for k in EXTRA if not k.startswith("native_raw_")))


def check_signature(info):
    """Only the four page pools and six input tables belong to this extension."""
    from pypto.pypto_core import DataType
    from pypto.pypto_core.ir import ParamDirection

    if {name for name in info if name.startswith("native_")} != EXTRA:
        raise ValueError("Unexpected native graph inputs")
    for name in EXTRA:
        p = info[name]
        raw = name.startswith("native_raw_")
        expected = (
            (-1, 58368 if name.endswith("_20") else 65536)
            if raw
            else ((-1, -1) if name.startswith("native_history_") else (-1,))
        )
        if (
            p.direction != ParamDirection.In
            or p.layout != "ND"
            or p.is_distributed
            or p.dtype != (DataType.UINT8 if raw else DataType.INT32)
            or tuple(p.shape) != expected
        ):
            raise ValueError(f"Wrong native input signature for {name}")


def original_inputs(kernel, values):
    if kernel is None:
        return values
    if not EXTRA <= kernel.inputs:
        raise ValueError("Expected the rank graph with all native page inputs")
    if values["target_c1a_table"].device.type == "npu" or hasattr(kernel, "info"):
        check_signature(kernel.info)
    return {k: values[k] for k in kernel.inputs - EXTRA}


class TableUpload:
    """Fixed host mirrors. One existing stream fence covers all inputs for a wave."""

    def __init__(self, values, names):
        self.values = values
        self.pending = False
        self.stream = None
        self.host = {}
        self.arrays = {}
        self.compact_history = settings("decode")["PD_COMPACT_HISTORY"]
        device = values["target_c1a_table"].device
        if device.type == "npu":
            self.stream = torch.npu.current_stream(device)
            for key in names:
                t = torch.empty_like(values[key], device="cpu", pin_memory=True)
                self.host[key] = t
                self.arrays[key] = t.numpy()

    def check_stream(self):
        if self.stream is not None and torch.npu.current_stream() != self.stream:
            raise RuntimeError("Native table stream changed")

    def copy(self, name, first, end, data):
        dest = self.values[name][first:end]
        if self.stream is None:
            dest.copy_(torch.as_tensor(data, dtype=torch.int32, device="cpu"))
            return
        self.check_stream()
        self.arrays[name][first:end] = data
        self.pending = True
        dest.copy_(self.host[name][first:end], non_blocking=True)

    def copy_history(self, name, first, end, padded, complete):
        """Pack only live page IDs, still transferring the entire dirty rows.

        RoutePlanner supplies one strictly positive ID per complete page and a
        zero tail. Zero that tail in the pinned mirror on every change, even
        when a live row moves, shrinks or becomes inactive. Never read a prior
        occupant's host row or assume it was initialized.
        """
        if self.stream is None or not self.compact_history:
            return self.copy(name, first, end, padded[first:end])
        self.check_stream()
        mirror = self.arrays[name]
        width = mirror.shape[1]
        for row in range(first, end):
            n = complete[row]
            if not 0 <= n <= width or len(padded[row]) != width:
                raise ValueError("Invalid native history row")
            if n:
                mirror[row, :n] = padded[row][:n]
            if n != width:
                mirror[row, n:].fill(0)
        self.pending = True
        self.values[name][first:end].copy_(self.host[name][first:end], non_blocking=True)

    def wait(self, stream):
        self.check_stream()
        if self.stream is not None and stream != self.stream:
            raise RuntimeError("Cannot confirm native upload on another stream")
        stream.synchronize()
        self.pending = False


def _address(t):
    storage = t.untyped_storage()
    return (
        t.device,
        t.data_ptr(),
        t.storage_offset(),
        storage.data_ptr(),
        storage.nbytes(),
        t.shape,
        t.stride(),
        t.dtype,
    )


def pool_views(worker, watches):
    """Inspect the actual planes only after the runner has installed its KV pools."""
    from v41_kv import _source

    modules = worker.vllm_config.compilation_config.static_forward_context
    groups = worker.model_runner.kv_cache_config.kv_cache_groups
    families = ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool")
    want = {(f, n) for n in LAYERS for f in families}
    found = {}
    for group in groups:
        for name in group.layer_names:
            if _source(name, 0) not in want:
                continue
            planes = cache_planes(modules.get(name))
            for i, t in enumerate(planes):
                k = _source(name, i)
                if k not in want or k in found or not torch.is_tensor(t):
                    raise ValueError(f"Invalid or duplicate native pool {name}")
                found[k] = t
            watches.append((modules, name, tuple((t, _address(t)) for t in planes)))
    if set(found) != want:
        raise ValueError(f"Missing native pool planes: {sorted(want - set(found))}")
    views = tuple(raw_pages(*(found[f, n] for f in families)) for n in LAYERS)
    for n, t in zip(LAYERS, views, strict=True):
        if t.size(1) != (58368 if n == 20 else 65536):
            raise ValueError(f"Unexpected row layout for layer {n}")
    return views


@dataclass(frozen=True, eq=False)
class Read:
    tracker: object
    generation: int
    owners: tuple

    def confirm(self):
        self.tracker.confirm(self)


class NativeRoutes:
    def __init__(self, values, context, capacity, private_pages, *, upload_factory=None):
        device = values["target_c1a_table"].device
        if device.type not in ("cpu", "npu", "meta"):
            raise ValueError("Unsupported native graph device")
        if device.type == "npu" and (
            upload_factory is not None or torch.npu.current_device() != device.index
        ):
            raise RuntimeError("Invalid rank device or upload backend")
        self.values = values
        self.capacity = capacity
        self.context = context
        self.lock = Lock()
        self.reads = set()
        self.pending = {}
        self.protected = {}
        self.live = {}
        self.active = ()
        self.generation = 0
        self.epoch = 0
        self.failed = False
        self.planner = None
        self.raw = None
        self.watches = []
        span = (context + 127) // 128
        table_rows = len(values["target_c1a_table"])
        if table_rows < capacity or private_pages < capacity * span:
            raise ValueError("Insufficient graph capacity")
        if device.type == "npu":
            from ..config import validate_slots

            validate_slots(capacity)
            if table_rows != 10:
                raise ValueError("Wrong K5 rank geometry")
        for family in ("target_c1a_table", "target_c2a_table"):
            t = values[family]
            if (
                t.device != device
                or t.dtype != torch.int32
                or not t.is_contiguous()
                or t.shape != (table_rows, span)
            ):
                raise ValueError("A private slot must cover exactly the configured context")
        for layer in LAYERS:
            values[f"native_history_{layer}"] = torch.zeros(
                (table_rows, span), dtype=torch.int32, device=device
            )
        values["native_complete"] = torch.zeros(table_rows, dtype=torch.int32, device=device)
        values["native_c1a_lookup"] = torch.zeros(private_pages, dtype=torch.int32, device=device)
        self.upload = (upload_factory or TableUpload)(values, TABLES)

    def _check(self):
        if self.failed:
            raise RuntimeError("Native page use needs a confirmed drain")
        if self.upload.pending:
            raise RuntimeError("Native table upload pending")

    def wait_upload(self, stream):
        try:
            self.upload.wait(stream)
        except BaseException:
            self.quarantine()
            raise

    def attach(self, worker, ptrs):
        self._check()
        if self.raw is not None:
            raise RuntimeError("Native pools already attached")
        watches = []
        raw = pool_views(worker, watches)
        if any(t.device != self.values["target_c1a_table"].device for t in raw):
            raise ValueError("Native pool and rank must be on the same device")
        if len({len(t) for t in raw}) != 1:
            raise ValueError("Native slots must share one physical page namespace")
        if raw[0].device.type != "meta":
            spans = sorted((t.data_ptr(), t.data_ptr() + t.numel()) for t in raw)
            if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
                raise ValueError("Overlapping native source slots")
        self.planner = RoutePlanner(self.context, self.capacity, tuple(len(t) for t in raw))
        self.raw = raw
        self.watches = watches
        for layer, t in zip(LAYERS, raw, strict=True):
            self.values[f"native_raw_{layer}"] = t
        for name in EXTRA:
            t = self.values[name]
            ptrs[name] = (t.data_ptr(), t.shape, t.dtype, t.stride())

    def verify_aliases(self):
        self._check()
        for modules, name, saved in self.watches:
            current = cache_planes(modules.get(name))
            if len(current) != len(saved) or any(
                t is not ref or _address(t) != addr for t, (ref, addr) in zip(current, saved, strict=True)
            ):
                raise RuntimeError(f"Native pool changed after capture: {name}")

    def before_stage(self, owner):
        self._check()
        if self.raw is None:
            raise RuntimeError("Native pools were not attached before recording")
        if self.reads or owner in self.live or owner in self.pending:
            raise RuntimeError("Cannot replace an active native allocation")
        if any(k[1] == owner[1] or k[0] == owner[0] for k in (*self.pending, *self.live)):
            raise RuntimeError("Slot is still owned")

    def stage(self, owner, prompt, bindings):
        self.before_stage(owner)
        if set(bindings) != set(LAYERS):
            raise ValueError("Missing source layer")
        raw = tuple(bindings[layer][0] for layer in LAYERS)
        if any(
            (t.device, t.data_ptr(), t.shape, t.stride(), t.dtype)
            != (r.device, r.data_ptr(), r.shape, r.stride(), r.dtype)
            for t, r in zip(raw, self.raw, strict=True)
        ):
            raise RuntimeError("Raw pool changed during the lifetime of a graph")
        full = prompt // 128
        if any(bindings[layer][2] != full for layer in LAYERS):
            raise ValueError("Invalid full-page boundary")
        history = tuple(tuple(bindings[layer][1][:full]) for layer in LAYERS)
        self.epoch += 1
        self.pending[owner] = (owner, prompt, history, self.epoch)
        self.protected[owner] = frozenset(block for pages in history for block in pages)

    def check_writes(self, batch):
        """The next native poll may zero or copy pages even on a decode-only rank."""
        self._check()
        zeros = getattr(batch, "new_block_ids_to_zero", None)
        copies = getattr(batch, "kv_cache_block_copies", None)
        if not zeros and not copies:
            return
        writes = set(zeros or ())
        writes.update(item.dst_block_id for item in copies or ())
        removed = batch.finished_req_ids | (batch.preempted_req_ids or set())
        for owner, pages in self.protected.items():
            if owner[0] not in removed and not pages.isdisjoint(writes):
                raise RuntimeError("Native operation would overwrite borrowed history")

    def publish(self, key):
        self._check()
        self.live[key] = self.pending.pop(key)

    def require_drained(self):
        with self.lock:
            self._check()
            if self.reads:
                raise RuntimeError("Native read still in flight")

    def retire(self, key):
        with self.lock:
            self._check()
            if self.reads:
                raise RuntimeError("Native read still in flight")
            if key in self.active:
                # A retry can publish a new allocation under the same owner.
                # A previously prepared launch must never survive retirement.
                self.generation += 1
                self.active = ()
            self.live.pop(key, None)
            self.protected.pop(key, None)

    def prebind(self, rows):
        with self.lock:
            self._check()
            if self.raw is None:
                raise RuntimeError("Native pools were not attached before recording")
            owners = tuple(r.key for r in rows)
            if self.reads and owners != self.active:
                raise RuntimeError("Cannot change an in-flight native binding")
            if any(k not in self.live for k in owners):
                raise RuntimeError("History was not published")
            return owners

    def bind(self, owners):
        with self.lock:
            self._check()
            if self.planner is None:
                raise RuntimeError("Native pools were not attached before recording")
            plan = self.planner.update(self.live[key] for key in owners)
            if not plan.row_ranges and not plan.lookup_ranges:
                return False
            if self.reads:
                self.planner.invalidate()
                raise RuntimeError("Cannot upload over a live page table")
            try:
                for first, end in plan.row_ranges:
                    for layer, table in zip(LAYERS, plan.tables, strict=True):
                        name = f"native_history_{layer}"
                        if isinstance(self.upload, TableUpload):
                            self.upload.copy_history(name, first, end, table, plan.complete)
                        else:
                            self.upload.copy(name, first, end, table[first:end])
                    self.upload.copy("native_complete", first, end, plan.complete[first:end])
                for first, end in plan.lookup_ranges:
                    self.upload.copy("native_c1a_lookup", first, end, plan.lookup[first:end])
            except BaseException:
                self.failed = True
                self.planner.invalidate()
                raise
            self.active = owners
            self.generation += 1
            return True

    def reserve(self, n, generation):
        with self.lock:
            self._check()
            if (
                n != len(self.active)
                or self.generation != generation
                or any(k not in self.live for k in self.active)
            ):
                raise RuntimeError("Stale replay binding")
            # Register before launch. Peer failures can leave no Future to drain.
            ticket = Read(self, generation, self.active)
            self.reads.add(ticket)
            return ticket

    def confirm(self, ticket):
        with self.lock:
            if ticket not in self.reads:
                raise RuntimeError("Stale completion event")
            self.reads.remove(ticket)

    def quarantine(self):
        with self.lock:
            self.failed = True

    def close(self, synchronize):
        # Clear nothing until the queue is known idle. Never reuse a closed tracker.
        self.quarantine()
        synchronize()
        with self.lock:
            self.reads.clear()
            self.pending.clear()
            self.protected.clear()
            self.live.clear()
            self.active = ()
