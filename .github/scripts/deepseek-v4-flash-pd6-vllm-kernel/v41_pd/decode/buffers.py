# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed addresses, dynamic row -> slot mapping. Only live rows are published."""

import json
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

import torch

from ..experiments import settings
from .binding import producers
from .packed_prefix import FIELD, PackedHistory
from .protocol import CAPACITY, VOCAB, WIDTH
from .transfer_four import transfer
from .worker_routes import NativeRoutes, original_inputs

# Signed one-shot marker in the existing K5 ABI. The drafter only assigns
# owners at count == 0. prepare/accept clamp negatives to zero, accept
# advances anchor + committed by one and clears the marker on the device.
FIRST_TARGET_ONLY = -1

# The K5 graph uses the same neutral values for greedy requests and inactive rows.
_SAMPLING = {
    "sampling_temperatures": (torch.float32, 1e-5),
    "sampling_top_ps": (torch.float32, 1.0),
    "sampling_seeds": (torch.int64, 0),
}
_LONG_TABLES = ("target_c1a_table", "target_c2a_table")
_SLOT_TABLES = ("slot_ids", "state_block_table", "target_window_table", "draft_table", *_LONG_TABLES)
_NEUTRAL = tuple(default for _, default in _SAMPLING.values())
_EMPTY = ((None, -1, -1), None)


def reserve(checkpoint, rank, device, context):
    import decode_fwd as abi
    from v41_state import PADDED_ROWS, _profile_view
    from pypto_serving.model.deepseek_v41.cache_pools import plan_decode_cache_pools
    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkResourceLayout,
        allocate_dspark_host_resources,
    )
    from pypto_serving.model.deepseek_v41.task_args import build_cache_groups
    from pypto_serving.model.deepseek_v41.weight_loader import plan_layers
    from rope_tables import prepare_decode_rope_tables

    if not 384 <= context <= 1048576:
        raise ValueError("Need three rolling pages and at most 1M positions")
    layers = plan_layers(json.loads((Path(checkpoint) / "config.json").read_text()))
    groups = build_cache_groups(layers, context, dp_size=8, request_slots=CAPACITY)
    plan = plan_decode_cache_pools(
        layers,
        groups,
        max_seq_len=context,
        request_slots=CAPACITY,
        primary_num_blocks=groups[0].max_blocks_per_seq * CAPACITY,
        abi=abi,
        max_prefill_tokens=min(context, 384),
    )
    layout = DSparkResourceLayout(8, context, vocab_size=VOCAB, draft_tokens=WIDTH - 1)
    resources = allocate_dspark_host_resources(layout, pipeline_slots=1)
    step = resources.decode_slot(0)
    values = {name: _profile_view(name, t[rank]).clone().to(device) for name, t in step.workspace.items()}
    for name in layout.state_shapes:
        values[name] = _profile_view(name, resources.state[name][rank]).clone().to(device)
    for name, t in step.cache_tables.items():
        values[name + "_table"] = _profile_view(name + "_table", t[rank]).clone().to(device)
    values["c2a_index_block_table"] = values["target_c2a_table"]
    values["c1a_index_block_table"] = values["target_c1a_table"]
    values["qkv_rope_tables"] = prepare_decode_rope_tables(context).to(device)
    values["draft_rope_table"] = values["qkv_rope_tables"][0]
    values["sample_logits_buf"] = torch.empty((PADDED_ROWS, VOCAB), dtype=torch.float32, device=device)
    values["rank"] = rank
    values["local_moe_tokens"] = values["attention_count"] = 0
    values["draft_window_cache"] = torch.zeros((3, 48, 128, 1, 528), device=device, dtype=torch.uint8)
    for spec in plan.buffers:
        dtype = torch.uint8 if spec.dtype == torch.float8_e8m0fnu else spec.dtype
        values[spec.name] = torch.zeros(spec.shape[1:], dtype=dtype, device=device).view(spec.dtype)
    return values, resources, plan, layers


class BatchState:
    def __init__(self, checkpoint, kernel, rank, device, weights, context):
        from v41_state import _profile_view

        self.rank = rank
        self.context = context
        values, self.resources, self.plan, self.layers = reserve(checkpoint, rank, device, context)
        if weights.keys() & values.keys():
            raise ValueError("Duplicate weight/buffer input")
        values.update(weights)
        self.values = original_inputs(kernel, values)
        self.ptrs = {
            k: (v.data_ptr(), v.shape, v.dtype, v.stride())
            for k, v in self.values.items()
            if torch.is_tensor(v)
        }
        self.routes = NativeRoutes(
            self.values, context, CAPACITY, self.plan.source_shapes("index_cache_pool")[-1][0]
        )
        self.owners = [None] * CAPACITY
        self.packed = PackedHistory(CAPACITY)
        self.reuse_packed = settings("decode")["PD_REUSE_PACKED"]
        self.packed_stats = {}
        self._upload_failed = False
        self._binding = None
        step = self.resources.decode_slot(0)
        # Serving now gives each in-flight step its own row-to-slot mapping.
        # Bind the tables that _upload_tables actually reads. Only token and
        # metadata pools remain generation-owned across steps.
        self._step_state = replace(self.resources.state, slot_ids=step.slot_ids, generations=step.generations)
        self._tables = {
            name + "_table": _profile_view(name + "_table", table[rank])
            for name, table in step.cache_tables.items()
        }
        self._tables["state_block_table"] = _profile_view(
            "state_block_table", step.workspace["state_block_table"][rank]
        )
        self._tables["slot_ids"] = _profile_view("slot_ids", step.slot_ids[rank])
        self._tables["generations"] = _profile_view("generations", step.generations[rank])
        for name, (dtype, _) in _SAMPLING.items():
            if name not in step.workspace or name not in self.values:
                raise ValueError("Missing K5 sampling input " + name)
            host = _profile_view(name, step.workspace[name][rank])
            for table in (host, self.values[name]):
                if table.dtype != dtype or table.shape != self._tables["slot_ids"].shape:
                    raise ValueError("Invalid K5 sampling input " + name)
            self._tables[name] = host
        # Reused until shutdown. OnlineRank.bind drains the stream before
        # publishing a changed binding, so these buffers cannot be overwritten.
        self._staging = {}
        self._slot_staging = {}
        if torch.device(device).type == "npu":
            self._staging = {
                name: table.pin_memory() for name, table in self._tables.items() if name in self.values
            }
            # Every incoming slot has a distinct source until the wave's stream wait.
            self._slot_staging = {
                name: _profile_view(name, self.resources.state[name][rank]).pin_memory()
                for name in ("state_tokens", "state_meta")
            }
        pages = {}
        self._page_tables = []
        for name in ("target_window_table", "target_c1a_table", "target_c2a_table"):
            width = self._tables[name].shape[-1]
            if width not in pages:
                pages[width] = torch.arange(CAPACITY * width, dtype=torch.int32, device="cpu").reshape(
                    CAPACITY, width
                )
            self._page_tables.append((name, pages[width]))

    def verify(self):
        if self._upload_failed:
            raise RuntimeError("Cannot reuse state after a failed upload")
        self.routes.verify_aliases()
        for k, saved in self.ptrs.items():
            t = self.values[k]
            if (t.data_ptr(), t.shape, t.dtype, t.stride()) != saved:
                raise RuntimeError("Captured address/shape changed: " + k)

    def wait_upload(self, stream):
        try:
            self.routes.wait_upload(stream)
        except BaseException:
            # The device may still reference the pinned input. Do not retry in place.
            self._binding = None
            self._upload_failed = True
            raise

    def initialize(self, worker, req, anchor, requantize, *, impl=transfer, sources=None, staged=False):
        self.verify()
        from decode_metadata import STATE_ANCHOR, STATE_COMMITTED, STATE_DRAFT_COUNT, STATE_DRAFT_WRITE_START

        length = req.computed
        if (
            req.ready
            or length != len(req.prompt) - 1
            or anchor != req.prompt[-1]
            or not 0 <= length < self.context
        ):
            raise RuntimeError("Invalid PyPTO first position")
        if type(req.slot) is not int or not 0 <= req.slot < CAPACITY:
            raise ValueError("Invalid KV slot")
        # _binding describes table contents, never ownership. A new generation
        # can reuse the slot's static page numbers. Force a refresh on a retry.
        if self._binding is not None and any(key == req.key for key, _ in self._binding):
            self._binding = None
        self.routes.before_stage(req.key)
        self.owners[req.slot] = None
        # Mooncake exports target KV, never local DSpark draft history.
        draft_start = length
        errors = []
        if sources is None:
            sources = producers(worker, req)
        decisions = []
        # Keep the old conversion path available for byte comparisons.
        kwargs = {}
        if self.reuse_packed and impl is transfer:
            kwargs.update(packed=self.packed, hint=(req.private or {}).get(FIELD), decisions=decisions)
        else:
            self.packed.entries[req.slot] = None
        changed, bindings = impl(
            sources,
            self.values,
            self.plan,
            self.layers,
            req.slot,
            length,
            self.context,
            allow_requantize=requantize,
            draft_start=draft_start,
            metrics=errors,
            **kwargs,
        )
        self.routes.stage(req.key, length, bindings)
        if changed != len(errors):
            raise RuntimeError("Incomplete KV probe")

        host = self.resources.state
        slot, r = req.slot, self.rank
        host.reset_slot(r, slot, generation=req.generation)
        host.initialize_slot(
            r,
            slot,
            generation=req.generation,
            prompt_length=len(req.prompt),
            anchor_token=anchor,
            position_limit=self.context,
        )
        # initialize_slot also clears the generation-owned history. Correct
        # both positions before publishing anything, including offset zero.
        meta = host["state_meta"][r, slot]
        meta[STATE_ANCHOR] = meta[STATE_COMMITTED] = length
        meta[STATE_DRAFT_COUNT] = FIRST_TARGET_ONLY
        meta[STATE_DRAFT_WRITE_START] = draft_start
        for name in ("state_tokens", "state_meta"):
            source = host[name][r, slot]
            if staged and name in self._slot_staging:
                pinned = self._slot_staging[name][slot]
                pinned.copy_(source)
                self.values[name][slot].copy_(pinned, non_blocking=True)
            else:
                self.values[name][slot].copy_(source)
        self.packed_stats = {}
        if decisions:
            (selection,) = decisions
            # All validation and repairs succeeded. Further copies on this
            # stream are ordered. Upload failures quarantine the whole pool.
            # Preserve the per-request diagnostics for reused groups.
            errors.extend(selection.errors)
            self.packed.publish(slot, selection, errors)
            self.packed_stats = selection.stats(slot, length)
            self.packed_stats["packed_repaired_groups"] = len(selection.errors)
        if not staged:
            self.routes.publish(req.key)
            self.owners[slot] = req.key
        if errors:
            from .kv_error import emit

            emit(req.rid, errors)
        return changed

    def size(self, n):
        self.values["attention_count"] = self.values["local_moe_tokens"] = n * WIDTH

    def bind(self, rows):
        """Return whether a new mapping was uploaded. A changed mapping requires a drained replay."""
        if self._upload_failed:
            raise RuntimeError("Cannot rebind state after a failed upload")
        if len(rows) > CAPACITY:
            raise ValueError("Duplicate or excess live slots")
        seen = 0
        entries = []
        for req in rows:
            entry = req.replay_key
            key = entry[0]
            _, slot, generation = key
            if type(slot) is not int or type(generation) is not int:
                raise TypeError("DSpark state indices and generation must be integers")
            if not 0 <= slot < CAPACITY or generation < 0 or self.owners[slot] != key:
                raise ValueError("Missing or stale KV owner")
            bit = 1 << slot
            if seen & bit:
                raise ValueError("Duplicate or excess live slots")
            seen |= bit
            entries.append(entry)
        owners = self.routes.prebind(rows)
        binding = tuple(entries)
        changed = binding != self._binding
        if changed:
            self.routes.require_drained()
        if changed:
            previous = self._binding
            self._binding = None
            self._upload_tables(binding, previous)
            self._binding = binding
        changed = self.routes.bind(owners) or changed
        self.values["accepted_counts"].zero_()
        self.size(len(rows))
        return changed

    def _update_rows(self, binding, previous):
        """Changing an owner, a slot and a sampling parameter affects different input tables."""
        tables = self._tables
        dirty = set()
        if previous and not binding:
            # One fill per column on an idle rank, including all draft layers.
            span = slice(0, len(previous))
            dirty.update(_SLOT_TABLES)
            dirty.add("generations")
            for i, name in enumerate(_SAMPLING):
                if any(params and params[i] != _NEUTRAL[i] for _, params in previous):
                    dirty.add(name)
            for name in dirty:
                table = tables[name][span] if name in _LONG_TABLES else tables[name]
                table.fill_(_SAMPLING[name][1] if name in _SAMPLING else -1)
            return dirty, span
        if previous is None:
            for name, table in tables.items():
                table.fill_(_SAMPLING[name][1] if name in _SAMPLING else -1)
            dirty.update(tables)
        first, last = CAPACITY, -1
        for row, (old, new) in enumerate(zip_longest(previous or (), binding, fillvalue=_EMPTY)):
            if old == new:
                continue
            (_, prior_slot, prior_gen), prior_params = old
            (_, slot, generation), params = new
            for name, before, after in zip(
                _SAMPLING, prior_params or _NEUTRAL, params or _NEUTRAL, strict=True
            ):
                if before != after:
                    tables[name][row] = after
                    dirty.add(name)
            if prior_gen != generation:
                dirty.add("generations")
            if slot != prior_slot or generation != prior_gen:
                if slot < 0:
                    tables["slot_ids"][row] = tables["generations"][row] = -1
                else:
                    self._step_state.bind_request(self.rank, row, slot=slot, generation=generation)
            if slot == prior_slot:
                continue
            first, last = min(first, row), row
            dirty.update(_SLOT_TABLES)
            tables["state_block_table"][row, 0] = slot
            for name, pages in self._page_tables:
                if slot < 0:
                    tables[name][row].fill_(-1)
                else:
                    tables[name][row].copy_(pages[slot])
            tables["draft_table"][:, row].copy_(tables["target_window_table"][row].expand(3, 3))
        return dirty, slice(None) if previous is None else slice(first, last + 1)

    def _upload_tables(self, binding, previous):
        dirty, span = self._update_rows(binding, previous)
        for name, table in self._tables.items():
            if name not in dirty or name not in self.values:
                continue
            dest = self.values[name]
            pinned = self._staging.get(name)
            if name in _LONG_TABLES:
                table, dest = table[span], dest[span]
                if pinned is not None:
                    pinned = pinned[span]
            if pinned is not None:
                pinned.copy_(table)
                dest.copy_(pinned, non_blocking=True)
            else:
                dest.copy_(table)
