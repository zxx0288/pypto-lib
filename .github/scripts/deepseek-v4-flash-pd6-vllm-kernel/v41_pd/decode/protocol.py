# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""vLLM 0.27 scheduler contract. Load the Lib result validator only on decode completion."""

import zlib
from dataclasses import dataclass, replace

from ..experiments import settings
from ..config import CAPACITY, VOCAB, WIDTH, sampling_error

_PRIVATE_LAYOUT = (
    "allocation_handle",
    "draft_write_start",
    "layout_version",
    "pool_type",
    "physical_block_size",
    "window_size",
    "blocks_per_allocation",
    "num_allocations",
    "private_num_blocks",
    "in_flight_tokens",
)


def check_sample(params):
    """Validate the V1 SamplingParams shared by prefill and decode."""
    limit = getattr(params, "max_tokens", None)
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected an explicit positive generation limit")
    reason = sampling_error(lambda key, default: getattr(params, key, default), normalized=True)
    if reason:
        raise ValueError(reason)


_check_prompt = None
if settings("decode")["PD_FAST_IDS"]:
    from pypto_v41_prompt_ids import checked as _check_prompt


def checked_ids(tokens):
    """Validate the exact snapshot retained by the request, consuming iterators once."""
    if not tokens:
        raise ValueError("Empty or invalid V4.1 token IDs")
    if type(tokens) is list or type(tokens) is tuple:
        if _check_prompt is not None and len(tokens) >= 256:
            return _check_prompt(tokens, VOCAB)
        snapshot = list(tokens)
        for token in snapshot:
            if type(token) is not int or token < 0 or token >= VOCAB:
                raise ValueError("Empty or invalid V4.1 token IDs")
    else:
        snapshot = []
        for token in tokens:
            if type(token) is not int or token < 0 or token >= VOCAB:
                raise ValueError("Empty or invalid V4.1 token IDs")
            snapshot.append(token)
    if not snapshot:
        raise ValueError("Empty or invalid V4.1 token IDs")
    return snapshot


@dataclass(frozen=True)
class _Origin:
    """Keep the sampling policy when V1 resumes from token history alone."""

    prompt: list
    limit: int
    temperature: float
    top_p: float
    seed: int

    @classmethod
    def from_request(cls, rid, prompt, params):
        # Mirror vLLM 0.27 SamplingParams before applying the DSpark per-request seed.
        temperature = float(params.temperature)
        if 0 < temperature < 0.01:
            temperature = 0.01
        seed = getattr(params, "seed", None)
        if seed is None or seed == -1:
            seed = zlib.crc32(rid.encode())
        # Use the target sampler's probability floor for the draft CDF as well.
        top_p = max(float(getattr(params, "top_p", 1.0)), 2.0**-32)
        return cls(prompt, params.max_tokens, temperature, top_p, seed)


@dataclass
class Request:
    rid: str
    slot: int
    generation: int
    prompt: list
    blocks: tuple
    remaining: int
    ready: bool = False
    computed: int = 0
    private: dict | None = None
    allow_lookahead: bool = False
    copied_dirty_layout: tuple | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    fixed_length: bool = False
    # The device owns the generation, but the scheduler has not been
    # credited with any token until validation on the result group.
    first_queued: bool = False

    @property
    def bound(self):
        return self.ready or self.first_queued

    @property
    def key(self):
        return self.rid, self.slot, self.generation

    @property
    def replay_key(self):
        # Match BatchState.bind: sampling for a greedy row uses neutral constants.
        return self.key, (self.temperature, self.top_p, self.seed) if self.temperature else None

    def unsafe_draft(self, packet):
        if not packet.get("draft_ring_dirty"):
            return False
        # A recycled native draft plane can remain flagged in scheduler metadata.
        # Only the copy published by this exact slot generation is independent.
        return (
            self.blocks != ()
            or self.copied_dirty_layout is None
            or self.copied_dirty_layout != (self.key, tuple(packet.get(k) for k in _PRIVATE_LAYOUT))
        )


def connector_only(batch):
    """Filter request-aligned fields only. Keep allocator and connector events intact."""
    old = batch.scheduled_cached_reqs
    fields = (old.new_block_ids, old.num_computed_tokens, old.num_output_tokens)
    if old.new_token_ids:
        fields += (old.new_token_ids,)
    if any(len(items) != len(old.req_ids) for items in fields):
        raise ValueError("Misaligned cached request state")
    result = replace(
        batch,
        scheduled_cached_reqs=type(old).make_empty(),
        scheduled_new_reqs=[],
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        partial_tail_offloads=None,
        num_invalid_spec_tokens=None,
    )
    if getattr(batch, "private_circle_metadata", None) is not None:
        result.private_circle_metadata = {}
    return result


class Ledger:
    def __init__(self, context):
        self.context = context
        self.live = {}
        self.origins = {}
        self.epochs = [0] * CAPACITY

    def can_defer(self, rows) -> bool:
        return self.defer_blocker(rows) is None

    def defer_blocker(self, rows, *, terminal=False) -> str | None:
        """The remaining budget still includes the issued K5 step."""
        slots = set()
        for req in rows:
            if not req.bound:
                return "not_ready"
            if not req.allow_lookahead:
                return "stop_policy"
            if self.live.get(req.rid) is not req:
                return "identity"
            if not 0 <= req.slot < CAPACITY:
                return "slot"
            if req.slot in slots:
                return "duplicate_slot"
            if self.epochs[req.slot] != req.generation:
                return "generation"
            # Fixed-length output always needs at least one more token after
            # a full outstanding step. accept() clips only the last result.
            minimum = WIDTH + 1 if terminal and req.fixed_length else 2 * WIDTH
            if req.remaining < minimum:
                return "remaining"
            if not 0 <= req.computed <= self.context - 2 * WIDTH:
                return "computed"
            if req.private is not None:
                if req.private.get("allocation_handle") is None:
                    return "allocation_missing"
                if req.unsafe_draft(req.private):
                    return "draft_ring_dirty"
            slots.add(req.slot)
        return None

    def can_pipeline(self, batch) -> bool:
        return self.pipeline_blocker(batch) is None

    def pipeline_blocker(self, batch, *, terminal=False, drained=False) -> str | None:
        """Report the first failed reservation check without advancing request state."""
        if batch is None:
            return "no_batch"
        if batch.scheduled_new_reqs:
            return "scheduled_new"
        live = self.live
        if batch.finished_req_ids:
            # After the old frame was collected, check only surviving rows.
            # plan() still commits retirement and passes the original events on.
            if not drained or not batch.finished_req_ids <= live.keys():
                return "finished"
            live = {rid: req for rid, req in live.items() if rid not in batch.finished_req_ids}
        if batch.preempted_req_ids:
            return "preempted"
        if batch.scheduled_encoder_inputs:
            return "encoder"
        if getattr(batch, "has_structured_output_requests", False):
            return "structured_output"
        if getattr(batch, "new_block_ids_to_zero", None):
            return "new_block_ids_to_zero"
        if batch.partial_tail_offloads:
            return "partial_tail_offloads"
        if batch.num_invalid_spec_tokens:
            return "num_invalid_spec_tokens"
        cached = batch.scheduled_cached_reqs
        n = len(live)
        if cached.resumed_req_ids:
            return "resumed"
        if cached.all_token_ids:
            return "cached.all_token_ids"
        if cached.new_token_ids:
            if len(cached.new_token_ids) != n:
                return "row_mismatch"
            if any(cached.new_token_ids):
                return "cached.new_token_ids"
        if len(cached.req_ids) != n or set(cached.req_ids) != live.keys():
            return "live_mismatch"
        if (
            len(cached.num_computed_tokens) != n
            or len(cached.num_output_tokens) != n
            or len(cached.new_block_ids) != n
        ):
            return "row_mismatch"
        if batch.total_num_scheduled_tokens != n * WIDTH:
            return "total_width"
        if batch.num_scheduled_tokens.keys() != live.keys():
            return "scheduled_mismatch"
        if batch.scheduled_spec_decode_tokens.keys() != live.keys():
            return "spec_mismatch"
        blocker = self.defer_blocker(live.values(), terminal=terminal)
        if blocker is not None:
            return blocker
        private = getattr(batch, "private_circle_metadata", None) or {}
        if not private.keys() <= live.keys():
            return "private_extra"
        for i, rid in enumerate(cached.req_ids):
            req = self.live[rid]
            done = cached.num_computed_tokens[i]
            blocks = cached.new_block_ids[i]
            if batch.num_scheduled_tokens[rid] != WIDTH:
                return "width"
            if batch.scheduled_spec_decode_tokens[rid] != [-1] * (WIDTH - 1):
                return "spec_placeholders"
            if req.first_queued and done < len(req.prompt):
                return "first_position_not_consumed"
            if not req.computed <= done:
                return "done_regression"
            if not done <= self.context - WIDTH:
                return "done_context"
            if blocks is not None and any(blocks):
                # After handoff the native allocator may extend its own tables.
                # The decode graph reads only its fixed, generation-owned pages.
                # Keep the native poll and all new-block zeroing barriers.
                if (
                    not req.bound
                    or req.blocks != ()
                    or not isinstance(blocks, tuple)
                    or any(
                        not isinstance(group, list)
                        or any(type(page) is not int or page < 0 for page in group)
                        for group in blocks
                    )
                ):
                    return "cached.new_block_ids"
            # Confirmed length and window positions advance within one allocation.
            packet = private.get(rid)
            if packet is None or req.private is None:
                if packet is not req.private:
                    return "private_missing" if packet is None else "private_new"
                continue
            if req.unsafe_draft(packet):
                return "draft_ring_dirty"
            for key in _PRIVATE_LAYOUT:
                if packet.get(key) != req.private.get(key):
                    if key == "allocation_handle":
                        return "allocation_changed"
                    if key in ("draft_write_start", "in_flight_tokens"):
                        return key
                    return "private_layout"
        return None

    def _assign(self, rid, history, blocks, computed, origin):
        left = origin.limit - (len(history) - len(origin.prompt))
        if left <= 0 or len(history) + left > self.context:
            raise ValueError("History and generation budget exceed context")
        if blocks is None or not 0 <= computed <= len(history):
            raise ValueError("Incomplete V1 cache state")
        free = set(range(CAPACITY)) - {x.slot for x in self.live.values()}
        if not free:
            raise RuntimeError("Exceeded five active requests")
        slot = min(free)
        self.epochs[slot] += 1
        self.live[rid] = Request(
            rid,
            slot,
            self.epochs[slot],
            history,
            tuple(list(b) for b in blocks),
            left,
            computed=computed,
            temperature=origin.temperature,
            top_p=origin.top_p,
            seed=origin.seed,
        )

    def plan(self, batch):
        for rid in batch.finished_req_ids:
            self.origins.pop(rid, None)
        for rid in batch.finished_req_ids | (batch.preempted_req_ids or set()):
            self.live.pop(rid, None)
        if batch.scheduled_encoder_inputs or getattr(batch, "has_structured_output_requests", False):
            raise ValueError("Only unstructured text is supported")
        cached = batch.scheduled_cached_reqs
        seen = set()
        for r in batch.scheduled_new_reqs:
            if r.req_id in self.live or r.mm_features or r.lora_request or r.prompt_embeds is not None:
                raise ValueError("Duplicate request, multimodal input, adapter or embeddings")
            check_sample(r.sampling_params)
            if r.req_id in self.origins:
                raise RuntimeError("Expected a cached V1 resume")
            # V1 leaves NewRequestData.prefill_token_ids unset.
            prompt = checked_ids(r.prompt_token_ids)
            params = r.sampling_params
            origin = _Origin.from_request(r.req_id, prompt, params)
            self._assign(r.req_id, prompt, r.block_ids, r.num_computed_tokens, origin)
            # The V1 scheduler accounts for all accepted K5 tokens before trimming
            # at EOS. It ignores the queued successor of an already finished request.
            # Finish, preemption and reuse drain that successor before changing slots.
            ignore = getattr(params, "ignore_eos", None)
            self.live[r.req_id].fixed_length = ignore is True
            eos = getattr(params, "eos_token_id", None)
            natural = ignore is False and type(eos) is int and 0 <= eos < VOCAB
            self.live[r.req_id].allow_lookahead = (
                (ignore is True or natural)
                and not getattr(params, "stop", None)
                and not getattr(params, "stop_token_ids", None)
                and getattr(params, "repetition_detection", None) is None
            )
            self.origins[r.req_id] = origin
            seen.add(r.req_id)
        for rid, blocks, done in zip(
            cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True
        ):
            if rid in seen:
                raise RuntimeError("Duplicate cached request")
            seen.add(rid)
            if rid in cached.resumed_req_ids:
                if rid in self.live or rid not in self.origins:
                    raise RuntimeError("Stale V1 resume")
                origin = self.origins[rid]
                history = checked_ids(cached.all_token_ids.get(rid))
                if history[: len(origin.prompt)] != origin.prompt:
                    raise ValueError("Unexpected resume history")
                self._assign(rid, history, blocks, done, origin)
                continue
            if rid not in self.live:
                raise RuntimeError("Stale cached request")
            req = self.live[rid]
            if not req.bound and blocks is not None:
                req.blocks = tuple(a + list(b) for a, b in zip(req.blocks, blocks, strict=True))
            req.computed = done
        if (
            seen != batch.num_scheduled_tokens.keys()
            or sum(batch.num_scheduled_tokens.values()) != batch.total_num_scheduled_tokens
        ):
            raise ValueError("Scheduled rows differ from token budget")
        graph = []
        for rid, width in batch.num_scheduled_tokens.items():
            req = self.live[rid]
            drafts = batch.scheduled_spec_decode_tokens.get(rid, [])
            private = getattr(batch, "private_circle_metadata", None)
            if private is not None and rid in private:
                packet = dict(private[rid])
                if (
                    req.private is not None
                    and packet["allocation_handle"] != req.private["allocation_handle"]
                ):
                    raise RuntimeError("Private ring allocation changed without preemption")
                if req.bound and (not packet.get("draft_ring_dirty") or req.unsafe_draft(packet)):
                    req.copied_dirty_layout = None
                req.private = packet
            if not req.bound:
                # The D connector owns history [0,N-1). A missing prefix or a
                # chunk cannot be made valid by treating its last row as decode.
                # AsyncScheduler may reserve K5 padding on a newly admitted tail.
                # Keep its reservation intact for rejection accounting. The graph
                # sees FIRST_TARGET_ONLY, and preview still requires one output.
                plain = width == 1 and not drafts
                padded = (
                    width == WIDTH
                    and type(drafts) is list
                    and len(drafts) == WIDTH - 1
                    and all(type(t) is int and t == -1 for t in drafts)
                )
                if (
                    type(width) is not int
                    or not (plain or padded)
                    or req.computed != len(req.prompt) - 1
                    or req.computed + width > self.context
                ):
                    raise RuntimeError("First PyPTO row requires exactly the last input position")
                if req.private is not None:
                    p = req.private
                    if (
                        p.get("confirmed_length", req.computed) != req.computed
                        or p.get("draft_write_start") != req.computed
                        or p.get("bounded_replay_length", 0) != 0
                    ):
                        raise RuntimeError("Unexpected imported prefix or draft boundary")
                graph.append(req)
            elif req.remaining > 0:
                if not 1 <= width <= WIDTH or width != 1 + len(drafts) or width < min(WIDTH, req.remaining):
                    raise RuntimeError("Non-terminal split or inconsistent K5 reservation")
                graph.append(req)
        return connector_only(batch), graph

    def current(self, req):
        if self.live.get(req.rid) is not req or self.epochs[req.slot] != req.generation:
            raise RuntimeError("Stale completion")

    def preview(self, req, count, tokens):
        from v41_state import accepted_tokens

        self.current(req)
        if type(count) is not int or not 1 <= count <= WIDTH or len(tokens) < count:
            raise RuntimeError("Invalid DSpark completion")
        if not req.ready and (count != 1 or req.remaining <= 0):
            raise RuntimeError("First position must produce exactly one sample")
        try:
            accepted = accepted_tokens(count, tokens)
        except ValueError:
            # Keep token IDs out of diagnostics and preserve the vLLM error contract.
            raise ValueError("Empty or invalid V4.1 token IDs") from None
        return accepted[: req.remaining]

    @staticmethod
    def mark_first_queued(req):
        if not req.bound:
            packet = req.private
            if (
                packet
                and packet.get("draft_ring_dirty") is True
                and packet.get("pool_type") == "private"
                and packet.get("layout_version") == 1
                and all(packet.get(k) is not None for k in _PRIVATE_LAYOUT)
            ):
                # The imported draft interval is empty. Subsequent draft writes
                # target the private PyPTO slot, never the recycled native ring.
                req.copied_dirty_layout = (req.key, tuple(packet[k] for k in _PRIVATE_LAYOUT))
            req.first_queued = True
            req.blocks = ()

    @staticmethod
    def commit(req, result):
        if not req.ready:
            Ledger.mark_first_queued(req)
            req.ready = True
            req.first_queued = False
        req.remaining -= len(result)


def verify_receipt(receipt):
    if receipt is not None and receipt.invalid_block_ids:
        raise RuntimeError("Invalid KV blocks in online accuracy run")


def merge_output(native, order, answers):
    """The scheduler indexes the combined native and graph rows by request ID."""
    indices = {rid: i for i, rid in enumerate(order)}
    if len(indices) != len(order) or answers.keys() - indices.keys():
        raise RuntimeError("Duplicate or unscheduled result")
    return replace(
        native,
        req_ids=order,
        req_id_to_index=indices,
        sampled_token_ids=[answers.get(rid, []) for rid in order],
        pooler_output=[None] * len(order),
    )
