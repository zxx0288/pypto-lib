# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""P workload estimation and D routing. Caller locks D choice and charge together."""

from dataclasses import dataclass, field
from time import monotonic
from array import array
from collections import deque
from statistics import median
import hashlib
import json


@dataclass(frozen=True)
class PromptWork:
    tokens: int
    units: int
    family: str


class WorkMeter:
    """Local estimates only. One event-loop worker owns the bounded history."""

    def __init__(self):
        self.ratios = {}

    def measure(self, data):
        prompt = data.get("prompt")
        if isinstance(prompt, list):  # validated flat token IDs
            return PromptWork(len(prompt), 0, "ids")
        if isinstance(prompt, str):
            family = "text" if prompt.isascii() else "text-unicode"
            units = len(prompt.encode(errors="replace"))
        else:
            family = "chat"
            units = 0
            messages = data.get("messages")
            for msg in messages if isinstance(messages, list) else ():
                if not isinstance(msg, dict):
                    continue
                units += 4  # turn framing; native lengths calibrate the ratio
                content = msg.get("content")
                if isinstance(content, str):
                    if not content.isascii():
                        family = "chat-unicode"
                    units += len(content.encode(errors="replace"))
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            if not part["text"].isascii():
                                family = "chat-unicode"
                            units += len(part["text"].encode(errors="replace"))
        units = max(units, 1)
        ratios = self.ratios.get(family)
        rate = median(ratios) if ratios else 0.25
        return PromptWork(max(1, round(rate * units)), units, family)

    def observe(self, work, response, params):
        if not work.units:
            return
        # Only after validate_handoff + identity checks. The native ring can
        # differ from the prompt by one token. Never infer a cache hit.
        valid = params["private_circle_layout"]["valid_length"]
        usage = response.get("usage")
        n = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if type(n) is not int or n not in (valid, valid + 1):
            n = valid
        if work.family not in self.ratios:
            self.ratios[work.family] = deque(maxlen=32)
        self.ratios[work.family].append(min(1.0, n / work.units))


def legacy_hints(data):
    model, salt = data.get("model", ""), data.get("cache_salt", "")
    if not isinstance(model, str) or not isinstance(salt, str) or len(model) + len(salt) > 1024:
        return ()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(json.dumps([model, salt]).encode())
    keys = []
    prompt = data.get("prompt")
    if isinstance(prompt, list):
        # Bound work even for 1M tokens. Nested prompts and invalid IDs use
        # the original policy. Native vLLM checks the full chained hashes.
        digest.update(b"tokens")
        start = 0
        for end in (128, 512, 2048, 8192):
            if end > len(prompt) - 2:
                break
            try:
                digest.update(array("I", prompt[start:end]).tobytes())
            except (ValueError, OverflowError, TypeError):
                return ()
            keys.append(digest.digest())
            start = end
    elif isinstance(prompt, str):
        digest.update(b"text")
        start = 0
        for end in (512, 2048, 8192):
            if end > len(prompt):
                break
            digest.update(prompt[start:end].encode(errors="replace"))
            keys.append(digest.digest())
            start = end
    elif isinstance(data.get("messages"), list):
        digest.update(b"chat")
        # Hash complete turns only. Drop oversized or ambiguous hints rather
        # than conflating histories with the same first chunk of text.
        remaining = 65536
        for msg in data["messages"][:6]:
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "system", "assistant"):
                break
            text = msg.get("content")
            if isinstance(text, list):
                if len(text) > 256 or not all(
                    isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                    for p in text
                ):
                    return ()
                if sum(len(p["text"]) for p in text) > remaining:
                    return ()
                text = "".join(p["text"] for p in text)
            if not isinstance(text, str) or len(text) > remaining:
                return ()
            remaining -= len(text)
            digest.update(json.dumps([msg["role"], text], ensure_ascii=True).encode())
            if msg["role"] == "user" and text:
                keys.append(digest.digest())
    return tuple(keys)


def prefix_hints(data):
    """Bounded placement sketches only. No role in block or request identity."""
    model, salt = data.get("model", ""), data.get("cache_salt", "")
    if not isinstance(model, str) or not isinstance(salt, str) or len(model) + len(salt) > 1024:
        return ()
    digest = hashlib.blake2b(json.dumps([model, salt]).encode(), digest_size=16)
    keys = deque(maxlen=8)

    def segment(value, start=0, end=None, ids=False, exact=False):
        end = len(value) if end is None else end
        digest.update((end - start).to_bytes(8, "big"))
        if exact or end - start <= 1024:
            piece = value[start:end]
        else:
            piece = value[start : start + 512] + value[end - 512 : end]
        digest.update(array("I", piece).tobytes() if ids else piece.encode(errors="replace"))

    prompt = data.get("prompt")
    if isinstance(prompt, (list, str)):
        ids = isinstance(prompt, list)
        digest.update(b"tokens" if ids else b"text")
        stop = len(prompt) - 2 if ids else len(prompt)
        start, end = 0, 128 if ids else 512
        while end <= stop:
            try:
                segment(prompt, start, end, ids, exact=end <= 8192)
            except (ValueError, OverflowError, TypeError):
                return ()
            keys.append(digest.digest())
            start, end = end, end * 4
    elif isinstance(data.get("messages"), list):
        digest.update(b"chat")
        remaining = 65536
        for msg in data["messages"]:
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "system", "assistant"):
                break
            content = msg.get("content")
            digest.update(msg["role"].encode())
            if isinstance(content, str):
                segment(content, exact=len(content) <= remaining)
                remaining -= len(content)
            elif isinstance(content, list):
                for part in content:
                    if (
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                    ):
                        return ()
                    segment(part["text"], exact=len(part["text"]) <= remaining)
                    remaining -= len(part["text"])
            else:
                break
            if msg["role"] == "user" and content:
                keys.append(digest.digest())
    return tuple(keys)


@dataclass
class Pressure:
    leases: dict[int, int] = field(default_factory=dict)
    pages: int = 0
    last_pick: int = 0

    @property
    def count(self):
        return len(self.leases)


class RankBalance:
    def __init__(self, slots: int, soft_pages: int | None):
        if slots <= 0 or (soft_pages is not None and soft_pages <= 0):
            raise ValueError("invalid D geometry")
        self.slots = slots
        self.soft_pages = soft_pages
        self.seq = 0

    def pick(self, pool, pages: int, hints=()):
        # The full exported prompt is a conservative demand proxy, not free
        # memory. Includes unscheduled requests; never veto a healthy rank.
        if type(pages) is not int or pages < 1:
            raise ValueError("expected positive D page count")
        now = monotonic()
        limit = self.soft_pages
        if limit is None:
            # Typical pages for one full batch, including this request.
            # Demand only: the consumer alone knows physical free blocks.
            total, count = pages, 1
            for key, entry in pool.servers.items():
                if key not in pool.tainted:
                    total += entry.pressure.pages
                    count += entry.pressure.count
            limit = (total * self.slots + count - 1) // count
        best = None
        low = None
        for key, entry in pool.servers.items():
            if key in pool.tainted:
                continue
            p = entry.pressure
            n = p.count
            low = n if low is None else min(low, n)
            over = p.pages + pages > limit
            # Prefer still-open ranks. Once full, a soft page warning may
            # trade at most ONE queue position for a less crowded page pool.
            loss = int(over and n >= self.slots)
            locality = max(
                (j for j, h in enumerate(hints, 1) if entry.d_prefix_history.get(h, 0) > now), default=0
            )
            score = (n + loss, over, n, -locality, p.pages, p.last_pick, entry.ordinal)
            if best is None or score < best[0]:
                best = score, key
        if best is None:
            raise RuntimeError("No healthy decoder for prefix routing")
        score, key = best
        entry = pool.servers[key]
        p = entry.pressure
        before = (p.count, low, p.pages, int(score[1]), -score[3])
        self.seq += 1
        p.last_pick = self.seq
        p.leases[self.seq] = pages
        p.pages += pages
        return dict(
            key=key, host=entry.host, port=entry.port, ordinal=entry.ordinal, pressure=before, lease=self.seq
        )

    @staticmethod
    def release(entry, lease):
        p = entry.pressure
        # Cancellation, retry and late completion may refer to a closed route.
        # Never debit another request, even on a reused host:port.
        p.pages -= p.leases.pop(lease, 0)
