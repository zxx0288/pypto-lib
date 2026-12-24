# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Adapted from https://github.com/vllm-project/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py

# SPDX-License-Identifier: Apache-2.0
#
"""vLLM Mooncake P/D example proxy with optional prefix-aware tie breaking."""

import argparse
import asyncio
import base64
import functools
import hashlib
import heapq
import ipaddress
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from array import array
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, cast

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from v41_pd.rank_balance import Pressure, RankBalance
from v41_pd.config import CAPACITY, VOCAB, sampling_error
from v41_pd.handoff import request_tag, validate_handoff

logger = logging.getLogger(__name__)


# Hints only break ties between equally loaded replicas. The scheduler owns KV validity.

_BALANCE = os.getenv("AX_D_BALANCE", "0")
if _BALANCE not in ("0", "1"):
    raise ValueError("AX_D_BALANCE must be 0 or 1")
_HINT_ENABLED = os.getenv("AX_D_PREFIX_TIE", "0") == "1"
_HINT_SECONDS = 240
_HINT_LIMIT = 512


def _d_hints(data):
    if not _HINT_ENABLED or not isinstance(data, dict):
        return ()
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


def _remember_d(entry, hints, now):
    # This is a placement hint on successful D completion. A response does
    # not guarantee cache residency. Removal of a backend drops its history.
    history = entry.d_prefix_history
    for key in hints:
        history.pop(key, None)
        history[key] = now + _HINT_SECONDS
    while len(history) > _HINT_LIMIT:
        history.pop(next(iter(history)))


def _d_tie(pool, first, hints, now):
    if not hints or first in pool.tainted:
        return first
    load = pool.servers[first].active_tokens
    best = first
    for digest in reversed(hints):
        if pool.servers[first].d_prefix_history.get(digest, 0) > now:
            return first
        winners = [
            key
            for key, entry in pool.servers.items()
            if key not in pool.tainted
            and entry.active_tokens == load
            and entry.d_prefix_history.get(digest, 0) > now
        ]
        if winners:
            return min(winners, key=lambda key: pool.servers[key].ordinal)
    return best


class ServerRole(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class InstanceInfo:
    request_id: str
    prefiller_key: str
    prefiller_score: float
    decoder_key: str
    decoder_score: float
    decoder_host: str
    decoder_port: int
    prefiller_cached_tokens: int | None = None
    decoder_hints: tuple[bytes, ...] = field(default=(), repr=False)
    decoder_ordinal: int = -1
    decoder_released: bool = False
    prefill_released: bool = False


TAINT_PRIORITY = 1e15


def extract_cached_tokens(response_json: dict) -> int | None:
    usage = response_json.get("usage") or {}
    prompt_tokens_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_tokens_details.get("cached_tokens")
    return cached_tokens if isinstance(cached_tokens, int) else 0


def update_cached_tokens_in_chunk(chunk_json: dict, cached_tokens: int | None) -> bool:
    if cached_tokens is None:
        return False
    usage = chunk_json.get("usage")
    if not isinstance(usage, dict):
        return False
    prompt_tokens_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_tokens_details, dict):
        prompt_tokens_details = {}
    usage["prompt_tokens_details"] = prompt_tokens_details
    prompt_tokens_details["cached_tokens"] = cached_tokens
    return True


def encode_response_chunk(chunk_json: dict, is_sse: bool) -> bytes:
    chunk = json.dumps(chunk_json, ensure_ascii=False).encode("utf-8")
    return b"data: " + chunk + b"\n\n" if is_sse else chunk


global_args: argparse.Namespace | None = None
shared_scheduler: "SharedProxyScheduler | None" = None
runtime: "WorkerRuntime | None" = None


@dataclass
class BackendServer:
    host: str
    port: int
    ordinal: int
    active_tokens: float = 0.0
    active_kv_cache: float = 0.0
    heap_seq: int = 0
    pressure: Pressure = field(default_factory=Pressure, repr=False)
    d_prefix_history: dict[bytes, float] = field(default_factory=dict, repr=False)


@dataclass
class RolePools:
    """Per-role scheduling state: live servers, priority heap, and drain-isolated keys."""

    servers: dict[str, BackendServer] = field(default_factory=dict)
    heap: list[tuple[float, int, int, str]] = field(default_factory=list)
    tainted: set[str] = field(default_factory=set)


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    logger.setLevel(getattr(logging, log_level.upper()))


def next_req_id() -> str:
    return str(uuid.uuid4())


def calculate_prefill_score(request_length: int) -> float:
    length_score = request_length / 4.0
    return length_score * 0.0345 + 120.0745


def calculate_decode_score(request_length: int) -> float:
    return request_length


def normalize_host(host: str) -> str:
    return host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")


def server_key(host: str, port: int) -> str:
    return f"{normalize_host(host)}:{int(port)}"


def build_server_url(host: str, port: int) -> str:
    url = f"http://{host}:{port}"
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            url = f"http://[{host}]:{port}"
    except Exception:
        pass
    return url


def build_base_url(host: str, port: int) -> str:
    return f"{build_server_url(host, port)}/v1"


class SharedProxyScheduler:
    """Centralized mutable scheduling state shared by all uvicorn workers.

    Uses lazy-deletion min-heap: on priority change, push a new entry and
    bump the server's ``heap_seq`` counter; stale entries (whose seq does
    not match) are skipped on pop.
    """

    def __init__(self, prefiller_instances, decoder_instances):
        self._lock = threading.RLock()
        self.request_num = 0
        self.waiting_nodes: dict[str, tuple[str, tuple[str, int], int]] = {}
        self._pools: dict[ServerRole, RolePools] = {
            ServerRole.PREFILL: RolePools(),
            ServerRole.DECODE: RolePools(),
        }
        self._ordinal = 0
        self.d_balance = None
        if _BALANCE == "1":
            self.d_balance = RankBalance(CAPACITY, int(os.environ["AX_D_SOFT_PAGES"]))

        for host, port in prefiller_instances:
            self._add_server_no_lock(ServerRole.PREFILL, host, port)
        for host, port in decoder_instances:
            self._add_server_no_lock(ServerRole.DECODE, host, port)

    def _pool(self, role: ServerRole) -> RolePools:
        return self._pools[role]

    @property
    def prefillers(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.PREFILL).servers

    @property
    def decoders(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.DECODE).servers

    def _next_ordinal(self) -> int:
        ordinal = self._ordinal
        self._ordinal += 1
        return ordinal

    def _priority(self, role: ServerRole, entry: BackendServer, key: str) -> float:
        if key in self._pool(role).tainted:
            return TAINT_PRIORITY
        if role is ServerRole.PREFILL:
            return entry.active_tokens + entry.active_kv_cache * 0.3
        return entry.active_tokens

    def _push_heap(self, role: ServerRole, key: str) -> None:
        pool = self._pool(role)
        entry = pool.servers[key]
        entry.heap_seq += 1
        heapq.heappush(pool.heap, (self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        if len(pool.heap) > 2 * len(pool.servers):
            self._reset_heap(role)

    def _pop_valid(self, role: ServerRole) -> str:
        pool = self._pool(role)
        while pool.heap:
            _, _, seq, key = heapq.heappop(pool.heap)
            if key not in pool.servers:
                continue
            entry = pool.servers[key]
            if entry.heap_seq == seq:
                return key
        raise RuntimeError(f"No available {role.value} servers")

    def _reset_heap(self, role: ServerRole, *, bump_seq: bool = False) -> None:
        pool = self._pool(role)
        heap = []
        for key, entry in pool.servers.items():
            if bump_seq:
                entry.heap_seq += 1
            heap.append((self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        heapq.heapify(heap)
        pool.heap = heap

    def _add_server_no_lock(self, role: ServerRole, host: str, port: int) -> bool:
        key = server_key(host, port)
        pool = self._pool(role)
        if key in pool.servers:
            return False
        pool.servers[key] = BackendServer(host, int(port), self._next_ordinal())
        self._push_heap(role, key)
        return True

    def get_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {
                "prefill_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.prefillers.items(), key=lambda item: item[1].ordinal)
                ],
                "decode_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.decoders.items(), key=lambda item: item[1].ordinal)
                ],
            }

    def log_status(self, msg: str) -> None:
        snapshot = self.get_snapshot()
        logger.info(
            "%s prefill=%s decode=%s",
            msg,
            [f"{s['host']}:{s['port']}" for s in snapshot["prefill_instances"]],
            [f"{s['host']}:{s['port']}" for s in snapshot["decode_instances"]],
        )

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "prefill_instances": len(self.prefillers),
                "decode_instances": len(self.decoders),
                "request_num": self.request_num,
            }

    def _pick_server(
        self,
        role: ServerRole,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
        hints: tuple[bytes, ...] = (),
    ) -> dict[str, Any]:
        key = self._pop_valid(role)
        if role is ServerRole.DECODE and hints:
            chosen = _d_tie(self._pool(role), key, hints, time.monotonic())
            if chosen != key:
                self._push_heap(role, key)
                key = chosen
        entry = self._pool(role).servers[key]
        if active_tokens:
            entry.active_tokens += load
        if kv_cache:
            entry.active_kv_cache += load
        self._push_heap(role, key)
        return {"key": key, "host": entry.host, "port": entry.port}

    def _release_load(
        self,
        role: ServerRole,
        key: str | None,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
    ) -> None:
        if not key or key not in self._pool(role).servers:
            return
        entry = self._pool(role).servers[key]
        if active_tokens and role is ServerRole.DECODE and self.d_balance is not None:
            self.d_balance.release(entry, load)
            return
        if active_tokens:
            entry.active_tokens -= load
        if kv_cache:
            entry.active_kv_cache = max(0.0, entry.active_kv_cache - load)
        self._push_heap(role, key)

    def begin_request(self, load: float) -> dict[str, Any]:
        """Pick a prefiller, reserve KV pressure, and count this as an active request."""
        with self._lock:
            picked = self._pick_server(ServerRole.PREFILL, load, kv_cache=True)
            self.request_num += 1
            return picked

    def reserve_prefill_kv(self, load: float) -> dict[str, Any]:
        """Pick a prefiller for recompute without bumping the active request count."""
        with self._lock:
            return self._pick_server(ServerRole.PREFILL, load, kv_cache=True)

    def pick_decoder(self, load: float, hints=()) -> dict[str, Any]:
        with self._lock:
            if not self.decoders.keys() - self._pool(ServerRole.DECODE).tainted:
                raise RuntimeError("No healthy decoder for prefix routing")
            if self.d_balance is not None:
                return self.d_balance.pick(self._pool(ServerRole.DECODE), load, hints)
            result = self._pick_server(ServerRole.DECODE, load, active_tokens=True, hints=hints)
            if hints:
                result["ordinal"] = self.decoders[result["key"]].ordinal
            return result

    def release_prefill_kv(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.PREFILL, key, load, kv_cache=True)

    def release_decoder(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.DECODE, key, load, active_tokens=True)

    def finish_request(
        self,
        prefiller_key: str | None,
        prefiller_load: float,
        decoder_key: str | None,
        decoder_load: float,
        release_prefill_kv: bool,
        ordinal: int = -1,
        hints: tuple[bytes, ...] = (),
    ) -> None:
        with self._lock:
            if release_prefill_kv:
                self._release_load(ServerRole.PREFILL, prefiller_key, prefiller_load, kv_cache=True)
            self._release_load(ServerRole.DECODE, decoder_key, decoder_load, active_tokens=True)
            self.request_num = max(0, self.request_num - 1)
            if hints and decoder_key not in self._pool(ServerRole.DECODE).tainted:
                entry = self.decoders.get(decoder_key)
                if entry is not None and entry.ordinal == ordinal:
                    _remember_d(entry, hints, time.monotonic())

    def get_waiting_nodes(self) -> dict[str, tuple[str, tuple[str, int], int]]:
        with self._lock:
            return dict(self.waiting_nodes)

    def add_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> list[str]:
        waiting_nodes: list[str] = []
        with self._lock:
            servers = self._pool(role).servers
            for host, port in instances:
                key = server_key(host, port)
                if key in servers or key in self.waiting_nodes:
                    continue
                self.waiting_nodes[key] = (role.value, (host, int(port)), 0)
                waiting_nodes.append(f"{host}:{port}")
        return waiting_nodes

    def mark_waiting_retry(self, key: str, retry_count: int) -> None:
        with self._lock:
            if key not in self.waiting_nodes:
                return
            instance_type, server, _ = self.waiting_nodes[key]
            self.waiting_nodes[key] = (instance_type, server, retry_count)

    def activate_waiting_instance(self, role: ServerRole, host: str, port: int) -> None:
        with self._lock:
            key = server_key(host, port)
            self.waiting_nodes.pop(key, None)
            pool = self._pool(role)
            if key in pool.tainted:
                pool.tainted.discard(key)
                self._push_heap(role, key)
                return
            if self._add_server_no_lock(role, host, port):
                self.log_status(f"Add {role.value} instance: {host}:{port}.")

    def drop_waiting_instance(self, key: str) -> None:
        with self._lock:
            self.waiting_nodes.pop(key, None)

    def remove_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> bool:
        if not instances:
            return False
        keys = {server_key(host, port) for host, port in instances}
        with self._lock:
            pool = self._pool(role)
            if self.request_num > 0:
                pool.tainted.update(keys)
                self._reset_heap(role, bump_seq=True)
                logger.warning("Start to taint %s instances %s.", role.value, sorted(keys))
                return True

            removed = False
            for key in keys:
                removed = pool.servers.pop(key, None) is not None or removed
                self.waiting_nodes.pop(key, None)
            pool.tainted.difference_update(keys)
            if removed:
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances: {sorted(keys)}.")
            return False

    def finalize_tainted_instances(self) -> None:
        with self._lock:
            if self.request_num != 0:
                return
            for role in ServerRole:
                pool = self._pool(role)
                if not pool.tainted:
                    continue
                keys = list(pool.tainted)
                for key in keys:
                    pool.servers.pop(key, None)
                pool.tainted.clear()
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances after drain: {keys}.")


class SchedulerManager(BaseManager):
    """Multiprocessing RPC bridge; body is empty but required by BaseManager."""


def _shared_scheduler_proxy() -> "SharedProxyScheduler":
    if shared_scheduler is None:
        raise RuntimeError("shared scheduler is not initialized")
    return shared_scheduler


SchedulerManager.register("get_scheduler", callable=_shared_scheduler_proxy)


class WorkerRuntime:
    def __init__(self, scheduler: Any):
        self.scheduler = scheduler
        self._clients: dict[ServerRole, dict[str, httpx.AsyncClient]] = {
            ServerRole.PREFILL: {},
            ServerRole.DECODE: {},
        }
        self._async_lock = asyncio.Lock()

    async def schedule(self, method: str, /, *args, **kwargs) -> Any:
        async with self._async_lock:
            return getattr(self.scheduler, method)(*args, **kwargs)

    async def get_client(self, role: ServerRole, key: str) -> httpx.AsyncClient:
        clients = self._clients[role]
        if key not in clients:
            await self.sync_clients()
        return clients[key]

    async def sync_clients(self) -> None:
        snapshot = self.scheduler.get_snapshot()
        role_targets = {
            ServerRole.PREFILL: {
                server_key(s["host"], s["port"]): (s["host"], s["port"])
                for s in snapshot["prefill_instances"]
            },
            ServerRole.DECODE: {
                server_key(s["host"], s["port"]): (s["host"], s["port"]) for s in snapshot["decode_instances"]
            },
        }
        for role, targets in role_targets.items():
            await self._sync_clients(role, targets)

    async def _sync_clients(self, role: ServerRole, targets: dict[str, tuple[str, int]]) -> None:
        clients = self._clients[role]
        for key in [key for key in clients if key not in targets]:
            await clients.pop(key).aclose()
        for key, (host, port) in targets.items():
            if key in clients:
                continue
            clients[key] = httpx.AsyncClient(
                timeout=None,
                base_url=build_base_url(host, port),
                limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
            )

    async def close(self) -> None:
        for role in ServerRole:
            for client in list(self._clients[role].values()):
                await client.aclose()
            self._clients[role].clear()


def get_runtime() -> WorkerRuntime:
    if runtime is None:
        raise RuntimeError("worker runtime is not initialized")
    return runtime


class NodeListener:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            args = get_global_args()
            for key, (instance_type, server, retries) in list(self.scheduler.get_waiting_nodes().items()):
                host, port = server
                is_valid = asyncio.run(self.check_instance_status(host, port))
                print(f"Checking instance {key}...")
                retries += 1
                if is_valid:
                    self.scheduler.activate_waiting_instance(ServerRole(instance_type), host, port)
                elif retries >= args.max_waiting_retries:
                    print(f"Instance {key} was not added to the proxy.")
                    self.scheduler.drop_waiting_instance(key)
                else:
                    self.scheduler.mark_waiting_retry(key, retries)

            self.scheduler.finalize_tainted_instances()
            time.sleep(args.waiting_retry_interval)

    @staticmethod
    async def check_instance_status(host: str, port: int) -> bool:
        endpoint = "/models"
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        try:
            async with httpx.AsyncClient(timeout=5.0, base_url=build_base_url(host, port)) as client:
                response = await client.get(endpoint, headers=headers)
                response.raise_for_status()
                return True
        except (httpx.RequestError, httpx.HTTPStatusError):
            return False


def manager_config_path(proxy_port: int) -> Path:
    return Path(tempfile.gettempdir()) / f"vllm_lb_proxy_manager_{proxy_port}.json"


def write_manager_config(proxy_port: int, host: str, manager_port: int, authkey: bytes) -> None:
    manager_config_path(proxy_port).write_text(
        json.dumps(
            {
                "host": host,
                "port": manager_port,
                "authkey": base64.b64encode(authkey).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )


def read_manager_config(proxy_port: int) -> dict[str, Any]:
    path = manager_config_path(proxy_port)
    if not path.is_file():
        raise RuntimeError(
            f"Manager config not found at {path}. "
            "Start the proxy from __main__ with --workers > 1 before worker processes connect."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def cleanup_manager_config(proxy_port: int) -> None:
    manager_config_path(proxy_port).unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument(
        "--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests"
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=0.001,
        help="Base delay (seconds) for exponential backoff retries",
    )
    parser.add_argument(
        "--max-waiting-retries",
        type=int,
        default=3,
        help="Maximum number of retries for waiting nodes to be started",
    )
    parser.add_argument(
        "--waiting-retry-interval",
        type=float,
        default=10,
        help="Check interval (seconds) for waiting nodes to be started",
    )
    parser.add_argument("--timeout-keep-alive", type=int, default=310)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of uvicorn worker processes. Scheduling state is shared across workers.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log level for the proxy server.",
    )
    args = parser.parse_args()
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


def get_global_args() -> argparse.Namespace:
    global global_args
    if global_args is None:
        global_args = parse_args()
    return global_args


def connect_shared_scheduler(proxy_port: int):
    manager_cfg = read_manager_config(proxy_port)
    manager = SchedulerManager(
        address=(manager_cfg["host"], manager_cfg["port"]),
        authkey=base64.b64decode(manager_cfg["authkey"]),
    )
    manager.connect()
    return manager.get_scheduler()  # type: ignore[attr-defined]


def bootstrap_parent_process(args: argparse.Namespace) -> None:
    """Initialize cross-worker shared state in the parent process before uvicorn spawns workers."""
    global shared_scheduler
    if args.workers <= 1:
        return

    shared_scheduler = SharedProxyScheduler(args.prefiller_instances, args.decoder_instances)
    NodeListener(shared_scheduler)

    authkey = os.urandom(16)
    manager = SchedulerManager(address=("127.0.0.1", 0), authkey=authkey)
    server = manager.get_server()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = cast(tuple[str, int], server.address)
    write_manager_config(args.port, host, port, authkey)


def _ensure_scheduler(args) -> SharedProxyScheduler:
    global shared_scheduler
    if shared_scheduler is not None:
        return shared_scheduler
    shared_scheduler = SharedProxyScheduler(args.prefiller_instances, args.decoder_instances)
    NodeListener(shared_scheduler)
    return shared_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    args = get_global_args()
    if args.workers > 1:
        scheduler = connect_shared_scheduler(args.port)
    else:
        scheduler = _ensure_scheduler(args)
    runtime = WorkerRuntime(scheduler)
    await runtime.sync_clients()
    snapshot = scheduler.get_snapshot()
    logger.info(
        "Initialized %s prefill clients and %s decode clients in worker %s.",
        len(snapshot["prefill_instances"]),
        len(snapshot["decode_instances"]),
        os.getpid(),
    )
    yield
    await runtime.close()
    runtime = None


app = FastAPI(lifespan=lifespan)


def create_app():
    setup_logging(get_global_args().log_level)
    return app


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        # One consumer for ASGI body messages before watching disconnects.
        await request.body()
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        disconnect = asyncio.create_task(listen_for_disconnect(request))
        handed_off = False
        try:
            done, _ = await asyncio.wait((handler_task, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                return None
            result = handler_task.result()
            handed_off = True
            return result
        finally:
            disconnect.cancel()
            if not handed_off:
                handler_task.cancel()
                result, _ = await asyncio.gather(handler_task, disconnect, return_exceptions=True)
                if isinstance(result, _ProxyResponse):
                    await result.aclose()

    return wrapper


def auth_headers(request_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def build_prefill_request(req_data: dict) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    return payload


async def send_request_to_service(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    req_data = build_prefill_request(req_data)
    headers = auth_headers(request_id)
    max_attempts = max(1, max_retries)
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def stream_service_response(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    headers = auth_headers(request_id)
    max_attempts = max(1, max_retries)
    for attempt in range(1, max_attempts + 1):
        first_chunk_sent = False
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                if response.status_code >= 400:
                    # Buffer the upstream error body so callers can forward the real
                    # cause (e.g. vLLM's "maximum context length" message) instead of
                    # dropping it into an empty 200. The body is unreadable once this
                    # streaming context exits, so read it before raising.
                    await response.aread()
                    response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    first_chunk_sent = True
                    yield chunk
                return
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if first_chunk_sent:
                raise
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except Exception as exc:
            if first_chunk_sent:
                raise
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def _abort_prefill_selection(
    runtime: WorkerRuntime,
    prefiller_key: str,
    prefiller_score: float,
    *,
    is_initial_request: bool,
) -> None:
    if is_initial_request:
        await runtime.schedule(
            "finish_request", prefiller_key, prefiller_score, None, 0.0, release_prefill_kv=True
        )
    else:
        await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)


async def _finish_instance(
    runtime: WorkerRuntime, info: InstanceInfo, *, release_prefill_kv: bool, success=False
) -> None:
    await runtime.schedule(
        "finish_request",
        info.prefiller_key,
        info.prefiller_score,
        None if info.decoder_released else info.decoder_key,
        info.decoder_score,
        release_prefill_kv and not info.prefill_released,
        info.decoder_ordinal,
        info.decoder_hints if success else (),
    )


def _check_producer_identity(api, request_id, reply, params, previous):
    # One prompt per request. vLLM 0.27.1 derives both IDs from X-Request-Id.
    # The engine can append an 8-character random suffix to the external ID.
    remote = params["remote_request_id"]
    if isinstance(previous, dict) and previous.get("remote_request_id") == remote:
        raise ValueError("Repeated producer request ID")
    chat = api.endswith("/chat/completions")
    external = ("chatcmpl-" if chat else "cmpl-") + request_id
    if reply.get("id") != external:
        raise ValueError("Unrelated prefill response ID")
    item = external if chat else external + "-0"
    suffix = remote.removeprefix(item + "-")
    if remote != item and (
        suffix == remote or len(suffix) != 8 or any(c not in "0123456789abcdef" for c in suffix)
    ):
        raise ValueError("Unrelated producer request ID")


def _handoff_warning(exc, params, prompt):
    # Never print response text, prompts, token IDs, addresses, or page numbers.
    p = params if isinstance(params, dict) else {}
    groups = p.get("remote_block_ids")
    sizes = (
        [len(g) if isinstance(g, (list, tuple)) else None for g in groups[:6]]
        if isinstance(groups, (list, tuple))
        else None
    )
    layout = p.get("private_circle_layout")
    valid = layout.get("valid_length") if isinstance(layout, dict) else None
    pages = p.get("num_prompt_blocks")
    reason = (
        str(exc)
        if type(exc) is ValueError
        and str(exc).startswith(
            (
                "Invalid V4.1 ",
                "Inconsistent V4.1 ",
                "Repeated producer ",
                "Unrelated ",
                "Invalid prefill ",
                "Invalid D prompt ",
            )
        )
        else type(exc).__name__
    )
    logger.warning(
        "P_HANDOFF_REJECT reason=%s prompt_len=%s page_count=%s group_sizes=%s valid=%s",
        reason,
        len(prompt) if isinstance(prompt, list) else None,
        pages if type(pages) is int else None,
        sizes,
        valid if type(valid) is int else None,
    )


async def assign_instances(
    api: str,
    req_data: Any,
    request_length: int,
    *,
    is_initial_request: bool,
) -> InstanceInfo:
    runtime = get_runtime()
    args = get_global_args()
    prefiller_score = calculate_prefill_score(request_length)
    decoder_score = calculate_decode_score(request_length)
    request_id = next_req_id()
    pick_prefill = "begin_request" if is_initial_request else "reserve_prefill_kv"
    previous = req_data.pop("kv_transfer_params", None)
    _pick_start = time.time_ns()
    prefiller = await runtime.schedule(pick_prefill, prefiller_score)
    _pick_end = time.time_ns()
    prefiller_key = prefiller["key"]

    try:
        response = await send_request_to_service(
            await runtime.get_client(ServerRole.PREFILL, prefiller_key),
            api,
            req_data,
            request_id,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
    except (Exception, asyncio.CancelledError):
        await _abort_prefill_selection(
            runtime, prefiller_key, prefiller_score, is_initial_request=is_initial_request
        )
        raise

    decoder_key = None
    try:
        try:
            params = None
            prompt = req_data.get("prompt")
            _p_end = time.time_ns()
            response_json = response.json()
            if not isinstance(response_json, dict) or "error" in response_json:
                raise ValueError("Invalid prefill reply")
            params = response_json.get("kv_transfer_params")
            validate_handoff(params, len(prompt) if isinstance(prompt, list) else None)
            _check_producer_identity(api, request_id, response_json, params, previous)
            prefiller_cached_tokens = extract_cached_tokens(response_json)
        except (ValueError, TypeError, AttributeError) as exc:
            _handoff_warning(exc, params, prompt)
            raise _UpstreamFailure("Missing or invalid prefill handoff") from exc
        req_data["kv_transfer_params"] = params
        hints = _d_hints(req_data) if is_initial_request else ()
        # Only charge pages after validating the producer's export. The reservation
        # follows the request into normal completion, cancellation and retry paths.
        demand = len(params["remote_block_ids"][0]) if _BALANCE == "1" else decoder_score
        decoder = await runtime.schedule("pick_decoder", demand, hints)
        decoder_key = decoder["key"]
        if _BALANCE == "1":
            decoder_score = decoder["lease"]
        prefiller_client = await runtime.get_client(ServerRole.PREFILL, prefiller_key)
        decoder_client = await runtime.get_client(ServerRole.DECODE, decoder_key)
    except (Exception, asyncio.CancelledError):
        if is_initial_request:
            await runtime.schedule(
                "finish_request", prefiller_key, prefiller_score, decoder_key, decoder_score, True
            )
        else:
            await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)
            if decoder_key is not None:
                await runtime.schedule("release_decoder", decoder_key, decoder_score)
        raise

    logger.info(
        "AX_ROUTE rid=%s pkey=%s start=%d picked=%d returned=%d ready=%d",
        request_tag(request_id),
        request_tag(params["remote_request_id"]),
        _pick_start,
        _pick_end,
        _p_end,
        time.time_ns(),
    )
    logger.debug("Using %s %s", prefiller_client.base_url, decoder_client.base_url)
    return InstanceInfo(
        request_id=request_id,
        prefiller_key=prefiller_key,
        prefiller_score=prefiller_score,
        decoder_key=decoder_key,
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
        prefiller_cached_tokens=prefiller_cached_tokens,
        decoder_hints=hints,
        decoder_ordinal=decoder.get("ordinal", -1),
    )


async def reassign_instances(
    api: str,
    req_data: Any,
    request_length: int,
    previous_instance: InstanceInfo,
    *,
    previous_prefiller_kv_released: bool,
) -> InstanceInfo:
    runtime = get_runtime()
    if not previous_prefiller_kv_released:
        await runtime.schedule(
            "release_prefill_kv", previous_instance.prefiller_key, previous_instance.prefiller_score
        )
    previous_instance.prefill_released = True
    await runtime.schedule("release_decoder", previous_instance.decoder_key, previous_instance.decoder_score)
    previous_instance.decoder_released = True
    return await assign_instances(api, req_data, request_length, is_initial_request=False)


def validate_single_request(body):
    if body.get("model") != "deepseek-v41":
        return "Expected model deepseek-v41"
    if ("prompt" in body) == ("messages" in body):
        return "Supply a single prompt or a single conversation"
    if "prompt" in body:
        prompt = body["prompt"]
        if not (
            isinstance(prompt, str)
            and prompt
            or isinstance(prompt, list)
            and prompt
            and all(type(token) is int and 0 <= token < VOCAB for token in prompt)
        ):
            return "Expected a string or a flat list of token IDs"
    for key in ("n", "best_of"):
        count = body.get(key, 1)
        if type(count) is not int or count != 1:
            return "Expected a single completion"
    if type(body.get("min_tokens", 0)) is not int:
        return "Expected integer min_tokens"
    for key in ("repetition_penalty", "frequency_penalty", "presence_penalty"):
        if key in body and type(body[key]) not in (float, int):
            return "Expected a numeric " + key
    return None


def accuracy_request_error(body):
    if not isinstance(body, dict):
        return "Expected a JSON object"
    reason = sampling_error(body.get) or validate_single_request(body)
    if reason:
        return reason
    limits = [body.get(k) for k in ("max_tokens", "max_completion_tokens") if body.get(k) is not None]
    if not limits or any(type(v) is not int or v < 1 or v != limits[0] for v in limits):
        return "Specify a positive integer max_tokens or max_completion_tokens"
    for name in (
        "tools",
        "tool_choice",
        "guided_json",
        "guided_regex",
        "guided_choice",
        "guided_grammar",
        "guided_decoding_backend",
        "prompt_embeds",
        "multi_modal_data",
        "top_logprobs",
    ):
        if body.get(name) not in (None, [], {}):
            return "Unsupported option " + name
    if body.get("logprobs") is not None and body["logprobs"] is not False:
        return "Unsupported logprobs"
    if body.get("response_format") not in (None, {"type": "text"}):
        return "Only text output is supported"
    if "messages" in body:
        messages = body["messages"]
        if not isinstance(messages, list) or not messages:
            return "Expected messages"
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not all(
                isinstance(part, dict) and part.get("type") == "text" for part in content
            ):
                return "Only text messages are supported"
    return None


class _UpstreamFailure(Exception):
    pass


def _failure(message):
    return {"error": {"message": message, "type": "upstream_error", "code": 502}}


async def _response_frames(source, streaming):
    """Frame bytes before UTF-8 decoding. HTTP chunks can split or join events."""
    buf = bytearray()
    boundary = re.compile(rb"\r?\n\r?\n")
    async for packet in source:
        start = max(0, len(buf) - 3)
        buf.extend(packet)
        if streaming:
            consumed = 0
            for sep in boundary.finditer(buf, start):
                yield bytes(buf[consumed : sep.end()])
                consumed = sep.end()
            if consumed:
                del buf[:consumed]
    if buf:
        if streaming:
            raise _UpstreamFailure("Incomplete event from decode backend")
        yield bytes(buf)


def _event_payload(frame):
    fields = []
    for line in frame.splitlines():
        if line == b"data":
            fields.append(b"")
        elif line.startswith(b"data:"):
            fields.append(line[5:].removeprefix(b" "))
    return b"\n".join(fields) if fields else None


def _empty_recompute(result, choice):
    """Only an explicit zero-token completion can be replayed without a tokenizer."""
    usage = result.get("usage")
    if (
        not isinstance(usage, dict)
        or type(usage.get("completion_tokens")) is not int
        or usage["completion_tokens"]
    ):
        return False
    for part_name in ("message", "delta"):
        part = choice.get(part_name)
        if part is not None and (
            not isinstance(part, dict) or any(value for name, value in part.items() if name != "role")
        ):
            return False
    return not any(
        value
        for name, value in choice.items()
        if name not in ("message", "delta", "index", "stop_reason", "finish_reason")
    )


class _DecodeBody:
    """Own both the pre-read upstream and the scheduler reservation until close."""

    def __init__(self, runtime, info, api, data, size):
        self.runtime, self.info = runtime, info
        self.api, self.data, self.size = api, data, size
        self.streaming = bool(data.get("stream", False))
        self.source = None
        self.frames = self._generate()
        self.pending = None
        self.closing = None
        self.success = False

    async def prepare(self):
        self.pending = await anext(self.frames, None)
        if self.pending is None:
            raise _UpstreamFailure("Empty response from decode backend")

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closing:
            raise StopAsyncIteration
        if self.pending is not None:
            frame, self.pending = self.pending, None
            return frame
        try:
            return await anext(self.frames)
        except (_UpstreamFailure, httpx.RequestError, httpx.HTTPStatusError):
            await self.aclose()
            if not self.streaming:
                raise
            return encode_response_chunk(_failure("Decode stream interrupted"), True) + b"data: [DONE]\n\n"
        except BaseException:
            await self.aclose()
            raise

    async def _close_source(self):
        if self.source is not None:
            source, self.source = self.source, None
            await source.aclose()

    async def _cleanup(self):
        try:
            await self.frames.aclose()
        finally:
            try:
                await self._close_source()
            finally:
                await _finish_instance(self.runtime, self.info, release_prefill_kv=True, success=self.success)

    async def aclose(self):
        if self.closing is None:
            self.closing = asyncio.create_task(self._cleanup())
        await asyncio.shield(self.closing)

    async def _generate(self):
        args = get_global_args()
        for attempt in range(2):
            info = self.info
            client = await self.runtime.get_client(ServerRole.DECODE, info.decoder_key)
            self.source = stream_service_response(
                client,
                self.api,
                self.data,
                request_id=info.request_id,
                max_retries=args.max_retries,
                base_delay=args.retry_delay,
            )
            _frame_begin = time.time_ns()
            seen = failed = done = False
            async for frame in _response_frames(self.source, self.streaming):
                if _frame_begin:
                    logger.info(
                        "AX_FIRST_FRAME rid=%s start=%d now=%d",
                        request_tag(info.request_id),
                        _frame_begin,
                        time.time_ns(),
                    )
                    _frame_begin = 0
                if self.streaming and any(
                    line.startswith(b"event:") and line[6:].strip() == b"error" for line in frame.splitlines()
                ):
                    failed = True
                    yield frame
                    continue
                raw = _event_payload(frame) if self.streaming else frame
                if raw is None:
                    yield frame
                    continue
                if self.streaming and raw.strip() == b"[DONE]":
                    done = True
                    yield frame
                    continue
                try:
                    result = json.loads(raw)
                except (UnicodeError, ValueError):
                    failed = True
                    yield frame
                    continue
                if (
                    not isinstance(result, dict)
                    or "error" in result
                    or result.get("object") == "error"
                    or result.get("type") == "error"
                    or done
                ):
                    failed = True
                    yield frame
                    continue
                choices = result.get("choices")
                if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
                    choice = choices[0]
                    if (
                        choice.get("stop_reason") == "recomputed"
                        or choice.get("finish_reason") == "recomputed"
                    ):
                        if (
                            attempt
                            or seen
                            or failed
                            or self.streaming
                            or not _empty_recompute(result, choice)
                        ):
                            raise _UpstreamFailure(
                                "Cannot replay incomplete generation without exact token history"
                            )
                        await self._close_source()
                        self.info = await reassign_instances(
                            self.api,
                            self.data,
                            self.size,
                            info,
                            previous_prefiller_kv_released=info.prefill_released,
                        )
                        break
                    if (
                        choice.get("finish_reason") in ("error", "abort")
                        or choice.get("stop_reason") in ("error", "abort")
                        or "error" in choice
                        or not any(k in choice for k in ("text", "message", "delta", "finish_reason"))
                    ):
                        failed = True
                        yield frame
                        continue
                    seen = True
                    if not info.prefill_released:
                        await self.runtime.schedule(
                            "release_prefill_kv", info.prefiller_key, info.prefiller_score
                        )
                        info.prefill_released = True
                elif choices != [] or not isinstance(result.get("usage"), dict):
                    failed = True
                    yield frame
                    continue
                if update_cached_tokens_in_chunk(result, info.prefiller_cached_tokens):
                    if self.streaming:
                        # Preserve optional SSE fields (id, retry, event) on usage events.
                        extra = b"".join(
                            line
                            for line in frame.splitlines(keepends=True)
                            if line.strip() and not line.startswith(b"data:") and line.strip() != b"data"
                        )
                        frame = extra + encode_response_chunk(result, True)
                    else:
                        frame = encode_response_chunk(result, False)
                yield frame
            else:
                if self.streaming and seen and not failed and not done:
                    raise _UpstreamFailure("Decode stream ended before DONE")
                self.success = seen and not failed and (not self.streaming or done)
                return


class _ProxyResponse(StreamingResponse):
    async def aclose(self):
        await self.body_iterator.aclose()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.aclose()


async def handle_completions_impl(api: str, request: Request):
    try:
        req_data = await request.json()
        reason = accuracy_request_error(req_data)
    except ValueError:
        reason = "Invalid JSON body"
    if reason:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": reason, "type": "invalid_request_error", "code": 400}},
        )
    data = req_data.copy()
    if "top_p" in data:
        data["top_p"] = max(data["top_p"], 2**-32)
    size = len(await request.body())
    body = None
    try:
        info = await assign_instances(api, data, size, is_initial_request=True)
        body = _DecodeBody(get_runtime(), info, api, data, size)
        await body.prepare()
        media_type = "text/event-stream" if body.streaming else "application/json"
        response = _ProxyResponse(body, media_type=media_type)
        body = None  # Ownership moves to the ASGI response, even before the first iteration.
        return response
    except httpx.HTTPStatusError as exc:
        return Response(
            content=exc.response.content, status_code=exc.response.status_code, media_type="application/json"
        )
    except (_UpstreamFailure, httpx.RequestError) as exc:
        logger.warning(
            "PROXY_502 stage=%s kind=%s", "decode" if body is not None else "prefill", type(exc).__name__
        )
        message = str(exc) if isinstance(exc, _UpstreamFailure) else "Backend request failed"
        return JSONResponse(status_code=502, content=_failure(message))
    finally:
        if body is not None:
            await body.aclose()


async def adjust_instances_impl(adjust_mode: str, request: Request):
    req_data = await request.json()
    instance_type = req_data.get("type", "")
    instances = req_data.get("instances", [])
    if isinstance(instances, str):
        instances = [instances]
    parsed_instances = parse_server_addresses(instances)
    all_msg = (
        f"{adjust_mode} {instance_type} instances: {[f'{host}:{port}' for host, port in parsed_instances]}."
    )

    try:
        role = ServerRole(instance_type)
    except ValueError:
        return {
            "error": (
                f"Instance type {instance_type!r} is not supported. "
                f"Only '{ServerRole.PREFILL.value}' and '{ServerRole.DECODE.value}' are allowed."
            )
        }

    scheduler = get_runtime().scheduler

    if adjust_mode == "add":
        waiting_nodes = scheduler.add_instances(role, parsed_instances)
        if waiting_nodes:
            all_msg = f"Instances {waiting_nodes} are waiting to be added."
    elif adjust_mode == "remove":
        need_waiting = scheduler.remove_instances(role, parsed_instances)
        if need_waiting:
            all_msg = (
                f"Instances {[f'{host}:{port}' for host, port in parsed_instances]} "
                "are isolated and waiting to be removed."
            )

    snapshot = scheduler.get_snapshot()
    return {
        "message": all_msg,
        "current_prefill_instances": [
            f"{server['host']}:{server['port']}" for server in snapshot["prefill_instances"]
        ],
        "current_decode_instances": [
            f"{server['host']}:{server['port']}" for server in snapshot["decode_instances"]
        ],
    }


def parse_server_addresses(instances: list[str]) -> list[tuple[str, int]]:
    return [(host, int(port)) for host, port in (instance.split(":") for instance in instances)]


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await handle_completions_impl("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await handle_completions_impl("/chat/completions", request)


async def handle_models_impl():
    runtime = get_runtime()
    request_id = next_req_id()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    candidates = [(ServerRole.PREFILL, s) for s in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, s) for s in snapshot["decode_instances"]
    ]
    if not candidates:
        return JSONResponse(status_code=503, content={"error": "No available backend instances"})
    failures: list[str] = []
    for role, server in candidates:
        host, port = server["host"], server["port"]
        key = server_key(host, port)
        try:
            client = await runtime.get_client(role, key)
            response = await client.get("/models", headers=auth_headers(request_id), timeout=3.0)
            response.raise_for_status()
            return Response(content=response.content, media_type="application/json")
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("GET /models from %s:%s failed: %s", host, port, exc)
            failures.append(f"{host}:{port}")
    return JSONResponse(
        status_code=503,
        content={
            "error": "All backend instances failed to serve /v1/models",
            "failed": failures,
        },
    )


@app.get("/v1/models")
async def handle_models():
    return await handle_models_impl()


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    params = dict(request.query_params)
    runtime = get_runtime()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    backend_instances = [(ServerRole.PREFILL, server) for server in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, server) for server in snapshot["decode_instances"]
    ]
    failures: list[str] = []
    for role, server in backend_instances:
        base_url = build_server_url(server["host"], server["port"])
        try:
            client = await runtime.get_client(role, server_key(server["host"], server["port"]))
            resp = await client.post(f"{base_url}/reset_prefix_cache", params=params)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", base_url, e)
            failures.append(base_url)
    if failures:
        return JSONResponse(status_code=500, content={"failed": failures})
    return Response(status_code=200)


@app.get("/healthcheck")
async def healthcheck():
    return get_runtime().scheduler.healthcheck()


@app.post("/instances/add")
async def handle_add_instances(request: Request):
    return await adjust_instances_impl("add", request)


@app.post("/instances/remove")
async def handle_remove_instances(request: Request):
    return await adjust_instances_impl("remove", request)


if __name__ == "__main__":
    global_args = parse_args()
    setup_logging(global_args.log_level)
    bootstrap_parent_process(global_args)
    import uvicorn

    module_name = Path(__file__).stem
    try:
        uvicorn.run(
            f"{module_name}:create_app",
            host=global_args.host,
            port=global_args.port,
            workers=global_args.workers,
            timeout_keep_alive=global_args.timeout_keep_alive,
            factory=True,
            app_dir=str(Path(__file__).resolve().parent),
        )
    finally:
        cleanup_manager_config(global_args.port)
