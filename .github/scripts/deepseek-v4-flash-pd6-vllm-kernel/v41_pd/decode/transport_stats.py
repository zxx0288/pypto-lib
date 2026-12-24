# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe the D worker's synchronous Mooncake reads in this process.

Each transport_read describes one engine invocation. Bytes count the supplied
lengths, including repeated reads. On failure the transferred prefix is unknown.
Each transport_pull describes one connector transfer method, which may perform
zero or multiple reads. Final request validity is reported by the KV receipt.
"""

from contextlib import suppress
from contextvars import ContextVar
from functools import wraps
from itertools import count
from time import perf_counter_ns

from ..handoff import request_tag


def _tag(request_id):
    return request_tag(request_id) if request_id else None


class _ReadObserver:
    """An instance-local view. The same engine can also serve AscendStore."""

    def __init__(self, engine, rank, audit, prefill_pp_size):
        self._engine = engine
        self._rank = rank
        self._audit = audit
        self._prefill_pp_size = prefill_pp_size
        self._serial = count(1)
        self._batches = ContextVar("mooncake_pull_batches", default=None)

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def batch_transfer_sync_read(self, *args, **kwargs):
        batches = self._batches.get()
        if batches is None:
            return self._engine.batch_transfer_sync_read(*args, **kwargs)

        # Mooncake supplies a materialized length_list, in bytes, as argument 4.
        segments = size = None
        with suppress(Exception):
            lengths = args[3] if len(args) > 3 else kwargs["length_list"]
            if isinstance(lengths, (list, tuple)):
                segments, size = len(lengths), int(sum(lengths))
        rc = error = None
        start = perf_counter_ns()
        try:
            rc = self._engine.batch_transfer_sync_read(*args, **kwargs)
            return rc
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            with suppress(Exception):
                elapsed = perf_counter_ns() - start
                status = "exception" if error else "unknown"
                if type(rc) is int:
                    status = "negative" if rc < 0 else "ok"
                batches.append(
                    dict(
                        batch=len(batches) + 1,
                        segments=segments,
                        bytes=size,
                        completed_bytes=size if status == "ok" else None,
                        elapsed_us=elapsed / 1000,
                        status=status,
                        error=error,
                        ret=rc if type(rc) is int else None,
                    )
                )

    def wrap(self, transfer):
        @wraps(transfer)
        def observed(req_meta):
            batches = []
            pull = next(self._serial)
            token = self._batches.set(batches)
            error = None
            start = perf_counter_ns()
            try:
                return transfer(req_meta)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                self._batches.reset(token)
                # Emit outside the connector's own read timer. An audit failure
                # must not turn a completed read into a failed or retried pull.
                with suppress(Exception):
                    elapsed = perf_counter_ns() - start
                    common = dict(
                        rank=self._rank,
                        pull=pull,
                        key=_tag(req_meta.get("request_id")),
                        remote_key=_tag(req_meta.get("remote_request_id")),
                        prefill_pp_size=self._prefill_pp_size,
                        tp_num_need_pulls=req_meta.get("tp_num_need_pulls"),
                        offset=req_meta.get("offset"),
                    )
                    for batch in batches:
                        with suppress(Exception):
                            self._audit("transport_read", **common, **batch)
                    status = "exception" if error else ("returned" if batches else "no_read")
                    self._audit(
                        "transport_pull",
                        **common,
                        batches=len(batches),
                        elapsed_us=elapsed / 1000,
                        status=status,
                        error=error,
                    )

        return observed


def install_transport_stats(rank, audit, *, connector=None):
    """Call once after register_kv_caches, before dispatching D-side requests."""
    if connector is None:
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        connector = get_kv_transfer_group()
    children = getattr(connector, "_connectors", (connector,))
    primary = children[0] if children else None
    config = getattr(primary, "_kv_transfer_config", None)
    worker = getattr(primary, "connector_worker", None)
    if (
        getattr(config, "kv_connector", None) != "MooncakeHybridConnector"
        or getattr(worker, "kv_role", None) != "kv_consumer"
    ):
        raise RuntimeError("Expected a primary MooncakeHybridConnector consumer")
    receiver = getattr(worker, "kv_recv_thread", None)
    engine = getattr(receiver, "engine", None)
    if not callable(getattr(engine, "batch_transfer_sync_read", None)) or not callable(audit):
        raise RuntimeError("Expected a registered Mooncake receiver and audit sink")
    if isinstance(engine, _ReadObserver):
        if engine._rank != rank or engine._audit != audit:
            raise RuntimeError("Mooncake receiver already observed by another worker")
        return
    name = "_transfer_kv_cache_all_groups" if receiver.use_hybrid else "_transfer_kv_cache"
    transfer = getattr(receiver, name, None)
    if not callable(transfer):
        raise RuntimeError("Unsupported Mooncake receiver transfer method")
    observer = _ReadObserver(engine, rank, audit, getattr(receiver, "_prefill_pp_size", None))
    setattr(receiver, name, observer.wrap(transfer))
    receiver.engine = observer
