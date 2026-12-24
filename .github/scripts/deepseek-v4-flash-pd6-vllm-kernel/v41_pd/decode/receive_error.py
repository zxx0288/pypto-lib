# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind a failed D pull to its exact local allocation, inside the D process group."""

from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class Pull:
    request_id: str
    remote_request_id: str
    groups: tuple

    @classmethod
    def capture(cls, rid, remote, groups):
        return cls(rid, remote, tuple(tuple(g) for g in groups))


@dataclass(frozen=True)
class FailedPulls:
    entries: tuple[Pull, ...]

    def aggregate(self, other):
        # Only TP1 PP1 is authorized by the adapter.
        raise RuntimeError("Unexpected aggregation of D receive errors")


class FailureJournal:
    """Only authorize receipts from the primary, asynchronous Mooncake reader.

    Polling completion and polling invalid IDs are separate native operations.
    Record the failed pull at its source, before the tracker posts completion.
    Leave unrelated errors on the original fail-closed Worker path.
    """

    def __init__(self, receiver, store, metadata_cls):
        self.metadata_cls = metadata_cls
        self.pending = {}
        self.drained = {}
        self.lock = Lock()
        self.current = ContextVar("d_pull", default=None)
        self.untrusted = False
        handle = receiver._handle_request
        mark = receiver._mark_failed_recv_request
        drain = receiver.get_and_clear_invalid_block_ids
        store_errors = store.get_block_ids_with_load_errors

        def context(req_meta):
            token = self.current.set(req_meta)
            try:
                return handle(req_meta)
            finally:
                self.current.reset(token)

        def failed(request_id, local_block_ids):
            with self.lock:
                result = mark(request_id, local_block_ids)
                meta = self.current.get()
                if (
                    not meta
                    or request_id != meta.get("request_id")
                    or local_block_ids is not meta.get("local_block_ids")
                    or len(local_block_ids) != 4
                    or not all(local_block_ids)
                    or not meta.get("remote_request_id")
                ):
                    self.untrusted = True
                    return result
                pull = Pull.capture(request_id, meta["remote_request_id"], local_block_ids)
                if self.pending.setdefault(request_id, pull) != pull:
                    self.untrusted = True
                return result

        def collect():
            with self.lock:
                ids = drain()
                if ids:
                    key = frozenset(ids)
                    if key in self.drained:
                        self.untrusted = True
                    self.drained[key] = FailedPulls(tuple(self.pending.values()))
                    self.pending.clear()
                return ids

        def check_store():
            ids = store_errors()
            if ids:
                with self.lock:
                    self.untrusted = True
            return ids

        receiver._handle_request = context
        receiver._mark_failed_recv_request = failed
        receiver.get_and_clear_invalid_block_ids = collect
        store.get_block_ids_with_load_errors = check_store

    def attach(self, receipt):
        ids = frozenset(receipt.invalid_block_ids)
        with self.lock:
            proof = self.drained.pop(ids, None)
            if self.untrusted or not proof or not proof.entries:
                return False
        if {b for p in proof.entries for b in p.groups[0]} != ids:
            return False
        # Preserve the second connector's native worker metadata. Mooncake's
        # first slot is unused in the pinned runtime; never overwrite it.
        meta = getattr(receipt, "kv_connector_worker_meta", None)
        if meta is not None and (
            not isinstance(meta, self.metadata_cls) or len(meta.metadata) != 2 or meta.metadata[0] is not None
        ):
            return False
        receipt.kv_connector_worker_meta = self.metadata_cls(
            metadata=(proof, meta.metadata[1] if meta is not None else None)
        )
        return True


def register_before_enqueue(worker):
    """D only. A queue consumer can complete even before put() returns."""
    if worker.kv_role != "kv_consumer" or worker.kv_send_thread is not None:
        raise RuntimeError("Expected a receive-only D worker")
    tracker = worker.kv_recv_thread.task_tracker
    start = worker.start_load_kv

    def load(metadata):
        ids = metadata.reqs_in_batch
        if not metadata.requests:
            return start(metadata)
        if not metadata.requests.keys() <= ids:
            raise RuntimeError("Unregistered D receive")
        # Keep the native per-pull counts and queue logic. Disable just the
        # trailing registration loop in this private metadata copy. Otherwise
        # a fast completion could put an already finished ID back in flight.
        batch = copy(metadata)
        batch.reqs_in_batch = set()
        with tracker.done_task_lock:
            for rid in ids:
                tracker.add_req_to_process(rid)
        return start(batch)

    worker.start_load_kv = load


def install_failure_journal():
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorWorkerMetadata

    primary, store = get_kv_transfer_group()._connectors
    if (
        primary._kv_transfer_config.kv_connector != "MooncakeHybridConnector"
        or store._kv_transfer_config.kv_connector != "AscendStoreConnector"
    ):
        raise RuntimeError("Unexpected D connector order")
    register_before_enqueue(primary.connector_worker)
    return FailureJournal(primary.connector_worker.kv_recv_thread, store, MultiKVConnectorWorkerMetadata)


def evidence(output):
    meta = getattr(output, "kv_connector_worker_meta", None)
    slots = getattr(meta, "metadata", ())
    if len(slots) == 2 and isinstance(slots[0], FailedPulls):
        return slots[0].entries
    return ()
