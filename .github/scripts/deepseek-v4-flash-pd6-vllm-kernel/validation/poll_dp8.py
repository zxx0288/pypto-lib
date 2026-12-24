# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise DP8 agreement on loopback CPU ranks with uneven request arrivals."""

import json
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dspark_kernel
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cpu_fixture import Routing
from first_tests import schedule, simulate

from v41_pd.config import CAPACITY

WORLD = 8
BAD = 5


def run(rank, path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, world_size=WORLD, rank=rank, timeout=timedelta(seconds=100)
    )
    ctx = Routing()
    Routing.setUpClass()
    vote = dspark_kernel.rank_local_stage
    ctx.setUp()
    w = ctx.w
    w.group = dist.group.WORLD
    w.online.rank = rank
    tracker = ctx.state.routes
    ctx.calls = []
    w.online.kernel.submit = lambda v: simulate(ctx, v)
    w.online.capture = True
    w.online.graphs = {
        n: SimpleNamespace(replay=lambda: simulate(ctx, ctx.state.values)) for n in range(CAPACITY + 1)
    }
    reductions = []
    real_reduce = dist.all_reduce

    def measured(t, *a, **kw):
        reductions.append((kw.get("group") is w.group, t.numel()))
        return real_reduce(t, *a, **kw)

    dist.all_reduce = measured
    sizes = []

    def wave(arrivals, cached, retired=()):
        new = [ctx.new(rid, length, limit=48) for rid, length in arrivals]
        for r in new:
            r.sampling_params.ignore_eos = True
        if not (new or cached):
            assert not retired
            w.execute_dummy_batch()
            assert w.pending is None
        else:
            batch = schedule(new, cached=cached, finished=retired)
            batch.scheduled_cached_reqs.num_computed_tokens = [
                int(ctx.state.values["state_meta"][w.ledger.live[k].slot, 2]) for k in cached
            ]
            w.execute_model(batch)
            result = w.sample_tokens(None)
            if hasattr(result, "get_output"):
                result = result.get_output()
            assert result.req_ids == [row.req_id for row in new] + list(cached)
            assert result.sampled_token_ids == [[42]] * len(new) + [[55]] * len(cached)
        if w._flight is not None and not new and not cached:
            w._flight.result(timeout=20)
        assert not tracker.reads
        assert len(ctx.calls) == len(sizes) + 1
        assert ctx.calls[-1] == [1] * len(new) + [6] * len(cached)
        sizes.append(len(cached))

    try:
        with patch("dspark_kernel.rank_local_stage", vote):
            w._start_pipeline(w.group, lambda: None)
            from threading import Event

            wait = Event()
            blocked = Event()
            prev = w.online.slots[0].done.synchronize

            def hold():
                blocked.set()
                assert wait.wait(15), "connector blocked a dummy readback"

            if not rank:
                w.online.slots[0].done.synchronize = hold
            replay = w.online.graphs[0].replay
            try:
                w.execute_dummy_batch()
                if not rank:
                    assert blocked.wait(8)
                    w.execute_model(schedule())
                    assert not w._flight.done() and tracker.reads

                    def release():
                        replay()
                        wait.set()

                    w.online.graphs[0].replay = release
                w.execute_dummy_batch()
                w._drain()
                assert not tracker.reads
                assert reductions.count((True, 1)) == 4 and reductions.count((False, 1)) == 2
                reductions.clear()
                ctx.calls.clear()
            finally:
                wait.set()
                w.online.graphs[0].replay = replay
                w.online.slots[0].done.synchronize = prev
            count = CAPACITY if rank == 5 else rank % 6
            ids = [f"{rank}-{i}" for i in range(count)]
            wave(list(zip(ids, (127, 128, 255, 256, 385, 129, 257, 383))), [])
            wave([], ids)
            # One idle peer starts receiving work while two busy peers retire
            # the first request and replace its slot. Rank 0 remains idle.
            new, retired = [], []
            if rank in (2, 5):
                if rank == 5:
                    last = next(rid for rid in ids if w.ledger.live[rid].slot == CAPACITY - 1)
                    ids.remove(last)
                    retired = [last]
                else:
                    retired = [ids.pop(0)]
                new = [(f"next-{rank}", 382)]
            elif rank == 6:
                new = [("late-0", 129), ("late-1", 256), ("late-2", 384)]
            wave(new, ids[::-1], retired)
            assert not w.phase
            if rank == 5:
                assert w.ledger.live["next-5"].slot == CAPACITY - 1
            ids += [name for name, _ in new]
            for i in range(12):
                if i % 3 == 1:
                    ids = ids[1:] + ids[:1]
                wave([], ids)
            assert not w.phase
            w._drain()
            assert len(tracker.live) == len(ids) and not tracker.pending
            assert reductions.count((True, 1)) == 2 * len(sizes), reductions
            assert reductions.count((False, 1)) == len(sizes), reductions
            good = list(ctx.calls)
            ctx.submit_failed = rank == BAD
            try:
                wave([], ids)
            except RuntimeError as exc:
                assert f"rank {BAD}" in str(exc) and "partial submission" in str(exc), str(exc)
            else:
                raise AssertionError("Missing peer fault")
            assert tracker.failed and len(tracker.reads) == 1
            assert w.pending is None and w._flight is None
            before = set(tracker.live)
            ctx.fail_sync = True
            try:
                tracker.close(ctx.wait)
            except RuntimeError as exc:
                assert "sync failed" in str(exc)
            else:
                raise AssertionError("Missing failed drain")
            assert set(tracker.live) == before and tracker.reads
            ctx.fail_sync = False
            tracker.close(ctx.wait)
            assert not tracker.reads and not tracker.live and not tracker.pending
            assert "torch_npu" not in sys.modules
            record = dict(
                rank=rank,
                successful_steps=len(sizes),
                rows=sizes,
                held=len(before),
                effective_widths=good,
                native_calls=w.phase,
                reductions=reductions[: 3 * len(sizes)],
                failed_rank=BAD,
                released=True,
                torch_npu=False,
            )
            rows = [None] * WORLD
            dist.all_gather_object(rows, record)
            if rank == 0:
                assert set(x["rows"][1] for x in rows) == set(range(5)) | {CAPACITY}
                Path("mixed.json").write_text(json.dumps(rows, indent=2) + "\n")
                print("PASS DP8 CPU", f"D{CAPACITY}", len(sizes), "steps per rank, all drained")
    finally:
        w._close_pipeline()
        ctx.doCleanups()
        dist.destroy_process_group()


if __name__ == "__main__":
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "-1"
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        mp.spawn(run, args=(str(Path(tmp) / "group"),), nprocs=WORLD, join=True)
