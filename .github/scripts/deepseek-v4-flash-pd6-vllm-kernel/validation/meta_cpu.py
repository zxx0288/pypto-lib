# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Execute the pinned DSL metadata bodies as scalar CPU code. No neural ops."""

import ast
import hashlib
import json
import operator
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

M = Path(os.environ["PD_MODEL"])


def view(off, shape):
    return tuple(slice(a, a + b) for a, b in zip(off, shape, strict=True))


def load(t, off, shape, valid=None):
    return t[view(off, valid or shape)].copy()


def store(x, off, t):
    t[view(off, x.shape)] = x


def full(shape, dtype, value):
    return np.full(shape, value, dtype)


def put(t, pos, x):
    t[tuple(pos)] = x


def allocate(shape, dtype):
    return np.zeros(shape, dtype)


def get(t, pos):
    return t[tuple(pos)].item()


def cast(x, dtype):
    return dtype(x).item()


def spmd(n, **kwargs):
    return range(n)


tile = NS(read=get, write=put, full=full, create=allocate, get_block_num=lambda: 1, get_block_idx=lambda: 0)
pl = NS(
    tile=tile,
    system=NS(available_aiv_count=lambda: 1),
    tensor=NS(dim=lambda a, b: a.shape[b]),
    INT32=np.int32,
    INT64=np.int64,
    INT8=np.int8,
    INDEX=np.int64,
    FP32=np.float32,
    spmd=spmd,
    range=range,
    unroll=range,
    load=load,
    store=store,
    read=get,
    write=put,
    cast=cast,
    create_tensor=allocate,
    reshape=np.reshape,
    full=full,
    min=min,
    max=max,
    add=operator.add,
    mul=operator.mul,
    sub=operator.sub,
    arange=lambda start, shape, dtype: np.arange(start, start + np.prod(shape), dtype=dtype).reshape(shape),
    cmp=lambda a, b, cmp_type: {5: operator.ge, 2: operator.lt}[cmp_type](a, b).astype(np.int32),
    set_validshape=lambda t, *shape: t[view([0] * len(shape), shape)],
)


def pack_x_hc(ids, weight, out, n, **kw):
    out[:] = ids


ROWS = DECODE_SEQ = STATE_TOKEN_WIDTH = 6
DECODE_BATCH = 10
TARGET_ROWS = 60
PADDED_ROWS = 64
DSPARK_QUERY_WIDTH = 5
DSPARK_DRAFT_LAYERS = 3
BLOCK_SIZE = WINDOW = 128
C2A_STORAGE_ROWS = 64
HC_MULT = 4
SAMPLED_IDS_PAD = 8
PACK_X_HC_TILE = 1
PREPARE_STARTS = 11
REQUEST_TILE = 16
ROPE_HALF = 2
COMPACT_REQUEST_TILE = 8
COMPACT_ROW_TILE = 64


class Lower(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func).endswith(".bind_dynamic"):
            return None
        return self.generic_visit(node)

    def visit_With(self, node):
        # Sequential execution of all prepare_read_rows tile workers.
        assert ast.unparse(node.items[0].context_expr.func) == "pl.spmd"
        assert ast.unparse(node.body[0]) == "worker = pl.tile.get_block_idx()"
        return ast.For(ast.Name("worker", ast.Store()), node.items[0].context_expr, node.body[1:], [])


def source(name):
    return ast.parse((M / name).read_text())


for file, names in [
    ("decode_metadata.py", ("decode_prepare", "decode_accept")),
    ("sample.py", ("prepare_read_rows",)),
]:
    for node in source(file).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).startswith("STATE_"):
            exec(ast.unparse(node), globals())
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            for arg in node.args.args:
                arg.annotation = None
            node.returns = None
            exec(
                compile(
                    ast.fix_missing_locations(ast.Module(body=[Lower().visit(node)], type_ignores=[])),
                    file,
                    "exec",
                ),
                globals(),
            )
decode_prepare = globals()["decode_prepare"]
decode_accept = globals()["decode_accept"]
prepare_read_rows = globals()["prepare_read_rows"]
# Extract both actual nested owner guards. Emulate matching lanes on the host.
nodes = [
    n
    for n in ast.walk(source("dspark_drafter.py"))
    if isinstance(n, ast.If) and "mk_valid == 1" in ast.unparse(n.test)
]
assert len(nodes) == 1 and ast.unparse(nodes[0].body[0].test) == "mk_count == 0"
guard = compile(
    ast.parse(ast.unparse(nodes[0].test) + " and " + ast.unparse(nodes[0].body[0].test), mode="eval"),
    "owner",
    "eval",
)


def ints(*shape):
    return np.zeros(shape, np.int32)


def run(slots, gens, tokens, meta, windows, c2, c1, draft, limit, accept=1):
    owners = ints(10) - 1
    submitted = int((slots >= 0).sum())
    for row, slot in enumerate(slots[:submitted]):
        valid, gen, pos, _, count, stop = map(int, meta[slot, :6])
        if gen == gens[row] and eval(
            guard, globals(), dict(mk_valid=valid, mk_pos=pos, mk_limit=stop, mk_count=count, rope_rows=limit)
        ):
            owners[slot] = row
    widths = ints(10)
    positions, rids, win, c2slot, c1slot, logits, ids = [ints(64) for _ in range(7)]
    proposals = ints(60, 8)
    samples = ints(60)
    drafts = np.arange(60, 110, dtype=np.int32).reshape(10, 5)
    decode_prepare(
        slots,
        gens,
        tokens,
        meta,
        drafts,
        owners,
        ints(10),
        widths,
        None,
        windows,
        c2,
        c1,
        ids,
        ints(64, 4),
        positions,
        rids,
        win,
        ints(64, 128),
        c2slot,
        c1slot,
        ints(11),
        logits,
        proposals,
        samples,
        submitted,
    )
    reads, verify, rowmap = prepare_read_rows(proposals, widths, ints(60), ints(60), ints(60))
    decisions = ints(60, 8)
    # Stand-ins only for logits and the sampler's actual accept/reject decisions.
    decisions[:, 0] = np.arange(60) + 42
    for row in range(submitted):
        decisions[6 * row : 6 * row + accept - 1, 1] = 1
    accepted = ints(10, 6)
    counts = ints(10)
    context = ints(3, 60)
    decode_accept(
        slots,
        gens,
        widths,
        decisions,
        tokens,
        meta,
        accepted,
        counts,
        ints(10),
        ints(10),
        ints(10),
        ints(10),
        ints(64, 1),
        draft,
        np.zeros((limit, 4), np.float32),
        context,
        ints(60, 2),
        ints(60, 2),
        ints(50, 2),
        ints(50, 2),
        ints(10),
    )
    return NS(**locals())


def check():
    results = []
    for length in (1, 2, 7, 8, 9, 127, 128, 129, 255, 256, 257, 131071, 131072, 131073, 1048575):
        for slot in [0, 4]:
            limit = 1048576
            slots = ints(10) - 1
            slots[:2] = [slot, 2]
            gens = ints(10) + 5
            tok = ints(10, 6)
            meta = ints(10, 16)
            tok[slot, 0], tok[2, 0] = 91, 89
            meta[slot, :6] = [1, 5, length - 1, length - 1, -1, limit]
            meta[2, :6] = [1, 5, 257, 257, 0, limit]
            win = np.arange(30).reshape(10, 3)
            table = np.arange(81920).reshape(10, 8192)
            args = (slots, gens, tok, meta, win, table, table, np.stack([win] * 3), limit)
            x = run(*args, accept=4)
            assert x.widths.tolist() == [1, 6] + [0] * 8 and x.owners[slot] == -1
            assert x.samples[:7].tolist() == [length, 0, 0, 0, 0, 0, 258]
            assert x.ids[:7].tolist() == [91, 0, 0, 0, 0, 0, 89]
            assert x.positions[:7].tolist() == [length - 1] + [-1] * 5 + [257]
            assert x.c1slot[0] == length - 1 and x.c2slot[0] == (length // 2 - 1 if length % 2 == 0 else -1)
            assert x.win[0] == (length - 1) % 384
            for v in (x.win, x.c1slot, x.c2slot, x.logits, x.rids):
                assert all(v[1:6] == -1)
            assert x.verify[:12].tolist() == [0] * 6 + [1] * 5 + [0] and not x.reads[:6].any()
            assert x.counts.tolist() == [1, 4] + [0] * 8 and tok[slot, 0] == 42
            assert meta[slot, 2:5].tolist() == [length, length, 0] and meta[2, 2] == 261
            assert (x.context[:, 0] == ((length - 1) % 384 if length + 5 < limit else -1)).all()
            y = run(*args)
            assert y.widths[0] == (6 if length + 5 < limit else 1)
            assert y.ids[0] == 42 and y.positions[0] == length
            results.append(
                dict(length=length, slot=slot, widths=x.widths[:2].tolist(), next=int(y.widths[0]))
            )
    Path("meta.json").write_text(
        json.dumps(
            dict(
                cases=results,
                files={
                    f: hashlib.sha256((M / f).read_bytes()).hexdigest()
                    for f in ["decode_metadata.py", "dspark_drafter.py", "sample.py"]
                },
            ),
            indent=2,
        )
    )
    print("PASS", len(results), "first + K5 metadata cases, CPU only")


if __name__ == "__main__":
    check()
