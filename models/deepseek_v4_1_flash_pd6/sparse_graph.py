# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path
import pypto.language as pl
from config import B_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, TABLE_DYN, T_DYN
from lightning_indexer import (
    LI_INCLUDES, WORKERS, REINDEX_FIRST, REINDEX_REUSE, REINDEX_SELECT,
    _sparse_reindex_score_reuse, _deepseek_reindex_select,
    alloc_sparse_reindex_plan, prepare_sparse_reindex_plan,
)

FIRST = Path(__file__).resolve().with_name("first.cpp")
NATIVE = pl.dynamic("NATIVE")
@pl.jit.extern(core_type="mixed", aic_source=FIRST, aiv_source=FIRST,
               dual_aiv_dispatch=True, include_dirs=LI_INCLUDES)
def _sparse_reindex_score_first(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    raw: pl.Tensor,
    lookup: pl.Tensor,
    compact: pl.Out[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def score_sparse_reindex(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    raw: pl.Tensor,
    lookup: pl.Tensor,
    compact: pl.Tensor,
    output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    is_first: pl.constexpr,
):
    """Score candidate pool using compacted NZ KV cache and select exact Top-512 physical rows."""
    tokens = pl.tensor.dim(query, 0)
    pool_cap = pl.tensor.dim(pool_ids, 1)
    page_rows = pl.cast(pl.tensor.dim(key, 1), pl.INT64)
    active_rows = pl.cast(active, pl.INT64)
    mixed_workers = pl.max(
        1,
        pl.min(
            WORKERS,
            pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2),
        ),
    )
    logits_cols = (pool_cap * 8 + 127) // 128 * 128
    logits = pl.create_tensor([tokens, logits_cols], dtype=pl.BF16)
    if is_first:
        with pl.spmd(mixed_workers, name_hint="sparse_reindex_score_first"):
            _sparse_reindex_score_first(
                query, query_scale, weights, key, key_scale,
                phys_starts, mapping, kv_splits, raw, lookup, compact, logits, active_rows, REINDEX_FIRST,
            )
    else:
        with pl.spmd(mixed_workers, name_hint="sparse_reindex_score_reuse"):
            _sparse_reindex_score_reuse(
                query, query_scale, weights, key, key_scale,
                phys_starts, mapping, kv_splits, compact, logits, active_rows, REINDEX_REUSE,
            )
    select_workers = pl.max(1, pl.min(tokens, pl.system.available_aiv_count()))
    with pl.spmd(select_workers, name_hint="deepseek_reindex_select"):
        _deepseek_reindex_select(
            logits, lengths, table, request_ids, pool_ids, pool_counts,
            output, REINDEX_SELECT, active_rows, page_rows,
        )




@pl.jit
def sparse_verify(
    query: pl.Tensor[[T_DYN, 2048], pl.UINT8],
    scales: pl.Tensor[[T_DYN, 128], pl.FP8E8M0],
    weights: pl.Tensor[[T_DYN, 32], pl.BF16],
    key: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, 64], pl.UINT8],
    scale: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, 4], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    req: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    counts: pl.Tensor[[T_DYN], pl.INT32],
    raw: pl.Tensor[[NATIVE, 58368], pl.UINT8],
    lookup: pl.Tensor[[INDEX_BLOCKS_DYN], pl.INT32],
    out: pl.InOut[pl.Tensor[[T_DYN, 512], pl.INT32]],
    reused: pl.InOut[pl.Tensor[[T_DYN, 512], pl.INT32]],
    active: pl.Scalar[pl.INT32],
):
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    raw.bind_dynamic(0, NATIVE)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    tokens = pl.tensor.dim(query, 0)
    cap = pl.tensor.dim(ids, 1)
    clean, sizes, phys, mapping, splits, compact = alloc_sparse_reindex_plan(tokens, cap)
    prepare_sparse_reindex_plan(ids, counts, lengths, req, table, key, clean, sizes, phys, mapping, splits, active)
    score_sparse_reindex(query, scales, weights, key, scale, table, req, lengths, clean, sizes,
                         phys, mapping, splits, raw, lookup, compact, out, active, True)
    score_sparse_reindex(query, scales, weights, key, scale, table, req, lengths, clean, sizes,
                         phys, mapping, splits, raw, lookup, compact, reused, active, False)
