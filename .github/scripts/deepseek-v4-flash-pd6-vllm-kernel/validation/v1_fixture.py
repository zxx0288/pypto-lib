# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Use vLLM 0.27.1 dataclasses from the deployment source without device imports."""

import ast
import hashlib
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace as NS

from v41_pd.source import load_manifest

source_root = Path(os.environ["V1_CPU_ROOT"])
scope = dict(dataclass=dataclass, field=field, cached_property=cached_property, __name__=__name__)
manifest, _ = load_manifest(decode=True)
for path in ("v1/core/sched/scheduler.py", "v1/core/sched/output.py", "v1/outputs.py"):
    digest = manifest["core"][path]
    content = (source_root / path).read_bytes()
    assert hashlib.sha256(content).hexdigest() == digest
    for node in ast.parse(content).body:
        if isinstance(node, ast.ClassDef) and node.name in (
            "NewRequestData",
            "SchedulerOutput",
            "CachedRequestData",
            "ScheduledEncoderInputStats",
            "ModelRunnerOutput",
            "KVConnectorOutput",
        ):
            exec("from __future__ import annotations\n" + ast.unparse(node), scope)

NewRequestData = scope["NewRequestData"]
SchedulerOutput = scope["SchedulerOutput"]
CachedRequestData = scope["CachedRequestData"]
ModelRunnerOutput = scope["ModelRunnerOutput"]
KVConnectorOutput = scope["KVConnectorOutput"]


def request(rid, limit=32):
    return NewRequestData(
        req_id=rid,
        prompt_token_ids=[9],
        mm_features=[],
        sampling_params=NS(temperature=0, max_tokens=limit),
        pooling_params=None,
        block_ids=(),
        num_computed_tokens=0,
        lora_request=None,
    )


def schedule(new=(), cached=(), finished=(), preempted=(), width=6):
    batch = SchedulerOutput.make_empty()
    batch.scheduled_new_reqs = list(new)
    n = len(cached)
    batch.scheduled_cached_reqs = CachedRequestData(list(cached), set(), [], {}, [None] * n, [3] * n, [1] * n)
    sizes = {r.req_id: len(r.prompt_token_ids) - r.num_computed_tokens for r in new} | {
        rid: width for rid in cached
    }
    batch.num_scheduled_tokens = sizes
    batch.total_num_scheduled_tokens = sum(sizes.values())
    batch.scheduled_spec_decode_tokens = {rid: [-1] * (width - 1) for rid in cached}
    batch.finished_req_ids = set(finished)
    batch.preempted_req_ids = set(preempted)
    batch.kv_connector_metadata = object()
    return batch
