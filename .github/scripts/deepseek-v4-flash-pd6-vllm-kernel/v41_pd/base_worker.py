# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared vLLM lifecycle and structured, request-ID-free logging."""

import json
import logging
from functools import lru_cache

import torch
from vllm_ascend.worker.worker import NPUWorker

from .config import check_config
from .experiments import report
from .handoff import request_tag
from .source import verify, worker_identity

log = logging.getLogger("v41_pd")


tag = lru_cache(maxsize=256)(request_tag)


def audit(event, **fields):
    log.info("V41_PD %s", json.dumps(dict(event=event, **fields), separators=(",", ":")))


class BaseWorker(NPUWorker):
    decode = False

    def init_device(self):
        from vllm_ascend.ascend_config import get_ascend_config

        check_config(self.vllm_config, self.decode, get_ascend_config())
        identity = verify(self.decode)
        report("decode" if self.decode else "prefill", phase="worker",
               rank=self.vllm_config.parallel_config.data_parallel_rank,
               manifest_sha256=identity["tree_sha256"], vllm=identity["vllm"],
               ascend=identity["ascend"], scheduler_sha256=identity["scheduler_sha256"])
        ret = super().init_device()
        identity = worker_identity(NPUWorker, type(self.model_runner), self.decode)
        audit(
            "startup",
            dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
            worker=type(self).__name__,
            engram=False,
            k=5,
            runner=type(self.model_runner).__module__,
            **identity,
        )
        return ret

    def initialize_from_config(self, kv_cache_config):
        result = super().initialize_from_config(kv_cache_config)
        if self.decode:
            from .decode.receive_error import install_failure_journal
            from .decode.transport_stats import install_transport_stats

            install_transport_stats(self.vllm_config.parallel_config.data_parallel_rank, audit)
            self._d_failures = install_failure_journal()
        audit(
            "kv_ready",
            dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
            blocks=kv_cache_config.num_blocks,
            groups=len(kv_cache_config.kv_cache_groups),
            allocated=torch.npu.memory_allocated(),
            peak_allocated=torch.npu.max_memory_allocated(),
            reserved=torch.npu.memory_reserved(),
            free=torch.npu.mem_get_info()[0],
        )
        return result
