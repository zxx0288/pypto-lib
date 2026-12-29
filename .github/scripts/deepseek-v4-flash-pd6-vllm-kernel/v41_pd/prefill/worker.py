# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native Prefill with explicit EP placement, optional operator priming and routing capture."""

import hashlib
import json
import logging
import os
import time
from pathlib import Path

from ..experiments import settings
from ..base_worker import BaseWorker, audit, tag
from . import warmup

log = logging.getLogger("v41_pd.prefill")


class PrefillWorker(BaseWorker):
    decode = False
    capture = None

    def load_model(self):
        parallel = self.vllm_config.parallel_config
        rank = parallel.data_parallel_rank
        placement = os.getenv("PYPTO_VLLM_PLACEMENT")
        if placement:
            from vllm_ascend.ascend_config import get_ascend_config
            from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41ForCausalLM

            from .placement import during_load, install, inverses

            if get_ascend_config().enable_force_eplb or parallel.enable_eplb:
                raise RuntimeError("Static placement requires unmodified logical routing")
            payload = Path(placement).read_bytes()
            plan = inverses(json.loads(payload))
            with during_load(AscendDeepseekV41ForCausalLM, parallel, plan):
                result = super().load_model()
            install(self.model_runner.get_model(), plan, rank)
            log.info(
                "V41_PLACEMENT dp_rank=%d layers=%s sha256=%s",
                rank,
                sorted(plan),
                hashlib.sha256(payload).hexdigest(),
            )
            return result
        result = super().load_model()
        target = os.getenv("PYPTO_VLLM_CAPTURE_DIR")
        if not target:
            return result
        from .routing_capture import RoutingCapture

        directory = Path(target)
        if not (directory / f"rank{rank}.json").exists():
            self.capture = RoutingCapture(self.model_runner.get_model(), rank, directory)
        return result

    def execute_model(self, scheduler_output):
        capture = self.capture
        if capture is None:
            return super().execute_model(scheduler_output)
        capture.begin(scheduler_output.total_num_scheduled_tokens)
        try:
            result = super().execute_model(scheduler_output)
        except BaseException:
            capture.close()
            raise
        capture.end()
        return result


class WarmPrefillWorker(PrefillWorker):
    def load_model(self):
        result = super().load_model()
        import torch
        from ops.attn_epilogue import _compile

        self._ep_rank = self.vllm_config.parallel_config.data_parallel_rank
        self._ep_seq = 0
        self._ep_info = _compile.cache_info
        device = torch.device(self.device)
        if device.index is None:
            device = torch.device("npu", torch.npu.current_device())
        options = settings("prefill")
        if options["AX_QLI_PRIME"]:
            warmup.prime_qli(self._ep_rank, audit)
        if options["AX_EP_PRIME"]:
            stats = warmup.prime_epilogue(device)
            audit("ep_preload", rank=self._ep_rank, device=str(device), **stats)
        return result

    def execute_model(self, scheduler_output):
        self._ep_seq += 1
        keys = [tag(k) for k in scheduler_output.num_scheduled_tokens]
        before = self._ep_info()
        stamp = time.time_ns()
        start = time.perf_counter_ns()
        result = super().execute_model(scheduler_output)
        elapsed = time.perf_counter_ns() - start
        after = self._ep_info()
        audit(
            "p_execute",
            rank=self._ep_rank,
            seq=self._ep_seq,
            keys=keys,
            tokens=scheduler_output.total_num_scheduled_tokens,
            ns=stamp,
            host_us=elapsed // 1000,
            hits=after.hits - before.hits,
            misses=after.misses - before.misses,
        )
        return result

    def sample_tokens(self, grammar_output):
        before = self._ep_info()
        stamp = time.time_ns()
        start = time.perf_counter_ns()
        result = super().sample_tokens(grammar_output)
        elapsed = time.perf_counter_ns() - start
        after = self._ep_info()
        audit(
            "p_sample",
            rank=self._ep_rank,
            seq=self._ep_seq,
            ns=stamp,
            host_us=elapsed // 1000,
            hits=after.hits - before.hits,
            misses=after.misses - before.misses,
        )
        return result
