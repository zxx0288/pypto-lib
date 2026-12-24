# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe the main model's logical expert counts in eager prefill workers."""

import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

_LOG = logging.getLogger(__name__)
_TOKENS, _TOP_K, _LAYERS, _EXPERTS = 12224, 6, 20, 384
_MISSING = object()


class RoutingCapture:
    """One worker, one model, one window of complete scheduled steps."""

    def __init__(self, model, rank, directory, steps=16):
        self.rank = rank
        self.steps = steps
        self._installed = []
        self._samples = []
        self._current = None
        try:
            from vllm_ascend.ascend_config import get_ascend_config
            from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

            if type(steps) is not int or steps <= 0 or steps % 2:
                return self._fail("steps must be a positive even integer")
            if get_ascend_config().enable_force_eplb:
                return self._fail("enable_force_eplb is enabled")
            layers = {}
            for layer in model.modules():
                if not isinstance(layer, AscendRoutedExperts):
                    continue
                index = layer.moe_instance_id
                if not 0 <= index < _LAYERS:
                    continue
                if index in layers or getattr(layer._select_experts, "_routing_capture", False):
                    return self._fail(f"duplicate layer or hook at layer {index}")
                if layer.moe_config.num_logical_experts != _EXPERTS:
                    return self._fail(f"layer {index} expected {_EXPERTS} logical experts")
                if layer.log2phy is not None or getattr(layer, "dynamic_eplb", False):
                    return self._fail(f"layer {index} has log2phy or dynamic_eplb")
                layers[index] = layer
            missing = sorted(set(range(_LAYERS)) - layers.keys())
            if missing:
                return self._fail(f"missing layers {missing}")
            self.directory = Path(directory)
            self.directory.mkdir(parents=True, exist_ok=True)
            for index, layer in layers.items():
                self._install(layer, index)
            _LOG.info("Routing capture rank=%s armed for %d full steps", rank, steps)
        except Exception as exc:
            self._fail(f"install failed ({type(exc).__name__})")

    def _install(self, layer, index):
        original = layer._select_experts
        previous = vars(layer).get("_select_experts", _MISSING)

        def observe(*args, **kwargs):
            try:
                result = original(*args, **kwargs)
            except Exception:
                self.close()
                raise
            if self._current is not None:
                try:
                    force = kwargs.get("enable_force_load_balance", args[2] if len(args) > 2 else False)
                    self._record(layer, index, result[1], force)
                except Exception as exc:
                    self._fail(f"layer {index} observation failed ({type(exc).__name__})")
            return result

        observe._routing_capture = True
        self._installed.append((layer, previous, observe))
        layer._select_experts = observe

    def begin(self, total_num_scheduled_tokens):
        if self._current is not None:
            self._fail("previous full step did not end")
        if self._installed and total_num_scheduled_tokens == _TOKENS:
            self._current = {}

    def _record(self, layer, index, ids, force):
        if force or layer.log2phy is not None or getattr(layer, "dynamic_eplb", False):
            return self._fail(f"layer {index} forced or remapped routing")
        if index in self._current:
            return self._fail(f"layer {index} routed twice in one step")
        if tuple(ids.shape) != (_TOKENS, _TOP_K) or ids.dtype not in (torch.int32, torch.int64):
            return self._fail(f"layer {index} unexpected topk_ids shape={tuple(ids.shape)} dtype={ids.dtype}")
        # A step has 73,344 assignments. FP32 represents every possible bin count exactly.
        self._current[index] = torch.histc(ids.detach().float(), bins=_EXPERTS, min=0, max=_EXPERTS - 1)

    def end(self):
        current, self._current = self._current, None
        if current is None:
            return
        try:
            missing = sorted(set(range(_LAYERS)) - current.keys())
            if missing:
                return self._fail(f"missing selections at layers {missing}")
            self._samples.append(torch.stack([current[i] for i in range(_LAYERS)]))
            if len(self._samples) == self.steps:
                self._publish()
                self.close()
        except Exception as exc:
            self._fail(f"step finalization failed ({type(exc).__name__})")

    def _publish(self):
        half = self.steps // 2
        # Reduce on device, then transfer both groups together at the end of the window.
        counts = torch.stack(self._samples).reshape(2, half, _LAYERS, _EXPERTS)
        groups = counts.to(torch.int32).sum(dim=1, dtype=torch.int32).cpu().tolist()
        report = {"rank": self.rank, "steps": self.steps}
        for name, rows in zip(("train", "holdout"), groups):
            for index, row in enumerate(rows):
                if sum(row) != half * _TOKENS * _TOP_K:
                    return self._fail(f"{name} layer {index} invalid histogram total {sum(row)}")
            report[name] = rows
        target = self.directory / f"rank{self.rank}.json"
        tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False)
        try:
            with tmp:
                json.dump(report, tmp, separators=(",", ":"))
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        _LOG.info("Routing capture rank=%s saved %d full steps", self.rank, self.steps)

    def _fail(self, reason):
        _LOG.error(
            "Routing capture rank=%s stopped after %d steps, %s", self.rank, len(self._samples), reason
        )
        self.close()

    def close(self):
        """Release observations and restore only hooks that this observer still owns."""
        self._current = None
        self._samples.clear()
        while self._installed:
            layer, previous, observe = self._installed.pop()
            if vars(layer).get("_select_experts") is observe:
                if previous is _MISSING:
                    del layer._select_experts
                else:
                    layer._select_experts = previous
