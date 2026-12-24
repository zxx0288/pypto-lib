# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static physical placement for the first 20 layers of the V4.1 prefill model."""

import re
from contextlib import contextmanager

_EXPERT = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts(?:\.|$)")


def inverses(document):
    """Build logical -> physical maps, excluding identity layers."""
    layout = document["layout"]
    if not isinstance(layout, list) or len(layout) != 20:
        raise ValueError("Expected exactly the prefill head")
    plan = {}
    for index, rows in enumerate(layout):
        if len(rows) != 8 or any(len(row) != 48 for row in rows):
            raise ValueError(f"Invalid EP8 shape at layer {index}")
        ids = [expert for row in rows for expert in row]
        if any(type(x) is not int for x in ids) or sorted(ids) != list(range(384)):
            raise ValueError(f"Invalid expert permutation at layer {index}")
        if ids != list(range(384)):
            inverse = [None] * 384
            for physical, logical in enumerate(ids):
                inverse[logical] = physical
            plan[index] = inverse
    if not plan or list(plan) != document["report"]["accepted_layers"]:
        raise ValueError("No accepted placement or inconsistent layer report")
    return plan


def reorder(weights, plan):
    """Use native contiguous physical shards. Never modify the checkpoint."""
    seen = set()
    for name, tensor in weights:
        match = _EXPERT.fullmatch(name)
        if match is not None and (index := int(match[1])) in plan:
            logical = int(match[2])
            if logical >= 384 or match[1] != str(index) or match[2] != str(logical) or name in seen:
                raise ValueError(f"Duplicate or invalid expert entry {name}")
            seen.add(name)
            physical = plan[index][logical]
            name = name[: match.start(2)] + str(physical) + name[match.end(2) :]
        yield name, tensor
    if len(seen) != len(plan) * 384 * 6:
        raise ValueError(f"Incomplete V4.1 expert weights/scales: {len(seen)} entries")


@contextmanager
def during_load(model_type, parallel, plan):
    """Scope checkpoint translation to this worker and one main model load."""
    original = model_type.load_weights
    filtering = parallel.enable_ep_weight_filter
    loaded = []

    def load(model, weights):
        if loaded:
            raise RuntimeError("Unexpected second V4.1 main checkpoint")
        complete = False

        def stream():
            nonlocal complete
            yield from reorder(weights, plan)
            complete = True

        result = original(model, stream())
        if not complete:
            raise RuntimeError("Checkpoint loader returned with incomplete expert weights")
        loaded.append(model)
        return result

    try:
        parallel.enable_ep_weight_filter = False
        model_type.load_weights = load
        yield
        if len(loaded) != 1:
            raise RuntimeError("Missing V4.1 main checkpoint")
    finally:
        model_type.load_weights = original
        parallel.enable_ep_weight_filter = filtering


def install(model, plan, rank):
    """Preserve the physical dispatcher's contiguous local map after remapping IDs."""
    import torch
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

    layers = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, AscendRoutedExperts) or layer.moe_instance_id not in plan:
            continue
        index = layer.moe_instance_id
        match = _LAYER.search(name)
        cfg = layer.moe_config
        if (
            not match
            or int(match[1]) != index
            or index in layers
            or cfg.num_logical_experts != 384
            or cfg.num_experts != 384
            or cfg.ep_size != 8
            or cfg.ep_rank != rank
            or layer.local_num_experts != 48
            or layer.log2phy is not None
            or layer.dynamic_eplb
            or layer.mix_placement
        ):
            raise RuntimeError(f"Unsupported EP8 layout {name}, layer {index}")
        expected = [i % 48 if i // 48 == rank else -1 for i in range(384)]
        if (
            layer.ascend_expert_map.tolist() != expected
            or layer.expert_map_manager.expert_map.tolist() != expected
        ):
            raise RuntimeError(f"Physical expert map changed at {name}")
        layers[index] = layer
    if layers.keys() != plan.keys():
        raise RuntimeError("Missing routed layers in V4.1 prefill")
    for i, layer in layers.items():
        layer.log2phy = torch.tensor(plan[i], dtype=torch.int32, device=layer.moe_load.device)
        layer._promote_attr_to_buffer("log2phy")
        if layer.log2phy.cpu().tolist() != plan[i]:
            raise RuntimeError(f"Placement verification failed at layer {i}")
