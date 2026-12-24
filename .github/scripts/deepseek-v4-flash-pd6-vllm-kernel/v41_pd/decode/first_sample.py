# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full-vocabulary target-only step. Runs on the same stream before readback."""

import torch


def distribution(logits, temperature, p):
    scaled = logits / temperature.unsqueeze(-1)
    probs = scaled.softmax(-1)
    ascending = probs.sort(dim=-1, descending=False).values
    discard = ascending.cumsum(-1) <= (1 - p.unsqueeze(1))
    discard = torch.cat((discard[:, :-1], torch.zeros_like(discard[:, -1:])), 1)
    cutoff = ascending.gather(-1, discard.sum(-1, keepdim=True))
    return scaled.masked_fill(probs < cutoff, -float("inf")).softmax(-1)


def draw(probs, seed):
    generator = torch.Generator(device=probs.device)
    generator.manual_seed(seed)
    noise = torch.empty_like(probs).exponential_(generator=generator)
    result = (probs / noise).argmax(-1)
    return torch.where(torch.isfinite(probs.sum(-1)), result, -1)


def finalize(v, first):
    # First rows have no proposals. decode_accept has consumed the input only.
    # No K/V or history field depends on the new token until the next replay.
    # Access row-indexed outputs and physical-slot state separately.
    logits = v["sample_logits_buf"]
    for row, slot, temperature, seed in first:
        start = row * 6
        x = logits[start : start + 1]
        if temperature == 0:
            token = x.argmax(-1)
        else:
            probs = distribution(
                x, v["sampling_temperatures"][row : row + 1], v["sampling_top_ps"][row : row + 1]
            )
            token = draw(probs, seed)
        v["state_tokens"][slot, :1].copy_(token)
        v["anchor_ids"][row : row + 1].copy_(token)
        v["last_sampled"][row : row + 1].copy_(token)
        tok32 = token.to(torch.int32)
        v["accepted_ids"][row, :1].copy_(tok32)
        v["target_sampled_ids"][start, :1].copy_(tok32)
