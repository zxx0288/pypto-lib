# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared vLLM 0.27 and A5 graph preconditions."""

import os


def validate_slots(value):
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("Expected 1 through 8 active K5 decode slots")
    return value


def receive_window_enabled():
    legacy = os.getenv("PD_D5_RECEIVE_WINDOW")
    flag = os.getenv("PD_RECEIVE_WINDOW", legacy if legacy is not None else "0")
    if legacy is not None and legacy != flag:
        raise ValueError("Conflicting receive window flags")
    if flag not in ("0", "1"):
        raise ValueError("PD_RECEIVE_WINDOW must be 0 or 1")
    return flag == "1"


CAPACITY = validate_slots(int(os.environ.get("PYPTO_VLLM_DECODE_SLOTS", "5")))
WIDTH, VOCAB = 6, 129280


def sampling_error(get, *, normalized=False):
    """Validate shared sampling options on wire JSON or normalized vLLM parameters."""
    t = get("temperature", None)
    if type(t) not in (float, int) or not 0 <= t <= 1:
        return "Specify a numeric temperature from 0 through 1"
    p = get("top_p", 1)
    if type(p) not in (float, int) or not 0 < p <= 1:
        return "Expected top_p in (0,1]"
    # Greedy SamplingParams have already been normalized by vLLM.
    if t != 0 or not normalized:
        k = get("top_k", -1)
        if type(k) is not int or k < -1 or (t != 0 and k not in (-1, 0)):
            return "Custom top_k is unavailable for DSpark sampling"
        min_p = get("min_p", 0)
        if type(min_p) not in (float, int) or min_p != 0:
            return "Custom min_p is unavailable for DSpark"
    seed = get("seed", None)
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 63)):
        return "Expected a signed INT64 seed"
    for name, default in (
        ("n", 1),
        ("min_tokens", 0),
        ("repetition_penalty", 1),
        ("frequency_penalty", 0),
        ("presence_penalty", 0),
    ):
        if get(name, default) != default:
            return "Unsupported sampling option " + name
    for name in (
        "prompt_logprobs",
        "structured_outputs",
        "allowed_token_ids",
        "logit_bias",
        "bad_words",
        "logits_processors",
        "thinking_token_budget",
    ):
        if get(name, None) not in (None, [], {}):
            return "Unsupported sampling option " + name
    if normalized and get("logprobs", None) not in (None, [], {}):
        return "Unsupported sampling option logprobs"
    return None


def check_config(config, decode, ascend):
    from vllm_ascend.speculative_mode import SpeculativeMode, classify_speculative_mode

    if ascend.enable_engram or ascend.enable_engram_offload:
        raise ValueError("Online K5 requires Engram and its offload to be disabled")
    spec = config.speculative_config
    if (
        classify_speculative_mode(spec) != SpeculativeMode.DSPARK
        or spec.num_speculative_tokens != 5
        or getattr(spec, "rejection_sample_method", None) == "synthetic"
        or getattr(spec, "synthetic_acceptance_length", None) is not None
        or getattr(spec, "synthetic_acceptance_rates", None) is not None
    ):
        raise ValueError("Expected real DSpark K5 acceptance")
    pc = config.parallel_config
    if (
        pc.tensor_parallel_size,
        pc.pipeline_parallel_size,
        pc.data_parallel_size,
        pc.enable_expert_parallel,
        config.cache_config.block_size,
    ) != (1, 1, 8, True, 128):
        raise ValueError("Expected TP1 PP1 DP8 EP8 with 128-token pages")
    if decode and (
        config.scheduler_config.max_num_seqs != CAPACITY
        or not config.scheduler_config.async_scheduling
        or not config.cache_config.enable_prefix_caching
    ):
        raise ValueError(f"Expected asynchronous Decode D{CAPACITY} with guarded D prefix caching")
    if decode:
        if config.scheduler_config.max_num_batched_tokens < CAPACITY * WIDTH:
            raise ValueError("Insufficient token budget for a full K5 step")
        if getattr(pc, "distributed_executor_backend", None) == "external_launcher":
            raise ValueError("External launcher performs a native DP dummy during zero-token polling")
        from .decode.prefix_scheduler import PrefixScheduler

        if config.scheduler_config.get_scheduler_cls() is not PrefixScheduler:
            raise ValueError("Refusing D prefix caching without the confirmed receive policy")
        transfer = config.kv_transfer_config
        if transfer.kv_role != "kv_consumer" or transfer.kv_connector != "MultiConnector":
            raise ValueError("Wrong D prefix connector")

        check_decode_runtime()


def check_decode_runtime():
    """Reject an incompatible Serving layout before loading weights."""
    import inspect

    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_width
    from pypto_serving.model.deepseek_v41.weight_loader import iter_decode_weight_slices

    if draft_width() + 1 != WIDTH or os.getenv("PYPTO_V41_DECODE_BATCH") != "10":
        raise RuntimeError("Select DSpark K5 and DECODE_BATCH=10 before importing Serving")
    if "ep_rank" not in inspect.signature(iter_decode_weight_slices).parameters:
        raise RuntimeError("PD6 requires rank-local V4.1 weight loading")
