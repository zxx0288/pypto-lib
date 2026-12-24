# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the V4.1 K5 Mooncake producer export before consumer allocation."""

import hashlib


def request_tag(rid):
    return hashlib.sha256(rid.encode()).hexdigest()[:20]


def _positive_id(value):
    return type(value) is int and 0 < value < (1 << 31)


def _identifier(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 1024
        and value.isprintable()
        and not any(ch.isspace() for ch in value)
    )


def _has_endpoint(params, host_key, engine_key):
    return (
        isinstance(params, dict) and _identifier(params.get(host_key)) and _identifier(params.get(engine_key))
    )


def validate_handoff(params, prompt_len=None):
    """Check wire JSON or the native producer tuple. prompt_len is the D token count."""
    if (
        not _has_endpoint(params, "remote_host", "remote_engine_id")
        or params.get("do_remote_prefill") is not True
        or params.get("do_remote_decode") is not False
        or not _identifier(params.get("remote_request_id"))
        or not _positive_id(params.get("remote_port"))
        or params["remote_port"] > 65535
        or type(params.get("remote_ptp_size")) is not int
        or params["remote_ptp_size"] != 1
    ):
        raise ValueError("Invalid V4.1 remote prefill endpoint")
    peers = params.get("remote_multi_nodes_meta_mapping")
    if not isinstance(peers, dict) or any(
        not isinstance(offset, str)
        or not offset.isascii()
        or not offset.isdecimal()
        or not _has_endpoint(peer, "host", "engine_id")
        for offset, peer in peers.items()
    ):
        raise ValueError("Invalid V4.1 handshake metadata")
    if type(params.get("last_token_id")) is not int or not 0 <= params["last_token_id"] < 129280:
        raise ValueError("Invalid V4.1 producer token")
    groups = params.get("remote_block_ids")
    # EngineCore uses min(group block sizes) for Mooncake's prompt
    # count. Group 0 exports 128-token pages; the state ring uses 16.
    # These counts are checked independently against the SAME export.
    prompt_blocks = params.get("num_prompt_blocks")
    if (
        not _positive_id(prompt_blocks)
        or not isinstance(groups, (tuple, list))
        or len(groups) != 4
        or any(
            not isinstance(group, (tuple, list)) or not group or not all(map(_positive_id, group))
            for group in groups
        )
    ):
        raise ValueError("Invalid V4.1 block tables")
    full, state, target, draft = groups
    if len(set(full)) != len(full) or len(state) != 1 or state[0] in full:
        raise ValueError("Inconsistent V4.1 shared and state blocks")

    layout = params.get("private_circle_layout")
    required = dict(
        layout_version=1,
        group_id=2,
        physical_block_size=128,
        window_size=128,
        in_flight_tokens=6,
        blocks_per_allocation=2,
    )
    if (
        not isinstance(layout, dict)
        or layout.get("pool_type") != "private"
        or any(type(layout.get(k)) is not int or layout[k] != v for k, v in required.items())
        or any(
            type(layout.get(k)) is not int
            for k in (
                "allocation_handle",
                "valid_length",
                "confirmed_length",
                "window_start",
                "first_page_offset",
                "last_page_valid_length",
            )
        )
    ):
        raise ValueError("Invalid V4.1 private circle layout")
    valid, handle = layout["valid_length"], layout["allocation_handle"]
    start = max(0, valid - 128)
    if (
        handle < 0
        or valid <= 0
        or layout["confirmed_length"] != valid
        or layout["window_start"] != start
        or layout["first_page_offset"] != start % 128
        or layout["last_page_valid_length"] != (valid % 128 or 128)
    ):
        raise ValueError("Invalid V4.1 private circle span")
    expected = [1 + 2 * handle + i % 2 for i in range(start // 128, (valid - 1) // 128 + 1)]
    order = layout.get("page_order")
    if (
        not isinstance(order, (list, tuple))
        or not all(map(_positive_id, order))
        or list(order) != expected
        or list(target) != expected
        or list(draft) != expected
    ):
        raise ValueError("Inconsistent V4.1 private circle page order")

    # The shared export omits the last token for N>1. A producer sentinel
    # may advance the private ring one step without exporting another shared page.
    if prompt_len is not None and not _positive_id(prompt_len):
        raise ValueError("Invalid D prompt length")
    lengths = (max(1, prompt_len - 1),) if prompt_len is not None else (valid, valid - 1)
    if not any(
        n > 0 and valid in (n, n + 1) and prompt_blocks == (n + 15) // 16 and len(full) == (n + 127) // 128
        for n in lengths
    ):
        raise ValueError("Inconsistent V4.1 handoff length")
