# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Functional coverage for the shared PD6 experiment configuration."""

import json
import os
import subprocess
import sys

import pytest

import pd_proxy as proxy
from v41_pd.experiments import ROOT, STABLE, PROFILES, resolve


@pytest.mark.parametrize("role", ["prefill", "decode", "proxy"])
@pytest.mark.parametrize("profile", PROFILES)
def test_defaults(role, profile):
    result = resolve(role, {"PD_PROFILE": profile})
    enabled = {key for key, value in result.flags.items() if value}
    if profile in ("baseline", "custom"):
        assert not enabled
    elif profile == "stable":
        assert result == resolve(role, {})
        assert enabled == set(STABLE[role])
    elif role == "decode":
        assert enabled == set(STABLE[role]) | {"PD_RECEIVE_WINDOW", "PD_DYNAMIC_RESERVE", "PD_DYNAMIC_RETRY"}
    elif role == "proxy":
        assert enabled == {"AX_P_TOKEN_WORK", "AX_D_BALANCE", "AX_D_PREFIX_TIE", "AX_D_LONG_PREFIX"}
    else:
        assert enabled == {"AX_EP_PRIME", "AX_QLI_PRIME"}
    with pytest.raises(TypeError):
        result.flags["another"] = True


@pytest.mark.parametrize("role", ["prefill", "decode", "proxy"])
def test_toggle_every_flag(role):
    for key in resolve(role, {}).flags:
        base = {"PD_PROFILE": "custom"}
        if key in ("PD_DYNAMIC_RESERVE", "PD_DYNAMIC_RETRY"):
            base["PD_RECEIVE_WINDOW"] = "1"
        if key == "AX_D_LONG_PREFIX":
            base["AX_D_PREFIX_TIE"] = "1"
        off = resolve(role, {**base, key: "0"}).flags
        on = resolve(role, {**base, key: "1"}).flags
        assert [k for k in off if off[k] != on[k]] == [key]
        with pytest.raises(ValueError):
            resolve(role, {**base, key: "yes"})


@pytest.mark.parametrize(
    "role, option, value",
    [
        ("proxy", "PD_PROFILE", "unlisted"),
        ("proxy", "AX_D_LONG_PREFIX", "1"),
        ("decode", "PD_DYNAMIC_RESERVE", "1"),
        ("decode", "PD_DYNAMIC_RETRY", "1"),
        ("proxy", "AX_D_SOFT_PAGES", "0"),
        ("proxy", "AX_D_SOFT_PAGES", "-1"),
        ("proxy", "PYPTO_VLLM_DECODE_SLOTS", "9"),
    ],
)
def test_invalid(role, option, value):
    with pytest.raises(ValueError):
        resolve(role, {option: value})


def test_charge_paths():
    data = {"prompt": [1, 123, 456, 789]}
    meter = proxy.WorkMeter()
    for p in (0, 1):
        for d in (0, 1):
            cfg = resolve("proxy", {"AX_P_TOKEN_WORK": str(p), "AX_D_TOKEN_WORK": str(d)})
            charge = proxy.request_charge(data, 160, cfg, meter)
            assert charge.prefill == proxy.calculate_prefill_score(4 if p else 40)
            assert charge.decode == (4 if d else 160)
            assert (charge.estimate is not None) == bool(p or d)
    with pytest.raises(ValueError, match="conflicts"):
        resolve("proxy", {"AX_D_BALANCE": "1", "AX_D_TOKEN_WORK": "1"})


def test_tie_without_extended_history(monkeypatch):
    monkeypatch.setattr(proxy, "_HINT_ENABLED", True)
    data = {"messages": [{"role": "user", "content": "same"}] * 6}

    def hints(x):
        return proxy._d_hints({"messages": data["messages"] + [{"role": "user", "content": x}]})

    for enabled in ("0", "1"):
        cfg = resolve("proxy", {"AX_D_PREFIX_TIE": "1", "AX_D_LONG_PREFIX": enabled})
        monkeypatch.setattr(proxy, "_OPTIONS", cfg)
        assert bool(hints("A"))
        assert (hints("A") != hints("B")) == (enabled == "1")


def test_config_file(tmp_path):
    path = tmp_path / "switches.json"
    env = {"PD_EXPERIMENT_FILE": str(path)}
    path.write_text(
        '{"PD_PROFILE":"custom","PD_REUSE_PACKED":1,"AX_D_PREFIX_TIE":1,"PYPTO_VLLM_DECODE_SLOTS":8}'
    )
    assert resolve("decode", env)["PD_REUSE_PACKED"]
    assert resolve("proxy", env).slots == resolve("decode", env).slots == 8
    assert not resolve("decode", {**env, "PD_REUSE_PACKED": "0"})["PD_REUSE_PACKED"]
    for text in (
        '{"PD_ASYNC_TAIL":1,"PD_ASYNC_TAIL":0}',
        '{"PD_REUSE_PACKD":1}',
        '{"AX_D_PREFIX_TIE":true}',
        "[]",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            resolve("decode", env)


def test_startup_json_does_not_leak_environment():
    env = {key: value for key, value in os.environ.items() if not key.startswith(("AX_", "PD_", "PYPTO_"))}
    env.update(PD_PROFILE="experimental", PD_DYNAMIC_RETRY="0", OPENAI_API_KEY="do-not-include")
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "v41_pd/experiments.py"), "decode"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=20,
    )
    assert "do-not-include" not in result.stderr
    line = next(x for x in result.stderr.splitlines() if x.startswith("V41_EXPERIMENT "))
    record = json.loads(line.split(" ", 1)[1])
    assert record["fixed_retry_steps"] == 8 and record["flags"]["PD_DYNAMIC_RESERVE"]
    assert record["slots"] == 5 and record["graph_batch"] == 10 and record["k"] == 5
    assert len(record["adapter_sha256"]) == len(record["config_sha256"]) == 64
    assert record["phase"] == "preview"


def test_process_freezes_settings(monkeypatch):
    from v41_pd.experiments import settings, report

    before = settings("proxy")["AX_P_TOKEN_WORK"]
    monkeypatch.setenv("AX_P_TOKEN_WORK", "0" if before else "1")
    with pytest.raises(RuntimeError, match="restart"):
        report("proxy", phase="startup")


def test_example_only_changes_retry():
    env = {"PD_EXPERIMENT_FILE": str(ROOT / "experiment.example.json")}
    first = resolve("decode", env)
    second = resolve("decode", {**env, "PD_DYNAMIC_RETRY": "1"})
    assert [key for key in first.flags if first[key] != second[key]] == ["PD_DYNAMIC_RETRY"]
    assert first["PD_RECEIVE_WINDOW"] and first["PD_DYNAMIC_RESERVE"]
    assert first.record()["fixed_retry_steps"] == 8
    assert second.record()["fixed_retry_steps"] is None
    for role in ("prefill", "proxy"):
        assert resolve(role, env) == resolve(role, {**env, "PD_DYNAMIC_RETRY": "1"})
