# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve experiment switches once per serving process, before loading its role."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("baseline", "stable", "experimental", "custom")
# Flags enabled by the original adapter and the additional experimental set.
STABLE = {
    "prefill": ("AX_EP_PRIME", "AX_QLI_PRIME"),
    "decode": ("PD_REUSE_PACKED", "PD_BATCH_WINDOW", "PD_COMPACT_HISTORY", "PD_ASYNC_TAIL", "PD_EMPTY_POLL"),
    "proxy": ("AX_P_TOKEN_WORK", "AX_D_TOKEN_WORK"),
}
EXTRA = {
    "prefill": (),
    "decode": ("PD_RECEIVE_WINDOW",),
    "proxy": ("AX_D_BALANCE", "AX_D_PREFIX_TIE"),
}
# Native extensions and diagnostics always require explicit opt-in.
OPTIONAL = {"prefill": (), "decode": ("PD_FAST_IDS", "PD_WINDOW_TIMES"), "proxy": ()}
CHILDREN = {
    "prefill": {},
    "decode": {"PD_DYNAMIC_RESERVE": "PD_RECEIVE_WINDOW", "PD_DYNAMIC_RETRY": "PD_RECEIVE_WINDOW"},
    "proxy": {"AX_D_LONG_PREFIX": "AX_D_PREFIX_TIE"},
}


def _switch(env, name, default):
    if name not in env:
        return default
    if env[name] not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return env[name] == "1"


@dataclass(frozen=True)
class Settings:
    role: str
    profile: str
    flags: MappingProxyType
    slots: int | None
    soft_pages: int | None

    def __getitem__(self, key):
        return self.flags[key]

    def record(self):
        result = dict(role=self.role, profile=self.profile, flags=dict(self.flags))
        if self.slots is not None:
            result["slots"] = self.slots
        if self.role == "proxy":
            result["soft_pages"] = (self.soft_pages or "auto") if self["AX_D_BALANCE"] else None
        if self.role == "decode":
            result.update(graph_batch=10, k=5, fixed_reserve_pages=None, fixed_retry_steps=None)
            if self["PD_RECEIVE_WINDOW"]:
                if not self["PD_DYNAMIC_RESERVE"]:
                    result["fixed_reserve_pages"] = 512
                if not self["PD_DYNAMIC_RETRY"]:
                    result["fixed_retry_steps"] = 8
        return result


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate PD6 option {key}")
        result[key] = value
    return result


def _environment(environ):
    env = dict(os.environ if environ is None else environ)
    if "PD_EXPERIMENT_FILE" not in env:
        return env
    path = Path(env["PD_EXPERIMENT_FILE"])
    if not path.is_absolute():
        raise ValueError("Use an absolute PD_EXPERIMENT_FILE path for spawned workers")
    data = path.read_bytes()
    if environ is None:
        digest = hashlib.sha256(data).hexdigest()
        if os.environ.setdefault("PD_EXPERIMENT_SHA256", digest) != digest:
            raise ValueError("Experiment file changed since launch")
    options = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(options, dict):
        raise ValueError("Expected a PD6 JSON object")
    allowed = {"PD_PROFILE", "AX_D_SOFT_PAGES", "PYPTO_VLLM_DECODE_SLOTS"}
    for table in (STABLE, EXTRA, OPTIONAL, CHILDREN):
        for row in table.values():
            allowed.update(row)
    for name, value in options.items():
        if name not in allowed or type(value) not in (int, str):
            raise ValueError(f"Invalid PD6 option {name}")
        if name not in ("PD_PROFILE", "AX_D_SOFT_PAGES", "PYPTO_VLLM_DECODE_SLOTS"):
            _switch({name: str(value)}, name, False)
        env.setdefault(name, str(value))
    return env


def _slots(env):
    value = env.get("PYPTO_VLLM_DECODE_SLOTS", "5")
    if len(value) != 1 or value not in "12345678":
        raise ValueError("PYPTO_VLLM_DECODE_SLOTS must be 1 through 8")
    return int(value)


def active_slots():
    return _slots(_environment(None))


def resolve(role, environ=None):
    env = _environment(environ)
    profile = env.get("PD_PROFILE", "stable")
    if role not in STABLE or profile not in PROFILES:
        raise ValueError("Expected a PD6 role and PD_PROFILE in " + ", ".join(PROFILES))
    if role == "decode" and "PD_D5_RECEIVE_WINDOW" in env:
        legacy = env["PD_D5_RECEIVE_WINDOW"]
        if env.setdefault("PD_RECEIVE_WINDOW", legacy) != legacy:
            raise ValueError("Conflicting receive window flags")
    defaults = set(STABLE[role]) if profile in ("stable", "experimental") else set()
    if profile == "experimental":
        defaults.update(EXTRA[role])
    flags = {
        name: _switch(env, name, name in defaults) for name in STABLE[role] + EXTRA[role] + OPTIONAL[role]
    }
    for child, parent in CHILDREN[role].items():
        flags[child] = _switch(env, child, flags[parent] and profile in ("stable", "experimental"))
        if flags[child] and not flags[parent]:
            raise ValueError(f"{child} requires {parent}=1")
    slots = None if role == "prefill" else _slots(env)
    pages = None
    if role == "proxy":
        raw = env.get("AX_D_SOFT_PAGES", "auto" if profile in ("stable", "experimental") else "19600")
        if raw != "auto":
            if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
                raise ValueError("AX_D_SOFT_PAGES must be auto or a positive integer")
            pages = int(raw)
        if flags["AX_D_BALANCE"]:
            if "AX_D_TOKEN_WORK" in env and flags["AX_D_TOKEN_WORK"]:
                raise ValueError("AX_D_TOKEN_WORK=1 conflicts with AX_D_BALANCE=1 (page routing)")
            flags["AX_D_TOKEN_WORK"] = False
    return Settings(role, profile, MappingProxyType(flags), slots, pages)


@lru_cache(maxsize=3)
def settings(role):
    return resolve(role)


@lru_cache(maxsize=1)
def code_version():
    # Exported source bundles may have no Git metadata. Always identify their actual bytes.
    digest = hashlib.sha256()
    for path in sorted([*ROOT.glob("*.py"), *ROOT.glob("v41_pd/**/*.py"), ROOT / "adapter.sh"]):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    revision = None
    repo = ROOT.parents[2]
    if (repo / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return revision, digest.hexdigest()


def report(role, **details):
    current = settings(role)
    if current != resolve(role):
        raise RuntimeError(f"{role} experiment settings changed after import, restart the process")
    record = current.record()
    revision, digest = code_version()
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    record.update(
        config_sha256=hashlib.sha256(encoded).hexdigest(),
        git_commit=revision,
        experiment_sha256=os.getenv("PD_EXPERIMENT_SHA256") if os.getenv("PD_EXPERIMENT_FILE") else None,
        adapter_sha256=digest,
        **details,
    )
    print(
        "V41_EXPERIMENT " + json.dumps(record, sort_keys=True, separators=(",", ":")),
        file=sys.stderr,
        flush=True,
    )
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(STABLE))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if args.check:
            options = resolve(args.role)
            print(
                options.slots or 0,
                os.getenv("PD_EXPERIMENT_SHA256", "") if os.getenv("PD_EXPERIMENT_FILE") else "",
            )
        else:
            report(args.role, phase="preview")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
