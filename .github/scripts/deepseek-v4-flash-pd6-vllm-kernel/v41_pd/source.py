# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the installed vLLM and Ascend execution paths against the pinned role manifest."""

import hashlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import sys
from pathlib import Path

PIN = "54b01c871cdb53b10938a7836f60901feeea42cf"
CORE = (
    "v1/core/sched/output.py",
    "v1/outputs.py",
    "v1/core/sched/scheduler.py",
    "v1/worker/gpu/block_table.py",
    "config/vllm.py",
)
PATHS = (
    "worker/worker.py",
    "worker/v2/model_runner.py",
    "worker/model_runner_v1.py",
    "worker/v2/block_table.py",
    "speculative_mode.py",
    "models/deepseek_v41/indexer.py",
    "core/deepseek_v41.py",
    "patch/platform/patch_private_circle_pool.py",
)

REPLAY_PATH = "patch/platform/patch_private_circle_pool.py"
REPLAY_BASE = "a215dd99a49d1ee50ec7886f04a7f87130a31235672d9f00ead0ad4185bdd523"
REPLAY_BUILD = "186c8629536f6ecc641406284d3597444437380b8cc4696f4c0c59da2fbafc50"


def package(name):
    return Path(importlib.util.find_spec(name).origin).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths():
    return package("vllm_ascend"), package("vllm")


def load_manifest(decode):
    """Require a trusted per-role image manifest, independent of the installation path."""
    import os

    role = "DECODE" if decode else "PREFILL"
    prefix = "PYPTO_VLLM_" + role
    record = Path(os.environ[prefix + "_MANIFEST"])
    data = record.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != os.environ[prefix + "_SHA256"]:
        raise RuntimeError(f"Unexpected {role} image manifest")
    return json.loads(data), digest


def verify(decode):
    expected, digest = load_manifest(decode)
    plugin, vllm = paths()
    version = md.version("vllm")
    if version.split(".")[:2] != ["0", "27"] or version != expected["vllm"]:
        raise RuntimeError(f"Expected the pinned vLLM 0.27 image, found {version}")
    if expected["reference_commit"] != PIN or md.version("vllm-ascend") != expected["ascend"]:
        raise RuntimeError("Unexpected Ascend reference or package version")
    (binding,) = plugin.glob("vllm_ascend_C.*.so")
    if binding.name != expected["binding"]:
        raise RuntimeError("Unexpected Ascend binding")
    for name in (*PATHS, binding.name, "_build_info.py"):
        if sha(plugin / name) != expected["plugin"][name]:
            raise RuntimeError(f"Unexpected Ascend source: {name}")
    if expected["plugin"][REPLAY_PATH] != (REPLAY_BASE if decode else REPLAY_BUILD):
        raise RuntimeError("Wrong private-circle plugin for this worker role")
    selector = "patch/platform/patch_use_v2_model_runner.py"
    if sha(plugin / selector) != expected["python_files"][selector]:
        raise RuntimeError("Ascend runner selector differs")
    if decode:
        from .config import receive_window_enabled

        if receive_window_enabled():
            name = "v1/core/sched/scheduler.py"
            expected["core"][name] = expected["prefix_pins"]["VLLM"][name] = expected["receive_window_scheduler"]
    for name in CORE:
        if sha(vllm / name) != expected["core"][name]:
            raise RuntimeError(f"Unexpected vLLM source: {name}")
    if decode:
        # Include scheduler and transport sources outside the generic Worker checks.
        for group, root in (("PLUGIN", plugin), ("VLLM", vllm)):
            for relative, expected_sha in expected["prefix_pins"][group].items():
                path = (root / relative).resolve(strict=True)
                if not path.is_relative_to(root) or sha(path) != expected_sha:
                    raise RuntimeError(f"Changed prefix runtime file: {relative}")
    for name, module in tuple(sys.modules.items()):
        root = {"vllm": vllm, "vllm_ascend": plugin}.get(name.partition(".")[0])
        path = getattr(module, "__file__", None) if root else None
        if path and not Path(path).resolve().is_relative_to(root):
            raise RuntimeError(f"Unexpected module source: {name} {path}")
    return dict(
        reference_commit=PIN, plugin_root=str(plugin), vllm=version, tree_sha256=digest, binding=binding.name,
        ascend=expected["ascend"], scheduler_sha256=expected["core"]["v1/core/sched/scheduler.py"],
    )


def worker_identity(worker, runner, decode):
    plugin, _ = paths()
    for obj, path in ((worker, PATHS[0]), (runner, "worker/model_runner_v1.py")):
        if Path(inspect.getfile(obj)).resolve() != plugin / path:
            raise RuntimeError(f"Unexpected worker source: {obj}")
    return verify(decode)
