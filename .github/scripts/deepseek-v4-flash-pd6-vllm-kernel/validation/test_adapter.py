# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check worker selection from outside the checkout without importing the NPU backend."""

import os
import subprocess
from pathlib import Path

import pytest

ADAPTER = Path(__file__).resolve().parents[1] / "adapter.sh"


def run_shell(tmp_path, script, **settings):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYPTO_", "PD_", "DSPARK_", "AX_")) and k != "PYTHONPATH"
    }
    return subprocess.run(
        ["bash", "-euc", script, "bash", str(ADAPTER)],
        env={**env, **settings},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_role_uses_own_checkout_and_manifest(tmp_path, role):
    script = r"""
source "$1" "$ROLE"
python3 -B - "$1" "${V41_ADAPTER_ARGS[@]}" <<'PY'
import hashlib, os, sys
from pathlib import Path
import v41_pd

root = Path(sys.argv[1]).parent
assert Path(v41_pd.__file__).resolve().parent == root / "v41_pd"
role = os.environ["ROLE"]
prefix = "PYPTO_VLLM_" + role.upper()
manifest = Path(os.environ[prefix + "_MANIFEST"])
assert manifest == root / (role + ".manifest.json")
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == os.environ[prefix + "_SHA256"]
if role == "decode":
    assert Path(os.environ["PD_DECODER"]) == root
    assert Path(os.environ["PYPTO_LIB_ROOT"]) == root.parents[2]
    assert os.environ["PYPTO_V41_DSPARK_K"] == "5" and os.environ["PYPTO_V41_DECODE_BATCH"] == "10"
    assert sys.argv[2:] == ["--worker-cls", "v41_pd.decode.worker.OnlineWorker",
                           "--scheduler-cls", "v41_pd.decode.prefix_scheduler.PrefixScheduler"]
else:
    assert Path(os.environ["PYPTO_VLLM_PLACEMENT"]) == root / "placement.json"
    assert sys.argv[2:] == ["--worker-cls", "v41_pd.prefill.worker.WarmPrefillWorker"]
    assert "PD_MODEL" not in os.environ and "PYPTO_V41_DSPARK_K" not in os.environ
PY
"""
    result = run_shell(tmp_path, script, ROLE=role)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("key", ["PYPTO_LIB_ROOT", "PYPTO_V41_DSPARK_K", "PYPTO_V41_DECODE_BATCH"])
def test_conflicting_decode_configuration_is_rejected(tmp_path, key):
    value = str(tmp_path) if key == "PYPTO_LIB_ROOT" else "3"
    result = run_shell(tmp_path, 'source "$1" decode', **{key: value})
    assert result.returncode == 2
    assert "conflict" in result.stderr.lower()


@pytest.mark.parametrize("slots", ["1", "4", "5", "6", "8", "0", "9", "16", ""])
def test_active_capacity(tmp_path, slots):
    result = run_shell(
        tmp_path,
        'source "$1" decode && echo "$PYPTO_VLLM_DECODE_SLOTS/$PYPTO_V41_DECODE_BATCH"',
        PYPTO_VLLM_DECODE_SLOTS=slots,
    )
    if slots in ("1", "4", "5", "6", "8"):
        assert result.returncode == 0 and result.stdout.strip() == slots + "/10"
    else:
        assert result.returncode == 2


def test_role_keeps_overrides(tmp_path):
    result = run_shell(
        tmp_path,
        """
source "$1" decode
python3 -B - <<'PY'
from v41_pd.experiments import settings
o = settings("decode")
assert not o["PD_REUSE_PACKED"] and not o["PD_ASYNC_TAIL"]
assert o["PD_EMPTY_POLL"] and o.slots == 4
PY
""",
        PD_REUSE_PACKED="0",
        PD_ASYNC_TAIL="0",
        PYPTO_VLLM_DECODE_SLOTS="4",
    )
    assert result.returncode == 0, result.stderr


def test_role_reads_json_and_rejects_missing_parent(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"PD_PROFILE":"custom","PYPTO_VLLM_DECODE_SLOTS":6,"PD_DYNAMIC_RETRY":1}')
    result = run_shell(tmp_path, 'source "$1" decode', PD_EXPERIMENT_FILE=str(path))
    assert result.returncode == 2 and "requires PD_RECEIVE_WINDOW" in result.stderr
    result = run_shell(
        tmp_path,
        'source "$1" decode && echo "$PYPTO_VLLM_DECODE_SLOTS"',
        PD_EXPERIMENT_FILE=str(path),
        PD_RECEIVE_WINDOW="1",
    )
    assert result.returncode == 0 and result.stdout.strip() == "6"


def test_profile_is_pinned_before_spawn(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text('{"PD_PROFILE":"baseline"}')
    result = run_shell(
        tmp_path,
        """
source "$1" decode
echo '{}' > "$PD_EXPERIMENT_FILE"
python3 -B -c 'from v41_pd.experiments import settings; settings("decode")'
""",
        PD_EXPERIMENT_FILE=str(path),
    )
    assert result.returncode != 0 and "Experiment file changed" in result.stderr
