#!/usr/bin/env bash
# Run in an unallocated CPU environment with Serving and PyPTO installed.
set -euo pipefail
if [[ -n "${TASK_DEVICE:-}" ]]; then
    echo "Use an unallocated CPU shell" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
: "${V1_CPU_ROOT:?Point V1_CPU_ROOT at the vLLM package containing v1/outputs.py}"
V1_CPU_ROOT=$(realpath "$V1_CPU_ROOT")
export V1_CPU_ROOT
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
cd "$scratch"

# The proxy is standalone. Validate imports before setting the graph ABI.
PD_PROFILE=baseline AX_D_BALANCE=0 python3 -B "$here/validation/proxy_loopback.py"
PD_PROFILE=stable AX_D_BALANCE=0 python3 -B "$here/validation/proxy_loopback.py"
PD_PROFILE=experimental AX_D_BALANCE=1 AX_D_SOFT_PAGES=100 python3 -B "$here/validation/proxy_loopback.py"
(
    unset PYPTO_V41_DSPARK_K PYPTO_V41_DECODE_BATCH
    export PYTHONPATH="$here:$here/../../../models/deepseek_v4_1_flash_pd6${PYTHONPATH:+:$PYTHONPATH}"
    python3 -B -m pytest -q -p no:cacheprovider "$here/validation"/test_*.py
)
export PYPTO_VLLM_DECODE_SLOTS=5
source "$here/adapter.sh" decode
for case_name in check_bridge meta_cpu kv_roundtrip poll_cases packed_cases poll_dp8; do
    echo "CPU case: $case_name"
    python3 -B "$here/validation/$case_name.py"
    if [[ "$case_name" == packed_cases ]]; then
        echo "CPU case: packed_cases --padded"
        python3 -B "$here/validation/packed_cases.py" --padded
    fi
done
for case_name in check_bridge poll_dp8; do
    echo "CPU case: D8 $case_name"
    PYPTO_VLLM_DECODE_SLOTS=8 python3 -B "$here/validation/$case_name.py"
done
