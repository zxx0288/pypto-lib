#!/usr/bin/env bash
# Source in a fresh role-specific shell. The caller owns allocation, networking,
# service lifecycle and the model-specific vLLM/Ascend image configuration.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source adapter.sh prefill or adapter.sh decode" >&2
    exit 2
fi
_v41_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
_v41_base=v41_pd
# Resolve in the role process too. Never overwrite explicit experiment switches.
_v41_check=$(python3 -B "$_v41_dir/v41_pd/experiments.py" "${1:-}" --check) || return 2
read -r _v41_slots _v41_pin <<< "$_v41_check"
if [[ -n "$_v41_pin" ]]; then
    export PD_EXPERIMENT_SHA256="$_v41_pin"
fi
case "${1:-}" in
    prefill)
        export PYTHONPATH="$_v41_dir${PYTHONPATH:+:$PYTHONPATH}"
        export PYPTO_VLLM_PREFILL_MANIFEST="$_v41_dir/prefill.manifest.json"
        export PYPTO_VLLM_PREFILL_SHA256=abf2d65b638f7388fe34566baa5666091cef90447311ef63c842dbdd39a759b3
        export PYPTO_VLLM_PLACEMENT="$_v41_dir/placement.json"
        V41_ADAPTER_ARGS=(--worker-cls "$_v41_base.prefill.worker.WarmPrefillWorker")
        ;;
    decode)
        _v41_root=$(cd "$_v41_dir/../../.." && pwd -P) || return 1
        if [[ -n "${PYPTO_LIB_ROOT:-}" && ! "$PYPTO_LIB_ROOT" -ef "$_v41_root" ]]; then
            echo "PYPTO_LIB_ROOT conflicts with the checkout containing adapter.sh" >&2
            return 2
        fi
        export PYPTO_LIB_ROOT="$_v41_root"
        export PD_MODEL="$PYPTO_LIB_ROOT/models/deepseek_v4_1_flash_pd6"
        export PD_DECODER="$_v41_dir"
        if [[ ! -f "$PD_DECODER/v41_rank.py" || ! -f "$PD_MODEL/decode_metadata.py" ]]; then
            echo "Missing PD6 adapter or model in PYPTO_LIB_ROOT" >&2
            return 2
        fi
        if [[ "${PYPTO_V41_DSPARK_K:-5}" != 5 || "${PYPTO_V41_DECODE_BATCH:-10}" != 10 ]]; then
            echo "Conflicting PD6 graph settings" >&2
            return 2
        fi
        export PYPTO_VLLM_DECODE_SLOTS="$_v41_slots"
        export PYPTO_VLLM_DECODE_MANIFEST="$_v41_dir/decode.manifest.json"
        export PYPTO_VLLM_DECODE_SHA256=a1fa2f9bde30daf7f53b899bf74ae345e65a4778a57f8f04c7fa9a698c632ce6
        export PYTHONPATH="$PD_DECODER:$PD_MODEL:$PYPTO_LIB_ROOT${PYTHONPATH:+:$PYTHONPATH}"
        export PYPTO_V41_DSPARK_K=5 PYPTO_V41_DECODE_BATCH=10
        export DSPARK_V41_MODE=capture DSPARK_V41_REQUANTIZE=1
        V41_ADAPTER_ARGS=(--worker-cls "$_v41_base.decode.worker.OnlineWorker"
                          --scheduler-cls "$_v41_base.decode.prefix_scheduler.PrefixScheduler")
        ;;
    *)
        echo "Expected prefill or decode" >&2
        return 2
        ;;
esac
unset _v41_dir _v41_base _v41_root _v41_slots _v41_pin _v41_check
