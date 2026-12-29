# DeepSeek V4.1 Flash PD6 with vLLM on A5

This directory owns the optional vLLM workers, scheduler, proxy and CPU
checks next to the [PD6 graph adapter](PD6.md). The `v41_pd` package is
imported from this directory by the role launcher. Serving supplies the
model runtime. Its wheel does not need vLLM or the integration package.

## Reproducible experiment settings

Use a fresh shell per role. Set switches before importing any adapter modules.
[The registry](v41_pd/experiments.py) resolves each role once. Explicit
environment values override the optional flat JSON file, then profile defaults.
Use 0 or 1 for each switch. Keep the same file and overrides on all replicas
of a role. Restart processes between arms to clear workload calibration,
prefix history and reservations. Do not edit a file used by running workers.

| PD_PROFILE | Starting point |
| --- | --- |
| baseline | All listed optimizations off, HTTP byte scoring, unchanged K5 graph and safety checks |
| stable | Default behavior of the previous adapter, with token scoring and the original worker optimizations |
| experimental | Stable plus decode page balancing, long prefix ties, receive window and both adaptive standby policies |
| custom | All switches off until explicitly selected, intended for isolated combinations |

Baseline still uses the PD6 integration, real K5, the existing static
prefill placement and native KV validation. Stable names a default set and
does not certify a performance gain. Experimental requires the pinned
[decode scheduler patch](patches/vllm-decode-receive-window.patch).
Keep the slot count consistent across the proxy and D processes.

| Role | Control | Behavior |
| --- | --- | --- |
| Prefill | `AX_EP_PRIME`, `AX_QLI_PRIME` | Independent attention epilogue and QLI preloading, both on in stable |
| Proxy | `AX_P_TOKEN_WORK`, `AX_D_TOKEN_WORK` | Estimate P and D load independently, both on in stable. Off uses the original wire bytes |
| Proxy | `AX_D_PREFIX_TIE`, `AX_D_LONG_PREFIX` | Prefer matching prefixes on ties. Extended history requires prefix ties. With extension off the original hint bounds apply |
| Proxy | `AX_D_BALANCE`, `AX_D_SOFT_PAGES` | Route by page pressure in place of D token scoring. Explicit D token scoring conflicts. Use auto or a positive fixed limit |
| D | `PD_REUSE_PACKED`, `PD_BATCH_WINDOW`, `PD_COMPACT_HISTORY` | Reuse packed pages, batch the KV window, compact history updates. All on in stable |
| D | `PD_ASYNC_TAIL`, `PD_EMPTY_POLL` | Defer eligible fixed-length tails and overlap empty polls, both on in stable |
| D | `PD_RECEIVE_WINDOW` | Permit a standby transfer, off in stable. Also accepts the legacy environment name |
| D | `PD_DYNAMIC_RESERVE`, `PD_DYNAMIC_RETRY` | Require the receive window. Off selects a 512-page margin or an eight-step retry delay independently |
| D | `PD_FAST_IDS`, `PD_WINDOW_TIMES` | Optional C helper and timing probe. Off in all profiles unless explicitly enabled |
| Proxy and D | `PYPTO_VLLM_DECODE_SLOTS` | Active slots per rank, 1 through 8, default 5 |

With stable or experimental, enabling ties or standby also enables its child
defaults unless explicitly overridden. Baseline and custom leave children off.
The page threshold defaults to auto in stable and experimental and 19600 in
baseline and custom. It has no effect when pressure balancing is disabled.

For a single-variable standby comparison, prepare the patched D image and
use the same file for both arms. Change only the retry override in a fresh
shell. Preview does not allocate devices or start a server.

```bash
export PD_EXPERIMENT_FILE="$PWD/$adapter/experiment.example.json"
python3 -B "$adapter/v41_pd/experiments.py" decode
PD_DYNAMIC_RETRY=1 python3 -B "$adapter/v41_pd/experiments.py" decode
```

For the actual second arm, export `PD_DYNAMIC_RETRY=1` before sourcing the
adapter. Unknown JSON keys, duplicates, invalid booleans and missing parent
switches are rejected. Only the role being started is resolved. Preview each
role before a new deployment.

Startup emits one-line `V41_EXPERIMENT` JSON records to stderr with effective
per-role flags, a configuration digest, the adapter source digest and Git
HEAD when available. An exported tree can have a null Git revision.
Worker records include verified image and scheduler digests and the vLLM
and Ascend versions. Decode records include active slots and graph geometry.
The scheduler reports standby capability separately. The graph manifest
digest appears at `graph_loaded` after artifact verification. A true flag
permits a path. Request-level hits still depend on runtime conditions.


## Environment

Use separate processes for prefill, decode and the HTTP proxy. Start each
example from the Lib repository root with the following variable set.

```bash
adapter=.github/scripts/deepseek-v4-flash-pd6-vllm-kernel
```

The role manifests pin the CPython 3.12 AArch64 image, vLLM
`0.27.1+empty`, Ascend sources, binding and scheduler dependencies.
Workers reject unexpected files or a mismatched role. Verify new images
before updating either manifest and its digest in `adapter.sh`.

Both roles use TP1, PP1, DP8, EP8, 128-token pages and real DSpark K5
sampling. Disable Engram and its offload. The image launcher supplies the
model, PyPTO ops, topology, connector addresses and service lifecycle.
Source exactly one role per fresh Bash shell before any Python imports.
Pass `"${V41_ADAPTER_ARGS[@]}"` to the existing `vllm serve` command in
the same shell, replacing any earlier worker and scheduler overrides.

### Prefill

Apply [the producer fix](patches/vllm-ascend-prefill-private-circle.patch)
only to the matching prefill plugin checkout during image preparation.
Use the original file on decode. The accepted input and output hashes are
`REPLAY_BASE` and `REPLAY_BUILD` in [source.py](v41_pd/source.py).

```bash
patch_file="$PWD/$adapter/patches/vllm-ascend-prefill-private-circle.patch"
git -C "$PREFILL_ASCEND_ROOT" -c core.autocrlf=false apply --check "$patch_file"
git -C "$PREFILL_ASCEND_ROOT" -c core.autocrlf=false apply "$patch_file"
```

Select `v41_pd.prefill.worker.WarmPrefillWorker` using the supplied
placement and attention epilogue warmup in the prefill image. The worker
preloads regular, streaming and candidate QLI specializations. Native lookup
still handles every invocation. A first-use cache mismatch fails the run.
This worker does not replace Ascend's prefill computation.

```bash
source "$adapter/adapter.sh" prefill
printf '%s\n' "${V41_ADAPTER_ARGS[@]}"
```

For an explicit routing capture, unset `PYPTO_VLLM_PLACEMENT` after sourcing
and set `PYPTO_VLLM_CAPTURE_DIR` to a writable directory.

### Decode

Install a pypto-serving build with rank-local weight slicing
(`ep_rank`, included in [#437](https://github.com/hw-native-sys/pypto-serving/pull/437))
and opt-in K5 support ([#516](https://github.com/hw-native-sys/pypto-serving/pull/516)). Use a matching PyPTO build. Follow [graph setup](PD6.md)
and supply `DSPARK_V41_DECODE` and its trusted `DSPARK_V41_SHA256` to the launcher.

```bash
export PYPTO_VLLM_DECODE_SLOTS=5  # 1 through 8. Match --max-num-seqs on every D rank.
source "$adapter/adapter.sh" decode
printf '%s\n' "${V41_ADAPTER_ARGS[@]}"
```

The script resolves Lib from its own path and rejects a conflicting
`PYPTO_LIB_ROOT`. It selects `v41_pd.decode.worker.OnlineWorker` together
with `v41_pd.decode.prefix_scheduler.PrefixScheduler`. Use asynchronous
scheduling and prefix caching. Set the per-rank token budget to at least
six times the active slots (30 for D5, 48 for D8). All active widths require
the ten-slot K5 graph. The worker slices Serving's larger host allocation
to match the graph ABI. Check KV capacity separately for the intended
context length. The K3 graph in PD6.md is not an online worker profile. Use the MultiConnector KV
consumer. The external launcher is incompatible with empty decode polls.
The scheduler requires confirmed receipt before prefix reuse. D5 and D8
are the reference configurations. Check intermediate widths on the
target device before deployment.

#### Optional decode receive window

Keep the original scheduler by default. To overlap an extra remote KV
import with active decode, apply the [receive-only hook](patches/vllm-decode-receive-window.patch)
to the pinned **decode** vLLM checkout before starting the service.

```bash
patch_file="$PWD/$adapter/patches/vllm-decode-receive-window.patch"
git -C "$VLLM_ROOT" -c core.autocrlf=false apply --check "$patch_file"
git -C "$VLLM_ROOT" -c core.autocrlf=false apply "$patch_file"
export PD_RECEIVE_WINDOW=1
```

Use the same flag on all D processes. The decode manifest pins the
patched scheduler separately. If the legacy flag `PD_D5_RECEIVE_WINDOW`
is present it must agree. To revert, reverse the patch and unset both
flags before restarting. Keep prefill on the original scheduler.

Only FCFS consumers without LoRA or encoder inputs can stage a standby
request. Full compute batches may receive one extra transfer. The extra
margin is based on prompt pages and pool capacity, on top of native and
generation reservations. Repeated allocation failure backs off until
capacity returns or the queue head changes. A new opening bypasses the
standby delay. No extra graph row is scheduled.

The Python prompt snapshot path is the default. To use the optional C
extension, install it with matching Python headers and a C compiler, then
enable the switch before starting Python.

```bash
python3 -m pip install --no-build-isolation --no-deps "$adapter/native"
export PD_FAST_IDS=1
```

### HTTP proxy

Install FastAPI, HTTPX and Uvicorn. The proxy runs directly from Lib and
does not import Serving or the NPU workers. Adjust endpoints to match
the deployment.

```bash
python3 "$adapter/pd_proxy.py" --host 127.0.0.1 --port 8000 \
    --prefiller-hosts 127.0.0.1 --prefiller-ports 8001 \
    --decoder-hosts 127.0.0.1 --decoder-ports 8002
```

Send one prompt or conversation with model `deepseek-v41`, temperature
from 0 through 1 and a positive `max_tokens` or `max_completion_tokens`.
Set `AX_D_PREFIX_TIE=1` to enable prefix ties for equally loaded decoders.
Leave it unset for 128K. Routing hints never authorize KV reuse.

The proxy scores token IDs by length and estimates text and chat tokens
from decoded content. It calibrates each category using recent validated
producer lengths. Long prefix sketches are routing hints only. To enable optional
decoder pressure balancing, set `AX_D_BALANCE=1`, set
`PYPTO_VLLM_DECODE_SLOTS` to the same value as on D, and leave
`AX_D_SOFT_PAGES=auto` (default) to scale the mean outstanding prompt
pages by the slot count. A positive integer sets a fixed per-rank
budget in 128-token pages. This counts
exported pages of outstanding requests, not physical free memory. A soft
limit affects routing only. Completion and retries release reservations
by ID. The proxy's `--timeout-keep-alive` defaults to 310 seconds.

## CPU checks

Use a fresh unallocated shell with Python 3.12, pytest, CPU PyTorch with
Gloo, proxy dependencies, PyPTO libraries and the K5 Serving build on the
import and library paths. Point `V1_CPU_ROOT` at the pinned vLLM package
directory containing `v1/outputs.py`. Run from the Lib root.

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
python3 -m pytest -q tests/contract/test_deepseek_v4_1_flash_pd6_contract.py
bash "$adapter/run_cpu.sh"
```

The script checks HTTP loopback with fake P/D backends, launch paths,
manifests, sampling, graph ABI, 30 metadata boundary cases, KV conversion, worker polling, packed
prefixes, combined first and continuation steps and eight Gloo ranks.
Both D5 and D8 exercise full slot occupancy, replacement of the last slot,
peer failure and cleanup. The fixture simulates graph outputs on CPU.
Repeat with the optional extension installed and `PD_FAST_IDS=1` to check
both prompt paths. Device graph capture, kernel execution and real
cross-host KV exchange require separate validation.
