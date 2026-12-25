# AgentX V4.1 decode experiments

This branch preserves source changes as opt-in patches. Its base is
c0801048faf883fced6f7f7316fdc5e3cd5bec38. The reviewed v41_pd adapter
in the base remains unchanged. The experimental workers instead use
the historical wzc_online package. Keep them in separate environments.

## Source map

| Files | Scope and starting point |
| --- | --- |
| profiles/01-k5-d8 | Apply to this branch for the deployed EP8 model and adapter delta. D8 uses eight active requests with a ten-slot compiled profile. |
| profiles/02-k5-d16 | Apply after 01 for sixteen slots and 96 padded rows. Rebuild all dependent graphs and buffers. |
| decode/d8 | Standalone Python and C overlay. Includes admission, early import, private page reset, wire IDs, routing and asynchronous receive. |
| decode/d16 | Apply after decode/d8 for page leases, pool accounting, routing and transfer. |
| decode/d5 | Alternative slot budget on decode/d8. |
| decode/turnover | Apply after decode/d8 for the turnover tests below. |
| decode/probe | Separate K=5 instrumented worker snapshot for D8 replay. |
| decode/worker-v4 | Alternative early issue, prefix staging, row preview and timing on decode/d8. |
| runtime/native | Source fragments for the historical guards, activation, toggles and prompt IDs. Requires a rebuilt deployment layout. |
| vllm/receive-window | Optional vLLM 0.27 scheduler patch for the matching experimental prefix scheduler. |
| replay/d8 | Single-host harness sources. Choose at most one of front, layers or c2 on top of this snapshot. |
| replay/d16 | Host replay with prefix guards, drain, CLI and state handling. fixed-d16 is an optional delta on top. |
| replay/fixed-kv | Fixed page replay and CPU checks. No request snapshots are included. |
| replay/engram-compat | Isolated 128K capture and worker compatibility experiment. Capture remains unqualified. |
| replay/profiling | Host-side profiling helpers for the companion PyPTO diagnostic. |
| tests | Isolated source fixtures for turnover, pool pressure, shutdown, state, sampling and worker staging. Some require external inputs and matching modules. |
| trials | Historical, mutually incompatible source deltas. Review individually against their original parents. |

For the two main profiles use the matching
[Serving branch](https://github.com/zxx0288/pypto-serving/tree/232a5b5e633b36c3edef8861d4733009afa73675/experiments/agentx_v41)
and set PYPTO_V41_DSPARK_K=5 before importing the historical runtime.
The [Ascend fork](https://gitcode.com/zhangxinxing_xx/vllm-ascend-dsnext/tree/experiments/agentx-v41-20261225)
has the prefill worker, proxy and P7 changes. The
[PyPTO patch](https://github.com/zxx0288/pypto/tree/06718d3ab2ce2a642223cb5c8362009576be5a5b/experiments/agentx_v41)
is optional and applies only to the eager diagnostic.

## Reproduce the CPU turnover tests

Run from the repository root with Python 3.11 and Git. This only creates
a disposable source tree and uses synthetic inputs.

```sh
set -eu
p="$PWD/experiments/agentx_v41"
(cd "$p" && sha256sum -c SHA256SUMS)
work=$(mktemp -d)
cd "$work"
for patch in decode/d8 decode/turnover tests/turnover
do
    git -c core.autocrlf=false apply --check "$p/$patch.patch"
    git -c core.autocrlf=false apply "$p/$patch.patch"
done
python -B test_turnover.py
```

For a D16 worker use decode/d8 followed only by decode/d16 in a fresh
working directory. Do not mix the D8 turnover and D16 variants.
Use a separate disposable Git checkout for the model profiles.
Apply profiles/01-k5-d8.patch there, then profiles/02-k5-d16.patch for D16.
Use git apply --check before each application.

## Historical experiments

- Pipeline, issue, combo and gaps explore staging and overlapping admission.
  The first two also retain integration tests for an earlier v41_pd layout.
- Gap observation, gap4, gap5, gap5-worker, d1c07f22, next, fuse and ops
  capture distinct worker and operator experiments. Their deployment trees
  used integration/ and ports/ prefixes. The snapshots overlap.
- CDF, split, topk66, topk67, megamoe and moe-wait preserve sampling, KV
  transfer and operator variants. The identical live61 and CDF sources
  are stored once. K3, k3-plugin, capture and engram-r8 predate K=5.
- D16-wave, d16-shutdown and d16-operators preserve the sampling failure
  investigation, shutdown path and MHC/QKV changes. The known cancellation
  failures in the D8 high-concurrency and D16 runs remain open validation
  issues. A completed run alone does not certify these variants.

## Validation boundary

The D8 and D16 model and overlay chains were reconstructed and compared
with their source snapshots after path normalization. The turnover suite
passed 12 CPU tests. The scheduler patch round-tripped between the
following SHA-256 values using LF line endings.

```text
base      c67bda2886b52865ddafabaae7d797c359e930752f374421a33e537d94a5f45a
candidate 7fe370fa7b95c6dc2650b511b446b6253c592301bddcbb32c9b3433aa08ebcbd
```

The scheduler change is external to the reviewed adapter's core checks.
Archived trial diffs were checked for patch syntax only unless listed
above. These are source snapshots, with no new hardware qualification.
Machine paths, fixture names and hosts have been removed or parameterized.
Provide MODEL_PATH, MODEL_CACHE_PATH, DECODE_HOST, AGENTX_FIXTURE_NAME
and AGENTX_DECODE_TEMPLATE where referenced. Rebuild local manifests and
pins after relocation. Preserve the guards when doing so. Private inputs,
compiled graphs, installation trees, queue controllers, secrets, service
logs and model files are excluded.
