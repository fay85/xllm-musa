# DeepSeek V4 Flash MUSA 1P1D Runbook

## Validated topology

The following topology was validated on 2026-08-12:

| Role | Host | Container | Ports |
| --- | --- | --- | --- |
| Prefill | `10.121.38.90` | `wjm_xllm` | HTTP `18190`, PD `27790`, Mooncake `26090-26097` |
| Decode | `10.121.38.94` | `wjm_xllm` | HTTP `18194`, PD `27890`, Mooncake `26190-26197` |
| Control plane | `10.121.38.92` | `cmz` | etcd `2489`, service HTTP `29888`, RPC `29889` |

The tested model is:

```text
/data/nfs_shared/jiaming.wang/DeepSeek-V4-Flash-FP8
```

Do not reset a MUSA device during deployment or cleanup. Stop stale processes
with `kill` on the host or in the owning container.

## Current restrictions

The snapshot implementation currently requires all of the following:

```text
DP=1
CP=1
same EP topology on P and D
max_concurrent_requests=1
max_seqs_per_batch=1
MTP disabled
graph disabled
schedule overlap disabled
chunked prefill disabled
prefix cache disabled
prefill SP disabled
Mooncake PULL mode
```

The validated topology uses `EP=8`, one worker per MUSA device.

## Control plane

Run these commands inside the `cmz` container on `10.121.38.92`. Use a
dedicated etcd port so the test does not share stale xLLM registrations.

```bash
rm -rf /tmp/xllm-dsv4-pd-etcd
nohup /workspace/etcd-v3.7.1/etcd \
  --name xllm-dsv4-pd \
  --data-dir /tmp/xllm-dsv4-pd-etcd \
  --listen-client-urls http://0.0.0.0:2489 \
  --advertise-client-urls http://10.121.38.92:2489 \
  --listen-peer-urls http://127.0.0.1:2490 \
  --initial-advertise-peer-urls http://127.0.0.1:2490 \
  --initial-cluster xllm-dsv4-pd=http://127.0.0.1:2490 \
  --initial-cluster-state new \
  >/tmp/xllm-dsv4-pd-etcd.log 2>&1 &

nohup /workspace/xllm-service/build-cmake331-native/xllm_service/xllm_master_serving \
  --etcd_addr=127.0.0.1:2489 \
  --http_server_port=29888 \
  --rpc_server_port=29889 \
  --tokenizer_path=/data/nfs_shared/models/DeepSeek-V4-Flash \
  --logtostderr=true \
  >/tmp/xllm-dsv4-pd-master.log 2>&1 &
```

## Common instance environment

Run each instance from the repository directory inside `wjm_xllm`. Set
`XLLM_BIN` to the binary produced from this source tree.

```bash
export MODEL_PATH=/data/nfs_shared/jiaming.wang/DeepSeek-V4-Flash-FP8
export MODEL_NAME=DeepSeek-V4-Flash-FP8
export XLLM_BIN=/path/to/validated/xllm
export DEVICES=musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
export DP_SIZE=1
export EP_SIZE=8
export CP_SIZE=1
export BLOCK_SIZE=128
export MAX_MEMORY_UTILIZATION=0.75
export MAX_SEQS_PER_BATCH=1
export MAX_CONCURRENT_REQUESTS=1
export ENABLE_DISAGG_PD=1
export KV_CACHE_TRANSFER_TYPE=Mooncake
export KV_CACHE_TRANSFER_MODE=PULL
export ETCD_ADDR=10.121.38.92:2489
export ENABLE_PREFIX_CACHE=false
export ENABLE_CHUNKED_PREFILL=false
export ENABLE_PREFILL_SP=false
export ENABLE_SCHEDULE_OVERLAP=false
export ENABLE_GRAPH=0
export NUM_SPECULATIVE_TOKENS=0
export XLLM_USE_CUSTOM_ALLREDUCE=0
export XLLM_FORCE_SPAWN_LOCAL_WORKERS=1
export XLLM_DSV4_PD_SNAPSHOT_SLOT_BYTES=1073741824
export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS=60
export FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.2/mp31/cached_ops
```

The default process-group probe timeout in the current base branch is four
seconds, which is too short for an EP8 cold start on this topology. Keep the
explicit 60-second value. `FLASHINFER_OPS_PATH` is also required at runtime;
omitting it causes DeepSeek attention to fail fast on the first request.

## Start Prefill

Run inside `wjm_xllm` on `10.121.38.90`:

```bash
export INSTANCE_ROLE=PREFILL
export PORT=18190
export MASTER_NODE_ADDR=10.121.38.90:29790
export TRANSFER_LISTEN_PORT=26090
export DISAGG_PD_PORT=27790
export LOG_DIR=/data/nfs_shared/jiaming.wang/pd_1p1d/logs/prefill
bash run_xllm_musa.sh --background
```

## Start Decode

Run inside `wjm_xllm` on `10.121.38.94`:

```bash
export INSTANCE_ROLE=DECODE
export PORT=18194
export MASTER_NODE_ADDR=10.121.38.94:29794
export TRANSFER_LISTEN_PORT=26190
export DISAGG_PD_PORT=27890
export LOG_DIR=/data/nfs_shared/jiaming.wang/pd_1p1d/logs/decode
bash run_xllm_musa.sh --background
```

Wait until the service exposes the model:

```bash
curl -sS http://10.121.38.92:29888/v1/models
```

## End-to-end validation

```bash
curl -sS http://10.121.38.92:29888/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Flash-FP8",
    "prompt": "The capital of China is",
    "max_tokens": 8,
    "temperature": 0
  }'
```

A successful client response is necessary but not sufficient. Confirm all of
the following log events:

```text
P: FREE -> ACQUIRED -> READY -> TRANSFERRING -> RESTORED -> FREE
P: DSV4 MUSA PD snapshot ready
D: DSV4 MUSA PD exact-byte snapshot PULL completed
D: restore_complete=1 and native_direct_scatter_used=1
D: DSV4 PD decode committed transferred prompt KV
```

For the validated EP8 request, every rank transferred a `55,516,160` byte
snapshot with 332 entries and all 43 layers selected. The ABI fingerprint was
`18292779241505376706`.

## Known performance note

If the expected mate mega-MoE AOT object is not present under
`/root/.cache/mate`, xLLM falls back to the compatible kernel path. This is
functionally correct but has higher latency. Build the matching AOT objects
with `tools/mate_moe_ops/build_mate_mega_moe_ops.py` before performance
measurement.

## Rerun record: 2026-08-16

The canonical 1P1D path was rerun on 2026-08-16 (China Standard Time) after
stopping only the prior four-node Pro-FP8 processes that occupied the cards.
No GPU reset was performed.

| Component | Host/container | Endpoint | Runtime binary |
| --- | --- | --- | --- |
| Control plane | `10.121.38.92` / `cmz` | etcd `2489`, HTTP `29888`, RPC `29889` | xLLM master service |
| Prefill (P) | `10.121.38.90` / `wjm_xllm` | HTTP `18190`, master `29790`, transfer `26090`, PD `27790` | `/data/nfs_shared/cmz/pd_1p1d/bin_target_54450cbe/xllm` |
| Decode (D) | `10.121.38.94` / `wjm_xllm` | HTTP `18194`, master `29794`, transfer `26190`, PD `27890` | same binary |

The model was `/data/nfs_shared/jiaming.wang/DeepSeek-V4-Flash-FP8`, with
`DP=1`, `EP=8`, `CP=1`, block size 128, maximum memory utilization 0.75,
one sequence/concurrent request, chunked prefill/prefix cache/prefill-SP/
schedule overlap/graph disabled, and Mooncake `PULL` transfer. The binary
SHA256 was
`c1bf05e7b4f02b8434ed559d4a0b369599700cbf86c59dc4ea01ea44ccb4f952`.
The run used the historical cache path
`FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.2/mp31/cached_ops` and etcd
`10.121.38.92:2489` consistently on both instances.

The deterministic request was:

```json
{"model":"DeepSeek-V4-Flash-FP8","prompt":"Final target build: 6 + 7 =","max_tokens":4,"temperature":0}
```

It returned `text=" 13\n   "` (the answer is `13`; `completion_tokens=4`,
`finish_reason=length`). The saved response is
`/data/nfs_shared/jiaming.wang/pd_1p1d/rerun_flash_fp8_20260816_0920/math_6plus7.json`.

For request id
`cmpl-8432316273831854197-eEh5L6VyBgvMHrN6Aa63sd`, the P log recorded eight
`DSV4 MUSA PD snapshot ready` events, each with `bytes=49,382,656`,
`entries=250`, `layer_count=43`, and ABI fingerprint
`8694769930791763546`. The slot transitions were
`FREE -> ACQUIRED -> READY -> TRANSFERRING -> RESTORED -> FREE`.
The D log recorded eight exact-byte PULLs with the same byte count, entries,
layers, and ABI fingerprint; each had `restore_complete=1` and
`native_direct_scatter_used=1`. The run logs are:

```text
/data/nfs_shared/jiaming.wang/pd_1p1d/rerun_flash_fp8_20260816_0920/prefill.log
/data/nfs_shared/jiaming.wang/pd_1p1d/rerun_flash_fp8_20260816_0920/decode.log
```

Both instances remained alive after the request (one xLLM process plus eight
workers each), and the final log scans found no OOM, FATAL, segmentation-fault,
MUSA launch-timeout, or related error. A nonfatal missing Mega-MoE AOT warning
was present; the compatible fallback path still completed the request and the
full snapshot transfer.
