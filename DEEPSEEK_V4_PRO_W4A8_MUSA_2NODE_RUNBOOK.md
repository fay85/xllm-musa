# DeepSeek-V4 Pro W4A8 MUSA Two-Node Runbook

This document records the configuration that loaded and served
`DeepSeek-V4-Pro-W4A8` on two 8-GPU MUSA nodes, including the correctness fixes
required for the checkpoint's mixed FP8 and signed-INT4 representation.

## Validated environment

| Item | Value |
| --- | --- |
| Rank 0 / API node | `10.121.38.94` |
| Rank 1 | `10.121.38.96` |
| Container on each node | `wjm_xllm` |
| GPUs | 8 MTT S5000 per node, 80 GiB per GPU |
| Model | `/data/nfs_shared/jiaming.wang/DeepSeek-V4-Pro-W4A8` |
| Shared source | `/data/nfs_shared/jiaming.wang/code/c1/xllm-musa` |
| Experiment root | `/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496` |
| Parallel layout | `NNODES=2`, `DP=1`, `EP=16`, `CP=1` |
| Rank 0 API | `http://10.121.38.94:18051` |
| Master rendezvous | `10.121.38.94:19749` |

The validated build was based on
`deepseek-v4-musa-mtp-fullgraph-clean-20260805@54450cbe`. Authentication and
sudo credentials are intentionally not stored in this repository.

### Validated binaries

The staged binaries were under
`$EXPERIMENT_ROOT/bin/w4a8_compat`:

| Binary | Size | SHA-256 |
| --- | ---: | --- |
| `xllm` | 300402296 | `b7d313c986b93da4ba35fb05b94f49b0d08d4e1077604d0d0b7f0c11e49a7034` |
| `spawn_worker` | 276218056 | `d650880f237c63bc8b02046ed6a6efc2b34f800cae682ae4420e9ef6a4b1ab79` |

Always verify both nodes see the same hashes before starting a distributed
run. The model and binaries reside on NFS, so a stale attribute cache can make
timestamps misleading; use `sha256sum` as the final check.

## Why the original path failed

The checkpoint is not compatible with the historical xLLM FP4 assumptions:

1. Its `quant_method` is `w4afp8`: routed experts are packed W4 weights, while
   dense projections are block-wise FP8. MUSA common linear layers dispatch
   FP8 scale loading through the canonical `fp8` method. Treating the entire
   checkpoint as an unknown quantization type copied FP8 codes into BF16
   tensors without applying their block scales.
2. Routed expert scales use the Hugging Face suffix `weight_scale_inv` and the
   Group-128 shape `[out, in / 128]`. The old loader only accepted `scale` with
   a Group-32 shape.
3. Each packed expert byte contains two signed, two's-complement INT4 values,
   with the low nibble first. The old dequantizer interpreted the nibbles as
   NVFP4 E2M1. This produced a large negative bias and repetitive invalid text.
4. Fully resident routed experts exhausted an 80 GiB GPU near the end of model
   loading. Typical failures occurred while allocating the final 252 or 504
   MiB expert buffer after roughly 77 GiB had already been allocated.

The working implementation therefore:

- normalizes `w4afp8` to the dense FP8 loading path on MUSA;
- accepts `weight_scale_inv` and retains compact Group-128 scales;
- adds an explicit signed-INT4 mode to FP4 dequantization while preserving the
  legacy NVFP4 E2M1 mode;
- keeps each rank's full routed-expert tensors in host memory and transfers
  only selected experts to MUSA for eager execution;
- avoids a second full-layer GPU staging allocation during weight loading; and
- prevents Group-128 or CPU-resident weights from entering the Group-32
  grouped FP4 GEMM path.

The two-node `EP=16` layout also creates singleton process groups. Their local
TCP store must use `127.0.0.1`; otherwise a remote rank can try to create its
singleton store on the rank-0 host.

## Required runtime configuration

The following configuration corresponds to the validated `final_fast` run.
Graph capture and grouped FP4 GEMM must remain disabled while the eager CPU
expert-offload path is in use.

```bash
export XLLM_DISABLE_MUSA_BACKEND_INIT=1
unset MUSA_BACKEND_INIT_SO
unset XLLM_DSV4_MUSA_FP8_FORCE_DEQUANT

export XLLM_DSV4_MUSA_FP4_EXPERT_CPU_OFFLOAD=1
export XLLM_DSV4_MUSA_FP4_SCALE_STORAGE_UINT8=0
export XLLM_DSV4_MUSA_FUSED_FP4_UNPACK=1
export XLLM_DSV4_MUSA_FUSED_TOPK=1
export XLLM_DSV4_MUSA_FUSED_ROUTE=1
export XLLM_DSV4_MUSA_DISABLE_SHARED_EXPERT=0
export XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=0
export XLLM_DSV4_MUSA_MATE_FP8_LINEAR=0
export XLLM_DSV4_MUSA_MATE_FP8_MOE=0

export XLLM_DSV4_MUSA_MATE_HC_PRE=0
export XLLM_DSV4_MUSA_FUSED_HC_PRE_COMBINE=0
export XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE=0
export XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM=0
export XLLM_DSV4_MUSA_FUSED_HC_PREFILL_RSQRT=0

export XLLM_DSV4_MUSA_TRACE_WEIGHTS=0
export XLLM_DSV4_MUSA_TRACE=0
export XLLM_DSV4_MUSA_TRACE_VALUES=0
export ENABLE_GRAPH=0
export ENABLE_GRAPH_VMM_POOL=0
export DECODE_PIECEWISE_GRAPH=0
export ENABLE_PREFILL_PIECEWISE_GRAPH=0

export MAX_MEMORY_UTILIZATION=0.45
export MAX_SEQS_PER_BATCH=1
export MAX_TOKENS_PER_BATCH=32
export MAX_TOKENS_PER_CHUNK_FOR_PREFILL=32
export MAX_CONCURRENT_REQUESTS=1
export ENABLE_PREFIX_CACHE=false
export ENABLE_IN_BATCH_PREFIX_CACHE=false
export ENABLE_CHUNKED_PREFILL=false
export ENABLE_PREFILL_SP=false
export ENABLE_SCHEDULE_OVERLAP=false
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:False
```

`XLLM_DSV4_MUSA_FP4_SCALE_STORAGE_UINT8=0` is intentional. The validated run
uses BF16 persistent Group-128 scales; the optional uint8 scale experiment is
not part of the accepted configuration.

## Starting the service

Run the following inside `wjm_xllm` on each node after exporting the common
configuration above. Set `NODE_RANK=0` on `10.121.38.94` and `NODE_RANK=1` on
`10.121.38.96`.

```bash
export NODE_RANK=0  # use 1 on 10.121.38.96
export EXPERIMENT_ROOT=/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496
export XLLM_BIN=${EXPERIMENT_ROOT}/bin/w4a8_compat/xllm
export MODEL_PATH=/data/nfs_shared/jiaming.wang/DeepSeek-V4-Pro-W4A8
export MODEL_NAME=DeepSeek-V4-Pro-W4A8
export DEVICES=musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
export DP_SIZE=1
export EP_SIZE=16
export CP_SIZE=1
export NNODES=2
export MASTER_NODE_ADDR=10.121.38.94:19749
export COMMUNICATION_BACKEND=mccl
export FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/pd_1p1d/mate_ops_0.2.4
export LOG_DIR=${EXPERIMENT_ROOT}/signed_int4_final_fast_node${NODE_RANK}

cd /data/nfs_shared/jiaming.wang/code/c1/xllm-musa
ulimit -c 0
bash ./run_xllm_musa.sh --background \
  --model-path "${MODEL_PATH}" \
  --model-name "${MODEL_NAME}" \
  --port 18051 \
  --devices "${DEVICES}" \
  --dp-size 1 \
  --ep-size 16 \
  --cp-size 1 \
  --nnodes 2 \
  --node-rank "${NODE_RANK}" \
  --master-node-addr "${MASTER_NODE_ADDR}" \
  --communication-backend mccl \
  --max-memory-utilization 0.45 \
  --max-seqs-per-batch 1 \
  --max-tokens-per-batch 32 \
  --max-concurrent-requests 1
```

Start rank 0 first, wait approximately eight seconds, and then start rank 1.
Only rank 0 exposes the HTTP API; the lack of an API listener on rank 1 is
expected.

## Readiness checks

Wait for `Application startup complete` in the rank-0 log, then run:

```bash
curl -fsS --max-time 5 http://10.121.38.94:18051/health >/dev/null
curl -fsS --max-time 5 http://10.121.38.94:18051/v1/models
```

The model response must contain `DeepSeek-V4-Pro-W4A8`. Also verify that each
node has one `xllm` process and eight live `spawn_worker` processes. The
validated steady-state HBM usage was approximately 37.44-37.53 GiB per GPU.

Do not use a GPU reset as a recovery or cleanup step. To stop the service,
identify the exact `xllm` master processes from their complete command lines,
send them `SIGTERM`, and verify their corresponding workers have exited before
starting another run.

## Correctness validation

### Signed-INT4 kernel regression

The MUSA regression test covers all 16 nibble codes in both signed-INT4 and
legacy NVFP4 modes:

```text
DeepseekV4CacheOpsTest.Fp4DequantizeDecodesSignedInt4AndNvFp4
```

The validated result was one passing test in 3461 ms. The signed order is
`0, 1, ..., 7, -8, ..., -1`; the legacy path remains
`0, 0.5, 1, 1.5, 2, 3, 4, 6` with the sign-bit variants.

### End-to-end arithmetic smoke

Send a deterministic thinking-mode request:

```bash
curl -sS --max-time 600 \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Pro-W4A8",
    "messages": [{"role": "user", "content": "13/7=? Reply with only decimal"}],
    "chat_template_kwargs": {"thinking": true},
    "max_tokens": 128,
    "temperature": 0.0,
    "stream": false
  }' \
  http://10.121.38.94:18051/v1/chat/completions
```

Validated result on 2026-08-16:

```text
HTTP status:       200
finish_reason:     stop
prompt_tokens:     12
completion_tokens: 97
elapsed:           131.4 s
final answer:      1.8571428571428571
```

This closes the original repeated-token failure and exercises dense FP8
loading, signed-INT4 expert dequantization, routing, CPU expert offload, and
two-node communication. It is a smoke test, not a substitute for a full model
accuracy evaluation.

## Known limitations

- CPU expert offload is a correctness-oriented bring-up path. The observed
  generation speed was approximately 0.8 token/s, and aggregate host-memory
  use was roughly 1 TiB per node.
- Graph capture, grouped FP4 GEMM, prefix cache, chunked prefill, schedule
  overlap, and multi-request serving were not enabled in the accepted run.
- `MAX_TOKENS_PER_BATCH=32` rejects manual prompts longer than 32 tokens. That
  is a configured scheduler limit rather than a model-precision failure.
- Signed INT4 is currently selected from the checkpoint's Group-128 expert
  scale representation. A future format should carry an explicit packed
  4-bit format field instead of relying on this checkpoint-specific invariant.
- The arithmetic smoke and dequantization unit test do not establish complete
  numerical equivalence with a reference serving stack.
- The two nodes reported different MUSA driver versions during validation
  (`5.1.0-server` on rank 0 and `3.3.5-server` on rank 1). The run succeeded,
  but aligning driver versions is recommended before production use.

## Logs and experiment record

```text
/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496/experiment.log
/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496/s4_kernel_unit_test.log
/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496/signed_int4_final_fast_node0/
/data/nfs_shared/jiaming.wang/dsv4_pro_w4a8_2node_xllm_w4a8_9496/signed_int4_final_fast_node1/
```

Record binary hashes, launch parameters, readiness, request IDs, results, and
failures in `experiment.log` for every follow-up run.
