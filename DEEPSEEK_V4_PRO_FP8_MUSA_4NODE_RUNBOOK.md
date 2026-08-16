<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# DeepSeek-V4 Pro FP8 four-node MUSA runbook

This document records the four-node validation of
`DeepSeek-V4-Pro-FP8` with xLLM in the `wjm_xllm` container. The validation
was performed on 2026-08-16 (Asia/Shanghai) and did not reset any MUSA
device.

The validated source changes are already committed on the current topic
branch. `b8012f94` adds mixed-BF16 `wo_a` loading, per-node process-group host
resolution, and the opt-in DP MoE gather path; `d2f79afa` makes invalid DP
MoE-gather topology fail fast. The unrelated dirty files in the worktree are
not part of this validation. The runtime artifact is identified by the
SHA256 recorded below; a later rebuild must reproduce that hash or record a
new artifact and validation result.

## Validated topology

| Host | Node rank (global worker ranks) | MUSA devices | Service |
| --- | ---: | ---: | --- |
| `10.121.38.90` | 0 (0-7) | 0-7 | API `18084`, master store `20848` |
| `10.121.38.92` | 1 (8-15) | 0-7 | worker only |
| `10.121.38.94` | 2 (16-23) | 0-7 | worker only |
| `10.121.38.96` | 3 (24-31) | 0-7 | worker only |

The run uses 32 workers (eight per host), `DP=2`, `EP=32`, `CP=1`, and
`TP=16` within each DP replica. The model has 384 routed experts, so each
expert-parallel rank owns 12 experts. The model and source paths are:

```text
model: /data/nfs_shared/models/DeepSeek-V4-Pro-FP8
source: /data/nfs_shared/jiaming.wang/code/c1/xllm-musa
container: wjm_xllm
ops: /data/nfs_shared/jiaming.wang/pd_1p1d/mate_ops_0.2.4
```

The model is mixed precision: `attn.wo_a.weight` is dense BF16, while the
other applicable dense and routed-expert weights are block-wise FP8 E4M3 with
UE8M0/F32 scales. Set `XLLM_DSV4_MUSA_WO_A_DENSE=1` for this checkpoint so
the dense projection is not registered as an FP8 parameter without a scale.
Do not set this override for a checkpoint whose `wo_a.weight` is genuinely
FP8; leave it unset (or set it to `0`) so that the FP8 scale is applied.

## Runtime configuration

The following settings are the known-good baseline for this topology:

```bash
export XLLM_DISTRIBUTED_NODE_ADDRS=10.121.38.90,10.121.38.92,10.121.38.94,10.121.38.96
export FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/pd_1p1d/mate_ops_0.2.4
export XLLM_DSV4_MUSA_WO_A_DENSE=1
export XLLM_DSV4_MUSA_MATE_FP8_MOE=1
export XLLM_DSV4_MUSA_FP8_MOE_SELECTED_EXPERT_MATE=1
export XLLM_DSV4_MUSA_FP8_MOE_REFERENCE=0
export XLLM_DSV4_MUSA_DP_MOE_GATHER=1
export XLLM_DSV4_MUSA_FUSED_ROUTE=1
export XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE=0
export XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT=0
export XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE=0
export XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE=0
export XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE=0
export XLLM_USE_CUSTOM_ALLREDUCE=0
export XLLM_FORCE_SPAWN_LOCAL_WORKERS=1
export XLLM_DISABLE_MUSA_BACKEND_INIT=1
unset MUSA_BACKEND_INIT_SO
unset LD_PRELOAD
```

Use `--max_memory_utilization=0.90`, `--max_tokens_per_batch=32`,
`--max_tokens_per_chunk_for_prefill=32`, `--max-seqs-per-batch=1`, and
`--max_concurrent_requests=1`. Disable graph capture, prefix cache, chunked
prefill, prefill SP, and schedule overlap during bring-up. The external
`libmusa_backend_init.so` must not be preloaded: the validated binary already
initializes the MUSA backend, and preloading the shim a second time caused a
dispatcher-registration segfault before model loading.

Start each rank with a daemon-detached Docker exec and keep the xLLM command
in the foreground inside that exec. Do not use `docker exec -it` for a
long-running rank. Redirect each rank to an absolute log path under the
experiment directory so that an SSH disconnect cannot hide startup failures.
The rank-specific launcher variables are:

```bash
export MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Pro-FP8
export MODEL_NAME=DeepSeek-V4-Pro-FP8
export XLLM_BIN=/data/nfs_shared/jiaming.wang/dsv4_pro_fp8_4node_xllm_9092969496/bin/fp8_dp2_gather_selected_mate/xllm
export DEVICES=musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
export DP_SIZE=2 EP_SIZE=32 CP_SIZE=1 NNODES=4 NODE_RANK=<0..3>
export MASTER_NODE_ADDR=10.121.38.90:20848 PORT=18084 BLOCK_SIZE=128
export MAX_MEMORY_UTILIZATION=0.90 MAX_TOKENS_PER_BATCH=32
export MAX_TOKENS_PER_CHUNK_FOR_PREFILL=32
export MAX_SEQS_PER_BATCH=1 MAX_CONCURRENT_REQUESTS=1
export ENABLE_PREFIX_CACHE=false ENABLE_IN_BATCH_PREFIX_CACHE=false
export ENABLE_CHUNKED_PREFILL=false ENABLE_PREFILL_SP=false
export ENABLE_SCHEDULE_OVERLAP=false ENABLE_GRAPH=0
exec bash run_xllm_musa.sh
```

## Readiness and evidence

The validated artifacts were staged under:

```text
/data/nfs_shared/jiaming.wang/dsv4_pro_fp8_4node_xllm_9092969496/
  attempt6_dp2_gather_selected_mate/
```

The staged xLLM and worker SHA256 values were:

```text
xllm:        b358bc82e33f267a7ddcde5ecc3725a429b8e928f005ede996a9c071a92bf626
spawn_worker:2b16bf502cd328f510008283244f2eec58d1bc1d1ae22c19af7844beb1fc123a
```

On rank 0, both checks returned HTTP 200 after all 32 workers loaded the
model:

```bash
curl -sf http://10.121.38.90:18084/health
curl -sf http://10.121.38.90:18084/v1/models
```

Request-time logs on all four nodes included both of these markers:

```text
[DSV4_MUSA_DP_MOE_GATHER] gathered routed input and metadata before EP collective
[DSV4_MUSA_FP8_MOE_SELECTED_EXPERT] Mate blockwise kernel active
```

The same request wave had no `FP8_MOE_REFERENCE`, OOM, FATAL, segmentation
fault, or MUSA launch-timeout entries. The HC-pre shape message that falls
back to the xLLM HC kernel is a nonfatal warning for this configuration.

## Attempt history

The append-only experiment log records the following bring-up sequence:

* The first `max_memory_utilization=0.80` run loaded the weights but left zero
  KV-cache capacity. The successful baseline uses `0.90`.
* A DP4/EP32 single-request run reached the first MoE collective with
  different token counts on the DP replicas (`14` versus `1`) and eventually
  hit a MUSA watchdog timeout. This is why the accepted topology uses DP2 and
  the explicit DP MoE gather.
* The first DP2/gather/selected-Mate launch preloaded the external backend-init
  shim and segfaulted during Torch dispatcher registration, before model
  loading. The accepted launch disables that shim and leaves only the binary's
  built-in MUSA initialization enabled.
* The final attempt loaded all 32 workers, emitted the gather and selected-Mate
  kernel-active markers on all nodes, and passed the thinking-aware arithmetic
  smoke test documented below.

The corresponding append-only record is:

```text
/data/nfs_shared/jiaming.wang/dsv4_pro_fp8_4node_xllm_9092969496/experiment.log
```

## Math smoke test

DeepSeek-V4 has a thinking-aware chat format. A reliable arithmetic smoke
test therefore enables thinking explicitly instead of treating a short
non-thinking completion as a token-level oracle:

```json
{
  "model": "DeepSeek-V4-Pro-FP8",
  "messages": [
    {"role": "user", "content": "13/7=? Reply with only decimal"}
  ],
  "chat_template_kwargs": {"thinking": true},
  "temperature": 0,
  "top_p": 1,
  "max_tokens": 128,
  "stream": false
}
```

The request returned HTTP 200 with `finish_reason=stop` and the final value
`1.857142857142857...`, which is the correct decimal expansion of `13/7`.
The response also contained the model's reasoning before `</think>`; this is
expected when `thinking=true`. A separate `2+2` request returned `4`.

For completeness, a short request without the thinking template returned
`0.` and an assistant-prefix probe returned `**`. Those probes are retained
in the experiment artifacts but are not used as precision acceptance criteria:
they omit the model's required reasoning/chat format. The accepted arithmetic
evidence is the thinking-aware request above, saved as
`attempt6_dp2_gather_selected_mate/thinking_math_response.json`.

## Failure notes and cleanup policy

* A DP4/EP32 single request sent different token counts to the world EP
  collective (`14` on rank 0 versus `1` on other replicas), eventually causing
  a MUSA watchdog timeout. DP2 plus the DP MoE gather makes the EP input shape
  identical before the collective and slices the result back to each DP rank.
* `max_memory_utilization=0.80` left zero KV-cache capacity after loading the
  Pro-FP8 weights. `0.90` leaves a positive cache and was used for validation.
* If memory pressure requires cleanup, terminate only the exact xLLM and
  `spawn_worker` process group for this experiment. Never reset a MUSA device.
  The prior failed-shim cores were removed by exact path only; model files and
  unrelated core files were not touched.

The append-only experiment record is:

```text
/data/nfs_shared/jiaming.wang/dsv4_pro_fp8_4node_xllm_9092969496/experiment.log
```
