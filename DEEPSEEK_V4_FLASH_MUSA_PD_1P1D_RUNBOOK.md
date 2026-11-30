# DeepSeek V4 Flash MUSA 1P1D Runbook

## 当前优化版 Linux 脚本执行顺序（2026-08-17）

本节记录当前 DeepSeek-V4-Flash-FP8 的优化版 1P1D 启动契约。后面的
`2026-08-12` 章节是历史基线，不能覆盖本节的二进制、环境变量、端口和
启动顺序。

### 当前状态

- Q5 已在 `worker38090`（Prefill）和 `worker38094`（Decode）完成 6 个严格
  请求、自然 needle、停服和最终归档。Q5 目录是不可变证据，原脚本包含
  防重复执行门禁，**不得直接重跑或删除后复用**。
- Q5 的 `2500+1500` 四轮 TPOT 为 `44.672 / 44.598 / 44.779 /
  44.727 ms`，中位数为 `44.6995 ms`，即约 `22.3716 tok/s`。这次运行被
  标记为 `integration_diagnostic_only`，不能作为公平 SGLang 基线。
- Q6 是把同一运行契约迁移到 `worker38092`（Prefill）和
  `worker38094`（Decode）的公平同机候选，目前尚未运行。
- 当前禁止启动 Q6。最后一次只读检查中，`worker38092` 仍被外部
  Qwen3.6/vLLM 作业占用；此外，Q6 的 stop/finalize 契约还未同步 Q5 最终
  增加的 30 秒端口清退和 recovery 证据检查。修复后必须重新通过
  `.codex-goal-q6-static-audit.sh` 才能继续。

现在只允许运行静态审计和只读检查脚本：

```text
.codex-goal-q6-static-audit.sh
.codex-goal-q6-preflight-host-readonly.sh
.codex-goal-q6-preflight-container-readonly.sh
.codex-goal-q6-preflight-process-detail-readonly.sh
.codex-goal-q6-role-progress-readonly.sh
```

在上述阻塞解除前，不要运行 `prepare`、P/D、control、suite、needle、stop
或 finalize。

### Q6 角色和端口

| 角色 | 主机/容器 | 端口 |
| --- | --- | --- |
| Prefill | `10.121.38.92` / `wjm_xllm` | HTTP `18292`，master `29692`，PD `27692`，Mooncake `26292-26299` |
| Decode | `10.121.38.94` / `wjm_xllm` | HTTP `18194`，master `29794`，PD `27890`，Mooncake `26190-26197` |
| Control | `10.121.38.92` host，通过 `docker exec` 管理 `cmz` | etcd `2489`，HTTP `29888`，RPC `29889` |
| Client | `10.121.38.96` / `wjm_xllm` | 请求 `http://10.121.38.92:29888` |

P 和 D 各使用 8 张卡，均为 `DP=1`、`EP=8`、`CP=1`。P 开启 prefill
sequence parallel；D 开启 EP8 FP8 GEMV、fused cache gather、HC pre 和
split output projection。两端都关闭 prefix cache、chunked prefill、
schedule overlap 和 speculative decoding，并使用 Mooncake `PULL`。

运行时必须使用同一组已经验证的二进制：

```text
binary_dir=/data/nfs_shared/jiaming.wang/pd_1p1d/perf_goal_20260816/gemv_safety_ep8_preflight_stage_20260817_011845/bin
xllm_sha256=059072d3512334ce87cbc843cf5762db6f13296b76aa100a124ba4c34da210f7
spawn_worker_sha256=eccb82dee452eb6e8d994dbc94f80a1b0f348224f1acd8f7f13f466479974d76
```

### 脚本执行位置

Q6 helper 是实验脚本，不是通用启动器。所有 helper 必须来自同一份已审计
快照，并放在各主机和容器都能读取的共享 NFS 目录。以下示例假设：

```bash
export HELPER_DIR=/data/nfs_shared/jiaming.wang/pd_1p1d/q6_helpers
export RUN_DIR=/data/nfs_shared/jiaming.wang/pd_1p1d/perf_goal_20260816/optQ6_samehost_p92_d94_final_safety_ep8_gemv
```

静态审计后应记录全部 helper 的 SHA256，并冻结该目录；每次 detached 启动前
重新校验对应 P/D helper。不要把 `bash -s` 的标准输入直接接到 detached
`docker exec`，因为 SSH 退出后无法可靠证明脚本内容和进程身份。

执行位置必须严格区分：

| 脚本 | 执行位置 |
| --- | --- |
| `q6-preflight-host-readonly` | 92、94、96 的 host shell |
| `q6-prepare` | 96 的 `wjm_xllm` |
| `q6-preflight-container-readonly` | 92、94、96 的 `wjm_xllm` |
| `q6-start-control`、`q6-wait-control`、`q6-stop-control-clear-etcd` | 92 的 root host shell；脚本自身进入 `cmz` |
| `q6-decode`、`q6-wait-role`、`q6-stop-role` | 94 的 `wjm_xllm` |
| `q6-prefill`、`q6-wait-role`、`q6-stop-role` | 92 的 `wjm_xllm` |
| `q6-suite`、`q6-needle`、`q6-finalize` | 96 的 `wjm_xllm` |

不要在 `cmz` 内直接执行 control helper；它需要 host 上的 Docker CLI。
P/D 启动脚本最后会 `exec xllm`，必须用 detached `docker exec` 启动，不能
在交互 shell 中前台执行。

### 启动前硬门禁

只有以下条件全部满足，才能创建 Q6 run：

1. Q6 stop/recovery/finalize 契约已修复，完整 static audit 返回 0。
2. `RUN_DIR` 不存在；不得复用部分运行或历史目录。
3. Q5 的 `final_summary.json` 和 `artifacts.sha256` 校验通过。
4. 92、94 的 `wjm_xllm` 和 92 的 `cmz` 均处于预期状态。
5. P/D 目标端口全部空闲，四个 Q6 etcd key 全部为空。
6. 92 和 94 连续三次、间隔 10 秒满足：8 卡显存为 0 MiB、
   `mthreads-gmi --process-monitor` 无 GPU 进程、host load 已沉降。
7. 没有遗留的 xLLM、benchmark、suite、needle、build 或控制面进程。

现有 Q6 preflight/launch 脚本没有把第 6 条完整写成启动前 fail-closed
门禁。因此必须在外层先完成三次空闲采样，并在 `docker exec -d` 前再复验
一次，防止检查与启动之间发生 TOCTOU 竞态。另外，container preflight
发现占用的 etcd key 时只打印 `OCCUPIED`，不保证以非零状态退出；必须检查
输出，不能只看脚本返回码。

### 完整 Linux 执行顺序

下面是阻塞解除后的唯一推荐顺序。命令从一台能够 SSH 到四台机器的 Linux
控制机执行。`HELPER_DIR` 必须已包含完整的 Q5、Q6 和 SGLang oracle helper，
因为 Q6 static audit 会对这些脚本做交叉校验。

#### 0. 静态审计

```bash
ssh 10.121.38.96 \
  "docker exec wjm_xllm bash -lc 'cd $HELPER_DIR && bash ./.codex-goal-q6-static-audit.sh'"
```

返回非零时立即停止，不能跳过审计继续启动。

#### 1. 三台主机的只读 preflight

```bash
for host in 10.121.38.92 10.121.38.94 10.121.38.96; do
  ssh "$host" "sudo bash '$HELPER_DIR/.codex-goal-q6-preflight-host-readonly.sh'"
done
```

检查输出后完成前述三次 GPU/进程/load 空闲采样。任何一项不满足都保持
`WAIT`，不要停止或抢占外部任务。

#### 2. 在 96 创建全新的实验目录和 manifest

```bash
ssh 10.121.38.96 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-prepare.sh'"
```

`prepare` 要求 `RUN_DIR` 原本不存在，并会固定二进制 SHA、源码 diff 和
Q5/Q4 参考证据。失败后不要手工补文件或覆盖目录。

#### 3. 三个 `wjm_xllm` 容器的只读 preflight

```bash
for host in 10.121.38.92 10.121.38.94 10.121.38.96; do
  ssh "$host" \
    "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-preflight-container-readonly.sh'"
done
```

在启动前最后一次复验 92/94 的 GPU、进程和端口仍为空。

#### 4. 启动 control

```bash
ssh 10.121.38.92 \
  "sudo bash '$HELPER_DIR/.codex-goal-q6-start-control.sh'"
```

control helper 必须在 92 host 运行；它会核对 `cmz` 身份、etcd、端口和四个
目标键，然后在 `cmz` 中启动 `xllm_master_serving`。

#### 5. detached 启动 Decode，并等待完全 ready

```bash
ssh 10.121.38.94 \
  "docker exec -d -u 0 wjm_xllm bash -lc 'set -euo pipefail; set -C; exec bash \"$HELPER_DIR/.codex-goal-q6-decode.sh\" >\"$RUN_DIR/decode.log\" 2>&1 </dev/null'"

ssh 10.121.38.94 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-wait-role.sh'"
```

D 必须出现 1 个 main、8 个 worker、11 个监听端口，并完成
`8 ranks x 43 layers = 344` 条 EP8 FP8 GEMV startup preflight marker；任何
GEMV fallback、fatal 或身份不一致都必须停止本轮。

#### 6. detached 启动 Prefill，并等待完全 ready

```bash
ssh 10.121.38.92 \
  "docker exec -d -u 0 wjm_xllm bash -lc 'set -euo pipefail; set -C; exec bash \"$HELPER_DIR/.codex-goal-q6-prefill.sh\" >\"$RUN_DIR/prefill.log\" 2>&1 </dev/null'"

ssh 10.121.38.92 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-wait-role.sh'"
```

P 同样必须达到 1 个 main、8 个 worker 和 11 个端口；P 的
`TP_FP8_GEMV_DECODE` 必须为 0，prefill SP 必须为 true。

#### 7. 等待 control 注册完成

```bash
ssh 10.121.38.92 \
  "sudo bash '$HELPER_DIR/.codex-goal-q6-wait-control.sh'"
```

确认 `29888/29889`、`/v1/models` 和四个精确 etcd key 全部通过后，才允许
客户端发请求。

#### 8. 在 96 执行严格性能 suite

```bash
ssh 10.121.38.96 \
  "timeout 4h docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-suite.sh'"
```

suite 的固定顺序为：

```text
65+32
2500+64
2500+1500 cold
2500+1500 warm1
2500+1500 warm2
2500+1500 warm3
```

必须得到 6 个 strict JSON PASS、6 个 PD strict PASS，以及完整的 terminal
summary、snapshot/PULL/restore/commit 证据。任一阶段失败都不要盲目重发。

#### 9. suite 成功后执行自然 needle

```bash
ssh 10.121.38.96 \
  "timeout 1h docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-needle.sh'"
```

needle 必须复用固定 2195-token prompt，结果为 `7429`，并且 cached tokens
为 0。没有 `performance_suite.completed` 时禁止运行 needle。

#### 10. 安全停止：D，再 P，最后 control

只有在 Q6 stop/recovery/finalize 缺口修复并重新审计通过后，才能执行本节：

```bash
# Decode first
ssh 10.121.38.94 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-stop-role.sh'"

# Prefill second
ssh 10.121.38.92 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-stop-role.sh'"

# Control last; keep etcd and the cmz container alive
ssh 10.121.38.92 \
  "sudo bash '$HELPER_DIR/.codex-goal-q6-stop-control-clear-etcd.sh'"
```

只能向启动记录中捕获并重新验证过的 PID/PGID 发 TERM；必要时仅对同一精确
身份发 KILL。不得使用 `pkill`、`killall`、`docker stop` 或任何 GPU reset。

#### 11. 在 96 生成最终证据清单

```bash
ssh 10.121.38.96 \
  "docker exec wjm_xllm bash '$HELPER_DIR/.codex-goal-q6-finalize.sh'"
```

只有 finalize 返回 0、`final_summary.json` 与 `artifacts.sha256` 均生成并可
复验，Q6 才算完成。运行中断、缺少 stop/recovery 证据或哈希不一致时，
不得手工写 PASS。

### 失败处理原则

- 某一步失败后立即停止后续步骤，保留已有日志和 artifacts。
- 不重复执行已经生成 `.launch`、`.ready`、`.completed` 或 stop record 的
  helper。
- 不覆盖 Q5/Q6 run 目录，不清理不属于本次运行的 etcd key。
- 不停止外部任务，不 reset GPU。
- 先做只读身份、端口、日志和 GPU 检查，再决定是否需要专用 recovery。

## Historical validated topology (2026-08-12)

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

## Historical baseline restrictions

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

Run each instance inside `wjm_xllm`. Stage `xllm` and its matching
`spawn_worker` in the same immutable directory; the standalone server locates
the worker beside its own executable. The current `run_xllm_musa.sh` does not
forward the PD CLI options, so use the direct commands below.

```bash
export MODEL_PATH=/data/nfs_shared/jiaming.wang/DeepSeek-V4-Flash-FP8
export MODEL_NAME=DeepSeek-V4-Flash-FP8
export BIN_DIR=/path/to/validated/bin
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
export XLLM_DSV4_PD_SNAPSHOT_SLOT_COUNT=1
export XLLM_DSV4_PD_ONLINE_LAYER_PIPELINE=0
export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS=60
export XLLM_DSV4_MUSA_WO_A_DENSE=1
export FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.2/mp31/cached_ops

unset LD_PRELOAD XLLM_LD_PRELOAD MUSA_BACKEND_INIT_SO
export XLLM_DISABLE_MUSA_BACKEND_INIT=1
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/usr/local/mudnn/lib:/workspace/MCCL_2.3.0/mccl/lib:/usr/local/openmpi/lib:/usr/lib:/usr/lib/x86_64-linux-gnu
```

The default process-group probe timeout in the current base branch is four
seconds, which is too short for an EP8 cold start on this topology. Keep the
explicit 60-second value. `FLASHINFER_OPS_PATH` is also required at runtime;
omitting it causes DeepSeek attention to fail fast on the first request.
The Flash-FP8 checkpoint stores `attn.wo_a.weight` as BF16 without an FP8
scale, so `XLLM_DSV4_MUSA_WO_A_DENSE=1` is required. Do not set that switch
for checkpoints whose `wo_a` tensor is actually FP8.

## Start Decode

Start D before P. Run this direct command inside `wjm_xllm` on
`10.121.38.94`, preferably through daemon-detached `docker exec -d` with the
output redirected to an absolute shared path:

```bash
exec "$BIN_DIR/xllm" \
  --model="$MODEL_PATH" --model_id="$MODEL_NAME" --backend=llm \
  --devices="$DEVICES" \
  --port=18194 --master_node_addr=10.121.38.94:29794 \
  --nnodes=1 --node_rank=0 --dp_size=1 --ep_size=8 --cp_size=1 \
  --communication_backend=mccl --block_size=128 \
  --max_memory_utilization=0.75 \
  --enable_prefix_cache=false --enable_chunked_prefill=false \
  --enable_prefill_sp=false --enable_schedule_overlap=false \
  --enable_disagg_pd=true --instance_role=DECODE \
  --kv_cache_transfer_type=Mooncake --kv_cache_transfer_mode=PULL \
  --transfer_listen_port=26190 --disagg_pd_port=27890 \
  --etcd_addr=10.121.38.92:2489 \
  --max-seqs-per-batch=1 --max_concurrent_requests=1 \
  >>/absolute/shared/path/decode.log 2>&1 </dev/null
```

## Start Prefill

After D has loaded all eight workers and registered with etcd, run the
corresponding command inside `wjm_xllm` on `10.121.38.90`:

```bash
exec "$BIN_DIR/xllm" \
  --model="$MODEL_PATH" --model_id="$MODEL_NAME" --backend=llm \
  --devices="$DEVICES" \
  --port=18190 --master_node_addr=10.121.38.90:29790 \
  --nnodes=1 --node_rank=0 --dp_size=1 --ep_size=8 --cp_size=1 \
  --communication_backend=mccl --block_size=128 \
  --max_memory_utilization=0.75 \
  --enable_prefix_cache=false --enable_chunked_prefill=false \
  --enable_prefill_sp=false --enable_schedule_overlap=false \
  --enable_disagg_pd=true --instance_role=PREFILL \
  --kv_cache_transfer_type=Mooncake --kv_cache_transfer_mode=PULL \
  --transfer_listen_port=26090 --disagg_pd_port=27790 \
  --etcd_addr=10.121.38.92:2489 \
  --max-seqs-per-batch=1 --max_concurrent_requests=1 \
  >>/absolute/shared/path/prefill.log 2>&1 </dev/null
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

## Current-source validation record: 2026-08-16

The source checkout at
`/data/nfs_shared/jiaming.wang/code/c1/xllm-musa`, based on
`54450cbe0b9a75d7a8e78f4234ebba19ad55a2e1` plus the MUSA PD integration,
was rebuilt and validated independently of the historical prelinked binary.
The build produced:

```text
xllm          810df57fbf2d7d6980eb68fc199f5e8a49a8eab683355836363c85087e2a2f71
spawn_worker  0493cd445bbca5cd2d868dfaee71bca062ece08f6ff9fd78e216a9c7adbe1829
```

The matching executables were staged together under:

```text
/data/nfs_shared/jiaming.wang/pd_1p1d/current_repo_verify_20260816_132849/bin
```

Both executables had complete runtime dependencies and debug paths pointing
to the current source checkout. `dsv4_pd_snapshot_test` passed all 16 tests,
including layout/alignment, layer selection and publish ordering, empty and
corrupt snapshots, unknown roles, payload overflow, generation/ABI checks,
MTP-ratio bounds, and overlap cases.

An initial D-side launch without `XLLM_DSV4_MUSA_WO_A_DENSE=1` failed during
weight loading. Header inspection confirmed that all 43 main-layer
`attn.wo_a.weight` tensors, plus the MTP layer, are BF16 and have no scale in
the real Flash-FP8 shards. Relaunching with the required dense-WO_A switch
loaded all eight workers on D, then all eight on P, without a weight-scale
failure.

The deterministic request was:

```json
{"model":"DeepSeek-V4-Flash-FP8","prompt":"Current source build: 6 + 7 =","max_tokens":4,"temperature":0}
```

HTTP `/v1/models` and `/v1/completions` both returned 200. The response text
was `" 13\n#"`, so the expected answer was correct. The end-to-end request took
19,083 ms and used 10 prompt plus 4 completion tokens. The request id was
`cmpl-8432316273831854197-ydsvzKMAxyKU9QGBUgRA8m`.

For that request, all eight P workers published a 49,382,656-byte snapshot
with 250 entries, all 43 layers selected, ABI fingerprint
`8694769930791763546`, and native gather enabled. P completed
`FREE -> ACQUIRED -> READY -> TRANSFERRING -> RESTORED -> FREE`; the transfer
stage took 213.63 ms. All eight D workers completed exact-byte PULL and native
scatter with `restore_complete=1` and `native_direct_scatter_used=1`. Per-rank
PULL time was 13.39-14.69 ms and total restore time was 21.14-31.60 ms. D then
logged `DSV4 PD decode committed transferred prompt KV`.

The final P and D instances each remained at one xLLM process plus eight
workers. The successful-attempt logs contained no hard FATAL, OOM,
segmentation fault, FP8-scale failure, or MUSA launch timeout. The known
missing Mega-MoE AOT warning still selected the compatible fallback, so this
run is a functional and accuracy validation rather than a performance
baseline. No GPU reset was performed.

All artifacts are retained under:

```text
/data/nfs_shared/jiaming.wang/pd_1p1d/current_repo_verify_20260816_132849
```

## Committed-branch validation record: 2026-08-16

The validated source was committed on branch
`dsv4/feat/musa-flash-pd-1p1d` as:

```text
49ab22e466b89253ea29091aefda57d0ab88898c
```

An isolated build rooted at that branch compiled 1,013 targets successfully.
After the shutdown-lifecycle review fixes, a second seven-target convergence
build also succeeded, and the final Ninja dry run reported no remaining work.
`dsv4_pd_snapshot_test` again passed all 16 tests. The committed-branch
artifacts are:

```text
xllm          e39e008274b6ed22f2cc942dc834e1557da8363545a75dfc313c439fc9712509
spawn_worker  a455d2579e2a4af41b0b488c284b558731a96f06eab6a5f619555af5f2f39b26
snapshot test a309c5680d48bf60378cc814827f28b30b71cf59d5f585add6a4f614151746b0
```

The matching `xllm` and `spawn_worker` were staged together under:

```text
/data/nfs_shared/jiaming.wang/pd_1p1d/current_repo_verify_20260816_132849/branch_bin_49ab22e4
```

The old test instance was stopped by exact executable path and the committed
branch binaries were launched with the same P/D topology and required
`XLLM_DSV4_MUSA_WO_A_DENSE=1` setting. The final request was:

```json
{"model":"DeepSeek-V4-Flash-FP8","prompt":"Committed branch build: 6 + 7 =","max_tokens":4,"temperature":0}
```

Both HTTP requests returned 200. The response text was `" 13\n-"`, so the
expected answer was correct. End-to-end latency was 19,088 ms for 11 prompt
tokens and 4 completion tokens. The request id was
`cmpl-8432316273831854197-XRbiYnh2MzUD6BfShTuPpJ`.

All eight P ranks published a 49,382,656-byte snapshot containing 250 entries
for 43 layers. All eight D ranks completed exact-byte PULL and restore with
`restore_complete=1` and `native_direct_scatter_used=1`; D then committed the
transferred prompt KV. The P slot completed
`FREE -> ACQUIRED -> READY -> TRANSFERRING -> RESTORED -> FREE` and returned
to zero active transfers. The successful logs contained no FATAL, OOM,
segmentation fault, FP8-scale failure, or MUSA launch timeout. No GPU reset
was performed.

Committed-branch logs and response artifacts are retained under:

```text
/data/nfs_shared/jiaming.wang/pd_1p1d/current_repo_verify_20260816_132849/run_branch_49ab22e4
```
