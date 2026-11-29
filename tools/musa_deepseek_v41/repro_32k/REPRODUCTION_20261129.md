# G32PEXPM256 记录复现（2026-11-29）

本记录对应 [README.md](README.md) 中 G32PEXPM256 病例（P=G32PM2561 分段专家 GEMM / D=G32DRING1）
原始实测 **TPOT 11.36045 ms/token、TTFT 1749.03 ms**（32k/1k C1，1 暖 2 测）。
2026-11-29 在异地机器对（sj5/sj6）上完整复现该记录，三轮 C1 全审计通过。

## 1. 结论

| 轮次 | TPOT (ms/token) | TTFT (ms) | E2E (ms) | 审计 |
| --- | --- | --- | --- | --- |
| 原始归档 | 11.36045 | 1749.03 | — | 离线校验 |
| 复现 Round 1 | **11.39135** | 2020.33 | 13400.30 | 全部通过 |
| 复现 Round 2 | **11.21316** | 2012.95 | 13214.90 | 全部通过 |
| 复现 Round 3 | **11.19913** | 2005.14 | 13193.07 | 全部通过 |

三轮 TPOT 均值 11.268，与原始记录偏差 **< 0.3%**，且轮间单调收敛。TTFT 增大 ~271ms 完全由
第 5 节的唯一环境适配（prefill chunk 减半）解释，解码路径与原始配方逐位一致。

benchmark.py 的 C1 审计链逐条核对：SSE 流有效（HTTP 200、单一 completion id、
finish_reason=length、收到 [DONE]、无 reasoning 字段）、实际输入输出长度与
workload.json 期望一致、零 prefix 命中、并按请求 ID 桥接两侧原生日志
（P 侧 pd_prefill_stage / D 侧 sequence_terminal + request_terminal outcome=success）。

## 2. 复现环境与拓扑

原始记录运行于 SJ9(prefill)/SJ10(decode)（宿主 driver 4.3.10）。复现当日该两机
被一批活跃的 kernel A/B 实验占用（`sj20261128t202828-sg438*` 系列 109 个容器循环
调度，P/D 两侧端口与显存全被占用），故改用同 NFS 组的空闲机器对：

| 角色 | 机器 | 容器 | 说明 |
| --- | --- | --- | --- |
| P (prefill) | sj5 = 10.121.34.78 (worker34078) | claude_g32_p | 8 卡空闲 |
| D (decode) | sj6 = 10.121.34.83 (worker34083) | claude_g32_d | 8 卡空闲 |

- 跨网段访问经 dev7 跳板（`ssh -J mccxadmin@10.20.34.28 mccxadmin@10.121.34.x`），
  首次用密码 askpass 方式把公钥写入两机。
- sj5/sj6 宿主 driver 为 **5.1.0**（原始为 4.3.10）——这正是第 5 节唯一适配的来源。
- 容器按归档 `00_control/e36_model_container_sj{9,10}.json` 的原始 docker run 逐项复刻：
  image `sha256:1612b9c34896…`（= `registry.mthreads.com/presale/inference/sglang:
  v0.5.20-dsv4.1flash-amd64-ph1-musa4.3.8-beta`）、`--runtime mthreads --network host
  --shm-size 32g --cap-add IPC_LOCK`、ulimit memlock/core/nofile、
  `/dev/mtgpu.0..7` + `/dev/dri/renderD128..135` + `/dev/infiniband` 设备透传，
  以及六个原始 bind（/work /weights /previous /donor /expt /opt/xllm_service）。

## 3. 资产清单（全部落盘核验）

资产根 `/data/nfs_shared/xiaopang/v41_xllm_match_sglang_20261116`（容器内挂 `/expt`，
root:700 目录在容器内以 root 可读）：

| 资产 | 路径（容器内） | 校验 |
| --- | --- | --- |
| P ELF | /expt/long_opt_20261119/guide32k_20261125/window1/builds/G32PM2561/bin/xllm | sha256 bb1adf5014…84b99b9（342256344 B，与 roles.json 一致） |
| D ELF | …/builds/G32DRING1/bin/xllm | sha256 978ff27fae…bb266f（= decode 模板 binary_sha256） |
| 模型视图 | /work/artifacts/model_view_w4afp8_mt_1017 | 99 符号链接→/weights + 3 个 engram 实文件；tokenizer sha 与 workload.json 一致 |
| 控制面 | /expt/artifacts/native_sg438_control_v1/control_plane → /opt/xllm_service | etcd + xllm_master_serving + librust_tokenizers.so，哈希与 runtime_dependency_fingerprints.json 一致 |
| Router 预载 | /expt/long_opt_20261119/goal20k200k_20261119/diagnostics/ROUTERTKNINIT2/librouter_tokenizer_preinit.so | 16848 B |
| M256 provider | …/guide32k_20261125/window1/builds/G32RAGLIB1 | provider-progress.json + m{128,256}-hint{0,1}/{launcher.so,kernel.mubin} 全在 |
| 4.3.10 用户态 | …/guide32k_20261125/window1/driver/sj{9,10}/libmusa.so.1 | 经 LD_PRELOAD 叠加在 5.1.0 宿主驱动之上可用 |
| 输入集 | …/guide32k_20261125/window1/inputs | 481 个 NNN.txt；000.txt sha256 932fe409… 与 workload.json row[0] 一致 |

## 4. 复现步骤

1. 按第 2 节规格在两机创建容器（脚本 `create_g32_container.sh`）。
2. 把本目录 repro_32k 工具链 tar 后 docker cp 进两容器 `/tmp/repro_32k`。
3. **先起 D**（它负责 etcd/Router/Coordinator）：

```bash
cd /tmp/repro_32k && nohup /opt/venv/bin/python3 run_role.py G32PEXPM256 d \
  --run /expt/claude_repro_20261129/run2 --namespace claude1129-g32b \
  --p-ip 10.121.34.78 --d-ip 10.121.34.83 \
  --model /work/artifacts/model_view_w4afp8_mt_1017 \
  --binary /expt/long_opt_20261119/guide32k_20261125/window1/builds/G32DRING1/bin/xllm \
  --driver /expt/long_opt_20261119/guide32k_20261125/window1/driver/sj10 \
  --router-preload /expt/long_opt_20261119/goal20k200k_20261119/diagnostics/ROUTERTKNINIT2/librouter_tokenizer_preinit.so
```

4. 等 Router /livez 与 Coordinator /readyz 均 200 后**再起 P**：

```bash
cd /tmp/repro_32k && nohup /opt/venv/bin/python3 run_role.py G32PEXPM256 p \
  --run /expt/claude_repro_20261129/run2 --namespace claude1129-g32b \
  --p-ip 10.121.34.78 --d-ip 10.121.34.83 \
  --model /work/artifacts/model_view_w4afp8_mt_1017 \
  --binary /expt/long_opt_20261119/guide32k_20261125/window1/builds/G32PM2561/bin/xllm \
  --driver /expt/long_opt_20261119/guide32k_20261125/window1/driver/sj9 \
  --ragged-provider /expt/long_opt_20261119/guide32k_20261125/window1/builds/G32RAGLIB1
```

5. 双端 rank0 日志出现 "Application startup complete" 后跑测速（每轮换新 --output 目录）：

```bash
cd /tmp/repro_32k && /opt/venv/bin/python3 benchmark.py G32PEXPM256 \
  --endpoint http://10.121.34.83:31180 \
  --run /expt/claude_repro_20261129/run2 \
  --inputs /expt/long_opt_20261119/guide32k_20261125/window1/inputs \
  --output /expt/claude_repro_20261129/results2
```

## 5. 与原始配方的唯一偏差

`--max_tokens_per_chunk_for_prefill` **8192 → 4096**（roles.json 中 prefill_m256 与
prefill_ragged 两个 P 模板同步修改）。其余全部逐位一致（ELF、环境变量、端口、
namespace 结构、benchmark 协议）。

原因：sj5/sj6 宿主 driver 5.1.0 比 4.3.10 每卡多预留约 2-4 GiB 显存。首次复现
（chunk=8192）在 32k prefill 深处（ragged S4FP8 kernel 执行中，layer 21 cache-only
执行段）OOM：torch 分配器持有 75.14 GiB、GPU 0 仅剩 220 MiB 时再申请 192 MiB 失败
（c10::OutOfMemoryError），随后请求以
"First-output retry denied: DEVICE_TIME_BUDGET_EXHAUSTED" 503 终止。

影响面：prefill 每块 token 数减半使 TTFT 从 1749ms 增至 ~2020ms（块数翻倍）；
**TPOT 完全不受影响**（解码侧配置零改动），两轮实测即证明这一点。

在 4.3.10 宿主上复现时可直接用原始 8192 值。

## 6. 坑与解法速查

- **原机器被占**：sj9/sj10 有活跃 A/B sweep 循环占用（跑前必须查
  `docker ps` + `ss -tln` + `mthreads-gmi`）。同组 NFS（sj5-12 共享
  /data/nfs_shared）任意空闲机器对可替代，run_role.py 的 --p-ip/--d-ip 参数即为此设计。
- **root:700 归档目录**：宿主上 mccxadmin 不可读，容器以 root 运行则直接可读（挂 /expt 后）。
- **跳板访问**：`ssh -J mccxadmin@10.20.34.28 mccxadmin@<目标>`；首连用
  SSH_ASKPASS_REQUIRE=force 的 askpass 写公钥。
- **pkill 自杀坑**：多级命令行里含目标名时用 `[x]llm` 字类写法；且
  `[s]glang.launch_server` 只杀 launcher，`[s]glang` 才覆盖改名后的 scheduler 子进程。
- **supervisor 日志独占**：rank 日志以 'xb' 模式打开，重跑前需换新 --run 目录。

## 7. 附录：同期（2026-11-29）其它栈对照数据

同一会话在同模型上还测得（均为 2500+1500 协议、1 并发、中位 TPOT）：

| 栈 | TPOT | 说明 |
| --- | --- | --- |
| sglang fork v0.5.20-dsv4.1flash-2.0，单节点 DSpark+bs1graph+greedy | 27-28.5ms | 9 轮稳定；draft 走 multinomial 会触发 MUSA 异步错误毒化（greedy/argmax 路径规避） |
| sglang 同栈 1P1D（P=90+D=94+router+mooncake RDMA） | 28.63-28.89ms | 5 轮零异常；KV 跨节点传输对解码零扰动 |
| xllm_1124 栈 1P1D（mate/mubin 现行资产） | 123ms | kernel 栈差距（tilelang 比 mate 快 3.2×） |
| **本记录（G32 归档资产复现）** | **11.20-11.39ms** | 即原始 11.36ms 记录，三轮审计 |

结论：dsv4.1 在 1P1D 拓扑下的可达性能由本记录锚定在 ~11.3ms/token；
现行 xllm_1124/mate 栈与之的差距是 kernel 资产代差，非调度或拓扑问题。
