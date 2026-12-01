# deepseekbase 1P1D 32K C1 复现指南（TPOT 11.2 ms，2026-12-01）

对应分支 `deepseekbase` @ `6e80feefd`（feat(musa): align core to merge-1127 and
port G32 window 1P1D dialect）。本文记录 11.2 ms/token 的**测量口径**、**与
sglang 记录值的对比口径**、以及从构建到测试的完整复现步骤与实测数字。

## 1. 结果摘要

两轮独立验证（V21 冷栈 + V21B 热栈复测，各 1 暖 2 测，6/6 请求全审计通过）：

| 轮次 | warm | test1 | test2（稳态） | 汇总 TPOT | TTFT |
| --- | --- | --- | --- | --- | --- |
| V21 首轮 | 26.15 | 19.75 | **11.21** | 15.48 | 2134 ms |
| V21B 热栈 | 19.26 | 19.62 | **11.29** | 15.45 | 2125 ms |
| 归档对照 | — | — | 11.36（11.39/11.21/11.20） | — | ~2020 ms |

稳态轮与归档 11.36 ms 差 <1.3%。汇总均值偏高是因为前 1-2 个请求携带
41216 域 decode/verify 图捕获的一次性成本（draft 图经固定环后整个会话仅
捕获 1 次）。

## 2. 测量口径（11 ms 是怎么测出来的）

工具 `repro_32k/benchmark.py`（与归档 11.36 记录同一个测量器）：

- 负载：`000.txt`（32K token，sha256 932fe409…）+ `max_tokens=1000`、
  `temperature=0`、并发 C1、1 暖 2 测顺序发。
- 打点：客户端 SSE 流式——TTFT=首 chunk、**TPOT=(E2E−TTFT)/(输出数−1)**、
  E2E=末 chunk（含 `[DONE]`）。
- 每请求审计链全过才算数：HTTP 200、单一 completion id、
  `finish_reason=length`、收到 `[DONE]`、无 reasoning 字段、实际输入/输出
  长度与 workload.json 一致、零 prefix 命中、原生日志桥接（P 侧
  `pd_prefill_stage`、D 侧 `sequence_terminal` `outcome=success`，按
  request id 对齐）。
- 交叉验证：D 侧 `generation speed: 88.6 tokens/s` 与客户端 11.29 ms 吻合。

## 3. 与 sglang 记录值的口径对比

| | xllm native（本文） | sglang（战役记录） |
| --- | --- | --- |
| TPOT | 11.2 ms（1P1D，32K/1K） | 28.6-28.9 ms（1P1D）/ 27-28.5 ms（单机 20K graph） |
| 上下文 | 32K 输入 | 20K 输入 |
| decode | C++ 图重放 + DSpark 5-token 投机 | MUSA graph |

结论：**TPOT 定义相同（bs=1 客户端流式 inter-token 延迟），方向可比；
栈 / 上下文深度 / 投机配置不同，不是严格 A/B。** 11.2 vs 27-28.9 的差
（~2.5×）来自 decode 路径本身（专用 8 卡 D 节点 + 图重放 + 投机）。

## 4. 复现步骤

### 4.1 拓扑与资产

| 角色 | 机器 | 容器 | 端口 |
| --- | --- | --- | --- |
| P（prefill，8 rank） | 10.121.38.90 (sj1) | xllm_1124 | DisaggPD :22000+，RAGLIB provider :22200 |
| D（decode，8 rank） | 10.121.38.96 (sj4) | xllm_1124 | :32000+，控制面 etcd :31179 / router :31180 |
| router | D 机控制面 | `/opt/xllm_service/bin/xllm_master_serving`（镜像自带，`--service_deployment_role=ROUTER --native_pd_routing_policy=STATIC_BUCKET`） | :31180 |

共用资产（两机同路径，sj1-4 段共享 NFS）：模型视图
`/workspace/dsb_runtime/artifacts/model_view_w4afp8_mt_1017`、输入集
`/workspace/dsb_runtime/long_opt_20261119/guide32k_20261125/window1/inputs`、
router 预载
`/workspace/dsb_runtime/long_opt_20261119/goal20k200k_20261119/diagnostics/ROUTERTKNINIT2/librouter_tokenizer_preinit.so`、
M256 provider
`/workspace/dsb_runtime/long_opt_20261119/guide32k_20261125/window1/builds/G32RAGLIB1`。

### 4.2 构建

在 D 机（96）`xllm_1124` 容器内 `deepseekbase` 检出上：

```bash
cd /workspace/deepseekbase
MAX_JOBS=16 NINJA_TARGET=xllm bash _build_cuda_graph_musa.sh
# 产物 build/lib.linux-x86_64-cpython-310/xllm/xllm（~344 MB）
```

构建环境门槛（首次从干净容器起需要，均在战役记录中验证过）：Go 1.25
工具链（94 容器打包经 NFS，`GOPROXY=off GOSUMDB=off`）、预编 rust
`librust_tokenizers.a`+`libsafetensors.a`（96 xllm-mt-main 产物直接落位）、
`vcpkg_installed` 构建目录（~981 MB）、MATE w4afp8 工件（LongC1 头部按
`per_token_scale` 选择 Apergroup/Apertoken 变体——需
`XLLM_DSV41_W4A8_STATIC_ACTIVATION=1` 走 Apertoken）。

二进制同步到 P 机：**必须经共享 NFS 中转**（直 scp 在该段网络恒截断
261120 字节）：

```bash
# 96: cp <build>/xllm /data/nfs_shared/tmp/dsb_bin_v21 && md5sum …
# 90: cp /data/nfs_shared/tmp/dsb_bin_v21 <build>/xllm && md5sum …（两侧一致）
```

**换二进制前必须停栈**（运行中进程持有旧 inode，直接 cp 报 ETXTBSY）。

### 4.3 启动（先 D 后 P）

工具链 `repro_32k/`（run_role.py + roles.json + benchmark.py）部署到两机
`/tmp/dsb_repro`。roles.json 关键 env（归档配方原样）：
`XLLM_DSV41_DECODE_41216_BUCKET=1`、`XLLM_DSV41_DRAFT_BOUND_GRAPH_RING=1`、
`XLLM_DSV41_BOUNDED_PREFILL_REPLAY=1`、
`XLLM_TILELANG_LIB=/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtilelang.so`、
`--max_tokens_per_chunk_for_prefill=4096`（5.1.0 驱动 OOM 预防）、DSpark
投机三件套（`--num_speculative_tokens=5 --speculative_algorithm=DSpark
--draft_model=$MODEL` + SPEC/VERIFY/DECODE_EP custom AR env）。

```bash
# 1) 先起 D（带控制面 etcd/router/coordinator）
cd /tmp/dsb_repro && nohup python3 run_role.py G32PEXPM256 d \
  --run /data/nfs_shared/tmp/<run> --namespace <ns> \
  --p-ip 10.121.38.90 --d-ip 10.121.38.96 \
  --model /workspace/dsb_runtime/artifacts/model_view_w4afp8_mt_1017 \
  --binary /workspace/deepseekbase/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  --binary-sha256 <sha256> \
  --router-preload /workspace/dsb_runtime/long_opt_20261119/goal20k200k_20261119/diagnostics/ROUTERTKNINIT2/librouter_tokenizer_preinit.so

# 2) D 就绪判据：sj10/rank0.log "Application startup complete"
#    + http://<d-ip>:31180/livez 200 + coordinator lifecycle=READY

# 3) 再起 P
cd /tmp/dsb_repro && nohup python3 run_role.py G32PEXPM256 p \
  --run /data/nfs_shared/tmp/<run> --namespace <ns> \
  --p-ip 10.121.38.90 --d-ip 10.121.38.96 \
  --model … --binary … --binary-sha256 <sha256> \
  --ragged-provider /workspace/dsb_runtime/long_opt_20191119/guide32k_20261125/window1/builds/G32RAGLIB1

# 4) P 就绪判据：sj9/rank0.log "Application startup complete"
#    + "Attached Native Provider Descriptor, connector=pull"
```

**每次重启用全新 run 目录 + 全新 etcd namespace**（陈旧实例残留会卡引擎
层）。停栈：向 run 目录根部/sj9/sj10/sj10/control 各写一个 `stop.request`
文件，等进程清零再动二进制。

### 4.4 基准测试

```bash
cd /tmp/dsb_repro && python3 benchmark.py G32PEXPM256 \
  --endpoint http://10.121.38.96:31180 \
  --run /data/nfs_shared/tmp/<run> \
  --inputs /workspace/dsb_runtime/long_opt_20261119/guide32k_20261125/window1/inputs \
  --output <results_dir>
```

### 4.5 验证与预期

1. D 启动日志必须出现 **`capacities=512/4096/21504/41216`**（41216 桶生效
   ——32K 请求上下文 33006 入图；止于 21504 时全请求走 eager，TPOT 会退到
   ~48 ms）。
2. 稳态 TPOT 11.2-11.3 ms（= DSpark 5-token 投机 ÷ 图重放 ~56 ms/步）；
   首 1-2 请求 19-26 ms 携带图捕获成本。
3. 审计 3/3：status 200、`sse_valid=true`、`finish=length`、`[DONE]`、
   P/D 原生日志桥接。

## 5. 机制速记（为什么是 11 ms）

TPOT = 每步耗时 ÷ 每步产出 token 数。DSpark 5-token 投机高接受率下每步
产出 ~5 token；decode/verify 图（41216 容量桶）把 61 层 MoE 的整步打包成
一次图重放 ~56 ms → 56/5 ≈ 11.2 ms/token。图不生效时同样的计算走 eager
（数百次 kernel 启动 + host 同步）→ ~48 ms/token（V20 实测）——差 4.3×
全是执行开销，计算量不变。TTFT ~2.1 s 为 84×4096 块 prefill（M256 ragged
S4FP8 路径）+ 首 token 派发。

## 6. 坑速查

- **ETXTBSY**：换二进制前停栈。
- **scp 截断 261120 B**：二进制走 NFS 中转 + md5 双侧校验。
- **陈旧 etcd/实例**：重启必须新 run dir + 新 namespace。
- **先 D 后 P**：P 注册依赖 D 侧控制面。
- **`--binary-sha256` 门**：run_role.py 校验二进制指纹，换版必带。
- **git status 卡死**：源树 third_party/etcd_cpp_apiv3 子模块 HEAD 损坏
  时用路径限定 `git diff <base> -- xllm/` 提取修复集。
