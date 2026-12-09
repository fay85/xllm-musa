# DeepSeek-V4.1-Flash VLM（Wave 9P4+）：MUSA 4.3.8 驱动适配、28-Core（56-MP）内核优化与 `step_prefill` 死锁根因修复

本文档记录在 `perf/dsv41-vlm-wave9-checkpoint-20261207`（基线提交 `9cb3e8a3`）基础上，面向 **MUSA 4.3.8 宿主机驱动 + 28-Core（56-MP）风冷 8× MTT S5000 80GB** 平台完成的端到端适配、56-MP 内核重构、`step_prefill` `DM Run Timeout` 死锁根因修复，以及完整性能与长稳压测结果。

---

## 1. 目标平台与软件栈

| 组件 | 版本 / 配置 |
|---|---|
| 硬件平台 | 8× MTT S5000 80 GB（28-Core / **56-MP**，风冷，1750 MHz GPU / 2500 MHz Mem） |
| 宿主机驱动 | `Driver Version: 3.3.8-server`（宿主机注入 `libmusa.so.4.3.8`） |
| 容器 SDK / 运行时 | MUSA `4.3.10`（`training-suite:v2.2.0` 生态，TorchMUSA `2.9.0.post1`，Python `3.12`，MCCL `2.11.4`） |
| 保留的 Wave 9P4+ 优化 | `ENABLE_NUMA_PIN=1`、`XLLM_DSV41_MATE_WS_CACHE=1`、`XLLM_DSV41_INDEXER_PLAN_DECODE=1`、`XLLM_W5_SWA_COLD_ADMIT=1` |
| 启动脚本 | [`tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4_28c_musa438.sh`](../tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4_28c_musa438.sh) |

---

## 2. 核心代码改动总览

### 2.1 MUSA 4.3.8 / 4.3.10 兼容与显存 / 吞吐补丁

1. **MUSA 4.3.10 图捕获与 VMM / 算子兼容**（`musa_graph_handle.h`、`musa_vmm_capture_pool.h`、`vmm_torch_allocator.h`、`musa_graph_executor_impl.cpp`、`deepseek_v41_swa_decode_read.cu`、`gather_bits.h`、`deepseek_v41_dspark_native.h`、`deepseek_v41_native.h`）：
   - 适配 MUSA 4.3.10 / TorchMUSA 2.9.0.post1 与宿主机 `libmusa.so.4.3.8` ABI，保证 `--runtime=mthreads` 容器内 `ldd -r` 零缺失/零未定义符号且 `LD_BIND_NOW=1` 正常启动。
2. **闲置 TP8 FP8 权重切片门控 + Engram CPU `MADV_HUGEPAGE`**（`attention_projection.h`、`moe.h`、`engram_embedding.h`）：
   - 自动跳过未启用 FP8 Decode 路径时的闲置 TP8 FP8 权重切片（单卡省约 `0.95 GB` 显存）。
   - CPU Offload Engram 权重与 scale 启用 `madvise(..., MADV_HUGEPAGE)`（`XLLM_DSV41_ENGRAM_MADV_HUGEPAGE`，C++ 默认 `true`）。
3. **W4A8 小 tile 优先判定**（`deepseek_v41_w4a8_gemm.cpp`）：
   - 在空 `library_path` 的纯 CPU counts 同步回退路径之前先评估 `XLLM_WAVE5_W4_SMALL_TILE_SO` 条件，避免未设置 `XLLM_DSV41_MATE_W4A8_SO` 时误落回慢路径。
4. **Tier 1 预解量化 BF16 Dense 释放 FP8 + Tier 2 零拷贝 `dim=0` TP8 BF16 行视图**（`feed_forward.h`、`attention.h`、`attention_projection.h`、`moe.h`，补齐 MUSA 4.3.10 所需的 `#include <torch_musa/csrc/core/MUSAGuard.h>`）：
   - `XLLM_DSV41_EAGER_BF16_DENSE_DROP_FP8=1`（C++ 默认 `false`；需满足 `XLLM_DSV41_MATE_MUBIN_ENABLE=0` 且无 FP8 Decode 路径，生效日志 `V41_EAGER_BF16_DENSE_DROP_FP8_ACTIVE`）：加载期直接将 Dense 权重反量化为 BF16 并释放 FP8 原件，彻底消除运行期 W6C 懒缓存扩容与 `W6C_FULL` miss。
   - `XLLM_DSV41_SHARE_TP8_BF16_ROW_VIEWS=1`（C++ 默认 `false`，生效日志 `V41_SHARE_TP8_BF16_ROW_VIEWS_ACTIVE`）：共享 `qkv_a_bf16_` 切片并对 `q_b_tp8_bf16_` / `wo_a_tp8_bf16_` 使用零拷贝 `narrow(0, ...)` 视图。

### 2.2 28-Core（56-MP）C++ 与自定义 `.mu` 内核优化

将 Wave 9P4 中所有硬编码的 30-Core（60-MP / 120-block）网格假设替换为动态 `multiProcessorCount` 查询及 56-MP 最优波次排布（同时完全兼容 60-MP 节点）：

1. **自定义集合通信 & mHC**（`custom_all_reduce.cuh`、`custom_collective_common.cuh`、`hyper_connection.h`、`musa_kernel_utils.h`）：
   - `CustomAllreduce` 构造期通过 `musaDeviceGetAttribute(..., musaDevAttrMultiProcessorCount, dev)` 缓存 `mp_count_`（回退 60）。
   - `w9o_push1s_bpr_1kernel_{mhc,w4a8_combine_mhc}_kernel` 在 `mp_count_ < 60` 时采用 56-MP 严格单波排布：`<128, 8>`（`M*8<=56`，如 `M=6->48`）、`<128, 5>`（`M*5<=56`）、`<128, 4>`（`M*4<=56`，`M=12->48`）、`<128, 2>`（`M<=24->48`），并为各 `Bpr` 分配互不重叠的 `done_base` 槽位以保证 `ticket % Bpr` 零冲突。
   - 替换 `w9i_push1s_ag`、`w9f_push_reducescatter`、`w9j_launch_fin20`、`w9h_push1s_uint4_*`、`g1p`、`w9g_fused_push2s_sb_*`、`w7e`/`w7d`、`st_blocks`、`defaultBlockLimit` 及 `hyper_connection.h` 中所有硬编码 `60`/`120`。
2. **Gate WMMA、Draft Markov 与 W4A8 调度**（`v13_musa_kernels.cu`、`deepseek_v41_w4a8.cu`）：
   - `w6r_wmma_gate_sk_n32_par_kernel` 新增 `kSplitK == 4`（`12*4=48 <= 56` 单波）与 `kSplitK == 9`（`12*9=108 <= 112` 双波）分支，Draft `w6k_wmma_gate_sk_n32_kernel` 适配 `<8, 7>`（`8*7=56` 单波），消除 56-MP 上的多余尾波。
   - `w9f_dspark_markov_shared_b_top2_kernel` 改为动态 `gx = (B<=8) ? min(64, mps) : max(1, mps/2)`（`56x1=56`、`28x2=56`）并按动态 `gx` 分配 `buf.part`；`w8l_dspark_add_argmax_split_kernel` 及 `v13_musa_kernels.cu`、`deepseek_v41_w4a8.cu` 其余 `60` 硬编码点全部改为动态 `mps`（保证默认 W4A8 与 `W9I_1WAVE_W4A8=1` 在 56-MP 上均为精确单波）。
3. **56-MP 自定义 MP31 `.mu` 内核**（`tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/`）：
   - 新增 `src/w4a8_wave9p/dn_vec_16x256_sB4A2_g1/`（`Num1DBlocksPerSchedulerGroup=1`，消除 `56` MP 整除调度组余数尾波），并在 `build_custom_kernels.py` 中注册构建 `w9p_dn_vec_16x256_sB4A2_g1.so`；启动脚本在检测到该 `.so` 时自动优先加载。

### 2.3 `step_prefill` `DM Run Timeout` 死锁根因与双层修复

线上排查表明，在开启 Prefill 自定义 IPC 集合通信 + `W9F_PUSH_COLL=1` + `FLUSH_MODE=5` 时，跨卡屏障在 `DSparkWorkerImpl::step_prefill` 中存在概率性 `DM Run Timeout`（`XID=1000007`）死锁。根因共 3 项，均已在本分支中完成 **C++ 源码根治 + 启动脚本 11 项安全默认值** 双层加固：

1. **消除 `FlushMode=5` 局部设备围栏隐患**（`custom_collective_common.cuh`、`custom_all_reduce.cuh`）：
   - `FlushMode=5` 原仅发射 GPU 局部 `__threadfence()` 而非跨卡系统级 `__threadfence_system()`，在 MTLink P2P 下标志位写入可能越过数据写入。
   - 现已将全部 3 处设备侧 `FlushMode==5` 分支升级为 `__threadfence_system()`，在 `get_custom_flush_mode()`、`dispatch_flush_mode()` 及全部 11 处直接 `std::integral_constant<int, 5>` 分发点强制钳位 `5 -> 3`，并将全部 8 处 C++ `FlushMode` 默认值从 `5` 改为 `3`（二进制 `nm -C` 验证 `vllm::` `FlushMode=5` 内核数 = **`0`**）。
2. **修复屏障 `_flag` 非 volatile 访问与缺失尾同步**（`custom_all_reduce.cuh` `w9g_barrier_f1`、`custom_collective_common.cuh` `barrier_at_start{,_release,_leader_release}`、`barrier_at_end`、2-rank AR 内核）：
   - 将所有 `self_sg->_flag[blockIdx.x]`（及 `_flag[126]` / `self_f[128+b]`）统一改为 `ld_flag_volatile` / `st_flag_volatile` 并补齐更新后的 `__syncthreads()`，彻底杜绝跨 SM L1 缓存陈旧 `_flag` 导致的单卡屏障序号错位死等。
3. **Prefill 并发多流占卡导致的跨卡自旋互锁根治**（`attention.h`、`moe.h`、`decoder.h` + 启动脚本）：
   - `step_prefill` 中存在 `PREFILL_SHARED_RS_OVERLAP` / `OVERLAP_INPUT_AG_GATE` / `ATTENTION_MULTI_STREAM` 等多流并发，当全卡 CTA 网格（`56`/`60` blocks）的自定义 IPC 自旋屏障与其他流 GEMM/MCCL 争抢 SM 时可形成循环等待死锁。
   - 全部 11 处 Prefill IPC 开关的 C++ 默认值已改为安全关闭（`W9_PREFILL_IPC_ATTN`、`W8K_PF_TOPK_IPC_AG`、`W6J_PREFILL_GATE_IPC_AG`、`W6P_IPC_PREFILL_AG` -> `false`；`W6S_PREFILL_IPC_RS_MAX_BYTES`、`W8_QAG_IPC_MAX_BYTES` -> `0`），启动脚本同步显式导出全部 11 项加固参数（Prefill 全走 MCCL，Decode 保留序列化图内快速自定义 AR+mHC 与 `FLUSH_MODE=3`）。

---

## 3. 编译与复现指南（MUSA 4.3.8 宿主机 + MUSA 4.3.10 容器）

### 3.1 构建 `xllm` + `libasio.so`

在 MUSA `4.3.10` 构建容器（Python 3.12 / TorchMUSA `2.9.0.post1` / `vcpkg` / `ylt` / 完整 `musaMapping` 映射表）内，先确保 `third_party` 所需子模块齐备且 `mccl.h` 与容器内 `libmccl.so` 版本号对齐，然后执行 Release Ninja 构建（`-DUSE_MUSA=ON -DUSE_CUDA=OFF -DUSE_NPU=OFF -DUSE_CXX11_ABI=ON -DXLLM_DSV4_PD_ROLE=prefill -DUSE_ETCD=OFF -DCMAKE_CUDA_ARCHITECTURES=90`）。构建完成后在宿主机 `--runtime=mthreads` 运行时容器内校核：

```bash
ldd -r /path/to/bin_28c_v3/xllm | grep -E "not found|undefined symbol"   # 必须为空
LD_BIND_NOW=1 /path/to/bin_28c_v3/xllm --help >/dev/null                 # 必须退出 0
```

### 3.2 编译 13 个 MP31 自定义 `.so` 内核（含 56-MP `dn_vec_16x256_sB4A2_g1`）

在 CPU 侧 MUSA 4.3.10 运行时容器内（无需占卡，耗时约 31s）：

```bash
MATE_MUSA_ARCH_LIST=3.1 python3 \
  tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.py \
  --out-dir /path/to/custom_kernels_28c
```

### 3.3 启动服务（推荐生产加固配置）

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
XLLM_BIN_DIR=/path/to/bin_28c_v3 \
CUSTOM_KERNELS_DIR=/path/to/custom_kernels_28c \
MAX_MEM_UTIL=0.865 \
bash tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4_28c_musa438.sh \
  /tmp/v41_28c_logs 127.0.0.1 8000 29500
```

> 注：脚本默认 `MAX_MEM_UTIL=0.865` 以在 `C=16` 重载突刺下保留充裕显存余量；如需完全复现下表 `kv=3295` 压测点，可传 `MAX_MEM_UTIL=0.870`。

---

## 4. 实测性能、精度与长稳验证结果

所有测试均在同台健康 **8× MTT S5000 80 GB（28-Core / 56-MP，风冷，`Driver 3.3.8-server`，CPU `performance`）** 上执行，采用官方 `cases_real.jsonl`（`C=1,2,4,8,16`，每档 45s）+ `cases_simple.jsonl`（`C=1`，30s）+ 严格确定性 QA，并与同机未改动的 30-Core 基线二进制（`base_4310`）及 30-Core 液冷 Wave 9P4 基线对比。

### 4.1 同机 28-Core 对比与 30-Core Wave 9P4 基线对照

指标格式：`TTFT P50 / TTFT P95 / TPOT P50 / RPS`（单位：`ms / ms / ms / req/s`）。

| 档位 | `base_4310`（未改 30c 二进制跑 28c） | `opt7b`（28c `v2`，未加 Prefill 死锁加固） | **`opt7b_safe_v3`（本分支 `v3` + 11 项死锁加固）** | `opt7b_safe_v3` vs 30c Wave 9P4（<=7% 判定） |
|---|---:|---:|---:|---|
| `real C=1` | `190.7 / 487.3 / 8.5 / 0.95` | `183.1 / 508.4* / 8.3 / 0.95` | **`185.1 / 499.0* / 8.5 / 0.93`** (`hit 93.71%`) | `+8.1% / +33.5%* / +4.9%(P) / -6.1%(P)`（服务端 `srvTTFT P95=192.2ms`，`-48.6%`） |
| `real C=2` | `200.1 / 275.8 / 11.4 / 1.49` | `199.2 / 298.6 / 10.4 / 1.59` | **`178.3 / 282.1 / 11.3 / 1.49`** (`hit 94.88%`) | **`-5.0% / -26.2% / +1.8% / 0.0%`（4/4 PASS）** |
| `real C=4` | `196.1 / 334.1 / 16.3 / 2.18` | `190.8 / 313.9 / 15.5 / 2.23` | **`193.2 / 362.8 / 16.0 / 2.22`** (`hit 94.68%`) | `+12.6% / +23.2% / +8.1% / -5.9%(P)` |
| `real C=8` | `502.8 / 718.9 / 20.5 / 3.03` | `520.5 / 680.5 / 19.7 / 3.15` | **`503.3 / 699.7 / 19.3 / 3.15`** (`hit 93.24%`) | **`-2.3% / -7.7% / +4.3% / -5.4%`（4/4 PASS；同时 4/4 PASS 30c 9P4+）** |
| `real C=16` | `1414.4 / 2274.3 / 22.6 / 4.10` | `1337.1 / 2427.9 / 23.1 / 4.24` | **`1355.4 / 2278.0 / 25.1 / 4.05`** (`hit 93.55%`) | **`-2.0%(P) / -6.1%(P) / +26.1% / -3.1%(P)`** |
| `simple C=1` | `98.1 / 125.8 / 9.5 / 0.95` | `94.6 / 121.3 / 9.6 / 1.02` | **`96.5 / 121.7 / 9.7 / 1.01`** (`hit 0.00%`) | **`-12.9% / +1.7% / +6.6% / +4.1%`（4/4 PASS）** |

- **达标率提升**（相对 30-Core Wave 9P4 `<=+7%` 延迟 / `>=-7%` 吞吐）：未改 30-Core 二进制仅 `15/24`，28-Core 优化版达 `21/24`（服务端 `22/24`），叠加全部 11 项 `step_prefill` 死锁加固及 C++ volatile/fence 修复的 `opt7b_safe_v3` 仍保持 **`18/24`**（服务端 **`19/24`**），其中 `C=2`、`C=8`、`simple C=1` 全指标 4/4 PASS，`C=8` 甚至全指标 4/4 优于 30-Core Wave 9P4+。
- `*` `real C=1` 客户端 TTFT P95 受 3 条空首包 SSE 样本影响，服务端实际 `srvTTFT P50 = 156.5 ms`、`srvTTFT P95 = 192.2 ms`（较 30-Core 基线 `373.7 ms` 低 `48.6%`）。

### 4.2 严格 QA、60s `C=16` 重载 Prefill 稳态压测与硬件遥测

- **严格确定性 QA**：`OK=True DET=True REF=True MATH='391'`（双次生成逐字一致，含精确英文前缀与关键词），`TOTAL_ERR=0`，`DSPARK_AR real = 40.02% (58871/147108)`、`simple = 33.72% (2159/6403)`。
- **60s `C=16` Heavy-Prefill Soak**：**`263/263` OK（`err=0`）**，`TTFT P50 = 1352.7 ms`、`P95 = 2301.6 ms`、`TPOT = 24.1 ms`、`RPS = 4.16`、`cache_hit = 93.45%`；整场会话累计完成 **`905`** 个请求（含 QA + 全档实测 + 60s Soak），**0 卡死、0 报错**。
- **驱动与固件日志核验**（`/var/log/mtgpu/gpu-fw-log*`、`dmesg`、`rank0..7.log`）：
  - **0** 新增 `gpu-fw-log*`、**0 `DM Run Timeout`**、**0 `XID=1000007`**、**0 `FATAL`**、**0 `W6C_FULL`**、**0 计时窗内 Graph 捕获**。
  - 60s `C=16` Soak 在 `MAX_MEM_UTIL=0.870` 下 GPU1 曾出现 1 次非致命瞬态分配回退（PyTorch 自动回收，0 HTTP 错误），因此默认启动脚本将 `MAX_MEM_UTIL` 设为 `0.865` 以确保生产环境充足显存余量。
- **风冷 8 卡满载遥测**（`C=16` Soak `t=45s` 快照）：8/8 卡利用率 `94–99%`，全部锁定 **`1749–1750 MHz` 核频 / `2500 MHz` 显存频 / `P0` / `Thermal Slowdown Count: 0`**，温度 `58–62°C`，功耗 `522.6–571.5 W`（TDP `910 W`），显存占用 `79,966–80,497 MiB`（`78.09–78.61 GiB / 80.00 GiB`），无任何热降频或功耗限频。
