# DeepSeek-V4.1-Flash VLM（Wave 9P4+）：NUMA 绑核、工作区复用与 SWA 抗扫描缓存优化及消融报告

> **28-Core（56-MP）/ MUSA 4.3.10 驱动与 `step_prefill` 死锁根治更新**：完整 Wave 10 28-Core 实测性能、死锁/低显存双加固方案与复现指南见 [`DSV41_VLM_WAVE10_MUSA4310_28CORE_20261209.md`](DSV41_VLM_WAVE10_MUSA4310_28CORE_20261209.md)。

本文档记录在 `perf/dsv41-vlm-wave9-checkpoint-20261207` 分支上验证并合入的 4 项单机 8 卡通用性能优化（均严格 100% 确定性无损、带独立环境变量开关），包含实现原理、安全边界、单变量消融数据及同分支同二进制端到端实测结果。

---

## 1. 优化项原理与安全边界

所有 C++ 补丁在引擎代码内默认关闭（`=0`），由启动脚本 [`tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh`](../tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh) 默认开启（`=1`）并允许通过外部环境变量逐项覆写，方便任意 A/B 回归验证。

### 1.1 自适应 8 卡 NUMA CPU 绑核（`ENABLE_NUMA_PIN`）

- **改动文件**：`tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh`、`run_bench_repro.sh`
- **原理**：在双路多核主机（如 256 核 AMD EPYC 9T34 或 128 核 Intel Xeon）上，GPU 0–3 与 GPU 4–7 分属两个 NUMA 节点。未绑核时 8 个进程的 `OMP_NUM_THREADS=16`、Engram CPU Offload 查表与 SHM 同步线程会跨 Socket 漂移，增大 PCIe / 跨节点访存尾延迟。
- **自适应探测**：`resolve_rank_cpulist()` 优先解析 `mthreads-gmi topo -m` 对应 `GPU<rank>` 的精确 `CPU Affinity` 列，若容器内不可用则自动回退读取 `/sys/devices/system/node/node{0,1}/cpulist`（天然跳过离线核），无 `taskset` 时静默降级不报错。

### 1.2 双流安全 MATE Sparse Attention 写缓冲复用（`XLLM_DSV41_MATE_WS_CACHE`）

- **改动文件**：`xllm/core/kernels/musa/deepseek_v41/deepseek_v41_sparse_attention.cpp`
- **原理**：`run_mate_sparse_attention()` 每次调用都会新分配 `max_logits` 与 `lse` 两个 `{rows, heads}` FP32 临时张量并传给 MATE FFI 算子，但返回后即丢弃。由于 `rows <= 512` 且 `heads ∈ {8, 64}`，最大单份缓冲区仅 128 KB；预分配 `{512, heads}` 持久化张量并通过 `.narrow(0, 0, rows)` 零分配复用，显著减少每步几十次 PyTorch CachingAllocator 开销。
- **安全加固**：
  1. 缓存键采用 `(device_index, reinterpret_cast<uintptr_t>(current_musa_stream), heads)`，避免开启 `XLLM_DSV41_ATTENTION_MULTI_STREAM=1` 时两条并发流共享同一块 scratch 发生数据竞争；
  2. 通过 `is_stream_capturing()` 保护，禁止在 MUSA Graph 捕获期间创建新的持久化缓冲（若预热期已创建，捕图内直接安全复用静态显存地址；否则回退 `torch::empty`）。

### 1.3 Decode 侧 Indexer 可见性计划缓存（`XLLM_DSV41_INDEXER_PLAN_DECODE`）

- **改动文件**：`xllm/core/layers/musa/deepseek_v41/attention.h`、`indexer.h`、`xllm/core/kernels/musa/deepseek_v41/deepseek_v41_indexer_score.{h,cpp}`
- **原理**：Decode 阶段每个 Full-Attention 层都会对相同的 `positions` 张量重复执行 `torch::floor_divide(positions + 1, ratio)` 及 `clamp(0, committed).to(kInt32).contiguous()`。在 `DeepseekV41AttentionRuntime` 中新增按 `(ptr, numel, dtype, ratio)` 索引的 `plan_cache`（`DeepseekV41PlanEntry`），并将预计算好的 `visible_prepared` 透传至 `score()` / `score_batched()`，消除跨层重复逐元素算子发射。
- **安全加固**：仅替换表达式严格为 `torch::floor_divide(positions + 1, ratio)`（及 `local_positions`）的调用点，**完整保留** Wave 8O 树形投机（`W8O_TREE_2B`）专用的 `positions.narrow(0, 0, 1) + per_req_q` / `+ positions.numel()` 表达式，确保与树形投机 100% 逐位一致。

### 1.4 驱逐感知型 SWA 前缀缓存抗扫描冷准入（`XLLM_W5_SWA_COLD_ADMIT`）

- **改动文件**：`xllm/core/framework/prefix_cache/prefix_cache.{h,cpp}`、`linear_state_prefix_cache.cpp`
- **原理**：在长上下文多并发（如 `C=8/16`）下，一次性新请求的 SWA（Sliding Window Attention）页如果直接插入 LRU 热端（MRU），会快速把高频共享前缀的 SWA 状态挤出缓存，导致前缀缓存命中率下滑与重算开销激增。
- **模式设计**：
  - `=0`（C++ 默认）：标准 MRU 插入；
  - `=1`（推荐，启动脚本默认）：**驱逐感知冷准入**。在 `PrefixCache` 基类记录真实驱逐计数 `total_evicted_blocks_`，在缓存未满（`total_evicted_blocks_ == 0`）的冷启动/低并发阶段保持标准 MRU 准入（零冷启动命中率回撤）；一旦缓存填满发生首次真实驱逐（`total_evicted_blocks_ > 0`），自动切换为 15/16 新 SWA 页插入冷端（`lru_lst_.push_front`），待二次命中后按正常路径晋升至热端；
  - `=2`：无条件 15/16 冷端准入（用于消融对照）。

---

## 2. 本分支同机同二进制端到端验证（`sj9`，Driver `5.3.0-server`）

- **分支与基础提交**：`perf/dsv41-vlm-wave9-checkpoint-20261207`（基于 `639f4c917`）
- **测试节点**：`sj9`（`worker32007`，8× X10000 80 GB，Driver `5.3.0-server`）
- **同一二进制 SHA-256**：`3dfe5123d1f0dfb47a195556ed9181cf4dc8cfbdb231567cdf6de100707e948c`
- **压测命令**：直接调用本仓库 `run_bench_repro.sh`（`cases_real.jsonl`，`WORKERS=1,2,4,8,16`，`REAL_SECONDS=45`，`RUN_SIMPLE=0`）
- **QA 与稳定性**：Control 与 Candidate 均通过 `QA_STRICT: OK=True DET=True REF=True MATH='391'`，输出逐字完全一致，`TOTAL_ERR=0`

| 并发 | Control (`0,0,0,0`) TTFT P50 (P95) | Candidate (`1,1,1,1`) TTFT P50 (P95) | Control TPOT / RPS / Hit | Candidate TPOT / RPS / Hit | 关键收益 |
|---:|---:|---:|---:|---:|---|
| **C=1** | `171.4` (`369.4`) ms | **`170.1`** (`375.5`) ms | `9.5 ms` / `0.92` / `93.71%` | **`8.4 ms`** / **`0.96`** / `93.70%` | **TPOT `-1.1 ms` (-11.6%)**，RPS `+4.3%`，冷启动命中无损 |
| **C=2** | `182.7` (`255.9`) ms | **`165.2`** (`271.8`) ms | `10.9 ms` / `1.54` / `94.21%` | **`10.2 ms`** / **`1.65`** / **`94.74%`** | **TTFT `-17.5 ms` (-9.6%)**，**TPOT `-0.7 ms` (-6.4%)**，RPS **`+7.1%`**，Hit **`+0.53 pp`** |
| **C=4** | `173.4` (`302.1`) ms | **`173.1`** (**`296.0`**) ms | `14.1 ms` / `2.37` / `94.31%` | `14.3 ms` / **`2.40`** / `94.28%` | TTFT P95 `-6.1 ms`，RPS `+1.3%` |
| **C=8** | `513.5` (`716.0`) ms | **`510.7`** (`830.3`) ms | `18.4 ms` / `3.36` / `93.37%` | **`18.3 ms`** / `3.26` / `93.09%` | TTFT `-2.8 ms`，TPOT `-0.1 ms` |
| **C=16** | `1429.1` (`2359.7`) ms | **`1317.1`** (**`2302.4`**) ms | `20.4 ms` / `4.24` / `92.58%` | `20.9 ms` / **`4.32`** / **`93.37%`** | **TTFT `-112.0 ms` (-7.8%)**，P95 `-57.3 ms`，Hit **`+0.79 pp`**，RPS `+1.9%` |

- **冷启动就绪时间**：`33s → 30s`（`-3s`）
- **总完成请求数（5 档共 225s）**：`575 → 586`（`+1.9%`，`err=0`）
- **激活日志核验**：
  - Control：`V41_SWA_COLD_ADMIT=0`，`V41_MATE_WS_CACHE=0`，`V41_INDEXER_PLAN_DECODE=0`
  - Candidate：`V41_MATE_WS_CACHE=32`（8 卡×双流全命中），`V41_INDEXER_PLAN_DECODE=16`（8 卡全命中），`V41_SWA_COLD_ADMIT=2`（在 `C=2` 缓存达到 `cached=534, evicted=7` 时精准自动激活，成功避开 `C=1` 冷启动阶段）。

---

## 3. 前置单变量消融参考（`sj6`，Driver `5.1.0-server`，Wave 9Y2 基线）

为精确拆解每一项优化的独立贡献（并决定取舍），此前在同型号 8× X10000 节点 `sj6`（`worker34083`）上完成了 6 组完整单变量消融（`cases_real.jsonl`，`C=2,4,8,16`，45s/档，全组 `QA ok=True det=True`、`err=0`）：

| 消融组 | 开启开关 | C=2 TPOT / Hit | C=4 TPOT / RPS | C=8 TPOT / RPS | C=16 TPOT / TTFT P95 / Hit | 结论 |
|---|---|---:|---:|---:|---:|---|
| **Control** | 全关 (`0,0,0,0`) | `11.3 ms` / `93.91%` | `14.6 ms` / `2.37` | `19.2 ms` / `3.33` | `21.4 ms` / `2080.6 ms` / `92.49%` | 基线 |
| **仅 `NUMA_PIN=1`** | 8 卡 NUMA 绑核 | `11.0 ms` / `93.93%` | **`13.9 ms`** / `2.50` | **`17.9 ms`** / **`3.51`** | `21.0 ms` / `2088.1 ms` / `92.52%` | **P0 保留（最大单项收益，C=8 TPOT -1.3ms）** |
| **仅计算补丁** | `MATE_WS + IDX_PLAN` | `10.8 ms` / `93.91%` | `14.0 ms` / `2.46` | `19.1 ms` / `3.37` | **`20.6 ms`** / `1883.2 ms` / `92.39%` | **P0 保留（全档零代价净胜）** |
| **零代价组合** | `NUMA + MATE_WS + IDX_PLAN` | **`10.5 ms`** / `93.93%` | **`13.9 ms`** / **`2.51`** | `18.2 ms` / `3.47` | `21.2 ms` / `2159.8 ms` / `92.39%` | **C=2/C=4 全场最佳** |
| **仅无条件 `SWA_COLD=2`** | 无条件 15/16 冷准入 | `11.8 ms` / `93.44%` | `14.1 ms` / `2.40` | `18.6 ms` / `3.43` | **`20.6 ms`** / `1868.4 ms` / **`93.68%`** | **高并发大胜，推动升级为驱逐感知 `mode=1`** |
| **未合入项：`EXACT_RAGGED_ALLOC`** | 非 M256 128 对齐分配 | — | — | — | — | **Drop**：Wave 9 开启 `PREFILL_EP_DYNAMIC_BALANCE=1` 后全 8 卡激活次数严格为 `0`，属冗余路径 |

---

## 4. 一键 A/B 复现命令

```bash
# Control（全关）
HOST_IP=127.0.0.1 BIN_SRC=/path/to/xllm ASIO_SRC=/path/to/libasio.so \
  WORKERS=1,2,4,8,16 REAL_SECONDS=45 RUN_SIMPLE=0 \
  ENABLE_NUMA_PIN=0 XLLM_DSV41_MATE_WS_CACHE=0 \
  XLLM_DSV41_INDEXER_PLAN_DECODE=0 XLLM_W5_SWA_COLD_ADMIT=0 \
  OUT_DIR=/tmp/w9p4_ctrl bash tools/musa_deepseek_v41/vlm_wave9p4/run_bench_repro.sh

# Candidate（默认全开）
HOST_IP=127.0.0.1 BIN_SRC=/path/to/xllm ASIO_SRC=/path/to/libasio.so \
  WORKERS=1,2,4,8,16 REAL_SECONDS=45 RUN_SIMPLE=0 \
  OUT_DIR=/tmp/w9p4_cand bash tools/musa_deepseek_v41/vlm_wave9p4/run_bench_repro.sh
```
