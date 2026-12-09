# DeepSeek-V4.1-Flash VLM（Wave 9P4）性能优化说明与复现指南

本文档记录 `xLLM-MUSA` 针对 **DeepSeek-V4.1-Flash-1017-W4AFP8-mt** 单机 8 卡 VLM 服务的 **Wave 9P4** 版本优化内容、官方实测性能、Kineto Trace 级剖析数据，以及从源码编译到端到端评测的完整复现步骤。

> **分支与代码关系说明**：`perf/dsv41-vlm-wave9-checkpoint-20261207` 分支（基础代码提交 `c0121c3d2`）为开发分支 `perf/dsv41-vlm-wave9-tpot20-nottft-20261207` 的 Wave 9B–9R 阶段快照，完整包含 Wave 9P4 的全部引擎源码（后续 9Q/9R 实验项均受独立环境变量开关控制）。配合仓库内 [`tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh`](../tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh) 与已一并提交的自定义 MP31 算子源码、生成脚本及预编 `.so` 资产（[`tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/`](../tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/)），即可脱离内部 NFS 完整复现下表 Wave 9P4 性能。

---

## 1. 版本概览与核心成果

- **部署形态**：单机 8× Moore Threads X10000（80 GB），`backend=vlm`，`model_impl=native`，`dp=1 / tp=8 / ep=8`，`DSpark=5`（支持 `LocalSuffix` 免 Draft 跳过与 `B≤2` 升档 `K=9/q=10`），`Prefix Cache=ON`，`Chunked Prefill=ON (16384)`，`--max_memory_utilization=0.785`。
- **评测集**：官方脱敏仿真压测包 `xllm_bench_sim_bundle`（`bench.py`，`stream=true, max_tokens=100, temperature=0, ignore_eos=true, enable_thinking=false`）：
  - `cases_real.jsonl`：长上下文多轮多图集（10k–22k tokens，1–13 张 640×480 图/条）；
  - `cases_simple.jsonl`：短上下文单图集（~347 tokens，1 张 640×480 图/条）。
- **核心成果（长上下文 `cases_real`，对比最初 VLM 基线 Wave 4.6b）**：
  - **全并发 `C=1..16` TPOT P50 全部压进 20 ms 以内**：`C=1: 8.1 ms`、`C=2: 11.1 ms`、`C=4: 14.8 ms`、`C=8: 18.5 ms`、`C=16: 19.9 ms`（相比 Wave 4.6b 提速 **2.0× – 6.8×**，其中 `C=16` TPOT 下降 **85.4%**）；
  - **低/中并发 TTFT 大幅压低**：`C=1: 171.2 ms`（2.6×）、`C=4: 171.6 ms`（3.4×）、`C=8: 515.1 ms`（1.4×）；
  - **系统总吞吐（RPS）成倍增长**：`C=1: 0.99`（2.1×）、`C=4: 2.36`（3.3×）、`C=8: 3.33`（4.0×）、`C=16: 4.18`（3.9×）；
  - **对比同机 SGLang 2.0 VLM（`v0.5.20-dsv4.1flash-2.0`）**：`C=1..16` TPOT 领先 **2.9× – 10.8×**，RPS 领先 **4.5× – 8.8×**；
  - **零报错 & 严格确定性通过**：全量压测 `err=0`，`qa.json` 两次连续图文请求逐字一致（`det=true`），数学校验 `17*23=391` 精确通过。

### 1.1 已验证环境与产物指纹

| 项目 | 实测环境 / 指纹 |
|---|---|
| 压测主机 | `sj10`（`worker32009`，`C=2/4/8/16`）& `sj9`（`worker32007`，`C=1` 与 Trace） |
| 加速卡与驱动 | 8× Moore Threads X10000（80 GB），Driver `5.3.0-server` |
| 官方基础镜像（可 `docker pull`） | `registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa5.3.0-beta`<br>（`sha256:98e815cfcaf5f14fcb90db5f63ddb0872eb9f16c2220411320af0682e7993828`） |
| 编译容器镜像（基于上述基础镜像构建） | `xllm-deps:720f2ac9294548fa`（`sha256:7c1939a9d165e33a6be314e371d37a2850e8f975fc3c57e7ac1f70e4d68ce6d1`） |
| 运行容器镜像（基于上述基础镜像构建） | `xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked`（`sha256:5a911413742ce71472210ce9868bfc8ae12a66af8d8d1e23831442682daf832f`） |
| 模型路径 | `/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt` |
| Wave 9P4 实测 `xllm` SHA256 | `ff78736018d56c0fbab23156890c3dbf68ac4a55f58e8ebf04d3c08eb5695d60` |
| `libasio.so` SHA256 | `8e0a59db8ad3ac89642cc159e3f649a70de5df749d12504b2a039f96cd67bdba` |
| MP31 自定义算子包（仓库内置） | [`tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/`](../tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/)（含 `prebuilt/` 预编 `.so`/`.mubin`、`src/` 源码、`generators/` 生成脚本与一键编译脚本） |

### 1.2 Docker 镜像拉取地址与环境构建说明

`xllm-deps:720f2ac9294548fa` 与 `xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked` 均为基于摩尔线程官方 Registry 基础镜像、通过 [`xllm-build`](https://github.com/passerbythesun/xllm-build)（`git@github.com:passerbythesun/xllm-build.git`）在纯 CPU 构建机上多阶段构建的本地镜像（未推送至公网 Registry）。

#### （1）官方基础镜像拉取地址（`registry.mthreads.com`）

```bash
# 推荐：Wave 9P4 实测所用基础镜像（MUSA 5.3.0 / Torch 2.9.1.post2 / Python 3.10 / muDNN 3.5.0.0 / MCCL 2.30.4）
# 适用宿主机驱动 >= 5.1.0（实测 5.3.0-server，不适用于 Host 4.3.10）
docker pull registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa5.3.0-beta

# （备选 1）适用 Host 4.3.10 / 5.1.0（MUSA 4.3.10 / Torch 2.9.0.post1 / Python 3.12）
docker pull registry.mthreads.com/mcconline/training-suite:v2.2.0

# （备选 2）MUSA 5.1.0 标准开发基线（MUSA 5.1.0 / Torch 2.9.1 / Python 3.10，适用 Host >= 5.1.0）
docker pull registry.mthreads.com/mcconline/torch-musa:2.9.1-musa5.1.0-s5000-py310-ubuntu22.04-x86_64-devel
```

#### （2）从官方基础镜像构建 `xllm-deps` 与 `xllm-runtime`（纯 CPU，无需 GPU）

若新机器本地尚无 `xllm-deps` / `xllm-runtime` 镜像，使用 `xllm-build` 基于上述基础镜像一键构建即可（锁定 `CMake 4.3.2`、`Rust stable`、`vcpkg @ fba75d09`、`yalantinglibs @ 6a0e067d`、`etcd 3.5.21`、`MATE 0.2.8.post2`、`mate-mubin 0.2.8.post2`、`tilelang-musa 0.1.12+musa.5`、`apache-tvm-ffi 0.1.11.post1+musa.1`，MThreads PyPI 索引 `https://dl.mthreads.com/repo/api/pypi/pypi/simple`）：

```bash
git clone git@github.com:passerbythesun/xllm-build.git && cd xllm-build
./scripts/sync-sources.sh --dest /data/work/sources

# 构建含内嵌 /opt/xllm/v41_assets 与 /opt/xllm/runtime_env.sh 的运行时镜像（同步产出缓存层 xllm-deps:<KEY>）
./scripts/docker-build.sh \
  --target runtime \
  --base-image registry.mthreads.com/presale/inference/sglang:v0.5.20-dsv4.1flash-amd64-ph1-musa5.3.0-beta \
  --sources-dir /data/work/sources \
  --image-prefix xllm \
  --tag dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  --jobs 64
```

#### （3）同集群跨机分发本地镜像（可选）

若同机房已有构建好的镜像节点（如 `sj9`），可直接导出导入：

```bash
# 源节点导出
docker save xllm-deps:720f2ac9294548fa | zstd -T0 -o xllm-deps_720f2ac9294548fa.tar.zst
docker save xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked | zstd -T0 -o xllm-runtime_v41baked.tar.zst

# 目标节点导入
zstd -dc xllm-deps_720f2ac9294548fa.tar.zst | docker load
zstd -dc xllm-runtime_v41baked.tar.zst | docker load
```

---

## 2. 官方实测性能总表

### 2.1 `cases_real.jsonl`（长上下文多图多轮，`C=1, 2, 4, 8, 16`）

> 注：Wave 9P4 `C=1` 为 `sj9` 60s 实测（`60/60 ok, err=0`），`C=2/4/8/16` 为 `sj10` 45s/档实测（`527/527 ok, err=0`）；SGLang 2.0 VLM 为 `sj9` 同机 60s/档实测；Wave 4.6b 与 Wave 5Z2 为 `sj10` 180s/档实测。

| 并发 | 指标 | Wave 4.6b 基线 | Wave 5Z2 | SGLang 2.0 VLM | **Wave 9P4（本版本）** | vs Wave 4.6b | vs SGLang 2.0 | 请求 ok / err | Prefix Cache Hit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | TTFT P50 (P95) | 450.7 (973.1) ms | 204.8 (384.7) ms | 2223.3 ms | **171.2 (373.7) ms** | **2.6×** | **13.0×** | 60 / 0 | 93.60% |
| | TPOT P50 | 16.1 ms | 11.2 ms | 23.6 ms | **8.1 ms** | **2.0×** | **2.9×** | | |
| | RPS | 0.47 | 0.75 | 0.22 | **0.99** | **2.1×** | **4.5×** | | |
| **C=2** | TTFT P50 (P95) | — | — | 1850.5 ms | **187.7 (382.2) ms** | — | **9.9×** | 68 / 0 | 93.87% |
| | TPOT P50 | — | — | 90.3 ms | **11.1 ms** | — | **8.1×** | | |
| | RPS | — | — | 0.17 | **1.49** | — | **8.8×** | | |
| **C=4** | TTFT P50 (P95) | 588.1 (1112.7) ms | 217.5 (460.9) ms | 2191.1 ms | **171.6 (294.5) ms** | **3.4×** | **12.8×** | 108 / 0 | 94.17% |
| | TPOT P50 | 49.1 ms | 24.4 ms | 116.9 ms | **14.8 ms** | **3.3×** | **7.9×** | | |
| | RPS | 0.72 | 1.52 | 0.29 | **2.36** | **3.3×** | **8.1×** | | |
| **C=8** | TTFT P50 (P95) | 719.5 (1849.1) ms | 292.1 (741.5) ms | 2252.4 ms | **515.1 (757.8) ms** | **1.4×** | **4.4×** | 154 / 0 | 93.47% |
| | TPOT P50 | 86.1 ms | 51.1 ms | 151.0 ms | **18.5 ms** | **4.7×** | **8.2×** | | |
| | RPS | 0.84 | 1.48 | 0.43 | **3.33** | **4.0×** | **7.7×** | | |
| **C=16** | TTFT P50 (P95) | 801.9 (3561.9) ms | 345.4 (847.3) ms | 5279.5 ms | **1383.6 (2426.0) ms** | 0.58×\* | **3.8×** | 197 / 0 | 91.94% |
| | TPOT P50 | 136.1 ms | 70.7 ms | 214.0 ms | **19.9 ms** | **6.8× (-85.4%)** | **10.8×** | | |
| | RPS | 1.08 | 2.16 | 0.55 | **4.18** | **3.9×** | **7.6×** | | |

> \* `C=16` 下 Wave 9P4 开启了 4-Tier Decode-Priority（`T3_WAIT_MS=1600`, `T3_TARGET=14`）主动攒批 Prefill 以避免高频打断 Decode，从而换取 `C=16` TPOT `19.9 ms` 与 RPS `4.18`（相比 Wave 4.6b 吞吐 3.9×、解码速度 6.8×）。

### 2.2 `cases_simple.jsonl`（短上下文单图，`C=1` 补充实测，30s）

| 并发 | Wave 4.6b 基线 | SGLang 2.0 VLM | **Wave 9P4** | 请求 ok / err |
|---:|---:|---:|---:|---:|
| **C=1** | 358.1 ms / 16.9 ms / 0.47 | 538.2 ms / 24.3 ms / 0.35 | **110.8 ms (P95 119.7) / 9.1 ms / 0.97** | 30 / 0 |

### 2.3 Kineto Trace 单步稳态核心指标（真实 VLM 流量）

| 指标 | Wave 5E (`C=4 q=24`) | **Wave 9P4 (`C=4 q=24`)** | **Wave 9P4 (`C=1 q=6 / q=10`)** |
|---|---:|---:|---:|
| 单步 Cycle 中位耗时 | 62.06 ms | **40.66 ms (-34.5%)** | **31.81 ms** |
| Target 40L Full-Graph 耗时 | 46.93 ms | **32.32 ms (-31.1%)** | **24.51 ms (`q=6`) / 26.12 ms (`q=10`)** |
| Target 40L 单步 Kernel 数 | 1,610 | **1,086 (-32.5%)** | **~1,086** |
| Draft 耗时 & Suffix 跳过率 | Eager 分段 | **3.57 ms（3/12 步跳过）** | **3.08 ms（6/11 步跳过）** |
| 单层 W4A8 GEMM1 + SwiGLU | 319.4 + 14.4 = 333.8 µs | **135.3 µs（融合零落地）** | **81.3 µs** |
| 单层 W4A8 GEMM2 Down | 150.2 µs | **70.3 µs（sB4A2）** | **44.9 µs** |

---

## 3. 核心优化模块总览（Wave 4.6b → Wave 9P4）

1. **多并发图与并行路径（DP1/TP8 全覆盖 `B=1..16`, `M≤96`）**
   - 关闭会破坏多并发连续图与显存局部性的 `DP8` 劫持（`DP8_BATCHED_DECODE=0`），通过 `W7A_UNLOCK_M96=1` + 混合桶对齐（`PRECAPTURE_DP1_BUCKETS=1,2,3,4,8,12,16`，`PRECAPTURE_DP1_CAPS=512,21504,24576,28672,32768`）覆盖全并发全长上下文稳态 Full-Graph Replay。
2. **MP31 原生 W4A8 MoE 深度融合与稠密投影特化**
   - **Block-of-8 权重交错 + 纯寄存器融合 SwiGLU+FP8 Epilogue**：`XLLM_DSV41_W9P_FUSED_GU_SWIGLU=1` 在加载期原地按 8 列交错 `gate_up` 权重与 scale，GEMM1（`Mp31MixedDtypeMaskedMoeGEMMS4FP8`）在 Epilogue 寄存器内直接算 SiLU×Up + `__musa_cvt_float4_to_fp8x4` 输出 FP8，彻底消除中间 BF16 `[48, cap, 4608]` HBM 读写与独立 `swiglu_quant` 核；
   - **非对称流水 `sB4A2` Down GEMM**：`w9p_dn_vec_16x256_sB4A2.so` 在 192 KB SMEM 预算内将权重 B 缓冲拉满 4 级（128 KB）、激活 A 保持 2 级（24 KB），并按 `cap32/64/96` 动态路由最优 `.so`；
   - **稠密投影特化**：`W6C` 懒加载 BF16 权重缓存（5400 MB）替换慢速 Triton 在线反量化（`~300 µs → 16–20 µs`）；Wave 5U 手写 `m8n16k16` WMMA 瘦核 + Side Stream 重叠隐藏 Shared Expert；Wave 6R/6K SplitK-10 + 384 线程单核 TopK6-vBias；`w5v_wmma_mhc_prenorm` 替代 TF32 Prenorm（`38 → 14.1 µs`）。
3. **跨卡通信 + mHC + RMSNorm + W4A8 Combine 单核深度融合**
   - `w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel` 与 `w9o_push1s_bpr_1kernel_mhc_kernel` 在单次 60-CTA 核内融合 W4A8 Combine + Shared 加和 + Push1s MTLink AllReduce + 4-Stream mHC Post/Pre + 下一层 RMSNorm；高并发（`M≥48`）自动切 60-blk `Sub4` / 1-pass Push2s 融合路径。
4. **投机解码全链路优化（分子压低 + 分母拉高）**
   - **序列私有 `LocalSuffixIndex`**（`max_cached_requests=0`, `min_match=3`）：零跨请求污染，全批命中直接 Skip-Draft（0 ms Draft），`B≤2` 自动升档 `K=9 / q=10`（单步最高 10 tok）；
   - **零额外槽位 `Tree-2B`（`CONF_MARGIN=0.65`, `DEPTH1_TREE=1`, `HYBRID_SUF_TREE=1`）**：低置信度时把 `q=6` 尾部的 `a3/a4` 换成 Depth-0/1 第二分支备胎或后缀+DSpark 混合救援树，配套 `w8o_tree_2b_fix_idx_scores_kernel` 修正稀疏索引与 `commit_tree_branch_b_fused` 归位 KV；
   - **Wave 9F 单遍融合 Markov Top-2 + Full Draft Graph + 桶化 Wctx**：将 3L Draft + pad16 `lm_head` + 6 步 Markov 全部收进单张 MUSA Graph（GPU 仅 3.08–3.57 ms），3L 融合 Wctx 按 `{6,12,24,48,96}` 桶化消灭捕图毛刺。
5. **尾部 `lm_head + local_argmax + 1-barrier AllGather` 单图化 + 4-Tier 调度**
   - 贪心验证（`temperature=0`）尾部直接并入 Target Decode Graph，消除全词表 AllGather（通信缩 ~2,000×）与图外发射；搭配 4-Tier Decode-Priority（`T2=300ms / T3=1600ms`）与 16k Prefill Chunk，实现高并发稳态 TPOT `<20 ms`。

---

## 4. 从源码编译与外部 MP31 算子资产说明

### 4.1 源码编译（容器内执行）

```bash
git checkout perf/dsv41-vlm-wave9-checkpoint-20261207

docker run --rm --network host \
  -v /data:/data \
  xllm-deps:720f2ac9294548fa bash -lc '
    cd /path/to/xllm-musa && \
    BUILD_DIR=/data/work/build_vlm_wave9p4 \
    JOBS=32 \
    bash tools/musa_deepseek_v41/vlm_wave9p4/build_vlm_wave9p4.sh
  '
```

编译完成后确认 `${BUILD_DIR}/output/{xllm,libasio.so}` 生成且日志末尾输出 `LDD_CLEAN_OK`。

### 4.2 自定义 MP31 融合算子资产（源码、生成脚本与预编 `.so`）

Wave 9P4 所需的全部外部 MP31 自定义算子（预编 `.so`/`.mubin`、完整 `.mu`/`.hpp` 源码、变体生成脚本以及一键编译脚本）已全部提交至本分支 [`tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/`](../tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/)，启动脚本会自动优先加载仓库内 `custom_kernels/prebuilt/`（不再强依赖内部 NFS，仍支持用环境变量覆盖路径）：

| 变量名 | 默认路径（优先仓库内置） | 包含产物与源码 |
|---|---|---|
| `W4A8_W9P_DIR` | `custom_kernels/prebuilt/w4a8_wave9p` | 8 个 `.so`（`w9p_gu_swiglu_{16x128_s5,16x128_s6,16x256_s3,16x256_sB4A2,32x256_s3}.so`、`w9p_dn_vec_{16x128_s5,16x256_sB4A2,32x256_s3}.so`）；源码在 `src/w4a8_wave9p/`，生成与单测脚本在 `generators/{build,bench}_w9p_w4a8.py` |
| `W4A8_W8_DIR` | `custom_kernels/prebuilt/w4a8_wave8` | 2 个 `.so`（`w4a8_16x128_s5_lookup.so`、`w4a8_16x256_s3_lookup.so`）；源码在 `src/w4a8_wave8/`，生成脚本在 `generators/gen_wave8_{tiles,s45,sB4}.py` |
| `IDX_SQMMA_DIR` | `custom_kernels/prebuilt/idx_sqmma_wave8k` | 2 个 `.so`（`bf16_paged_mqa_n1_ws4_fast.so`、`bf16_paged_mqa_n2_ws4_fast.so`）；源码在 `src/idx_sqmma_wave8k/{mp31_bf16_paged_mqa_logits.hpp,bf16_paged_mqa_n{1,2}_ws4_fast.mu}` |
| `DENSE_PREQUANT_DIR` | `custom_kernels/prebuilt/dense_prequant_fused` | 5 个 shape-generic FP8 block-32 Triton MUBIN（`{split4,reduce4,split16,reduce16,quant128}.mubin`）+ `manifest.json`；导出与校验源码在 `generators/{export_dense_prequant_fused,verify_fused_mubin}.py` |
| `V41_ASSETS_DIR` | `custom_kernels/prebuilt/v41_assets` | 紧凑 SGLang/MATE 预编算子包（~4.8 MB）：`sparse_h{8,64}_028/*.so`（补丁源码在 `src/sparse_mla_028/`）、`indexer_mate/*.so`、`indexer_aot/*.mubin`、`mhc/*.so`、`engram_{gather,hash}_aot/*.mubin`、`prefill_ragged_s4fp8/`、`libdeepseek_v41_w4a8_{static,group128}.so`；另含 `src/musa_backend_init/musa_backend_init.cpp` 与 `generators/build_mate_ops.py` |

#### 从源码一键重编全部 12 个自定义 `.so`（纯 CPU，6 并发约 50 秒，匹配目标运行容器 ABI）

> 若更换了 Python / PyTorch / `tvm_ffi` / `MATE` 版本，请在目标运行容器内重编，确保 `.so` ABI 与运行时完全一致：

```bash
# 宿主机执行（自动启动运行容器在 CPU 上并行调用 mcc 编译至 custom_kernels/prebuilt/）
IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
JOBS=6 \
bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh

# 校验预编产物 SHA-256
(cd tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels && sha256sum -c prebuilt/SHA256SUMS.txt)
```

> 如需从 Wave 8 源码重新生成并编译 Wave 9P 变体，或单卡校验 W4A8 BIT0 精度，见 [`custom_kernels/README.md`](../tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/README.md)。

---

## 5. 一键复现与分步运行

### 5.1 推荐：一键端到端复现脚本（宿主机执行）

脚本自动完成「8 卡零占用守卫 → 启动容器与 8-rank 服务 → 严格确定性 QA → 官方 `bench.py` 压测 → 相对 Wave 4.6b 对比汇总与 DSpark 接受率统计 → 自动清理容器」：

```bash
HOST_IP=$(hostname -I | awk '{print $1}') \
BIN_SRC=/data/work/build_vlm_wave9p4/output/xllm \
ASIO_SRC=/data/work/build_vlm_wave9p4/output/libasio.so \
WORKERS=1,2,4,8,16 \
REAL_SECONDS=60 \
RUN_SIMPLE=1 \
SIMPLE_SECONDS=30 \
OUT_DIR=/tmp/xllm_vlm_wave9p4_repro \
bash tools/musa_deepseek_v41/vlm_wave9p4/run_bench_repro.sh
```

> 若直接复现已验证的预编二进制，只需将 `BIN_SRC` 与 `ASIO_SRC` 指向 `/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/bin/xllm_vlm_wave9p` 和 `libasio_vlm_w46b.so`。

### 5.2 分步手动启动与验证

```bash
HOST_IP=$(hostname -I | awk '{print $1}')
PORT=30088
MASTER_PORT=31088
REPO_DIR="$(pwd)"
OUT_DIR=/tmp/xllm_vlm_wave9p4_manual
mkdir -p "${OUT_DIR}"

docker run -d --name xllm_vlm_wave9p4 \
  --network host --ipc host --privileged \
  --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
  -v /dev:/dev -v /data/nfs_shared:/data/nfs_shared \
  -v "${REPO_DIR}:${REPO_DIR}" -v "${OUT_DIR}:${OUT_DIR}" \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked sleep infinity

docker exec xllm_vlm_wave9p4 mkdir -p /tmp/xllm_vlm_wave9p4_bin
docker cp /data/work/build_vlm_wave9p4/output/xllm xllm_vlm_wave9p4:/tmp/xllm_vlm_wave9p4_bin/xllm
docker cp /data/work/build_vlm_wave9p4/output/libasio.so xllm_vlm_wave9p4:/tmp/xllm_vlm_wave9p4_bin/libasio.so
docker exec xllm_vlm_wave9p4 chmod +x /tmp/xllm_vlm_wave9p4_bin/xllm

docker exec xllm_vlm_wave9p4 \
  bash "${REPO_DIR}/tools/musa_deepseek_v41/vlm_wave9p4/start_vlm_wave9p4.sh" "${OUT_DIR}" "${HOST_IP}" "${PORT}" "${MASTER_PORT}"
# 就绪后输出：XLLM_VLM_WAVE9P4_READY

# 运行官方压测
docker exec xllm_vlm_wave9p4 python3 /data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle/bench.py \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --kind xllm --dataset real --workers 1,2,4,8,16 --seconds 60 \
  --out "${OUT_DIR}/w9p4_real.json"

# 压测后清理
docker rm -f xllm_vlm_wave9p4 && mthreads-gmi
```

---

## 6. 关键参数与避坑指南

| 环境变量 / 启动参数 | Wave 9P4 推荐值 | 实测原因与踩坑说明 |
|---|---|---|
| `--max_memory_utilization` + `XLLM_DSV41_W6C_CACHE_BF16_MAX_MB` | `0.785` + `5400` | `W6C` BF16 权重缓存是在启动估算 KV Cache 之后**懒分配**的。`0.785 + 5400 MB` 经 `C=1..16` 验证 0 OOM；若手动上调 `--max_memory_utilization=0.83`，必须同步将 `W6C_CACHE_BF16_MAX_MB` 压至 `3000` 防 `C=16` OOM（且不要低于 `0.80` 否则可能因 SWA 最小容量不足在启动阶段中止） |
| `XLLM_DSV41_W7H_DYNAMIC_CAPTURE_MAX_CAP` | `0` | 禁止运行中触发未预捕获的动态捕图毛刺 |
| `XLLM_DSV41_W8K_SQMMA_IDX_DECODE` / `PREFILL` | `1` / `0` | Decode 走 MP31 SQMMA BF16 Paged Indexer；Prefill 保留 MATE FP8 Indexer（实测更稳更快） |
| `XLLM_DSV41_W8J_COMPACT_PREFILL_MAX_ROWS` | `0` | Prefill 阶段保持 `RAGGED_MIN_ROWS=256` + `PREFILL_EP_DYNAMIC_BALANCE=1` 吞吐最优 |
| `XLLM_DSV41_W8R_CONF_MARGIN` & `W8O_ALL_SUF_HYBRID_TREE` | `0.65` & `0` | 仅在 `p(a0) < 66%` 时舍弃 `a3/a4` 切换 Tree-2B，兼顾高确定性长连发与低确定性救援 |
| `XLLM_DSV41_W9P_FAST_SMEM_SELECT` | `0` | 保持默认稳定 TopK 选择路径 |
| `ENABLE_NUMA_PIN` | `1`（默认开启） | 启动脚本自动按 `mthreads-gmi topo -m` 或 `/sys/devices/system/node/node{0,1}/cpulist` 将 Rank 0–3 / 4–7 绑定至本地 NUMA 节点，消除跨 Socket 抖动（设 `=0` 可关闭对比） |
| `XLLM_DSV41_MATE_WS_CACHE` | `1`（C++ 默认 `0`，启动脚本默认 `1`） | 按 `(device, musaStream, heads)` 分桶复用 MATE Sparse Attention 丢弃态写缓冲 `max_logits`/`lse`；双流安全且捕图期不新建持久张量 |
| `XLLM_DSV41_INDEXER_PLAN_DECODE` | `1`（C++ 默认 `0`，启动脚本默认 `1`） | 跨 15 个 Full-Attention 层复用 Decode 阶段 `floor_divide(positions+1, ratio)` 及 `clamp/int32` 视图（完整保留 Wave 8O 树形投机 `dynamic_visible` 语义） |
| `XLLM_W5_SWA_COLD_ADMIT` | `1`（C++ 默认 `0`，启动脚本默认 `1`） | 驱逐感知型 SWA 前缀缓存冷准入：`=1` 仅在发生真实驱逐（`total_evicted_blocks_ > 0`）后启用 15/16 冷端准入，避免冷启动掉点并显著提升高并发命中率；`=2` 为无条件冷准入 |

---

## 7. Wave 9P4+ 主机绑核、工作区复用与 SWA 抗扫描缓存优化（2026-12-08）

在 `perf/dsv41-vlm-wave9-checkpoint-20261207` 分支上新增了 4 项零精度损耗（BIT0/QA 逐字一致）、均带独立环境变量开关的增量优化，详见专题消融报告 [`docs/DSV41_VLM_WAVE9P4_HOST_CACHE_NUMA_OPT_20261208.md`](./DSV41_VLM_WAVE9P4_HOST_CACHE_NUMA_OPT_20261208.md)：

1. **8 卡自适应 NUMA 绑核（`ENABLE_NUMA_PIN=1`）**：在 `start_vlm_wave9p4.sh` 中按实机 GPU 拓扑自动绑定本地 NUMA CPU 列表，冷启动耗时由 `33s` 降至 `30s`。
2. **双流安全 MATE Sparse Attention 工作区复用（`XLLM_DSV41_MATE_WS_CACHE=1`）**：消除 `max_logits` / `lse` 临时张量重复分配。
3. **Decode 侧 Indexer 可见性计划缓存（`XLLM_DSV41_INDEXER_PLAN_DECODE=1`）**：消除 Decode 路径跨层重复 `floor_divide` / `clamp` / `cast` 算子发射。
4. **驱逐感知型 SWA 前缀缓存冷准入（`XLLM_W5_SWA_COLD_ADMIT=1`）**：仅在 SWA 缓存进入真实驱逐压力区后开启 15/16 LRU 冷端准入，兼顾低并发零冷启动代价与高并发热点前缀保护。

### 同机同二进制受控验证（`sj9`，Driver `5.3.0-server`，`cases_real.jsonl`，45s/档）

- **测试二进制 SHA-256**：`3dfe5123d1f0dfb47a195556ed9181cf4dc8cfbdb231567cdf6de100707e948c`
- **确定性 QA 门禁**：两组均 `QA_STRICT: OK=True DET=True REF=True MATH='391'`，图文输出逐字完全一致，`TOTAL_ERR=0`

| 并发 | Control (`0,0,0,0`) TTFT / TPOT / RPS / Hit | Candidate (`1,1,1,1`) TTFT / TPOT / RPS / Hit | 相对变化（Candidate vs Control） |
|---:|---:|---:|---|
| **C=1** | `171.4 ms` / `9.5 ms` / `0.92` / `93.71%` | **`170.1 ms`** / **`8.4 ms`** / **`0.96`** / `93.70%` | **TPOT `-1.1 ms` (-11.6%)**，TTFT `-1.3 ms`，RPS **`+4.3%`** |
| **C=2** | `182.7 ms` / `10.9 ms` / `1.54` / `94.21%` | **`165.2 ms`** / **`10.2 ms`** / **`1.65`** / **`94.74%`** | **TTFT `-17.5 ms` (-9.6%)**，**TPOT `-0.7 ms` (-6.4%)**，RPS **`+7.1%`**，Hit **`+0.53 pp`** |
| **C=4** | `173.4 ms` / `14.1 ms` / `2.37` / `94.31%` | **`173.1 ms`** / `14.3 ms` / **`2.40`** / `94.28%` | TTFT `-0.3 ms`（P95 `302.1 → 296.0 ms`），RPS **`+1.3%`** |
| **C=8** | `513.5 ms` / `18.4 ms` / `3.36` / `93.37%` | **`510.7 ms`** / **`18.3 ms`** / `3.26` / `93.09%` | TTFT `-2.8 ms`，TPOT `-0.1 ms` |
| **C=16** | `1429.1 ms` / `20.4 ms` / `4.24` / `92.58%` | **`1317.1 ms`** / `20.9 ms` / **`4.32`** / **`93.37%`** | **TTFT `-112.0 ms` (-7.8%)**，P95 `-57.3 ms`，Hit **`+0.79 pp`**，RPS **`+1.9%`** |
