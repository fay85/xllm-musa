# DeepSeek-V4.1-Flash VLM（Wave 5Z2）性能优化说明与复现指南

本文档记录 `xLLM-MUSA` 针对 **DeepSeek-V4.1-Flash-1017-W4AFP8-mt** 单机 8 卡 VLM 服务的 **Wave 5Z2** 版本优化内容、关键正确性修复、官方实测性能，以及从源码编译到端到端评测的完整复现步骤。

---

## 1. 版本概览与核心成果

- **部署形态**：单机 8× Moore Threads X10000（80 GB），`backend=vlm`，`model_impl=native`，`dp=1 / tp=8 / ep=8`，`DSpark=5`，`Prefix Cache=ON`，`Chunked Prefill=ON (4096)`。
- **评测集**：官方脱敏仿真压测包 `xllm_bench_sim_bundle`（`bench.py`，`stream=true, max_tokens=100, temperature=0, ignore_eos=true, enable_thinking=false`）：
  - `cases_real.jsonl`：长上下文多轮多图集（10k–22k tokens，1–13 张 640×480 图/条，每并发档持续 **180s**，`C=1/4/8/16`）；
  - `cases_simple.jsonl`：短上下文单图集（~347 tokens，1 张 640×480 图/条，每并发档持续 **60s**，`C=1/4/8/16`）。
- **核心成果（对比 Wave 4.6b 基线，全部 16/16 项指标下降均超过 30%）**：
  - **TTFT P50 降低 54.6% – 67.6%**（长上下文 `C=1` 降至 `204.8 ms`、`C=16` 降至 `345.4 ms`；短上下文 `C=1` 降至 `115.9 ms`、`C=16` 降至 `219.9 ms`）；
  - **TPOT P50 降低 30.4% – 58.9%**（长上下文 `C=1` 降至 `11.2 ms`、`C=16` 降至 `70.7 ms`；短上下文 `C=1` 降至 `11.1 ms`、`C=16` 降至 `60.0 ms`）；
  - **RPS 提升 +59.6% – +134.2%**；
  - **零报错 & 严格确定性通过**：全量压测共 **1,491 / 1,491** 请求成功（`err=0`），DSpark 接受率与基线持平，同时修复了基线中 `129..255`-token Prompt 下的静默越界输出缺陷。

### 1.1 已验证环境与产物指纹

| 项目 | 实测环境 / 指纹 |
|---|---|
| 压测主机 | `sj10`（`worker32009`，`10.121.32.9`） |
| 加速卡与驱动 | 8× Moore Threads X10000（80 GB），Driver `5.3.0-server` |
| 编译容器镜像 | `xllm-deps:720f2ac9294548fa` |
| 运行容器镜像 | `xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked` |
| 模型路径 | `/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt` |
| Wave 5Z2 `xllm` SHA256 | `9d3f571409a467bb84f911e5bc3abd563745b7fd2f67f0710400df1a8a8bbb6b` |
| `libasio.so` SHA256 | `8e0a59db8ad3ac89642cc159e3f649a70de5df749d12504b2a039f96cd67bdba` |
| 基线 Wave 4.6b `xllm` SHA256 | `6bca3dab87ea87c58f256594bb3aa1ac64928d20e5772a84f346279183d476d9` |
| 服务启动就绪时间 | ~42 秒（`rank0.log` 从进程启动到 `Brpc Server started`） |

---

## 2. 官方实测性能总表

### 2.1 `cases_real.jsonl`（长上下文多图多轮，每档 180s，`C=1, 4, 8, 16`）

- Wave 5Z2 总请求：**1,076 / 1,076 成功（`err=0`）**
- DSpark 真实接受率：**38.27%**（`73,142 / 191,125`，合 `2.9135 tok/step`，对比 Wave 4.6b `38.85%`）

| 并发 | 指标 | Wave 4.6b 基线 | SGLang 2.0 VLM\* | **Wave 5Z2（本版本）** | vs Wave 4.6b | vs SGLang 2.0 | 请求 ok / err | Prefix Cache Hit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | TTFT P50 (P95) | 450.7 (973.1) ms | 2188.1 (2957.6) ms | **204.8 (384.7) ms** | **-54.6%** | **10.7×** | 135 / 0 | 92.24% |
| | TPOT P50 | 16.1 ms | 22.5 ms | **11.2 ms** | **-30.4%** | **2.0×** | | |
| | RPS | 0.47 | 0.23 | **0.75** | **+59.6%** | **3.3×** | | |
| **C=4** | TTFT P50 (P95) | 588.1 (1112.7) ms | 2508.2 (5500.7) ms | **217.5 (460.9) ms** | **-63.0%** | **11.5×** | 275 / 0 | 92.55% |
| | TPOT P50 | 49.1 ms | 125.7 ms | **24.4 ms** | **-50.3%** | **5.2×** | | |
| | RPS | 0.72 | 0.26 | **1.52** | **+111.1%** | **5.8×** | | |
| **C=8** | TTFT P50 (P95) | 719.5 (1849.1) ms | 2710.1 (5616.1) ms | **292.1 (741.5) ms** | **-59.4%** | **9.3×** | 270 / 0 | 85.29% |
| | TPOT P50 | 86.1 ms | 179.5 ms | **51.1 ms** | **-40.7%** | **3.5×** | | |
| | RPS | 0.84 | 0.39 | **1.48** | **+76.2%** | **3.8×** | | |
| **C=16** | TTFT P50 (P95) | 801.9 (3561.9) ms | 3404.2 (8975.7) ms | **345.4 (847.3) ms** | **-56.9%** | **9.9×** | 396 / 0 | 87.50% |
| | TPOT P50 | 136.1 ms | 276.9 ms | **70.7 ms** | **-48.1%** | **3.9×** | | |
| | RPS | 1.08 | 0.51 | **2.16** | **+100.0%** | **4.2×** | | |

### 2.2 `cases_simple.jsonl`（短上下文单图，每档 60s，`C=1, 4, 8, 16`）

- Wave 5Z2 总请求：**415 / 415 成功（`err=0`）**
- DSpark 真实接受率：**30.36%**（`27,002 / 88,925`，合 `2.5182 tok/step`，对比 Wave 4.6b `30.04%`）

| 并发 | 指标 | Wave 4.6b 基线 | SGLang 2.0 VLM\* | **Wave 5Z2（本版本）** | vs Wave 4.6b | vs SGLang 2.0 | 请求 ok / err | Prefix Cache Hit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | TTFT P50 (P95) | 358.1 (602.3) ms | 535.6 (556.8) ms | **115.9 (120.4) ms** | **-67.6%** | **4.6×** | 47 / 0 | 0.00% |
| | TPOT P50 | 16.9 ms | 24.4 ms | **11.1 ms** | **-34.3%** | **2.2×** | | |
| | RPS | 0.47 | 0.34 | **0.78** | **+66.0%** | **2.3×** | | |
| **C=4** | TTFT P50 (P95) | 440.0 (948.5) ms | 937.1 (964.6) ms | **157.8 (262.7) ms** | **-64.1%** | **5.9×** | 106 / 0 | 0.00% |
| | TPOT P50 | 50.4 ms | 118.4 ms | **20.7 ms** | **-58.9%** | **5.7×** | | |
| | RPS | 0.73 | 0.31 | **1.71** | **+134.2%** | **5.5×** | | |
| **C=8** | TTFT P50 (P95) | 464.6 (1576.4) ms | 993.2 (1407.2) ms | **206.0 (448.0) ms** | **-55.7%** | **4.8×** | 103 / 0 | 0.00% |
| | TPOT P50 | 71.5 ms | 137.9 ms | **45.4 ms** | **-36.5%** | **3.0×** | | |
| | RPS | 1.02 | 0.53 | **1.66** | **+62.7%** | **3.1×** | | |
| **C=16** | TTFT P50 (P95) | 521.9 (3672.2) ms | 1236.2 (1753.4) ms | **219.9 (1011.2) ms** | **-57.9%** | **5.6×** | 159 / 0 | 0.00% |
| | TPOT P50 | 105.9 ms | 176.4 ms | **60.0 ms** | **-43.3%** | **2.9×** | | |
| | RPS | 1.35 | 0.83 | **2.50** | **+85.2%** | **3.0×** | | |

> \*注：Wave 4.6b 基线与 Wave 5Z2 均在 `sj10` 同机同驱动同数据集同参数下实测；SGLang 2.0 VLM 参考数据采集自同规格 8× X10000 节点 `sj6`（其 `cases_real` 日志中 `cache_hit_pct=0.0%`）。

### 2.3 严格确定性 QA 校验结果

- `sim_0001.jpg`（`max_tokens=64, temperature=0, enable_thinking=false`）连续两次请求完全一致（`Q1 == Q2`）：
  > `"This image depicts a brightly lit, minimalist room featuring a wooden door on the left, a desk with a chair in the center, and a large wooden structure on the right. Three figures are present: two seated behind the desk in the background and one standing prominently in the foreground wearing a yellow safety vest and a purple shirt"`
- 文本数学题 `"What is 17 * 23? Answer with just the number."` 输出 `"391"`。

---

## 3. 核心优化内容与根因缺陷修复

### 3.1 VLM 预处理、ViT 与 Prefill 路径优化（TTFT 下降 54.6% – 67.6%）

1. **视觉编码器 MUSA Graph 捕获 + 处理器缓存**：新增 ViT MUSA Graph 捕获（`deepseek_v41_vision.cpp`）与可配置图像预处理 LRU 缓存（`XLLM_VLM_DEFAULT_PROCESSOR_CACHE_ITEMS=2048`），配合 `--num_request_handling_threads=8`、`--num_response_handling_threads=8`、`--enable_shm=true` 和 `--max_tokens_per_chunk_for_prefill=4096`，大幅压缩请求排队与视觉前处理延迟。
2. **Prefill 算子融合与 BF16/Vec8 加速**：
   - 启用 `W5W_PREFILL_BF16_DENSE=1`、`W5W_PREFILL_BF16_QDQ=1` 消除密集层多余量化往返；
   - 启用 `ATTN_QUANT_V2=1`、`PREFILL_OUTPUT_ROPE_V2=1`、`KEY_ROPE_VEC8=1`、`RAGGED_VEC8=1`、`FUSED_COMPRESSOR_PROJ=1`、`PREFILL_TAIL_FUSED=1`、`PREFILL_SHARED_RS_OVERLAP=1`；
   - 新增 `W5Y_FAST_RESTORE_HISTORY=1`（`deepseek_v41_prefix_restore.cu`），加速 Prefix Cache 命中时的历史 KV/Indexer 状态恢复。
3. **快速冷启动**：通过 `XLLM_DSV41_PRECAPTURE_DP1_BUCKETS=""` 跳过冗余 DP1 启动预捕获，服务按需捕获稳定 bucket，启动时间约 42 秒。

### 3.2 Decode / Spec-Verify / DSpark Draft 热路径优化（TPOT 下降 30.4% – 58.9%）

1. **1-Barrier Fused IPC Collectives**：重构 MUSA 自定义 AllReduce / AllGather / ReduceScatter（`custom_all_reduce.cuh`、`musa_custom_all_reduce.cpp`），启用 `CUSTOM_AR/AG/RS_FUSED_1BARRIER=1`、`CUSTOM_AR_STATIC_GRAPH_BUF=1`、`CUSTOM_AR_FLUSH_MODE=4`、`DECODE_AR_MHC_FUSED=1`、`W5P_AR_MHC_SPLIT=1`。
2. **WMMA Tensor Core 算子替换高延迟小矩阵计算**（`v13_musa_kernels.cu`、`deepseek_v41_indexer_topk.cu`、`hyper_connection.h`）：
   - `W5U_WMMA_WCTX_PROJ=1` + `W5T_TP8_WCTX_PROJ=1`；
   - `W5V_WMMA_INDEXER_Q1=1`；
   - `W5V_WMMA_MHC_META=1`（`SPLITS=16`、`MHC_SIDE_LOW_PRIO=1`）+ `DECODE_MHC_FAST_FUSE=1` + `DECODE_MHC_CROSS_LAYER=1` + `DECODE_MHC_META_OVERLAP=1`；
   - `W5T_FAST_GATE_GEMV=1` + `GATE_BF16_FP32=1` + `DECODE_FUSED_GATE_VBIAS=1`。
3. **Indexer / TopK / Sparse 全链路加速**：启用 `TP_SHARD_DECODE_INDEXER=1`（含 `_ALL=1`）、`INDEXER_AOT_DIR`、`NATIVE_RADIX_TOPK=1`、`W5Q_MULTIBLOCK_SELECT=1`、`W5Q_FAST_IDX_HW=1`、`W5S_FAST_IDX_KEY=1`、`W5V_SKIP_ALLFIT_CANDIDATES=1`、`W5V_ZERO_FREE_DISPATCH=1`、`W5V_LAZY_DYN_VIS=1`。
4. **MoE / W4A8 与 DSpark Draft 融合**：
   - `STRIDED_EXPERTS=1`、`W5S_HW_FP8_W4A8=1`、`DECODE_BF16_SKIP_QDQ=1`、`W5R_FAST_COMBINE=1`；
   - `W5Q_GRAPH_GREEDY_HEAD=1`、`TARGET_GREEDY_LOCAL_HEAD=1`、`DRAFT_GREEDY_LOCAL_HEAD=1`、`DRAFT_FUSED_MARKOV_GRAPH=1`、`W5T_DRAFT_FAST_ATTN=1`、`W5S_DRAFT_NO_CLONE=1`、`W5R_ZERO_COPY_AUX_HIDDEN=1`。
5. **Engram Decode Hash 48× 并行重写（Wave 5Z2）**：在 `xllm/core/kernels/musa/deepseek_v41/v13_musa_kernels.cu` 中将 `w5r_engram_hash_small_kernel` 从单线程串行执行 48 次 64-bit 取模改为 `<<<1, 288>>>` 并行计算，实测 Decode Engram D2H 阶段耗时从 `0.584 ms` 降至 `0.116 ms`。

### 3.3 关键正确性缺陷修复（Bug Fixes）

1. **修复 `ZEROCOPY_PREFILL_TAIL` 在 `129..255`-token Prompt 下的静默越界**（`xllm/models/llm/musa/deepseek_v41_native.h`）：修正尾块未对齐 `block_size=128` 时的切片偏移计算，彻底消除 Wave 4.6b 基线在单图短 Prompt 下输出异常前导 `". "` 字符的问题。
2. **修复 `indexer_candidates_native_kernel` 在 `kThreads=512` 下的共享内存（SMEM）越界**（`xllm/core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.cu`）：按最大线程数正确对齐共享内存布局，根除高并发 `C=16` 下的潜在越界访存。
3. **支持可选关闭 etcd 构建**（`CMakeLists.txt`）：将 `USE_ETCD` / `STORE_USE_ETCD` 从 `FORCE ON` 调整为 `option(... ON)`，支持单机非 PD 场景直接传递 `-DUSE_ETCD=OFF -DSTORE_USE_ETCD=OFF` 编译。

---

## 4. 从源码编译复现

本仓库提供了参数化编译脚本 [`tools/musa_deepseek_v41/vlm_wave5z2/build_vlm_wave5z2.sh`](../tools/musa_deepseek_v41/vlm_wave5z2/build_vlm_wave5z2.sh)。

### 4.1 启动编译容器并完整编译

在具备 `xllm-deps:720f2ac9294548fa` 镜像的构建机上执行：

```bash
# 假设仓库位于 /data/work/xllm-musa，构建输出位于 /data/work/build_vlm_wave5z2
docker run --rm -it \
  -v /data:/data \
  -w /data/work/xllm-musa \
  xllm-deps:720f2ac9294548fa \
  bash -c '
    BUILD_DIR=/data/work/build_vlm_wave5z2 \
    JOBS=32 \
    bash tools/musa_deepseek_v41/vlm_wave5z2/build_vlm_wave5z2.sh
  '
```

> **提示**：
> - 若编译容器内的 `/usr/local/musa/include/mccl.h` 与目标 MUSA 5.3.0 环境不一致，可通过 `MCCL_HEADER=/path/to/mccl.h` 覆盖；
> - 若需要自定义 `mcc_wrapper`，可通过 `MCC_WRAPPER_SRC=/path/to/mcc_wrapper` 指定；
> - 首次 CMake 配置完成后，增量重编可设置 `SKIP_CONFIGURE=1`，仅运行 `ninja -C "$BUILD_DIR" -j32 xllm`。

### 4.2 编译产物校验

脚本结束时会自动复制 `libasio.so` 到 `${BUILD_DIR}/output/`、打印 SHA256 并运行 `ldd -r` 检查：

```bash
ls -lh /data/work/build_vlm_wave5z2/output/{xllm,libasio.so}
# 预期日志末尾输出：LDD_CLEAN_OK（无 not found 或 undefined symbol）
```

---

## 5. 服务启动与评测复现步骤

### 5.1 运行前资产与依赖检查

确保运行节点（8× X10000，Driver `5.3.0-server`）具备以下资源：

1. **Runtime 镜像**：`xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked`（内置 `/opt/xllm/v41_assets/{engram_hash_state.native,mhc,indexer_mate,sparse_h64_028,sparse_h8_028,dense_prequant_tp1,indexer_aot}`）；
2. **模型权重**：`/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt`；
3. **Dense Prequant 资产**：`/data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused`（可通过 `DENSE_PREQUANT_DIR` 覆盖）；
4. **官方压测包**：`/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle`（含 `bench.py`、`data/{cases_real,cases_simple}.jsonl` 与 `images/sim_0001.jpg ... sim_0381.jpg`）。

### 5.2 方式一：一键全自动复现（推荐）

使用仓库自带脚本 [`tools/musa_deepseek_v41/vlm_wave5z2/run_bench_repro.sh`](../tools/musa_deepseek_v41/vlm_wave5z2/run_bench_repro.sh)，自动完成 **GPU 零占用检查 -> 容器与 8 卡服务启动 -> 严格确定性 QA -> `cases_real` 180s -> `cases_simple` 60s -> 16/16 基线判定 + DSpark 接受率统计 -> 自动清理容器**：

```bash
HOST_IP=10.121.32.9 \
PORT=30088 \
MASTER_PORT=31088 \
BIN_SRC=/data/work/build_vlm_wave5z2/output/xllm \
ASIO_SRC=/data/work/build_vlm_wave5z2/output/libasio.so \
BENCH_DIR=/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle \
OUT_DIR=/tmp/xllm_vlm_wave5z2_repro \
bash tools/musa_deepseek_v41/vlm_wave5z2/run_bench_repro.sh
```

> 如需快速冒烟验证，可传 `WORKERS=1,16 REAL_SECONDS=30 SIMPLE_SECONDS=20`；完整官方验收请保持默认 `WORKERS=1,4,8,16 REAL_SECONDS=180 SIMPLE_SECONDS=60`。

### 5.3 方式二：手动分步复现

#### 步骤 1：确认 8 张 GPU 处于零占用状态

```bash
mthreads-gmi
# 确认 8 张 GPU 显存占用均 <= 500 MiB 且无残留 xllm/sglang/vllm 进程
```

#### 步骤 2：启动运行容器并拉起 8-rank VLM 服务

```bash
export HOST_IP=10.121.32.9
export PORT=30088
export MASTER_PORT=31088
export OUT_DIR=/tmp/xllm_vlm_wave5z2_manual
mkdir -p "${OUT_DIR}"

docker run -d --name xllm_vlm_wave5z2 \
  --network host --ipc host --privileged \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --shm-size=64g \
  -v /data/nfs_shared:/data/nfs_shared \
  -v "${OUT_DIR}:${OUT_DIR}" \
  -v /dev:/dev \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  sleep infinity

docker exec xllm_vlm_wave5z2 mkdir -p /tmp/xllm_vlm_wave5z2_bin
docker cp /data/work/build_vlm_wave5z2/output/xllm xllm_vlm_wave5z2:/tmp/xllm_vlm_wave5z2_bin/xllm
docker cp /data/work/build_vlm_wave5z2/output/libasio.so xllm_vlm_wave5z2:/tmp/xllm_vlm_wave5z2_bin/libasio.so
docker exec xllm_vlm_wave5z2 chmod +x /tmp/xllm_vlm_wave5z2_bin/xllm

cp tools/musa_deepseek_v41/vlm_wave5z2/start_vlm_wave5z2.sh "${OUT_DIR}/start_vlm_wave5z2.sh"
docker exec xllm_vlm_wave5z2 \
  bash "${OUT_DIR}/start_vlm_wave5z2.sh" "${OUT_DIR}" "${HOST_IP}" "${PORT}" "${MASTER_PORT}"
# 预期 ~42s 后输出：XLLM_VLM_WAVE5Z2_READY
```

完整环境变量与 8-rank 启动参数均固化在 [`tools/musa_deepseek_v41/vlm_wave5z2/start_vlm_wave5z2.sh`](../tools/musa_deepseek_v41/vlm_wave5z2/start_vlm_wave5z2.sh) 中，与官方实测环境 100% 一致。

#### 步骤 3：运行严格确定性 QA 校验

```bash
HOST_IP="${HOST_IP}" PORT="${PORT}" python3 - <<'PY'
import base64, json, os, urllib.request
url = f"http://{os.environ['HOST_IP']}:{os.environ['PORT']}/v1/chat/completions"
model = "DeepSeek-V4.1-Flash-1017-W4AFP8-mt"
img = base64.b64encode(open("/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle/images/sim_0001.jpg", "rb").read()).decode()
def ask(msgs, mt=64):
    req = urllib.request.Request(url, data=json.dumps({
        "model": model, "messages": msgs, "max_tokens": mt, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]

m1 = [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
    {"type": "text", "text": "Describe this room concisely in 2 sentences."},
]}]
q1, q2 = ask(m1, 64), ask(m1, 64)
q_math = ask([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], 16).strip()
assert q1 == q2 and q1.startswith("This image depicts a ") and not q1.startswith(".") and "391" in q_math
print("QA_PASS:", q_math, "|", q1[:120])
PY
```

#### 步骤 4：运行官方 `bench.py` 两档压测

```bash
BENCH=/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle/bench.py

# 1) 长上下文真实集（每档 180s）
docker exec xllm_vlm_wave5z2 python3 "${BENCH}" \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --kind xllm \
  --dataset real \
  --workers 1,4,8,16 \
  --seconds 180 \
  --out "${OUT_DIR}/xllm_w5_vlm_real_180s.json"

# 2) 短上下文简单集（每档 60s）
docker exec xllm_vlm_wave5z2 python3 "${BENCH}" \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --kind xllm \
  --dataset simple \
  --workers 1,4,8,16 \
  --seconds 60 \
  --out "${OUT_DIR}/xllm_w5_vlm_simple_60s.json"
```

#### 步骤 5：解析 DSpark 接受率并清理容器

```bash
python3 - "${OUT_DIR}/rank0.log" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
ra = rp = sa = sp = 0
for l in txt.splitlines():
    if "record_type: sequence_terminal" not in l: continue
    pt = int(re.search(r"prompt_tokens: (\d+)", l).group(1))
    gt = int(re.search(r"generated_tokens: (\d+)", l).group(1))
    if gt != 100: continue
    acc = int(re.search(r"speculative_accepted_tokens: (\d+)", l).group(1))
    prop = int(re.search(r"speculative_proposed_tokens: (\d+)", l).group(1))
    if pt > 1000: ra += acc; rp += prop
    else: sa += acc; sp += prop
if rp: print(f"real   AR: {ra}/{rp} = {100*ra/rp:.2f}% ({1+5*ra/rp:.4f} tok/step)")
if sp: print(f"simple AR: {sa}/{sp} = {100*sa/sp:.2f}% ({1+5*sa/sp:.4f} tok/step)")
PY

docker rm -f xllm_vlm_wave5z2
mthreads-gmi
```

---

## 6. 消融经验与不建议开启的开关（避坑指南）

在 Wave 5A–5Z2 迭代期间，以下实验开关经同机对照验证会导致性能回退或不稳定，**默认必须保持关闭/固定值**：

| 环境变量 | 推荐值 | 实测现象 / 原因 |
|---|---|---|
| `XLLM_DSV41_W5V_WMMA_MHC_SPLITS` | `16` | 改为 `8` 或 `32` 会导致 `C=1` TPOT 轻微退化 |
| `XLLM_DSV41_W5X_WMMA_MHC_1KERNEL` | `0` | 单核融合模式在 X10000 上 SM 占用不足，不如 2-kernel split=16 |
| `XLLM_DSV41_W5R_SINGLE_SELECT` | `0` | 与多块选择相比在高上下文长度下吞吐偏低 |
| `XLLM_DSV41_W5Z2_FUSED3_SELECT` | `0` | 三合一选择内核寄存器压力偏高，实测无净收益 |
| `XLLM_DSV41_DRAFT_MARKOV_TCU_BATCHED` | `0` | 保持 `DRAFT_FUSED_MARKOV_GRAPH=1` 收益更稳 |
| `XLLM_DSV41_ENGRAM_CPU_OFFLOAD` | `1` | 设为 `0` 会显著挤占显存并降低 KV Cache 容量，导致长上下文高并发驱逐 |
| `XLLM_DSV41_PRECAPTURE_DP1_BUCKETS` | 空字符串 | 预捕获多个全量 bucket 会拖慢服务启动且对稳态压测无额外收益 |
