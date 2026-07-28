# DeepSeek-V4 SGLang/Mate DSA 与 Attention 单算子对比

日期：2026-07-23  
项目：`fhxllm/xllm-musa`  
设备：MTT S5000，`musa:0`，MUSA 5.1，MP31

## 1. 测试范围

测试脚本为 [`tools/bench_dsv4_sglang_mate_unittest.py`](tools/bench_dsv4_sglang_mate_unittest.py)，使用 Python `unittest`，并显式固定源码路径：

- SGLang：`/data/nfs_shared/jiaming.wang/test/workspace_ds/sglang`
- Mate：`/data/nfs_shared/jiaming.wang/test/workspace_ds/mate`
- FlashMLA 兼容 wrapper：`workspace_ds/mate/wrappers/FlashMLA`

测试前为 TileLang/MUSA 5.1 增加了局部兼容头，补齐 `__musa_mul_bhf_bst4_vv`、`__musa_lma_wait`，并补充 TileLang host stub 所需的 DLPack include。没有修改 `workspace_ds` 下的 SGLang/Mate 源码。

## 2. 调用路径

### DSA indexer score

```text
SGLang tilelang_fp8_paged_mqa_logits
  -> sglang/srt/layers/attention/dsv4/tilelang_kernel.py
  -> TileLang MUSA kernel

Mate fp8_paged_mqa_logits
  -> mate.deep_gemm.fp8_paged_mqa_logits
  -> Mate paged MQA logits kernel
```

两条路径都完成 FP8 query/cache score 计算，输出完整的 `[batch, max_seq_len]` score tensor。此次 unittest **没有把 TopK 包含在计时内**，所以结果不能直接等价为完整 DSA latency。

### Sparse attention decode

```text
SGLang-compatible flash_mla_with_kvcache
  -> workspace_ds/mate/wrappers/FlashMLA/flash_mla/flash_mla_interface.py
  -> mate.flashmla.flash_mla_with_kvcache
  -> Mate MODEL1 sparse MLA TileLang kernel

Mate direct flash_mla_with_kvcache
  -> mate.flashmla.flash_mla_with_kvcache
  -> Mate MODEL1 sparse MLA TileLang kernel
```

因此 MUSA 上 SGLang attention wrapper 与 Mate direct 不是两套不同的底层 kernel；该对比主要验证兼容 wrapper 的调用开销和 ABI 一致性。为避免 metadata 生成和异步 workspace 干扰 kernel 对比，两条 API 共享同一份预生成 metadata/workspace。

## 3. 正确性验收

### DSA

- SGLang TileLang 与 Mate score 输出使用 `torch.testing.assert_close` 对拍，`rtol=2e-2`、`atol=2e-2`；同时将 FP8 page cache 解包后与 Torch FP32 score reference 对拍。
- `batch=1/4`、`seq_len=512/2048`、`num_heads=32` 均通过。
- Mate 的 paged MQA logits 当前支持 head 数 `32/64`，因此测试统一使用 32 heads。

| case | Mate/Torch FP32 最大 score 差 | 结果 |
|---|---:|---|
| B1, KV512 | `6.69e-4` | PASS |
| B1, KV2048 | `7.86e-4` | PASS |
| B4, KV512 | `1.23e-3` | PASS |

### Attention

测试使用 Mate 官方 MODEL1 cache page layout：每页先放 576-byte NoPE/RoPE payload，再放每个 token 的 8-byte scale，并保留页对齐 stride。此前用随机 584-byte 逐 token cache 会导致 NaN 或错误结果，不能作为合法 kernel 输入。

Attention 同时做两类对拍：

1. SGLang-compatible wrapper 与 Mate direct 对拍；
2. 将 FP8/E8M0 cache 解包后，使用 Torch FP32 dense softmax/reference 对拍。

| case | wrapper/direct 最大输出差 | Mate/reference 最大输出差 | Mate/reference 最大 LSE 差 | 结果 |
|---|---:|---:|---:|---|
| B1, KV512, TopK512 | `1.66e-3` | `1.67e-3` | `9.54e-7` | PASS |
| B1, KV2048, TopK512 | `8.32e-4` | `4.74e-5` | `9.54e-7` | PASS |
| B4, KV512, TopK512 | `8.09e-4` | `8.16e-4` | `9.54e-7` | PASS |

所有输出均为 finite，未触发 fallback。首次 JIT 编译时间不计入下表，只统计 warmup 后的同步稳态执行时间。

## 4. 性能结果

单位均为单次 kernel latency，`mean_ms` 为 20 次稳态迭代均值；B4 case 使用 10 次迭代。

| case | SGLang DSA score | Mate DSA score | Mate DSA 加速比 | SGLang wrapper attention | Mate direct attention | direct 相对 wrapper |
|---|---:|---:|---:|---:|---:|---:|
| B1, KV512, TopK512 | 0.103 ms | 0.060 ms | 1.71x | 0.162 ms | 0.155 ms | 1.05x |
| B1, KV2048, TopK512 | 0.151 ms | 0.062 ms | 2.44x | 0.162 ms | 0.156 ms | 1.04x |
| B4, KV512, TopK512 | 0.104 ms | 0.060 ms | 1.74x | 0.164 ms | 0.155 ms | 1.06x |

结论：

- 当前独立 DSA score kernel，Mate 在这三个 case 上比 SGLang TileLang 快约 `1.71x~2.44x`。
- Attention 两条路径底层相同，wrapper 额外开销约 `4%~6%`；这不是 SGLang kernel 与 Mate kernel 的性能差异。
- DSA 的绝对耗时只有 score 阶段，完整模型还要加 indexer dequant、TopK、mapping、compressed KV attention 和同步开销，不能用此表直接推导端到端 TPOT。

## 5. 复现命令

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

# B1, KV512, TopK512
MUSA_VISIBLE_DEVICES=0 \
XLLM_DSV4_BENCH_WARMUP=5 \
XLLM_DSV4_BENCH_ITERS=20 \
python3 tools/bench_dsv4_sglang_mate_unittest.py

# B1, KV2048, TopK512
MUSA_VISIBLE_DEVICES=0 \
XLLM_DSV4_BENCH_SEQ_LEN=2048 \
XLLM_DSV4_BENCH_TOPK=512 \
XLLM_DSV4_BENCH_WARMUP=5 \
XLLM_DSV4_BENCH_ITERS=20 \
python3 tools/bench_dsv4_sglang_mate_unittest.py

# 只跑 attention 或 DSA
XLLM_DSV4_BENCH_CASE=attention python3 tools/bench_dsv4_sglang_mate_unittest.py
XLLM_DSV4_BENCH_CASE=dsa python3 tools/bench_dsv4_sglang_mate_unittest.py
```

设置 `XLLM_DSV4_BENCH_JSON=log/result.json` 可以保存机器可读结果。脚本默认会执行两个 unittest，并在启动时固定 workspace_ds 源码路径，避免误用 `/workspace` 下的旧 Mate/SGLang。

## 6. 遗留工作

1. DSA：将分页 cache 反量化、indexer score、ReLU/head weighting、TopK 合并为真正的 MUSA fused kernel；当前 score 与 TopK 仍是分阶段路径。
2. Attention：把 Mate MODEL1 sparse MLA 通过 xLLM FFI 接入实际 DeepSeek-V4 decode，并验证 xLLM 的 C4/C128、SWA、sink、fragmented page 和长上下文 ABI。
3. 完整链路：增加 xLLM 端到端 prefill/decode、四卡 MCCL、多序列和连续请求验收；本报告只覆盖单算子。
4. 性能：分别测量 kernel、metadata、mapping、event/wait 和 host launch，不能只依据本报告的 score/attention kernel 数字判断 TTFT、TPOT、TGS。
