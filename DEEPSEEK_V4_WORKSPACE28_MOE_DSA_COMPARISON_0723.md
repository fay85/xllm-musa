# DeepSeek-V4 workspace_28 MoE / DSA / Attention 对比实验

日期：2026-07-23

## 1. 实验目的

本次实验回答两个问题：

1. SGLang 的 MUSA MoE 实现是否比当前 xLLM DeepSeek-V4 T=1 FP4 decode 更合适。
2. DSA/Attention 应优先接 SGLang 还是 Mate。

实验只读取下面两个隔离源码目录，没有修改其中任何文件：

- SGLang：`/data/nfs_shared/jiaming.wang/test/workspace_28/sglang`
- Mate：`/data/nfs_shared/jiaming.wang/test/workspace_28/mate`

测试和兼容代码放在 xLLM 目录：

- `tools/bench_workspace28_sglang_moe.py`
- `tools/bench_dsv4_sglang_mate_unittest.py`

为避免其他机器或其他 Mate 版本的 JIT 产物影响 MoE 测试，测试命令通过
`MATE_WORKSPACE_BASE=/tmp/...` 使用独立缓存。

## 2. 源码版本和环境

| 项目 | revision | 说明 |
| --- | --- | --- |
| xLLM | `6add4464` | `Optimize DeepSeek V4 MoE T1 FP4 decode` |
| SGLang | `9ba5bf96f` | branch `jom/dsv4_w4a8` |
| Mate | `015b3643` | version `0.2.4` |
| PyTorch | `2.7.1` | `torch_musa 2.7.1+0efe36f` |
| MUSA | `5.1` | MTT S5000 / MP31 |

Native MUSA/TVM-FFI 测试需要：

```bash
export LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so
export MUSA_VISIBLE_DEVICES=0
```

## 3. 总结结论

### 3.1 MoE

当前不应使用 SGLang W4A8 MoE 替换 xLLM 的 T=1 MXFP4/E8M0 路径。

原因：

1. 权重格式不兼容。SGLang 使用 signed INT4 + BF16 block-128 scale，xLLM
   使用 MXFP4 + E8M0，并保留 block-32 scale 语义。
2. 在 `T=1, H=4096, I=2048, local_routes=2` 下，SGLang 完整 wrapper
   为 `0.518 ms`，当前 xLLM route-loop + scale-group 为 `0.233 ms`。
3. 即使只比较 SGLang 内部的 Mate masked core，也需要 `0.404 ms`，仍慢于
   xLLM 当前路径。

SGLang/Mate masked/ragged grouped GEMM 仍值得用于较大 batch 或 prefill，但需
单独做 `M>=64` 的性能测试，不能从 T=1 结果推导。

### 3.2 DSA

当前 MUSA 环境下，DSA score 阶段优先使用 Mate，而不是 SGLang TileLang。

- `B=1, KV=512`：Mate 快 `1.74x`。
- `B=1, KV=2048`：Mate 快 `2.51x`。
- `B=4, KV=512`：Mate 快 `1.64x`。

注意：该测试只覆盖分页 FP8 cache 的反量化和 score 生成，不包含 TopK、
logical-to-physical mapping、最终 sparse attention，也不是完整 DSA 延迟。

### 3.3 Attention

workspace_28 的 SGLang `flash_mla` 在 MUSA 上是 Mate FlashMLA 的兼容 wrapper，
不是另一套独立 kernel。512-token sparse decode 中：

- SGLang wrapper：`0.161 ms`
- Mate direct：`0.154 ms`

输出完全一致，wrapper 约增加 4.8% 调用开销。因此 xLLM 应直接接 Mate ABI。

## 4. MoE 调用链

### 4.1 当前 xLLM

模型层入口：

```text
DeepseekV4MoEImpl::forward_with_selected_experts
  xllm/core/layers/musa/deepseek_v4_moe.cpp:726
    -> kernel::moe_fp4_grouped_gemm
       xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu:1681
```

`moe_fp4_grouped_gemm` 的主要选择顺序：

1. `try_mate_mutlass_fp4_moe`：仅显式选择 Mate backend、token 数满足条件、
   原始 E8M0 scale 和 TVM-FFI 函数都可用时进入。
2. `try_flashinfer_trtllm_fp4_moe`：要求 FlashInfer/TRTLLM layout 和 op 已注册。
3. 可选的 xLLM SGLang-style MXFP4 GEMV。
4. 默认 xLLM internal path：T=1 进入
   `moe_fp4_swiglu_stage_t1_route_loop_kernel`，W2 进入
   `moe_fp4_output_stage_tiled_kernel`。

默认内部路径并不是真正的 tensor-core grouped GEMM，但它避免了 padded
expert workspace、reorder 和 wrapper 开销，在当前 T=1 上更快。

### 4.2 SGLang + Mate W4A8

```text
musa_w4a8_moe
  workspace_28/sglang/.../musa_w4a8_moe.py:1927
    -> _tp_masked_moe                         :1560
       -> metadata + pre-reorder
       -> _masked_moe_core                    :944
          -> _musa_w4a8_moe_mm_masked         :856
             -> mate.gemm.masked_moe_gemm_mixed_dtype
                workspace_28/mate/mate/gemm.py:661
                -> TVM-FFI masked_moe_gemm_mixed_dtype
                   workspace_28/mate/csrc/moe_gemm_asm.mu:1362
          -> FP8 SwiGLU quant
          -> second masked W4A8 GEMM
       -> post-reorder + route-weight combine
```

SGLang T=1 仍将 activation 扩展到 `[E, expected_m=128, K]` 的 masked layout。
Mate core 使用 MP31 Mubin/tensor-core kernel，但完整 wrapper 还包含 metadata、
reorder、SwiGLU quant 和 combine。

## 5. MoE 精度排查过程

### 5.1 最初失败

最初使用 `T=1, H=128, I=128, E=8, topk=2` 作为最小 case，SGLang 输出
出现千万量级误差。SGLang 自带测试使用相同最小形状时也能复现。

排查过程：

1. **检查 scale dtype**：尝试 BF16 和 FP32 weight scale，问题不消失。
2. **全零权重**：输出为全零，排除简单的 output 未初始化。
3. **检查 INT4 pack**：将 benchmark 的 nibble 打包改为 Mate 测试使用的
   `int16` 中间值，避免 MUSA 窄整数移位；H=128 仍失败。
4. **运行 Mate 自带测试**：

   ```text
   16 passed, 5989 deselected
   ```

   Mate 自带 W4A8 masked case 使用 `N/K=512` 或 `1024`，没有覆盖 128。
5. **扩大到支持形状**：改为 `T=1, H=512, I=512` 后通过，最大绝对误差
   `1.90735e-05`，平均绝对误差 `3.94240e-06`。

结论：当前 Mate W4A8 Mubin 路径不能把 synthetic `N=K=128` 作为有效
正确性形状。DeepSeek 实际的 `H=4096, I=2048` 不受该边界限制。测试脚本
保留 `int16` pack，并将 correctness case 固定为 512 维。

### 5.2 DeepSeek 实际形状性能

SGLang/Mate W4A8，`T=1, H=4096, I=2048, E_local=64`：

| local routes | 路径 | mean | p50 | 说明 |
| --- | --- | ---: | ---: | --- |
| 2 | SGLang full wrapper | 0.518 ms | 0.515 ms | metadata/reorder/core/combine |
| 2 | Mate masked core | 0.404 ms | 0.402 ms | 仍包含 pre-reorder 和两次 GEMM |
| 6 | SGLang full wrapper | 0.607 ms | 0.602 ms | 所有 6 条 route 都是 local |
| 6 | Mate masked core | 0.475 ms | 0.474 ms | 不含最终 post-reorder |

`local_routes=2` 与 xLLM 当前 EP decode microbenchmark 更接近。

### 5.3 当前 xLLM MXFP4 基线

命令：

```bash
XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK=1 \
./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
  --gtest_filter='DeepseekV4CacheOpsTest.Fp4DecodePairDequantMatchesScalarTiled:DeepseekV4CacheOpsTest.Fp4DecodePairDequantPerformanceAB'
```

结果：两个测试均通过。

| 路径 | T=1, local_routes=2 |
| --- | ---: |
| scalar reference | 0.690 ms |
| paired tiled | 0.442 ms |
| scale-group | 0.427 ms |
| route-loop | 0.258 ms |
| route-loop + scale-group | **0.233 ms** |
| xLLM SGLang-style MXFP4 GEMV | 0.418 ms |

因此在当前 decode 形状下，xLLM 默认 route-loop 比 SGLang-style GEMV 快
约 `1.80x`，比 SGLang W4A8 完整 wrapper 快约 `2.23x`。由于量化格式不同，
这些数字用于选择工程方向，不能解释为相同数学输入的 kernel 等价比较。

## 6. DSA 对比

### 6.1 对比对象

SGLang：

```text
tilelang_fp8_paged_mqa_logits
  workspace_28/sglang/python/sglang/srt/layers/attention/dsv4/tilelang_kernel.py:88
```

Mate：

```text
mate.deep_gemm.get_paged_mqa_logits_metadata
  workspace_28/mate/mate/deep_gemm.py:379
mate.deep_gemm.fp8_paged_mqa_logits
  workspace_28/mate/mate/deep_gemm.py:410
```

两条路径使用完全相同的 FP8 paged cache、scale、page table、query 和 head
weight，并与独立 Torch FP32 reference 对拍。

### 6.2 结果

| B | KV length | SGLang TileLang | Mate | Mate speedup | max reference diff |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.10536 ms | 0.06065 ms | 1.74x | 0.000669 |
| 1 | 2048 | 0.15122 ms | 0.06033 ms | 2.51x | 0.000786 |
| 4 | 512 | 0.10327 ms | 0.06279 ms | 1.64x | 0.001234 |

三组测试均通过 `rtol=2e-2, atol=2e-2`。

该 Mate kernel 的优势会随 KV length 增长，因为 SGLang TileLang score
延迟随 KV length 上升更明显。下一步若接入 xLLM，应优先复用 Mate metadata
并做 workspace 常驻，然后再把 score 后面的 TopK/mapping 融合，而不是先
接 SGLang TileLang score kernel。

### 6.3 命令

```bash
XLLM_DSV4_BENCH_WORKSPACE=/data/nfs_shared/jiaming.wang/test/workspace_28 \
XLLM_DSV4_BENCH_BATCH=1 \
XLLM_DSV4_BENCH_SEQ_LEN=2048 \
XLLM_DSV4_BENCH_TOPK=512 \
python3 tools/bench_dsv4_sglang_mate_unittest.py --case dsa
```

## 7. Attention 对比

### 7.1 实际关系

SGLang-compatible wrapper：

```text
workspace_28/mate/wrappers/FlashMLA/flash_mla/flash_mla_interface.py
  get_mla_metadata                    :43
  flash_mla_with_kvcache             :139
```

Mate direct API：

```text
workspace_28/mate/mate/flashmla.py
  get_mla_metadata                    :53
  flash_mla_with_kvcache             :214
```

SGLang wrapper 最终调用 Mate，因此这里只测 wrapper/metadata 开销和 ABI
一致性，不是两个不同 attention kernel 的性能竞争。

### 7.2 结果

测试形状：`B=1, heads=16, topk=512, head_dim=512`，MODEL1 584-byte FP8
compressed cache。

| 路径 | mean | p50 |
| --- | ---: | ---: |
| SGLang flash_mla wrapper | 0.16098 ms | 0.16054 ms |
| Mate direct FlashMLA | 0.15367 ms | 0.15466 ms |

正确性：

- wrapper vs Mate output 最大差异：`0`
- wrapper vs Mate LSE 最大差异：`0`
- Mate vs Torch reference output 最大差异：`4.73512e-05`
- Mate vs Torch reference LSE 最大差异：`9.53674e-07`

早期测试曾因为 MODEL1 scheduler metadata 的 8 个 int32 中只有前 5 个由
kernel 写入，未清零的保留区导致结果不稳定。当前 unittest 会显式将
`metadata[:, 5:]` 清零，复测已稳定通过。

## 8. 接入与 fallback 建议

### 8.1 MoE

- T=1 decode：保留 xLLM route-loop + scale-group 默认路径。
- 不要把 SGLang W4A8 packed INT4 tensor 直接解释为 xLLM MXFP4 tensor。
- 若继续 tensor-core 化，应为 MXFP4/E8M0 编写或改造 Mate low-M kernel，
  保持 xLLM 当前 ABI，避免请求时重排整套专家权重。
- SGLang/Mate W4A8 可作为独立 FP8/INT4 模型路径，或用于大 M prefill；进入
  默认路径前必须补同格式 logits 对拍和端到端性能测试。

### 8.2 DSA

- score 阶段优先 Mate `fp8_paged_mqa_logits`。
- 当前对比没有包含 TopK；不能据此宣称完整 DSA 已融合。
- 下一步是融合 cache dequant + score + TopK，并减少 metadata/event/FFI 开销。
- kernel 不可用、shape 不支持或 metadata 构造失败时，保留当前 xLLM fused
  indexer 或 Torch fallback，且记录 fallback reason。

### 8.3 Attention

- 直接调用 Mate FlashMLA，不再增加 SGLang wrapper 层。
- MODEL1 metadata 保留字段必须初始化为零，workspace 和 metadata 应按
  device/shape 缓存。
- cache layout、topk、head 数或 batch 不满足 Mate ABI 时继续使用 xLLM
  compressed attention fallback。

## 9. 最终判断

| 模块 | 当前推荐 |
| --- | --- |
| MoE T=1 | xLLM internal MXFP4 route-loop + scale-group |
| MoE 大 M/prefill | 后续单独比较 SGLang/Mate masked/ragged grouped GEMM |
| DSA score | Mate `fp8_paged_mqa_logits` |
| DSA TopK | 仍需融合，当前对比不包含 |
| sparse Attention decode | Mate direct FlashMLA |
| SGLang Attention wrapper | 不接，功能与 Mate 重复且有额外开销 |

