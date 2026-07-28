# DeepSeek-V4-Flash MUSA：MoE T=1 与 DSA 长序列验收记录

日期：2026-07-24  
仓库：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`  
分支：`deepseek-v4-flash-musa-local-baseline`  
基线提交：`6add4464 Optimize DeepSeek V4 MoE T1 FP4 decode`  
硬件：4 x MTT S5000 / MP31，MUSA 5.1，MCCL  
模型：`/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash`

## 1. 最终结论

### 1.1 MoE T=1

需要区分两个目标：

| 目标 | 当前状态 | 结论 |
| --- | --- | --- |
| T=1 不再走通用 per-expert Torch matmul，且精度正确 | 已完成 | 默认进入 xLLM internal FP4 route-loop 路径 |
| T=1 使用真正的 Mate/Mutlass tensor-core grouped GEMM | 未完成 | 当前 MUSA 5.1 编译器和 FP4/E8M0 格式仍是阻塞点 |

因此，T=1 的“功能和当前可用性能路径”已经解决，但此前规划中的“真正
low-M tensor-core 化”不能标记为完成。当前不能为了形式上接入 tensor-core
而把更慢的 Mate8/SGLang W4A8 路径设成默认。

当前实测形状 `T=1, H=4096, I=2048, local_routes=2`：

| 路径 | 平均耗时 |
| --- | ---: |
| scalar reference | 0.662 ms |
| paired tiled | 0.438 ms |
| scale-group | 0.427 ms |
| xLLM T=1 route-loop | 0.257 ms |
| xLLM T=1 route-loop + scale-group | **0.233 ms** |
| xLLM SGLang-style MXFP4 GEMV | 0.315 ms |
| Mate8 T=1 persistent selected-expert cache | 0.403 ms |

本次重新编译后的单测结果为 `route-loop + scale-group = 0.233075 ms`。
Mate8 路径精度通过，但比当前路径慢约 `1.73x`；因此没有切换默认后端。

另外对 route-loop block 数做了并行扫参：

| blocks | route-loop + scale-group |
| ---: | ---: |
| 256 | 0.373 ms |
| 512 | 0.255 ms |
| 1024 | 0.259 ms |
| 2048 | **0.228 ms** |
| 4096 | 0.243 ms |

256 blocks 因 row-loop 过长，比通用 paired tiled 还慢，并触发性能测试断言；
2048 仍是当前 MP31/DeepSeek-V4 shape 的最优默认值，因此没有改动该参数。

### 1.2 DSA 长序列

“超过 1024 token 就统一 fallback”的问题已经解决并通过端到端验收。
当前默认路径在 3815 和约 8K 输入中都命中：

```text
compressed attention = 1
indexer = 1
fused indexer TopK = 1
Mate C4/C128 prefill = 1
Mate MODEL1 sparse decode = 1
```

本次把 C128 prefill 的默认保护上限从 `4096` 提高到经过实测的 `8192`。
超过 `8192` 仍保留 correctness fallback，避免把未验收的超长输入直接送入
当前 AOT workspace。

## 2. MoE T=1 调用链和当前实现

### 2.1 xLLM 入口

```text
DeepseekV4MoEImpl::forward_with_selected_experts
  xllm/core/layers/musa/deepseek_v4_moe.cpp:726
    -> kernel::moe_fp4_grouped_gemm
       xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu:1681
```

`forward_with_selected_experts` 负责接收 router 的 selected expert、路由权重、
packed FP4 权重和 E8M0 scale。`moe_fp4_grouped_gemm` 负责后端选择和以下阶段：

```text
W13 FP4 dequant/GEMM
  -> SwiGLU
  -> W2 FP4 dequant/GEMM
  -> top-k route weight combine
```

### 2.2 默认 T=1 路径

`run_xllm_musa.sh` 对 DeepSeek-V4 默认设置：

```text
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS=1
XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT=1
XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP=1
XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP=1
XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS=128
```

T=1 时使用：

- `moe_fp4_swiglu_stage_t1_route_loop_kernel`：在一个 W13 row block 内循环处理
  本 EP rank 实际拥有的 route，避免为 remote/empty expert 发射空 block。
- `moe_fp4_output_stage_tiled_kernel`：执行 W2 和输出写回。
- pair dequant：一次读取 packed byte，解出两个 FP4 nibble。
- scale-group：对一个 E8M0 group 的 32 个 FP4 元素复用 scale。

这条路径仍然是 xLLM 自定义 tiled kernel，不是 Mutlass grouped tensor-core GEMM；
但它已经消除了 T=1 下最主要的空 expert launch、完整 expert padding 和部分
dequant 重复开销。

### 2.3 后端选择和 fallback

当前 `moe_fp4_grouped_gemm` 的选择顺序大致为：

1. 显式选择 Mate/Mutlass 且原始 E8M0、FFI、shape 和 token guard 都满足时，尝试
   Mate/Mutlass FP4 ABI。
2. 满足 FlashInfer/TRTLLM layout 和注册条件时，尝试 FlashInfer FP4 grouped op。
3. 显式开启时，尝试 xLLM 的 SGLang-style MXFP4 GEMV。
4. 默认进入 xLLM internal path。
5. 任何外部 op 返回空 tensor、格式不符、FFI 不存在、metadata 不符或运行期
   检查失败，均回到 internal/per-expert correctness path。

当前主要 fallback 条件：

- `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=0`；
- token 数超过 `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS`，当前默认是 1，
  因此 prefill 的 T>1 仍可能走 per-expert unpack + matmul；
- packed FP4、E8M0 scale、expert id、route metadata 不满足 ABI；
- Mate/FlashInfer `.so` 未加载或 FFI 函数不存在；
- 空 expert、remote expert 或 local route 数不满足外部 kernel 的 metadata 要求。

### 2.4 SGLang/Mate 尝试及结果

参考目录保持只读：

- `/data/nfs_shared/jiaming.wang/test/workspace_28/sglang`
- `/data/nfs_shared/jiaming.wang/test/workspace_28/mate`

SGLang W4A8 的链路是：

```text
sglang musa_w4a8_moe
  -> masked/reorder metadata
  -> Mate masked_moe_gemm_mixed_dtype
  -> FP8 SwiGLU
  -> second W4A8 GEMM
  -> post-reorder/combine
```

该路径使用 signed INT4 + BF16 block-128 scale；xLLM DeepSeek-V4 使用 MXFP4
+ E8M0 block-32 scale，不能直接替换。为验证是否值得转换格式，已做以下尝试：

| 尝试 | 结果 | 原因 |
| --- | --- | --- |
| SGLang 完整 W4A8 wrapper | 0.518 ms | metadata、reorder、FP8 SwiGLU 和 combine 开销较大 |
| Mate W4A8 masked core | 0.404 ms | 只包含核心 grouped GEMM，仍慢于 xLLM T=1 |
| xLLM SGLang-style MXFP4 GEMV | 0.315 ms | 比当前 route-loop 慢 |
| Mate8 FP4->FP8 + ragged GEMM | 0.403 ms | active expert 转换、FFI 和 metadata 成本高 |
| Mate8 persistent selected-expert cache | 0.403 ms | 精度通过，但仍没有超过 0.233 ms |
| SGLang/Mutlass 原生 FP4 模板实例化 | 失败 | MUSA 5.1 `mcc` 在模板实例化阶段崩溃，未生成可用生产 `.so` |
| route-loop blocks 扫参 | 2048 最快 | 256 blocks 为 0.373 ms 并触发性能断言，2048 为 0.228 ms |

Mate8 此前还出现过真实路由下的 illegal memory access；已经修正 assignment
offset、empty expert、workspace cache、vectorized FP4->FP8 和 stream order，
当前单算子对拍通过。但由于性能仍劣于 internal path、且服务级收益不稳定，
默认配置仍关闭 Mate8 T=1 cache。

### 2.5 MoE 当前需要继续做什么

真正完成 tensor-core 化仍需要：

1. 取得能稳定编译当前 MP31 Mutlass/SGLang FP4 grouped template 的 MUSA/mcc
   版本，或将 kernel 拆成当前编译器可接受的更小模板。
2. 直接支持 xLLM MXFP4/E8M0 block-32 ABI，避免先 FP4->FP8 的中间转换。
3. 针对 `M=1/2/6` 的 persistent low-M W13/W2 kernel，合并 metadata、SwiGLU
   和 combine，避免 W4A8 wrapper 的 padded M=128 方案。
4. 在 4/8 卡真实路由上分别验收精度、TPOT、显存和 rank 间同步，再决定是否替换
   当前 0.233 ms route-loop 默认路径。

## 3. DSA 长序列调用链和 fallback

### 3.1 Indexer score + TopK

decode 入口在：

```text
DSAttentionImpl::forward
  xllm/core/layers/musa/deepseek_v4_attention.cpp:2938
    -> DSAttentionImpl::build_indexer_topk:2695
       -> kernel::deepseek_v4_indexer_topk
          xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu:2110
```

当 `q_tokens == 1` 且 index cache、scale cache、block table 都存在时，
`build_indexer_topk` 不再 gather 完整 BF16 KV，也不生成完整 Torch score tensor，
而是调用 paged score + radix TopK：

```text
INT8 paged index cache
  -> in-kernel dequant/score
  -> warp score + radix TopK
  -> logical compressed indices
  -> fused logical-to-physical mapping
```

`kv_len` 是运行时传入值，kernel 内按 `valid_count` 裁剪；没有 `1024` 或 `4096`
的硬编码长度 fallback。`topk` 当前最多 512，超过有效历史的槽位填 `-1`，这是
模型算法/ABI 的 top-k 限制，不是上下文长度限制。

### 3.2 C4/C128 prefill

DSA compressed prefill 走 Mate MODEL1 AOT，失败后才回到 xLLM/Torch compressed
attention。主要 guard 位于：

- `try_dsv4_mate_model1_sparse_prefill`
  `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu:1435`
- `try_dsv4_mate_model1_c4_prefill`
  `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu:1640`

当前限制：

- C128 只支持已编译的 heads/packed layout、BF16、head_dim=512；
- C128 默认 `XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN=8192`；
- C4 h8 使用 h16 ABI 兼容长序列，默认 `H8_USE_H16=1`；
- h8/h16/h32、page table、compressed cache layout、sink、SWA tail 和 top-k
  metadata 任一不满足时回退；
- chunked prefill、未加载 compressor/indexer APE、batch>1 的不稳定组合仍按
  保护条件回退；
- `XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE=0` 默认关闭多序列 Mate DSA，
  因为此前并发请求出现过检索数字漂移；
- 超过 8192 的 C128 prefill 暂未宣称 AOT 验收通过，保留 fallback。

### 3.3 本次 DSA 修复

本次实际修改了：

1. `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`
   - `dsv4_mate_prefill_max_seq_len()` 默认值 `4096 -> 8192`。
   - 增加注释，说明 4229/8192 heads=16 已通过参考对拍。
2. `run_xllm_musa.sh`
   - 默认导出 `XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN=8192`。
   - preflight 输出同步显示 8192，避免启动时误判仍是 4096。

### 3.4 DSA 结果

#### 单算子

| 测试 | 结果 |
| --- | --- |
| fragmented page indexer TopK | PASS，与 Torch reference 一致 |
| warp score + radix TopK | PASS，与 Torch reference 一致 |
| logical TopK -> physical page mapping，KV=4096 | PASS |
| DSA mapping fused vs separate | `4.63 us` vs `8.14 us`，约 `1.76x` |
| Mate MODEL1 sparse decode，fragmented page | PASS |
| C128 prefill heads=16, seq=4229，重复3次 | PASS，output max abs `0.008735` |
| C128 prefill heads=16, seq=8192，重复3次 | PASS，output max abs `0.007870`，max-logit/LSE 约 `3e-6/1e-6` |

#### 四卡 3815-token 端到端

命令使用 `MUSA_VISIBLE_DEVICES=0,1,2,3`、EP4、MCCL、eager、Mate DSA trace。

```text
prompt_tokens=3815
completion_tokens=3
answer=7429
latency=40.9 s
```

日志统计：

```text
DSV4_MATE_ROUTE is_prefill=1: 84 次
DSV4_MUSA_FUSED_INDEXER:      168 次
DSV4_MATE_MODEL1:             168 次
DSV4_MATE_REJECT:               0 次
```

prefill 每个 rank 都记录 `max_kv_len=3815, use_compressed=1,
use_indexer=1`；decode 记录 `max_kv_len=3817`，没有因超过 1K 而切换路径。

#### 四卡约 8K-token 端到端

使用 450 段背景文本构造的检索请求，实际 tokenizer 结果为 8135 tokens：

```text
prompt_tokens=8135
completion_tokens=3
answer=7429
latency=73.7 s
```

关键 route trace：

```text
prefill: max_kv_len=8135, use_compressed=1, use_indexer=1
decode:  max_kv_len=8137, fused indexer kv_tokens=2034, topk=512
decode:  Mate MODEL1 batch=1 heads=16 topk_length=512 extra_topk_length=128
```

这证明当前 8192 guard 下，C128/C4 prefill、INT8 paged indexer、fused TopK、
logical-to-physical mapping 和 Mate sparse decode 可以串起来工作；不是只在
单算子测试中通过。

## 4. 本次命令和验收入口

### 4.1 编译

```bash
cmake --build build/cmake.linux-x86_64-cpython-310 \
  --target xllm spawn_worker deepseek_v4_cache_ops_test -j 16
```

### 4.2 MoE/DSA kernel 对拍

```bash
env MUSA_VISIBLE_DEVICES=0 \
  LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
  XLLM_DSV4_RUN_DSA_MAPPING_BENCHMARK=1 \
  XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK=1 \
  ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
  --gtest_filter='DeepseekV4CacheOpsTest.IndexerWarpRadixTopkMatchesTorchAcrossFragmentedPages:DeepseekV4CacheOpsTest.PrepareMateDsaIndicesFusesCompressedAndSwaMapping:DeepseekV4CacheOpsTest.PrepareMateDsaIndicesPerformanceAB:DeepseekV4CacheOpsTest.MateModel1SparseDecodeMatchesReferenceWithFragmentedPages:DeepseekV4CacheOpsTest.Fp4DecodePairDequantMatchesScalarTiled:DeepseekV4CacheOpsTest.Fp4DecodePairDequantPerformanceAB'
```

### 4.3 C128 超过旧 4K 上限的独立对拍

```bash
env MUSA_VISIBLE_DEVICES=0 \
  LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
  python3 tools/mate_dsa_ops/smoke_mate_model1_prefill.py \
  --heads 16 --seq-len 4229 --repeat-kernel 3

env MUSA_VISIBLE_DEVICES=0 \
  LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
  python3 tools/mate_dsa_ops/smoke_mate_model1_prefill.py \
  --heads 16 --seq-len 8192 --repeat-kernel 3
```

### 4.4 MoE8 persistent cache A/B

```bash
counts="$(python3 -c 'print(",".join(["1","1"] + ["0"]*62))')"
env MUSA_VISIBLE_DEVICES=0 \
  LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
  python3 tools/fp4_moe_ops/bench_fp4_moe_paths.py \
  --case deepseek_v4_ep4 --iters 10 --counts-csv "$counts" \
  --paths mate8-t1-cache --path-max-tokens 1 --mate8-cache-slots 8 \
  --fail-on-mismatch
```

## 5. 失败尝试和注意事项

### 5.1 MoE

- 直接用 SGLang W4A8 替换 xLLM MXFP4/E8M0：格式不兼容，且完整 wrapper
  性能更慢；没有接入默认路径。
- Mate8 T=1 persistent cache：精度通过，但 A/B 为 0.403 ms，仍慢于 xLLM
  route-loop；服务级历史测试还出现过约 18% 变慢。
- 原生 SGLang/Mutlass FP4 grouped template：MUSA 5.1 `mcc` 在模板实例化阶段
  崩溃，没有可靠的 `.so` 产物，不能以“编译成功”作为接入完成。

### 5.2 DSA/服务

- 本次一次性后台启动的四卡服务曾出现进程立即退出且日志为空；以前台使用同一
  新编译二进制启动成功，随后 8K 请求通过。因此该现象没有证据表明是 DSA
  kernel 失败，后续应优先检查 launcher 的后台进程组/日志重定向。
- 前台服务请求完成后 Ctrl-C 退出阶段返回 `SIGSEGV`。请求结果、route trace、
  进程清理均已完成；这属于 shutdown 生命周期遗留问题，不影响本次 DSA
  计算路径精度结论，但后续应单独修复。
- 日志中大量 “attention fallback only guarantees unquantized weights” 是权重加载
  阶段的保护性 warning，不等于 DSA decode 使用了 dense fallback。判断实际路径
  必须看 `DSV4_MATE_ROUTE`、`DSV4_MUSA_FUSED_INDEXER` 和 `DSV4_MATE_MODEL1`。

## 6. 剩余工作优先级

### P0

1. 在更新的 MUSA/mcc 环境重新落地真正 MXFP4/E8M0 low-M tensor-core grouped GEMM，
   先实现 W13/W2 的 selected-expert persistent layout，再做 4/8 卡真实 TPOT A/B。
2. 修复服务 shutdown 的 SIGSEGV，以及 launcher 后台启动偶发空日志退出。

### P1

1. 把 C128 验收扩展到 16K、32K，并补足真实模型 logits 对拍后再提高 guard。
2. 验证 C4 h8 原生 ABI、batch>1、多序列、sink/SWA、fragmented page 和八卡。
3. 将 DSA trace 改成计数器或 debug-only summary，避免正式性能测试产生大量 host log。

### P2

1. 继续做 prefill T>1 的 MoE grouped GEMM，减少当前 `unpack_fp4_weight -> matmul`
   fallback 对 TTFT 的影响。
2. 评估 fused indexer score/dequant/TopK 与 metadata 常驻对真实长上下文 TTFT 的收益。

## 7. 状态一句话

当前 DeepSeek-V4-Flash MUSA：**MoE T=1 的正确且最快可用路径已经落地，但真正
Mutlass/tensor-core 化仍未完成；DSA 超过 1K 的 fallback 已解决，并已将经过
4229/8192 单算子和 3815/8135 四卡端到端验收的 C128 默认范围扩大到 8192。**
