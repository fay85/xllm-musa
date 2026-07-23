# DeepSeek-V4-Flash MUSA MoE T=1 接入与实验记录（2026-07-23）

## 1. 结论

- 当前生产默认仍使用 xLLM 内部 FP4 T=1 route-loop，不默认启用外部 Mate8。
- 本次将 E8M0 scale-group 复用合入该默认路径。EP4 典型 `local_routes=2` 最新一轮从 `0.259943 ms` 降到 `0.235147 ms`，提升 `9.54%`；重复测试提升范围为 `9.5%` 到 `10.3%`，并与 scalar reference 对拍通过。
- Mate8/Mutlass 路径已经通过独立算子精度测试；固定 expert 且 persistent cache 命中时为 `0.411 ms`，相对外部 reference 提升 `3.097x`。
- Mate8 在真实 EP 随机路由/cache miss 下为 `2.460 ms`，只有 reference 的 `0.470x`；无 persistent cache 时为 `5.399 ms`。因此暂时只能 opt-in，不能作为默认 T=1 路径。
- SGLang-style GEMV 在该外部单算子测试中为 `1.277 ms`，与 `1.274 ms` reference 基本持平；xLLM 内部最新测试为 `0.363223 ms`，慢于新的 route-loop + scale-group。
- 服务级短数学题尚未执行：当前模型约 `149 GB`，四卡 4/5/6/7 只剩约 `6/17/6/17 GB`，容器内无可清理的对应进程，无法安全装载四卡模型。

本次结论只说明 MoE T=1 单算子精度和性能已验收，不把它表述为完整模型精度已验收，也不把单算子收益直接等同于 TPOT 收益。

## 2. 基线与任务拆分

- 仓库：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`
- 分支：`deepseek-v4-flash-musa-local-baseline`
- 基线提交：`391b428a Reduce DeepSeek V4 temporary tensor overhead`
- 模型形状：`H=4096`、`I=2048`、`E=256`、`topk=6`、`43 layers`；EP4 每 rank 为 `64 experts`。

并行拆分如下：

1. xLLM 侧：梳理 ABI、默认路径、fallback 和 T=1 内核参数。
2. 候选侧：并行检查 SGLang MUSA W4A8 与 Mate MP31 grouped GEMM/W4A8。
3. 验收侧：独立算子 correctness/performance A/B，再决定是否进入默认路径。
4. 服务侧：只跑一条短数学题做端到端验收。

当前 Codex 会话没有可创建独立 subagent 的接口，因此没有启动多个可写仓库的 Codex。实际执行采用并行查阅/独立算子实验、串行修改同一 worktree 的方式，避免多个进程同时修改相同文件。若后续使用多个 Codex，应为候选算子准备独立 `git worktree`，主 worktree 只做最终挑选和接入。

## 3. MoE T=1 调用与接入流程

### 3.1 模型层

入口为：

`DeepseekV4MoEImpl::forward_with_selected_experts`

文件：`xllm/core/layers/musa/deepseek_v4_moe.cpp`

主要步骤：

1. 将 hidden state、router weight、expert id 整理成 `[T,H]`、`[T,topk]`。
2. 在 FP4 权重已加载且 grouped FP4 开关打开时，构造 `kernel::MoeFp4GroupedGemmParams`。
3. 传入 packed FP4 W13/W2、FP32 scale、原始 E8M0 scale byte、global expert id、EP offset 和预分配 workspace。
4. 调用 `kernel::moe_fp4_grouped_gemm`。
5. grouped op 返回 undefined 时，退回 `moe_gen_idx -> apply_expert -> moe_combine_result`；该路径会按 expert unpack/dequant 并调用 Torch matmul。
6. rank 内输出完成后执行 EP allreduce，再计算 shared expert。

### 3.2 xLLM kernel ABI

`MoeFp4GroupedGemmParams` 定义在 `xllm/core/kernels/param.h`，关键格式为：

- input：`[T,H]` BF16/FP16。
- topk_weights：`[T,topk]` FP32。
- global/local_expert_ids：`[T,topk]` INT32，非本 rank expert 记为 `-1`。
- W13 packed：`[E_local,2I,H/2]`，每 byte 两个 FP4 E2M1。
- W13 scale：`[E_local,2I,H/32]`，内部路径使用 FP32 scale，外部 MXFP4 路径可直接使用 E8M0 byte。
- W2 packed：`[E_local,H,I/2]`。
- W2 scale：`[E_local,H,I/32]`。

`kernel::moe_fp4_grouped_gemm` 在 `xllm/core/kernels/ops_api.cpp` 中转发到 `cuda::moe_fp4_grouped_gemm`。

### 3.3 后端选择顺序

`xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu` 的执行顺序为：

1. 将 global expert id 本地化为 local expert id。
2. 尝试 Mate/Mutlass TVM-FFI：`try_mate_mutlass_fp4_moe`。
3. 尝试 FlashInfer/TRTLLM 外部路径。
4. 可选 SGLang-style low-M GEMV。
5. 使用 xLLM internal kernel；`T=1` 默认进入 route-loop W13，再进入 tiled W2 + combine。

本次实际进入默认路径的是第 5 条。它在一个 W13 row block 内遍历 topk，只计算当前 EP rank 的 1 到 2 个 local route，避免为 6 个 global route 都发完整 reduction block。

## 4. 本次主要修改

### 4.1 默认 scale-group 复用

文件：`xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu`

函数：`grouped_fp4_scale_group_enabled`

修改：默认值由 `false` 改为 `true`。内核按每 32 个 FP4 数共享一个 E8M0 scale，把线程映射到 scale group 后一次读取 scale，再解码该组的 16 个 packed byte，减少重复 scale load 和地址计算。

### 4.2 启动配置

文件：`run_xllm_musa.sh`

修改：

- `XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP` 默认由 `0` 改为 `1`。
- 启动日志显示该默认值，并注明 `fallback=0`。

### 4.3 correctness/performance test

文件：`tests/core/kernels/cuda/deepseek_v4_cache_ops_test.cpp`

测试：

- `Fp4DecodePairDequantMatchesScalarTiled` 新增 route-loop + scale-group 对 scalar reference 的 allclose。
- `Fp4DecodePairDequantPerformanceAB` 新增 128/256 threads 与 scale-group 组合测试。

### 4.4 独立外部算子 benchmark

文件：`tools/fp4_moe_ops/bench_fp4_moe_paths.py`

修改：

- 新增真实 `deepseek_v4_ep4` preset：`T=1,H=4096,I=2048,E=64,topk=6`。
- `mate8` 显式设置 `MIN_TOKENS=0`，保证测试确实进入 Mate8，而不是静默走 reference。
- 新增 `mate8-t1-cache`，显式打开 static route、persistent cache 和 cache slots。
- 每条路径都会重置相关环境变量，避免同一进程内前一条路径污染后一条路径。

独立算子实现已抽取在：

- `tools/fp4_moe_ops/fp4_moe_ops.mu`
- `tools/fp4_moe_ops/build_fp4_moe_ops.sh`
- `/workspace/mate_cached_ops/fp4_moe_ops/fp4_moe_ops.so`

它通过 TVM-FFI 导出 `fp4_grouped_moe`，xLLM 侧保持既有 ABI，不需要模型层感知 Mate。

## 5. SGLang 与 Mate 候选评估

### 5.1 SGLang MUSA W4A8

参考位置：

`/data/nfs_shared/jiaming.wang/sgl-workspace/sglang/sgl-kernel/csrc_musa/moe/cutlass_moe/w4a8/`

关键文件：

- `w4a8_grouped_mm_c3x.mu`
- `w4a8_grouped_mm_c3x.muh`
- `w4a8_get_group_starts.muh`

该实现提供 Mutlass grouped GEMM 的调度和 grouped problem 组织方式，但权重是线性 INT4，activation 是 FP8；DeepSeek-V4 权重是 FP4 E2M1 + E8M0 block scale，不能直接替换。xLLM 已复用其 low-M block-N/block-K GEMV 布局并替换为 FP4 decoder，但当前实测慢于 route-loop + scale-group。

### 5.2 Mate MP31

Mate master 中可复用的主体是：

- `/data/nfs_shared/jiaming.wang/test/mate/csrc/moe_gemm_asm.mu`
- `/data/nfs_shared/jiaming.wang/test/mate/csrc/mubin/mp31/mp31_moe_gemm_8bit_registry.hpp`

它适合 FP8/BF16 grouped GEMM。本项目外部算子采用“FP4 selected expert 转 FP8 + Mate8 GEMM”的方式接入。

真正的 MXFP4 W4A8 位于 Mate 分支 `origin/nql/feat/deep_gemm_w4a8`，评估 worktree 为 `/tmp/mate-w4a8-eval-0720`，核心文件为：

- `mate/jit/gemm/deep_gemm/w4a8.py`
- `include/mate/gemm/deep_gemm/mp31_w4a8_gemm_1D2D.hpp`
- `benchmarks/bench_deep_gemm_w4a8_mp31.py`

该路径的格式最匹配，但当前 MUSA 5.1 `mcc` 在 MP31 backend pass `MTGPU Instr Dependency Setting - LINEAR SCAN` 中段错误，`ninja` 返回 254，没有生成 `.so`。这不是 timeout，也不是 xLLM ABI 问题，而是当前编译器处理该模板实例失败。该 worktree 原本已有未提交的 header 修改，本次没有覆盖或提交它。

## 6. 单算子精度与性能结果

### 6.1 xLLM internal，真实 EP4 典型 local_routes=2

测试命令核心环境：

```bash
MUSA_VISIBLE_DEVICES=7 \
XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK=1 \
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=internal \
XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT=1 \
XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP=1 \
./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
  --gtest_filter=DeepseekV4CacheOpsTest.Fp4DecodePairDequantPerformanceAB
```

结果：

| Path | Time (ms) | 相对当前 route-loop |
| --- | ---: | ---: |
| scalar reference | 0.690390 | 0.376x |
| pair tiled | 0.444944 | 0.584x |
| scale-group tiled | 0.432057 | 0.602x |
| T=1 route-loop | 0.259943 | 1.000x |
| T=1 route-loop + scale-group | **0.235147** | **1.105x** |
| T=1 route-loop, 256 threads | 0.304228 | 0.854x |
| T=1 route-loop + scale-group, 256 threads | 0.310568 | 0.837x |
| SGLang-style GEMV | 0.363223 | 0.716x |

结论：保留 128 threads；启用 scale-group；不启用 256 threads 和 SGLang GEMV。无 local route 时 route-loop 为 `0.024178 ms`，比 tiled 的 `0.039930 ms` 快 `1.652x`。

correctness：scalar、pair、scale-group、route-loop、route-loop + scale-group 和 SGLang GEMV 均通过 BF16 allclose。

### 6.2 外部 Mate8，固定 expert/hot cache

```bash
MUSA_VISIBLE_DEVICES=7 python3 tools/fp4_moe_ops/bench_fp4_moe_paths.py \
  --case deepseek_v4_ep4 --iters 10 --route-mode local \
  --paths mate8-t1-cache sglang-gemv \
  --mate8-cache-slots 8 --fail-on-mismatch
```

| Path | Time (ms) | Speedup | Correctness |
| --- | ---: | ---: | --- |
| external reference | 1.274 | 1.000x | reference |
| Mate8 T1 persistent cache | **0.411** | **3.097x** | allclose=true, max_abs=0.0253906 |
| SGLang-style GEMV | 1.277 | 0.998x | allclose=true, max_abs=0 |

### 6.3 外部 Mate8，真实 EP 随机路由/cache miss

```bash
MUSA_VISIBLE_DEVICES=7 python3 tools/fp4_moe_ops/bench_fp4_moe_paths.py \
  --case deepseek_v4_ep4 --iters 10 --route-mode random-ep \
  --total-experts 256 --vary-local-routes \
  --paths mate8-t1-cache --mate8-cache-slots 8 --fail-on-mismatch
```

| Path | Time (ms) | Speedup | Correctness |
| --- | ---: | ---: | --- |
| external reference | 1.155 | 1.000x | reference |
| Mate8 T1 cache miss | 2.460 | 0.470x | allclose=true, max_abs=0.0209961 |

无 persistent cache、固定 local route 时 Mate8 为 `5.399 ms`，reference 为 `1.283 ms`，只有 `0.238x`。

慢的原因包括：

1. 每次 miss 都要把 W13/W2 的 selected expert 从 FP4+E8M0 转成 FP8。
2. 当前 Mate8 T1 static route 按 `topk * 128 = 768` 行 padding，真实 EP rank 只有约 1 到 2 条 local route，大量 tensor-core 计算为空。
3. 为 43 层长期缓存大量 expert 的 FP8 W13/W2 会占用过多显存，不能简单把 cache slots 扩到 64 并作为服务默认。

## 7. Fallback 条件

### 7.1 模型层 fallback

以下任一条件成立时不进入 grouped FP4：

- checkpoint 不是 FP4 expert 权重；
- `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=0`；
- token 数超过 `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS`。

之后优先退到 fused route metadata + per-expert `apply_expert` + `moe_combine_result`，再退到 host route list + Torch path。

### 7.2 外部 Mate fallback 到 internal

- `T=1` 默认不满足 Mate8 的 `MIN_TOKENS=64`，所以生产默认直接使用 internal route-loop。
- `FLASHINFER_OPS_PATH` 未设置、`.so` 不存在、FFI 函数不存在、E8M0 byte scale 缺失、dtype/shape 不匹配或 FFI 调用异常时，返回 internal kernel。
- 设置 `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_STRICT=1` 后，上述情况不 fallback，而是立即报错，适合单算子调试。
- Mate8 T=1 只有显式设置 `MIN_TOKENS=0`、`T1_STATIC_ROUTE=1` 和 `T1_PERSISTENT_CACHE=1` 才进入本次测试的 hot-cache 路径。

### 7.3 新默认的回退开关

```bash
XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP=0
```

该设置只关闭 scale-group 复用，仍保留 pair dequant 和 T=1 route-loop，便于线上单变量回退。

## 8. 已完成、失败尝试与遗留问题

### 已完成

- 梳理模型层到 MUSA kernel 的完整调用和 fallback。
- 对比 SGLang MUSA、Mate master 和 Mate W4A8 分支。
- 独立测试 xLLM internal、SGLang GEMV、Mate8 hot-cache、cache miss 和 no-cache。
- route-loop + scale-group correctness 通过。
- MUSA 目标重新编译和链接通过。
- 独立 benchmark Python 语法检查通过。

### 失败或不采用的尝试

- SGLang W4A8 不能直接使用：INT4/scale layout 与 DeepSeek MXFP4 不匹配。
- SGLang-style GEMV 可运行且精度正确，但单算子慢于当前 route-loop。
- Mate8 hot-cache 很快，但真实随机路由/cache miss 变慢，显存成本也不适合全层大 cache，因此不设为默认。
- Mate 原生 MXFP4 W4A8 在当前 `mcc 5.1.0` 编译器 backend pass 崩溃；需升级编译器或缩减模板实例后继续。
- 服务级短数学题因为卡上残留占用无法装载模型，没有用历史结果替代本次验收。

### 遗留问题和下一步

1. P0：在升级后的 MUSA/mcc 上重新编译 Mate 原生 MXFP4 W4A8，消除 FP4 到 FP8 cache miss 转换。
2. P0：为 EP T=1 实现只对实际 local routes 建 problem 的 low-M Mutlass/GEMV，去掉固定 768 rows padding。
3. P0：卡资源释放后，分别以 `SCALE_GROUP=0/1` 启动四卡服务，只跑同一条短数学题，记录答案、TTFT、TPOT 和 request latency。
4. P1：设计有上限的跨 token selected-expert cache，按 layer/expert 热度淘汰，并记录 cache hit rate；不能直接为 43 层缓存全部 64 experts。
5. P1：用 profiler 统计每 token 的 MoE kernel、MCCL allreduce、shared expert 和 attention 占比。

针对此前约 `285.5 ms/token` 的 TPOT，当前单个 MoE 调用节省约 `0.0248 ms`。即使按 43 层简单估算也只有约 `1.07 ms/token`，所以它是稳定小幅优化，不可能单独解决完整 TPOT。下一阶段必须同时处理 MCCL、attention/DSA、shared expert 和 kernel launch/sync。

## 9. 验收边界

- 已确认：单算子编译、内部 scalar 对拍、外部 reference 对拍、T=1 microbenchmark。
- 未确认：本次代码在四卡 DeepSeek-V4-Flash 服务上的短数学题输出和端到端性能。
- 在服务级数学题通过前，不应把本次状态描述为“完整模型精度 OK”；可以描述为“MoE T=1 kernel accuracy OK，待服务级复验”。
