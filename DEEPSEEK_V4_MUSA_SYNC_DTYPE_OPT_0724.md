# DeepSeek-V4-Flash MUSA 同步与 dtype/copy 优化记录（2026-07-24）

## 1. 结论

本轮完成了两类低风险优化：

1. 移除 DeepSeek-V4 cache gather/scatter 与 compressor pool 的默认设备级同步，改为同一 MUSA stream 上的依赖排序；旧同步行为保留为环境变量回退。
2. 减少 attention 路径中的 Torch FP32 fallback 和临时 tensor：放宽 Q RMSNorm 对 strided row-major view 的限制，并让 fused compressor pool 直接消费 BF16/FP16 projection。

四卡 EP4 短序列（64 input / 256 output，严格输出 1..128）精度通过。最终实测为：

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| 修改前基线 | 9105.8 ms | 221.86 ms/token | 4.507 token/s | PASS |
| cache sync 默认关闭 | 8953.1 ms | 220.66 ms/token | 4.532 token/s | PASS |
| cache + compressor sync 关闭 | 8942.9 ms | 218.79 ms/token | 4.571 token/s | PASS |

本轮对 TPOT 的提升约 1.4%，说明已消除的同步确实有效，但不是当前主瓶颈。MoE T=1 FP4、量化 Linear fallback 和大量小 kernel 仍主导 decode。

## 2. Profile 依据

优化前四卡 EP4、64 input / 64 output 的 Torch profiler（rank 3）显示：

| 项目 | 调用次数 | 累计时间 |
|---|---:|---:|
| `musaStreamSynchronize` | 115724 | 26997.6 ms |
| `musaLaunchKernel` | 483182 | 33980.7 ms |
| `musaMemcpyAsync` | 116076 | 4810.9 ms |
| `aten::to` | 65846 | 3221.0 ms |
| `aten::_to_copy` | 65027 | 3179.3 ms |
| `aten::copy_` | 66388 | 2085.3 ms |
| `aten::mean` | 150 | 4315.7 ms |

这些 profiler 累计时间包含 CPU/GPU 异步重叠，不能直接相加。它们适合判断热点，不代表请求墙钟时间。该次 MUPTI 只稳定产出 rank 3 trace，因此本轮以真实四卡服务 A/B 作为最终性能结论。

## 3. 代码修改

### 3.1 Cache gather/scatter 异步化

文件：`xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`

- `dsv4_musa_cache_gather_sync_enabled()` 的 MUSA 默认值由 `true` 改为 `false`。
- gather/scatter kernel 与后续 consumer 使用 caller current stream，同一 stream 已保证执行顺序，不需要每层 `cudaStreamSynchronize()`。
- 遇到特定运行时稳定性问题时可显式设置：

```bash
XLLM_DSV4_MUSA_CACHE_GATHER_SYNC=1
XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC=1
```

### 3.2 Compressor pool 异步化

文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`

- `dsv4_musa_compress_pool_sync_enabled()` 默认改为 `false`。
- `maybe_sync_attention_stage()` 不再默认在每个 compressor/indexer compressor 边界调用 `musaDeviceSynchronize()`。
- 四卡短序列 A/B 精度通过；如长上下文或不同驱动出现 rank 提交边界问题，可回退：

```bash
XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1
```

### 3.3 Q RMSNorm 避免 Torch FP32 fallback

文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`

函数：`rms_norm_last_dim()`

- 旧条件要求 `input.is_contiguous()`，Q reshape/view 只要整体非连续就退回 Torch：`to(float32) -> pow -> mean -> rsqrt -> mul -> to(input dtype)`。
- MUSA RMSNorm kernel 实际支持 row stride，因此条件改为只要求 `stride(-1) == 1`。
- 输出使用 contiguous `torch::empty(input.sizes(), input.options())`，避免 `empty_like()` 继承非连续布局。

仍会 fallback 的条件：输入最后一维不连续、input/weight dtype 或 device 不一致、CPU tensor、或关闭 `XLLM_DSV4_MUSA_CUDA_RMS_NORM`。

### 3.4 Compressor projection 保留 BF16/FP16

文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`

函数：

- `DSAttentionImpl::compress_prefill_sequence()`
- `DSAttentionImpl::compress_indexer_prefill_sequence()`

fused compressor pool 本身以 FP32 累加且接受 BF16/FP16 K/V 输入。因此 fused 路径不再提前将完整 projection 转成 FP32；只有关闭 fused pool 时才保留旧 `to_float32_contiguous_if_needed()` fallback。

### 3.5 启动配置

文件：`run_xllm_musa.sh`

DeepSeek-V4 默认值：

```bash
XLLM_DSV4_MUSA_CACHE_GATHER_SYNC=0
XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC=0
XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=0
```

preflight 会打印实际同步配置，便于复现实验和回退。

## 4. 验证

### 4.1 编译

```bash
cmake --build build/cmake.linux-x86_64-cpython-310 \
  --target xllm spawn_worker deepseek_v4_cache_ops_test -j 16
```

结果：编译和链接通过。

### 4.2 算子单测

```bash
LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
  ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test
```

结果：22 个功能/精度测试通过，6 个显式性能测试按环境开关跳过，0 个失败。未 preload backend bridge 时会报 `PrivateUse1HooksInterface` 未注册，这属于测试启动环境错误，不是算子失败。

### 4.3 短序列服务验收

```bash
python3 tools/deepseek_v4_stream_benchmark.py \
  --url http://127.0.0.1:8065/v1/chat/completions \
  --model DeepSeek-V4-Flash \
  --model-path /data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  --input-tokens 64 --output-tokens 256 --count-to 128 \
  --timeout 600 \
  --output log/short_perf_0724_opt/benchmark_64_256_compress_sync0.json
```

最终结果：64 prompt tokens、256 completion tokens，严格输出 1..128，`accuracy.passed=true`；TTFT 8942.9 ms、TPOT 218.79 ms/token、TGS 4.571 token/s。

## 5. 当前关键算子状态

| 模块 | 当前生产路径 | fallback / 限制 | 状态 |
|---|---|---|---|
| Q RMSNorm | xLLM MUSA fused RMSNorm | last-dim 非连续或 dtype/device 不匹配时 Torch FP32 | 本轮扩大覆盖 |
| KV cache gather | xLLM MUSA paged gather | 可用环境变量恢复同步 | fused，可异步 |
| KV cache scatter | 已有 MUSA scatter；默认部分路径仍关闭 fused scatter | 可用同步回退 | 非主瓶颈 |
| Compressor pool | xLLM MUSA fused pool，BF16/FP16 input、FP32 accumulate | fused 关闭时 Torch FP32；同步可回退 | 本轮减少 copy/sync |
| Indexer score + TopK | MUSA fused paged INT8 score/radix TopK | unsupported shape/多序列走已有 fallback | 已接入，仍有 launch/metadata 开销 |
| DSA decode | Mate MODEL1 sparse attention + xLLM mapping/cache | h8、多序列及部分 shape 保守 fallback | 功能可用，FFI/metadata 未完全融合 |
| C4 prefill | Mate fused C4，特定 h8 shape 复用 h16 ABI | 超出已验收 shape 使用 Torch/full compressed attention | 部分高性能化 |
| C128 prefill | Mate AOT，最大已验收 8192 | unsupported shape fallback | 可用，metadata/workspace 仍有开销 |
| Gate/TopK | MUSA gate GEMV（T<=4）+ fused routing TopK | prefill Gate logits 仍可能 Torch matmul | decode 已 fused |
| MoE T=1 FP4 | xLLM internal tiled FP4 route-loop | 不是 Mutlass/tensor-core；其他 token 数走 grouped/Torch 路径 | 当前 TPOT P0 |
| FP8 Linear | Mate FP8 Linear opt-in | 默认未全面覆盖 Q/K/V/O 和 projection | P0 |
| Attention dense/paged decode | xLLM paged decode + compressed/DSA 路由 | 长 KV/不支持 shape走 dense/fallback | 小 kernel 多 |
| MCCL/custom allreduce | MCCL 默认；custom allreduce 为 opt-in | group/bytes/拓扑不满足时 MCCL | 当前不是首要热点 |
| Graph | 默认关闭 | 动态 allocation、FFI 和 host metadata 影响完整 capture | 尚未形成稳定收益 |

## 6. 后续优化优先级

### P0：MoE T=1 真正低-M tensor-core 化

当前 decode 每层仍是 internal tiled FP4 dot-loop，是 TPOT 最大瓶颈。应保留现有 FP4/E8M0 ABI，把 W13/W2 内核替换为 Mate MP31 Mutlass persistent GEMV/grouped GEMM；同时缓存 selected expert 的 packed weight、scale 与 workspace。

### P0：FP8 Linear 全面覆盖

Attention Q/K/V/O、compressor/indexer projection 和共享 expert linear 仍会产生大量 `aten::to/_to_copy/copy_`。应优先对 T=1 做 fused activation quant + Mate FP8 GEMM + BF16 output，并逐 shape A/B 后启用默认路径。

### P0：Attention/DSA decode 融合

继续合并 indexer query quant、INT8 cache dequant、score、TopK、logical-to-physical mapping 与 Mate FFI metadata；减少每层小 kernel、event/wait 和 host metadata。扩展 Mate sparse attention 的 h8、多序列和更长 KV 覆盖。

### P1：Prefill projection 与 compressor 融合

本轮只删除 K/V projection 的 FP32 materialization。Gate score、output projection、C4/C128 metadata 仍有 Torch op 和临时 tensor，应进一步融合 projection + pool/quant/scatter，并让 workspace 常驻。

### P1：Graph 与 launch 合并

只有在 MoE、FP8 Linear、DSA FFI 都消除动态分配和 host sync 后，完整 43 层 graph 才可能稳定获益。当前直接启用 graph 不能解决 dot-loop 和 Torch fallback，且已有 graph 比 eager 慢的历史结果。

### P2：关闭阶段后的稳定性矩阵

需要补长上下文、fragmented page、C4/C128、SWA/sink、256-token decode、重复请求、batch>1、多 sequence 和八卡测试。若某一 case 只在异步模式失败，应只对该具体阶段恢复 event/fence，不恢复全局 `musaDeviceSynchronize()`。

## 7. 已知非算子问题

服务处理请求和释放显存正常，但 Ctrl-C 退出阶段仍可能报 `MUSA_ERROR_INVALID_CONTEXT` 或 segfault。错误发生在所有 HTTP/worker service 已注销之后，不影响本轮请求精度和性能数据，但需要单独修复资源析构顺序。
