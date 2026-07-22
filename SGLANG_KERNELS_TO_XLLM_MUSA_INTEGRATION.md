# SGLang MUSA Kernel 接入 xLLM 可行性与实现路径

本文档汇总 `/data/nfs_shared/jiaming.wang/sgl-workspace/sglang` 中可能接入 xLLM MUSA DeepSeek-V4-Flash 路径的关键算子，并说明：

1. 哪些 SGLang 算子有明确 MUSA 实现。
2. 这些算子在 SGLang 中的调用链。
3. xLLM 当前对应模块和差异。
4. 接入 xLLM 的建议方式、实现路径和验证要求。

目标 xLLM 工程：

```text
/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa
```

参考 SGLang 工程：

```text
/data/nfs_shared/jiaming.wang/sgl-workspace/sglang
```

## 1. 总体结论

SGLang 里最值得优先参考和接入 xLLM 的 MUSA 算子是：

1. **MoE gate/topk**：`topk_gating.mu`，以及 MUSA 下 `mate.moe_fused_gate` 的 grouped topk 思路。
2. **MoE dispatch/align/combine**：`moe_align_block_size.mu`、`moe_sum_reduce.mu`。
3. **FP8 grouped MoE GEMM**：`fp8_blockwise_moe_kernel.mu`。
4. **W4A8/FP4 grouped GEMM 框架**：`mutlass_w4a8_moe_mm` 相关 `.mu`，可作为 xLLM FP4 grouped GEMM tensor-core 化的参考。
5. **KV cache transfer/layout**：`kvcacheio/transfer.mu`。
6. **MLA decode ABI**：`mutlass_mla_decode`，可参考 ABI，但当前 SGLang 实现偏 SM100，不适合直接作为 MUSA MP31 DeepSeek-V4 的默认实现。
7. **Sparse attention metadata/kernels**：`convert_vertical_slash_indexes`、`fwd_sparse`，可参考 DSA metadata 组织方式，但不能直接等价替换 DeepSeek-V4 compressed attention。

当前建议的接入顺序：

```text
P0: gate/topk + moe_align + moe_sum_reduce
P1: FP8 grouped MoE GEMM
P2: W4A8/FP4 grouped GEMM tensor-core 化
P3: KV cache transfer/layout
P4: MLA decode / DSA / sparse attention
P5: elementwise cleanup，如 silu_and_mul、rmsnorm、copy 等
```

## 2. SGLang 与 xLLM 的接入方式差异

### 2.1 Runtime 结构差异

SGLang 的典型调用链：

```text
Python model/layer
  -> Python wrapper in sgl_kernel
  -> torch.ops.sgl_kernel.xxx
  -> csrc_musa/common_extension.cc 注册 PrivateUse1 op
  -> csrc_musa/*.mu MUSA kernel
```

xLLM 的典型调用链：

```text
C++ model/layer
  -> xllm/core/layers/musa/*.cpp
  -> xllm::kernel::* C++ wrapper
  -> xllm/core/kernels/cuda/*.cu 或 *.cpp
  -> MUSA/CUDA-compatible kernel
```

主要差异：

- SGLang 以 Python 为主，op 通过 `torch.ops.sgl_kernel` 暴露。
- xLLM 以 C++ libtorch module 为主，模型 layer 里直接调用 C++ kernel wrapper。
- SGLang MUSA op 注册到 `torch::kPrivateUse1`。
- xLLM 当前 MUSA 运行依赖 Torch-MUSA、`libmusa_backend_init.so` 和 CUDA-to-MUSA dispatch bridge。
- SGLang 的 MUSA JIT kernel 有一部分在 `python/sglang/srt/hardware_backend/musa/jit_kernel` 下运行时编译/加载；xLLM 服务进程里不适合直接依赖 Python JIT 路径。

### 2.2 推荐接入方式

接入 xLLM 时建议采用两种方式之一：

**方式 A：源码级 port 到 xLLM**

适合最终默认启用的高性能算子。

实现方式：

```text
sglang/csrc_musa/*.mu
  -> xllm/core/kernels/cuda/sglang_musa/*.mu 或独立 .cu/.cpp
  -> xLLM CMake 编译
  -> xllm::kernel::* wrapper
  -> xllm/core/layers/musa/deepseek_v4_*.cpp 调用
```

优点：

- 可以纳入 xLLM 编译、测试、发布流程。
- C++ ABI 可控。
- 更容易处理 fallback 和 env gate。

缺点：

- 需要处理依赖头文件、MUSA/MUTLASS include、license 和 build flags。
- 需要把 SGLang Python wrapper 中隐含的 shape/layout 逻辑迁移到 C++。

**方式 B：外部 `.so` / TVM-FFI 方式**

适合快速验证或实验路径。当前 xLLM 的 `tools/fp4_moe_ops/fp4_moe_ops.mu` 已经采用类似方式。

实现方式：

```text
SGLang/Mate kernel
  -> 单独编译成 .so
  -> xLLM 通过 env 指定路径
  -> xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu 动态加载/调用
```

优点：

- 验证快。
- 不需要立刻改 xLLM 主 CMake。

缺点：

- 默认部署复杂。
- ABI 和依赖更容易漂移。
- 出现 hang/illegal memory access 时定位成本更高。

结论：  
算子成熟前可以用方式 B 试验；准备默认启用时应迁移到方式 A。

## 3. 可接入算子清单

### 3.1 Gate / TopK

#### SGLang 相关文件

```text
python/sglang/srt/layers/moe/topk.py
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe.py
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe/topk_gating.mu
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/moe/moe_topk_softmax_kernels.mu
sgl-kernel/csrc_musa/moe/moe_topk_sigmoid_kernels.mu
```

#### SGLang 调用逻辑

普通 topk：

```text
fused_topk(...)
  -> topk_softmax(...) 或 topk_sigmoid(...)
  -> MUSA: hardware_backend/musa/jit_kernel/csrc/moe.py
  -> load_musa_jit("sglang_musa_topk_gating", "moe/topk_gating.mu")
  -> sgl_musa_topk_softmax / sgl_musa_topk_sigmoid
```

DeepSeek biased grouped topk：

```text
biased_grouped_topk_gpu(...)
  -> MUSA 分支
  -> mate.moe_fused_gate(...)
```

#### xLLM 当前对应点

```text
xllm/core/layers/musa/deepseek_v4_gate.cpp
xllm/core/layers/musa/deepseek_v4_gate.h
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/kernels/cuda/moe/moe_fused_topk.cu
xllm/core/layers/common/moe_fused_topk.cpp
```

当前 xLLM DeepSeek-V4 gate 主要函数：

```text
DeepseekV4GateImpl::forward
DeepseekV4GateImpl::select_experts_fused_topk
DeepseekV4GateImpl::select_experts_fused_hash
DeepseekV4GateImpl::select_experts_native
```

当前已有 env：

```text
XLLM_DSV4_MUSA_FUSED_TOPK
```

#### 接入差异

SGLang：

- Python 层传入 `gating_output`。
- 输出 `topk_weights/topk_ids`。
- MUSA JIT 可按 softmax/sigmoid 直接选择 topk。
- DeepSeek grouped topk 在 MUSA 分支更依赖 `mate.moe_fused_gate`。

xLLM：

- C++ layer 里已经先算 `logits = hidden * gate_weight^T`。
- DeepSeek-V4 需要支持 `correction_bias`、group topk、route scale、hash layer 特殊路径。
- 当前 `select_experts_fused_topk` 走 xLLM 自己的 `kernel::moe_active_topk`。

#### 接入建议

优先级：**P0**

建议先做两个层次：

1. 先把 SGLang `topk_gating.mu` 的普通 `topk_softmax/topk_sigmoid` port 成 xLLM C++ kernel，用于非 grouped 或可降级场景。
2. DeepSeek-V4 biased grouped topk 优先参考 SGLang/Mate 的 grouped gate 逻辑，单独做 xLLM ABI：

```cpp
struct DeepseekV4GroupedTopKParams {
  torch::Tensor logits;           // [T, E]
  torch::Tensor correction_bias;  // [E]
  int64_t num_expert_group;
  int64_t topk_group;
  int64_t topk;
  float routed_scaling_factor;
  bool renormalize;
};
```

接入点：

```text
DeepseekV4GateImpl::select_experts_fused_topk
  -> kernel::deepseek_v4_grouped_topk(params)
  -> fallback: select_experts_native
```

验证：

- 对拍 `select_experts_native`。
- 检查 `topk_ids` 完全一致或在 tie 情况下权重一致。
- 检查 `topk_weights` 误差。
- 覆盖 hash layer、普通 layer、batch=1、多 token、多卡 EP。

### 3.2 MoE Dispatch / Align

#### SGLang 相关文件

```text
python/sglang/srt/layers/moe/fused_moe_triton/moe_align_block_size.py
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe.py
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe/moe_align_block_size.mu
sgl-kernel/csrc_musa/moe/moe_align_kernel.mu
```

#### SGLang 调用逻辑

```text
moe_align_block_size(topk_ids, block_size, num_experts)
  -> allocate sorted_token_ids
  -> allocate expert_ids
  -> allocate num_tokens_post_pad
  -> sgl_moe_align_block_size(...)
  -> MUSA JIT: moe_align_block_size.mu
```

MUSA 版本按 token 数选择：

```text
small/default path
chunked_direct path
large_sort path
```

输出含义：

```text
sorted_token_ids: 按 expert 排列后的 token assignment
expert_ids: 每个 GEMM block 对应的 expert
num_tokens_post_pad: padding 后 assignment 数
cumsum_buffer: expert assignment prefix sum
```

#### xLLM 当前对应点

```text
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
tools/fp4_moe_ops/fp4_moe_ops.mu
```

xLLM 当前在 `DeepseekV4MoEImpl::forward_with_selected_experts` 中会基于 `topk_ids/topk_weights` 构造 expert assignment，并在 grouped FP4 路径中使用：

```text
assignment_indices
expert_counts
expert_offsets
local_expert_ids
```

#### 接入差异

SGLang 的 align 输出服务于 grouped GEMM：

```text
sorted_token_ids + expert_ids + problem_sizes
```

xLLM 当前 grouped FP4 ABI 更偏：

```text
assignment_indices + expert_counts + expert_offsets + local_expert_ids
```

两者不是完全相同，但可互相转换。

#### 接入建议

优先级：**P0**

建议新增 xLLM MUSA align kernel：

```text
kernel::deepseek_v4_moe_align_assignments
```

输出两套 metadata：

1. 保持当前 xLLM `fp4_grouped_moe` 需要的：

```text
assignment_indices
expert_counts
expert_offsets
```

2. 为后续 SGLang/MUTLASS grouped GEMM 准备：

```text
sorted_token_ids
expert_ids
num_tokens_post_pad
problem_sizes1
problem_sizes2
input_permutation
output_permutation
```

这样可以先替换 dispatch/align，不立刻替换 GEMM。

验证：

- 对拍当前 C++/torch assignment 生成结果。
- 检查每个 expert token count。
- 检查 padding 后 block 对齐。
- 覆盖 `topk=1/8`、empty expert、全部 token 命中同一 expert、多卡 local expert。

### 3.3 MoE Combine / Sum Reduce

#### SGLang 相关文件

```text
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe.py
python/sglang/srt/hardware_backend/musa/jit_kernel/csrc/moe/moe_sum_reduce.mu
sgl-kernel/csrc_musa/moe/moe_sum_reduce.mu
```

#### SGLang 调用逻辑

```text
moe_sum_reduce(input_tensor, output_tensor, routed_scaling_factor)
  -> sgl_musa_moe_sum_reduce(...)
```

用于把 topk expert 输出合并回 token 输出。

#### xLLM 当前对应点

```text
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
tools/fp4_moe_ops/fp4_moe_ops.mu
```

xLLM 当前 combine 可能出现在两层：

- fallback path：按 expert 输出后手动加权累加。
- grouped FP4 path：`fp4_grouped_moe` 内部完成 topk reduce。

#### 接入差异

SGLang 常见形态是：

```text
[T, topk, H] -> [T, H]
```

xLLM 当前部分路径直接输出 `[T, H]`，不一定保留 `[T, topk, H]` 中间结果。

#### 接入建议

优先级：**P0/P1**

如果后续 GEMM 采用 SGLang/MUTLASS 风格，建议显式保留：

```text
expert_output: [T * topk, H]
topk_weights: [T, topk]
output_permutation/c_map
```

然后接入：

```text
kernel::deepseek_v4_moe_sum_reduce
```

如果继续保持 `fp4_grouped_moe` 内部 reduce，则只参考 SGLang `moe_sum_reduce.mu` 的实现方式，把内部 reduce kernel 替换掉。

### 3.4 FP8 Blockwise Grouped MoE GEMM

#### SGLang 相关文件

```text
python/sglang/srt/layers/moe/cutlass_moe.py
sgl-kernel/python/sgl_kernel/moe.py
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/moe/fp8_blockwise_moe_kernel.mu
sgl-kernel/csrc_musa/gemm/fp8_blockwise_gemm_kernel.mu
```

#### SGLang 调用逻辑

主入口：

```text
cutlass_fused_experts_fp8(...)
```

执行链：

```text
prepare_moe_input
  -> per-token group quant FP8
  -> shuffle_rows
  -> fp8_blockwise_scaled_grouped_mm  # W13
  -> silu_and_mul
  -> per-token group quant FP8
  -> fp8_blockwise_scaled_grouped_mm  # W2
  -> apply_shuffle_mul_sum
```

底层 op：

```text
torch.ops.sgl_kernel.fp8_blockwise_scaled_grouped_mm
```

MUSA 注册：

```text
common_extension.cc
  -> fp8_blockwise_scaled_grouped_mm
  -> csrc_musa/moe/fp8_blockwise_moe_kernel.mu
```

#### xLLM 当前对应点

```text
xllm/core/kernels/cuda/moe_fp8_blockwise_grouped_gemm.cpp
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/layers/common/linear.cpp
```

当前 xLLM DeepSeek-V4-Flash 的 FP4 path 已经有：

```text
kernel::moe_fp4_grouped_gemm
try_mate_mutlass_fp4_moe
tools/fp4_moe_ops/fp4_grouped_moe
```

#### 接入差异

SGLang FP8 grouped GEMM 要求：

```text
A: FP8 activation
B: FP8 weight
scales_a/scales_b: blockwise scales
problem_sizes/expert_offsets/strides/ptrs
```

xLLM DeepSeek-V4-Flash 当前权重是 FP4 packed + E8M0 scale 风格，不能直接当作 SGLang FP8 weight 使用。

可行路径有两种：

1. **FP4 -> FP8 临时转换后复用 FP8 grouped GEMM**
   - 实现成本较低。
   - 有额外转换开销。
   - 适合先验证性能上限和精度。

2. **直接实现 FP4/W4A8 grouped GEMM**
   - 性能上限更高。
   - 需要处理 xLLM FP4 packed layout 和 scale ABI。
   - 实现成本更高。

#### 接入建议

优先级：**P1**

建议先做 FP8 path：

```text
DeepseekV4MoEImpl::forward_with_selected_experts
  -> gate/topk
  -> align/prepare problem sizes
  -> FP4 weights preformat/cache成 FP8 或 W4A8-compatible
  -> kernel::deepseek_v4_fp8_grouped_moe
  -> fallback: kernel::moe_fp4_grouped_gemm / torch fallback
```

新增 env：

```text
XLLM_DSV4_MUSA_GROUPED_FP8_GEMM=1
XLLM_DSV4_MUSA_GROUPED_FP8_GEMM_STRICT=0
```

验证：

- 单层 MoE fused vs fallback。
- 整模型 accuracy smoke。
- 长上下文检索。
- 真实路由、大 token、多 expert、多卡。
- 性能对比：prefill/decode token latency、MoE layer latency。

### 3.5 W4A8 / FP4 Grouped GEMM

#### SGLang 相关文件

```text
python/sglang/srt/layers/moe/cutlass_w4a8_moe.py
sgl-kernel/python/sgl_kernel/cutlass_moe.py
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/moe/cutlass_moe/w4a8/scaled_mm_entry.mu
sgl-kernel/csrc_musa/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.mu
sgl-kernel/csrc_musa/moe/cutlass_moe/w4a8/w4a8_moe_data.mu
```

#### SGLang 调用逻辑

Python 层叫 `cutlass_w4a8_moe`：

```text
cutlass_w4a8_moe(...)
  -> pre_reorder_for_cutlass_moe
  -> get_cutlass_w4a8_moe_mm_data
  -> cutlass_w4a8_moe_mm  # W13
  -> silu + tensorwise quant
  -> cutlass_w4a8_moe_mm  # W2
  -> post_reorder_for_cutlass_moe
```

但 MUSA 注册名不是 `cutlass_w4a8_moe_mm`，而是：

```text
get_mutlass_w4a8_moe_mm_data
mutlass_w4a8_moe_mm
```

MUSA 底层：

```text
scaled_mm_entry.mu
  -> mutlass_w4a8_moe_mm_sm90
  -> w4a8_grouped_mm_c3x.mu
```

#### xLLM 当前对应点

```text
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
tools/fp4_moe_ops/fp4_moe_ops.mu
xllm/core/layers/musa/deepseek_v4_moe.cpp
```

xLLM 当前 FP4 ABI 关键字段：

```text
input: [T, H]
topk_weights: [T, topk]
local_expert_ids: [T, topk]
w13_packed: [E, 2I, H/2]
w13_scale: [E, 2I, H/32]
w2_packed: [E, H, I/2]
w2_scale: [E, H, I/32]
assignment_indices: [T * topk]
expert_counts: [E]
expert_offsets: [E + 1]
out: [T, H]
```

#### 接入差异

SGLang W4A8 layout：

```text
w1_q: [E, N * 2, K / 2]
w2_q: [E, K, N / 2]
w1_scale: [E, K / 512, N * 8]
w2_scale: [E, N / 512, K * 4]
activation: FP8
```

xLLM DeepSeek-V4 FP4 layout：

```text
w13_packed: [E, 2I, H / 2]
w13_scale: [E, 2I, H / 32]
w2_packed: [E, H, I / 2]
w2_scale: [E, H, I / 32]
scale dtype: E8M0 one-byte scale
```

主要差异：

- scale layout 不同。
- SGLang W4A8 更接近 W4A8 cutlass/mutlass ABI，xLLM 是 DeepSeek-V4 FP4/E8M0 权重格式。
- 直接调用 SGLang `mutlass_w4a8_moe_mm` 前，需要 preformat。
- Python wrapper 名字和 MUSA op 名字不一致，不能直接照搬 `cutlass_*` 命名。

#### 接入建议

优先级：**P2**

推荐路线：

```text
阶段 1: 离线/加载时 preformat
  xLLM FP4 packed + E8M0 scale
    -> SGLang/MUTLASS W4A8-compatible weight layout
    -> 缓存到 DeepseekV4MoEImpl

阶段 2: runtime align
  topk_ids
    -> expert_offsets / problem_sizes / permutation

阶段 3: 两次 mutlass_w4a8_moe_mm
  gate_up GEMM
    -> silu_and_mul + activation quant
    -> down GEMM
    -> combine
```

建议新增接口：

```text
kernel::deepseek_v4_prepare_mutlass_w4a8_moe
kernel::deepseek_v4_mutlass_w4a8_moe
```

建议 env：

```text
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=sglang_mutlass_w4a8
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_STRICT=0
```

验证重点：

- preformat 后权重 dequant 对拍原 FP4 unpack。
- W13 单 GEMM 对拍。
- W2 单 GEMM 对拍。
- 完整 MoE 对拍。
- `T=1` decode、`T>64` prefill、真实 topk 路由。

### 3.6 KV Cache Transfer / Layout

#### SGLang 相关文件

```text
sgl-kernel/python/sgl_kernel/kvcacheio.py
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/kvcacheio/transfer.mu
python/sglang/srt/mem_cache/memory_pool_host.py
```

#### SGLang 调用逻辑

普通 K/V：

```text
transfer_kv_per_layer
transfer_kv_per_layer_pf_lf
transfer_kv_per_layer_ph_lf
transfer_kv_all_layer
transfer_kv_direct
```

MLA compressed KV：

```text
transfer_kv_per_layer_mla
transfer_kv_per_layer_mla_pf_lf
transfer_kv_all_layer_mla
transfer_kv_all_layer_mla_lf_pf
```

底层 kernel 核心：

```text
src_indices / dst_indices
  -> page id 映射
  -> warp 粒度 transfer_item_warp
  -> 支持 layer_first / page_first / page_head / MLA
```

#### xLLM 当前对应点

```text
xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/framework/kv_cache/deepseek_v4_kv_cache_impl.cpp
xllm/core/framework/kv_cache/deepseek_v4_cache_policy.h
xllm/core/framework/kv_cache_transfer/*.cpp
```

xLLM 当前已有：

```text
kernel::deepseek_v4_gather_cache
kernel::deepseek_v4_scatter_cache
```

#### 接入差异

SGLang transfer：

- 主要做 page-level cache copy。
- 输入是 `src_indices/dst_indices`。
- 支持 host/device cache 或不同 layout 之间搬运。

xLLM DeepSeek-V4 attention：

- decode 时需要基于 `block_table/slot` 读取 compressed KV。
- 当前 gather/scatter 更贴近 attention 读写。
- xLLM cache 和 scheduler 强绑定 `block_size/slot_mapping`。

#### 接入建议

优先级：**P3**

不要直接替换 attention 的 gather cache。建议先把 SGLang transfer 思路接到 xLLM 的 cache transfer/layout 层：

```text
framework/kv_cache_transfer
  -> deepseek_v4_compressed_cache_transfer
  -> kernel::deepseek_v4_transfer_compressed_kv
```

再逐步替换 attention decode 中的 gather/scatter：

```text
slot/block table
  -> page-level compressed KV layout
  -> fused attention/DSA 直接按 page_table 读取
```

验证：

- 单 layer cache copy。
- all layer cache copy。
- layer_first/page_first layout。
- block table、slot mapping、window、sink 组合。
- 长上下文检索。

### 3.7 MLA Decode / Attention

#### SGLang 相关文件

```text
python/sglang/srt/layers/attention/cutlass_mla_backend.py
sgl-kernel/python/sgl_kernel/attention.py
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/attention/cutlass_mla_kernel.mu
```

#### SGLang 调用逻辑

```text
CutlassMLABackend.init_forward_metadata
  -> create_flashmla_kv_indices_triton
  -> cutlass_mla_get_workspace_size
  -> workspace + block_kv_indices

CutlassMLABackend.forward_decode
  -> set_mla_kv_buffer
  -> q_nope/q_pe reshape
  -> k_cache.view(-1, PAGE_SIZE, kv_cache_dim)
  -> cutlass_mla_decode(...)
```

Python ABI：

```text
cutlass_mla_decode(
  q_nope,                  // [B, H, 512]
  q_pe,                    // [B, H, 64]
  kv_c_and_k_pe_cache,     // [num_pages, PAGE_SIZE, 512 + 64]
  seq_lens,                // int32 [B]
  page_table,              // int32 [B, num_pages_per_seq]
  workspace,
  sm_scale,
  num_kv_splits
)
```

#### xLLM 当前对应点

```text
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu
xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu
tests/core/kernels/cuda/deepseek_v4_paged_attention_decode_test.cpp
```

xLLM 当前已有：

```text
kernel::deepseek_v4_dense_attention_decode
kernel::deepseek_v4_paged_attention_decode
kernel::deepseek_v4_gather_cache
```

#### 接入差异

SGLang `mutlass_mla_decode`：

- ABI 清晰，适合参考。
- 当前 MUSA 实现中检查 `sm_version == 100`。
- 更偏 SM100/CUTLASS/MUTLASS MLA。
- 不一定适合当前 MUSA MP31。

xLLM 当前 DeepSeek-V4：

- compressed KV cache layout 已接入当前 attention fallback/custom kernel。
- paged decode 已有 xLLM 自定义 kernel。
- 需要解决的是 MP31 上的 fused MLA/DSA，而不是简单替换成 SM100 kernel。

#### 接入建议

优先级：**P4**

不要直接把 SGLang `cutlass_mla_kernel.mu` 作为默认 decode kernel。建议：

1. 先按 SGLang ABI 梳理 xLLM compressed KV：

```text
xLLM ckv/kpe/cache/block_table/kv_len
  -> [num_pages, PAGE_SIZE, 576] + page_table + seq_lens
```

2. 如果能映射，再接 Mate MP31 FlashMLA。
3. 如果不能映射，先实现 DSA gather/index kernel。
4. SGLang `mutlass_mla_decode` 只作为 ABI 和 metadata 构造参考。

### 3.8 Sparse Attention / DSA

#### SGLang 相关文件

```text
sgl-kernel/python/sgl_kernel/sparse_flash_attn.py
sgl-kernel/csrc_musa/common_extension.cc
sgl-kernel/csrc_musa/attention/vertical_slash_index.mu
sgl-kernel/csrc_musa/attention/merge_attn_states.mu
```

#### SGLang 调用逻辑

```text
convert_vertical_slash_indexes(...)
  -> block_count
  -> block_offset
  -> column_count
  -> column_index

sparse_attn_func(...)
  -> torch.ops.sgl_kernel.fwd_sparse
```

#### xLLM 当前对应点

```text
xllm/core/layers/common/dsa_metadata_builder.cpp
xllm/core/layers/common/dsa_metadata_builder.h
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/layers/mlu/deepseek_v4/deepseek_v4_indexer.cpp
xllm/core/layers/npu_torch/deepseek_sparse_attention.cpp
```

#### 接入差异

SGLang sparse attention 是 vertical/slash sparse pattern。

xLLM DeepSeek-V4 DSA/compressed attention 更依赖：

```text
compressed KV
swa/window
c4/c128 compressed cache
sink
block table
slot mapping
```

二者 metadata 不同，不能直接替换。

#### 接入建议

优先级：**P4**

可参考 SGLang 的 metadata 转换方式，但先做 xLLM 自己的 DSA index/gather：

```text
dsa_metadata_builder
  -> compressed cache index
  -> DSA gather/index kernel
  -> fused sparse/MLA attention
```

验证：

- block table。
- compressed KV。
- sink。
- window。
- 长上下文检索。

### 3.9 Elementwise / Norm / Activation / Copy

#### SGLang 相关文件

```text
sgl-kernel/csrc_musa/elementwise/activation.mu
sgl-kernel/csrc_musa/elementwise/fused_add_rms_norm_kernel.mu
sgl-kernel/csrc_musa/elementwise/copy.mu
sgl-kernel/csrc_musa/common_extension.cc
```

#### 可参考算子

```text
silu_and_mul
gelu_and_mul
rmsnorm
fused_add_rmsnorm
copy_to_gpu_no_ce
concat_mla_k
concat_mla_absorb_q
```

#### xLLM 当前对应点

```text
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/kernels/cuda/activation.cu
xllm/core/kernels/ops_api.cpp
```

#### 接入建议

优先级：**P5**

这类算子单点收益通常不如 MoE GEMM 和 attention decode，但能减少 fallback 和同步。建议在 P0-P4 稳定后逐步替换：

```text
swiglu -> silu_and_mul kernel
hc_pre/hc_post -> fused add/rmsnorm
cache copy -> copy_to_gpu_no_ce 或自定义 no-ce copy
```

## 4. xLLM 侧建议实现路径

### 4.1 新增 SGLang MUSA kernel 适配层

建议新增目录：

```text
xllm/core/kernels/cuda/sglang_musa/
```

或如果不想新增目录，也可以继续放在：

```text
xllm/core/kernels/cuda/
```

建议按模块拆：

```text
sglang_musa_moe_topk.cu/.mu
sglang_musa_moe_align.cu/.mu
sglang_musa_moe_sum_reduce.cu/.mu
sglang_musa_fp8_grouped_gemm.cu/.mu
sglang_musa_w4a8_grouped_gemm.cu/.mu
sglang_musa_kvcache_transfer.cu/.mu
```

每个模块都提供 xLLM 风格 C++ wrapper：

```cpp
namespace xllm::kernel {

std::tuple<torch::Tensor, torch::Tensor>
deepseek_v4_grouped_topk(const DeepseekV4GroupedTopKParams& params);

DeepseekV4MoeAlignOutput
deepseek_v4_moe_align(const DeepseekV4MoeAlignParams& params);

torch::Tensor
deepseek_v4_fp8_grouped_moe(const DeepseekV4Fp8GroupedMoeParams& params);

}
```

### 4.2 xLLM layer 接入点

Gate：

```text
xllm/core/layers/musa/deepseek_v4_gate.cpp
  -> DeepseekV4GateImpl::select_experts_fused_topk
  -> kernel::deepseek_v4_grouped_topk
```

MoE dispatch/GEMM/combine：

```text
xllm/core/layers/musa/deepseek_v4_moe.cpp
  -> DeepseekV4MoEImpl::forward_with_selected_experts
  -> kernel::deepseek_v4_moe_align
  -> kernel::deepseek_v4_fp8_grouped_moe 或 kernel::deepseek_v4_mutlass_w4a8_moe
  -> fallback: apply_expert / moe_fp4_grouped_gemm
```

Attention / KV：

```text
xllm/core/layers/musa/deepseek_v4_attention.cpp
  -> gather_cache / scatter_cache
  -> dense_attention / paged decode
  -> kernel::deepseek_v4_transfer_compressed_kv
  -> future: Mate MP31 FlashMLA / fused DSA
```

Linear / FP8：

```text
xllm/core/layers/common/linear.cpp
  -> MUSA dynamic FP8/E8M0 materialize
  -> future: sgl_per_token_group_quant_8bit / fp8_scaled_mm / fp8_blockwise_scaled_mm
```

### 4.3 Env 开关建议

所有新路径必须有 env gate 和 fallback：

```text
XLLM_DSV4_MUSA_SGLANG_TOPK=1
XLLM_DSV4_MUSA_SGLANG_MOE_ALIGN=1
XLLM_DSV4_MUSA_SGLANG_MOE_SUM_REDUCE=1
XLLM_DSV4_MUSA_GROUPED_FP8_GEMM=1
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=sglang_mutlass_w4a8
XLLM_DSV4_MUSA_SGLANG_KVCACHE_TRANSFER=1
XLLM_DSV4_MUSA_SGLANG_STRICT=0
```

规则：

- `STRICT=0`：失败时自动 fallback 当前稳定路径。
- `STRICT=1`：失败直接报错，用于调试和 CI。

## 5. 推荐优先级

### P0：TopK + Align + Sum Reduce

原因：

- 接口相对独立。
- 对 MoE dispatch overhead 影响明显。
- 可单独对拍，不需要先改 GEMM。
- SGLang MUSA JIT 已经有比较完整的实现。

接入目标：

```text
DeepseekV4GateImpl::select_experts_fused_topk
DeepseekV4MoEImpl::forward_with_selected_experts metadata 生成
```

### P1：FP8 Blockwise Grouped MoE GEMM

原因：

- 比直接 FP4 tensor-core 化更容易先跑通。
- SGLang 已有完整 W13/W2 + quant + combine 组织方式。
- 可作为 FP4 -> FP8 主优化路径的性能验证。

接入目标：

```text
kernel::deepseek_v4_fp8_grouped_moe
```

### P2：W4A8 / FP4 Grouped GEMM Tensor-Core 化

原因：

- 理论上收益最大。
- 但 xLLM DeepSeek-V4 FP4/E8M0 layout 与 SGLang W4A8 layout 不同。
- 需要 preformat 和 scale layout 转换。

接入目标：

```text
kernel::deepseek_v4_prepare_mutlass_w4a8_moe
kernel::deepseek_v4_mutlass_w4a8_moe
```

### P3：KV Cache Transfer / Layout

原因：

- 对长上下文、多机/多卡和 cache migration 有价值。
- 可以参考 SGLang page-level transfer 设计。
- 但不能直接替换 attention gather/scatter。

接入目标：

```text
kernel::deepseek_v4_transfer_compressed_kv
framework/kv_cache_transfer DeepSeek-V4 compressed cache path
```

### P4：MLA Decode / DSA / Sparse Attention

原因：

- 收益高，但 ABI/layout 风险最大。
- SGLang `mutlass_mla_decode` 当前偏 SM100，不适合直接作为 MP31 默认路径。
- DSA metadata 与 SGLang vertical/slash sparse attention 不完全一致。

接入目标：

```text
先做 ABI mapping / DSA gather-index
再接 Mate MP31 FlashMLA 或自研 fused DSA
```

### P5：Elementwise Cleanup

原因：

- 单点收益较小。
- 适合在主路径稳定后减少 fallback 和同步。

接入目标：

```text
silu_and_mul
fused_add_rmsnorm
copy_to_gpu_no_ce
concat_mla_k
```

## 6. 验证方案

每个算子替换后必须按以下顺序验证。

### 6.1 单算子对拍

Gate/topk：

```text
fused topk vs native topk
检查 topk_ids/topk_weights
```

Align：

```text
SGLang align output vs xLLM 当前 assignment/expert_counts/expert_offsets
```

MoE GEMM：

```text
W13 单独对拍
SwiGLU 对拍
W2 单独对拍
完整 MoE output 对拍
```

KV cache：

```text
copy/gather/scatter 后 cache tensor 对拍
block table / slot mapping / window / sink 覆盖
```

Attention/DSA：

```text
短上下文 decode 对拍
长上下文检索对拍
fused vs fallback 输出对拍
```

### 6.2 xLLM 固定 smoke

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

RESULT_DIR="log/current_baseline_accuracy_smoke_$(date +%Y%m%d_%H%M%S)" \
MUSA_VISIBLE_DEVICES=2,5,6,7 \
ACCURACY_SUITE=smoke \
bash deepseek_v4_flash_accuracy_smoke.sh --fused-only
```

期望：

```text
ACCURACY_SMOKE: PASS
```

### 6.3 Kernel 单测

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

export LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_paged_attention_decode_test
```

新增算子后应补充：

```text
deepseek_v4_moe_topk_test
deepseek_v4_moe_align_test
deepseek_v4_fp8_grouped_moe_test
deepseek_v4_mutlass_w4a8_moe_test
deepseek_v4_kvcache_transfer_test
```

## 7. 需要避免的问题

1. 不要把 SGLang CUDA 命名的 Python wrapper 直接当成 MUSA 默认路径。  
   例如 `cutlass_w4a8_moe.py` 是上层组织逻辑；MUSA extension 真实导出是 `mutlass_w4a8_moe_mm`。

2. 不要直接复用 SGLang `mutlass_mla_decode` 作为 xLLM MP31 默认 attention。  
   该实现当前检查 SM100，更多是 ABI 参考。

3. 不要直接把 SGLang W4A8 权重 ABI 套到 xLLM DeepSeek-V4 FP4 权重。  
   必须先处理 packed layout 和 E8M0 scale layout。

4. 不要一次替换 gate、align、GEMM、combine、attention。  
   每次只替换一个阶段，保证 fallback 可用。

5. 不要跳过长上下文验证。  
   DeepSeek-V4 的精度问题通常会在长上下文、compressed KV、block table、window/sink 组合场景暴露。

## 8. 建议落地顺序

第一阶段：

```text
1. port topk_gating.mu 到 xLLM
2. port moe_align_block_size.mu 到 xLLM
3. port moe_sum_reduce.mu 到 xLLM
4. 完成 gate/align/combine fused vs fallback 对拍
```

第二阶段：

```text
1. 接 FP8 blockwise grouped GEMM
2. 跑 W13/W2/完整 MoE 对拍
3. 跑 accuracy smoke 和长上下文
4. 对比性能收益
```

第三阶段：

```text
1. 做 xLLM FP4/E8M0 -> SGLang/MUTLASS W4A8 preformat
2. 接 mutlass_w4a8_moe_mm
3. 替换 FP4 grouped GEMM correctness-first 路径
4. 多卡真实路由验证
```

第四阶段：

```text
1. 参考 SGLang kvcacheio/transfer.mu 做 compressed KV transfer/layout
2. 梳理 xLLM compressed KV 到 MLA ABI 的 mapping
3. 决定接 Mate MP31 FlashMLA 还是先写 DSA gather/index
```

最终目标：

```text
DeepSeek-V4-Flash MUSA:
  gate/topk: fused
  dispatch/align: fused
  MoE GEMM: FP8 或 FP4/W4A8 tensor-core grouped GEMM
  combine: fused
  KV cache transfer/layout: fused
  decode attention: Mate MP31 FlashMLA 或 xLLM fused DSA/MLA
  prefill attention: 最后优化
```

