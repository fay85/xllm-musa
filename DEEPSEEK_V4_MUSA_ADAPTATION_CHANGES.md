# DeepSeek-V4-Flash MUSA 适配改动说明

本文档说明 `/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa` 在适配 DeepSeek-V4-Flash 过程中，xLLM 侧主要修改了哪些文件、支持了哪些功能，以及这些能力是如何支持的。

当前结论：

- DeepSeek-V4-Flash 已经接入 xLLM 的 MUSA 路径，可以完成模型注册、权重加载、多卡启动、请求推理和基础 accuracy smoke。
- 最初跑通版本的核心策略是：模型结构沿用 xLLM 已有 DeepSeek-V4/NPU/MLU 设计，MUSA 侧新增 `attention/gate/moe` layer，用 torch fallback 和少量自实现 MUSA kernel 先接住完整执行链路。
- 后续已经补充部分 MUSA custom kernel 和实验优化路径，包括 KV cache gather/scatter、dense/paged decode attention、FP4 unpack、FP4 grouped MoE、gate topk、MoE combine 等。
- 当前不是所有关键算子都已经是最优实现。Attention/DSA/部分 MoE GEMM 仍需要继续向 SGLang/Mate 的高性能 fused kernel 对齐。

## 1. 适配范围总览

DeepSeek-V4-Flash 适配主要覆盖以下层面：

| 模块 | 主要文件 | 支持能力 | 实现来源/方式 |
| --- | --- | --- | --- |
| 模型注册与参数 | `xllm/models/models.h`, `xllm/models/llm/deepseek_v4.h` | 注册 `deepseek_v4`，读取 DeepSeek-V4 参数，处理 PAD/EOS/stop token | 基于 xLLM 新版 DeepSeek-V4 模型文件，MUSA 下跳过 NPU/MLU 专用 metadata kernel |
| 构建系统 | `xllm/CMakeLists.txt`, `xllm/core/layers/CMakeLists.txt`, `xllm/core/layers/musa/CMakeLists.txt` | MUSA 编译 DeepSeek-V4 decoder/layer，链接 MUSA layer library | 按 xLLM 原有 CMake 风格新增 MUSA 分支 |
| Decoder layer | `xllm/core/layers/deepseek_v4_decoder_layer.cpp/.h` | DeepSeek-V4 layer 执行链路切到 MUSA attention/gate/moe | 复用 DeepSeek-V4 decoder 结构，MUSA 下替换 NPU layer 实现 |
| Attention | `xllm/core/layers/musa/deepseek_v4_attention.cpp/.h` | Q/KV/O projection、RoPE、compressed KV、SWA、attention sink、prefill/decode fallback | MUSA 自实现 layer，结构参考 DeepSeek-V4 原模型逻辑，计算先用 torch fallback，后续接入自定义 kernel |
| Gate/TopK | `xllm/core/layers/musa/deepseek_v4_gate.cpp/.h`, `xllm/core/kernels/cuda/moe/moe_gating_top_k_hash.cu` | gate 权重加载、router score、top-k expert 选择、hash route | 最初 torch/native fallback，后续补 MUSA fused topk/hash route |
| MoE | `xllm/core/layers/musa/deepseek_v4_moe.cpp/.h` | shared expert、routed expert、EP 切分、FP4 expert 权重加载和执行 | MUSA 自实现 layer；最初按 expert fallback，后续接入 FP4 grouped GEMM 和 Mate 实验路径 |
| FP8/E8M0 linear | `xllm/core/layers/common/linear.cpp/.h`, `xllm/core/framework/state_dict/state_dict.cpp` | 加载 FP8/E8M0 scale，MUSA 下 materialize/dequant 后参与 matmul | xLLM linear 层扩展，MUSA fallback 自实现 dequant/materialize |
| KV cache | `xllm/core/framework/kv_cache/deepseek_v4_*`, `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu` | DeepSeek-V4 compressed KV cache，cache gather/scatter | 框架侧沿用 DeepSeek-V4 cache 设计，MUSA 侧新增 gather/scatter kernel |
| DSA metadata | `xllm/core/layers/common/dsa_metadata_builder.cpp/.h` | seq len、query len、block table、SWA group metadata 对齐 | 基于 xLLM DSA metadata builder 修改，兼容 MUSA fallback 需要 |
| HC pre/post | `xllm/core/kernels/ops_api.cpp`, `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu` | high-compression residual mixing 的 pre/post/comb | 最初 torch fallback，后续增加 MUSA combine kernel |
| Sampler | `xllm/core/framework/sampling/sampler.cpp` | 抑制 DeepSeek-V4 BOS token 异常生成 | xLLM sampler 中新增 DeepSeek-V4 专用保护 |
| 多卡/worker | `xllm/core/distributed_runtime/*`, `run_xllm_musa.sh` | dp/ep/cp 参数传递，多卡 `spawn_worker` 启动 | 在 xLLM 分布式框架上补参数透传和启动脚本 |
| 验证工具 | `deepseek_v4_flash_accuracy_smoke.sh`, `tools/deepseek_v4_flash_accuracy_cases.py`, `tests/core/kernels/cuda/*` | 固定 smoke、长上下文检索、kernel 单测 | 新增测试脚本和 C++ kernel test |

## 2. 模型注册、参数与配置

### 2.1 `xllm/models/models.h`

支持内容：

- 在模型注册入口包含 `llm/deepseek_v4.h` 和 `llm/deepseek_v4_mtp.h`。
- 在 `USE_MUSA` 路径下显式包含 `llm/deepseek_v4.h`，保证 MUSA 编译时 DeepSeek-V4 model class 被注册。

实现方式：

- 按 xLLM 原有模型注册机制接入，不是单独写一个 MUSA-only 模型注册器。
- 适配方式接近新版 xLLM 已有 DeepSeek-V4 支持，把模型暴露给统一 registry。

### 2.2 `xllm/models/llm/deepseek_v4.h`

支持内容：

- 读取 DeepSeek-V4 config 中的核心参数：
  - hidden size、layer 数、attention head、LoRA rank、compress ratio、window size、index head/topk、MoE expert 数、activated expert 数等。
- 注册：
  - `REGISTER_CAUSAL_MODEL(deepseek_v4, DeepseekV4ForCausalLM)`
  - `REGISTER_MODEL_ARGS(deepseek_v4, ...)`
- 支持 `pad_token_id` 缺省时回退到 `eos_token_id`。
- stop token 只使用 EOS/PAD，不再把 BOS 当作 stop token。
- MUSA 路径下跳过 NPU/MLU 专用 sparse attention / quant-lightning metadata kernel。

实现方式：

- 模型结构和参数解析主要来自 xLLM 已有 DeepSeek-V4 实现。
- MUSA 适配是条件编译和 runtime 分支：
  - NPU/MLU 可以继续走其 metadata/custom op。
  - MUSA 不走这些专用 kernel，而是使用 MUSA layer 的 fallback/cache/attention 逻辑。

为什么这样做：

- DeepSeek-V4 的 NPU/MLU sparse metadata kernel 不能直接在 MUSA 上运行。
- 先保留模型结构一致性，再让 MUSA layer 自己完成 attention、compressed cache 和 MoE 计算，是最小风险的跑通路径。

## 3. 构建系统

### 3.1 `xllm/core/layers/CMakeLists.txt`

支持内容：

- `USE_MUSA` 或 `XLLM_TORCH_MUSA` 下编译 `deepseek_v4_decoder_layer.cpp/.h`。
- CUDA + torch_musa 兼容构建时进入 `xllm/core/layers/musa`。
- 链接 `deepseek_v4_musa_layers`。

实现方式：

- 按 xLLM 已有 backend 分支增加 MUSA 条件。
- 没有把 NPU layer 直接编入 MUSA，而是新增 MUSA layer library。

### 3.2 `xllm/core/layers/musa/CMakeLists.txt`

支持内容：

- 新增 `deepseek_v4_musa_layers`：
  - `deepseek_v4_attention.cpp/.h`
  - `deepseek_v4_gate.cpp/.h`
  - `deepseek_v4_moe.cpp/.h`

实现方式：

- 采用独立 library，避免影响原有 Qwen MUSA layer。
- 让 DeepSeek-V4 的 MUSA layer 和普通 MUSA layer 可以分开维护。

### 3.3 `xllm/CMakeLists.txt`

支持内容：

- 当 `spawn_worker` target 存在时，让主 `xllm` target 依赖 `spawn_worker`。

实现方式：

- 解决只编译主 binary 时多进程 worker 缺失的问题。
- 这是 DeepSeek-V4 多卡运行需要的工程化补丁。

## 4. Decoder Layer 调度

### 4.1 `xllm/core/layers/deepseek_v4_decoder_layer.cpp/.h`

支持内容：

- DeepSeek-V4 layer 在 MUSA 下使用：
  - `musa/deepseek_v4_attention.h`
  - `musa/deepseek_v4_gate.h`
  - `musa/deepseek_v4_moe.h`
- 保留 DeepSeek-V4 原始执行结构：
  - `hc_pre`
  - RMSNorm
  - attention
  - `hc_post`
  - `hc_pre`
  - RMSNorm
  - gate
  - MoE
  - `hc_post`
- 增加 MUSA stage trace/sync：
  - `XLLM_DSV4_MUSA_TRACE`
  - `XLLM_DSV4_MUSA_SYNC_LAYER_STAGES`
  - `XLLM_DSV4_MUSA_TRACE_LAYER_STAGES`
  - `XLLM_DSV4_MUSA_SYNC_TRACE`

实现方式：

- 结构上参考/复用 DeepSeek-V4 NPU/MLU decoder layer 的模块拆分。
- MUSA 下不是调用 NPU layer，而是在同一 decoder 框架里替换为 MUSA attention/gate/moe。
- 同步和 trace 是 MUSA debug 稳定性需要，主要用于定位多卡 stage hang、rank 未进入 executor、attention sync timeout 等问题。

推理主链路：

```text
DeepseekV4ModelImpl::forward
  -> DeepseekV4DecoderLayerImpl::forward
       -> kernel::hc_pre
       -> input_layernorm
       -> DSAttentionImpl::forward
       -> kernel::hc_post
       -> kernel::hc_pre
       -> post_attention_layernorm
       -> DeepseekV4GateImpl::forward
       -> DeepseekV4MoEImpl::forward_with_selected_experts
       -> kernel::hc_post
```

## 5. Attention 适配

### 5.1 `xllm/core/layers/musa/deepseek_v4_attention.cpp/.h`

核心类和函数：

- `DSAttentionImpl`
- `DSAttentionImpl::forward`
- `DSAttentionImpl::dense_attention`
- `DSAttentionImpl::paged_dense_attention`
- `DSAttentionImpl::gather_cache`
- `DSAttentionImpl::compress_prefill_sequence`
- `DSAttentionImpl::compress_decode_step`

支持内容：

- Q projection：
  - `q_a_proj`
  - `q_b_proj`
  - `q_layernorm`
- KV projection：
  - `kv_proj`
  - `kv_layernorm`
- Output projection：
  - `o_a_proj`
  - `o_b_proj`
- Compressor：
  - `compressor_wkv`
  - `compressor_wgate`
  - `compressor_norm`
  - compressor hidden/state history
- RoPE：
  - 普通 q/k RoPE
  - c4/c128 compressed KV 的 RoPE 位置处理
- DeepSeek-V4 compressed KV：
  - ratio 4
  - ratio 128
- Sliding window attention。
- Attention sink。
- Prefill full-KV mask 修复。
- Decode dense attention。
- Paged decode attention。
- KV cache gather/scatter。
- output projection chunk，降低峰值显存。

实现方式：

- 最初版本：MUSA 自实现 layer + torch fallback 计算。
  - attention score、mask、softmax、context 聚合主要通过 torch tensor op 实现。
  - 这样能尽快保证语义正确和端到端跑通。
- 后续增强：在 fallback 外逐步接入 MUSA custom kernel：
  - `deepseek_v4_dense_attention_decode`
  - `deepseek_v4_paged_attention_decode`
  - `deepseek_v4_gather_cache`
  - `deepseek_v4_scatter_cache`
- 不是直接调用 NPU `sparse_attn_sharedkv` 或 NPU DSA custom op。
- 也不是直接接入 SGLang/Mate FlashMLA；当前只是为后续接入保留了 fused/paged/cache 路径。

主要环境开关：

- `XLLM_DSV4_MUSA_FUSED_DENSE_DECODE`
- `XLLM_DSV4_MUSA_FUSED_CACHE_GATHER`
- `XLLM_DSV4_MUSA_FUSED_CACHE_SCATTER`
- `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE`
- `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN`
- `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED`
- `XLLM_DSV4_MUSA_SPLIT_OB_PROJ`
- `XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS`
- `XLLM_DSV4_MUSA_PREFILL_ATTENTION_CHUNK`
- `XLLM_DSV4_MUSA_PREFILL_FULL_KV_THRESHOLD`
- `XLLM_DSV4_MUSA_COMPRESS_FALLBACK`

当前状态：

- 已支持端到端推理和基础精度 smoke。
- decode attention 已有 xLLM 自实现 MUSA-compatible kernel。
- prefill / DSA / compressed attention 仍主要是 fallback，不是最终高性能 fused attention。

## 6. Gate / TopK 适配

### 6.1 `xllm/core/layers/musa/deepseek_v4_gate.cpp/.h`

核心类和函数：

- `DeepseekV4GateImpl`
- `DeepseekV4GateImpl::forward`
- `DeepseekV4GateImpl::select_experts_native`
- `DeepseekV4GateImpl::select_experts_fused_hash`
- `DeepseekV4GateImpl::select_experts_fused_topk`
- `DeepseekV4GateImpl::load_state_dict`

支持内容：

- 加载 gate 权重。
- 支持普通 router logits。
- 支持 hash layer 的 `tid2eid` 路由。
- 支持 top-k expert 选择。
- 支持 top-k weight 归一化。

实现方式：

- 最初版本：torch/native topk fallback，保证 routing 语义正确。
- 后续增强：
  - `xllm/core/kernels/cuda/moe/moe_gating_top_k_hash.cu` 增加 MUSA-compatible hash topk kernel。
  - `xllm/core/kernels/cuda/moe/moe_fused_topk.cu` 和 `moe_topk_sigmoid_kernels.cuh` 增加/修正 sigmoid topk 路径。
- 设计上参考了 SGLang topk/route 的思路，但 xLLM 接口仍走 `DeepseekV4GateImpl -> xllm::kernel`，不是直接调用 SGLang Python op。

主要环境开关：

- `XLLM_DSV4_MUSA_FUSED_TOPK`

当前状态：

- 功能可用。
- 后续仍建议继续对齐 SGLang 的 `topk_gating.mu`、`moe_align_block_size.mu`、`moe_sum_reduce.mu` 这类 MUSA kernel。

## 7. MoE / FP4 Expert 适配

### 7.1 `xllm/core/layers/musa/deepseek_v4_moe.cpp/.h`

核心类和函数：

- `DeepseekV4MoEImpl`
- `DeepseekV4MoEImpl::forward_with_selected_experts`
- `DeepseekV4MoEImpl::load_state_dict`
- `DeepseekV4MoEImpl::load_experts`
- `DeepseekV4MoEImpl::apply_expert`
- `DeepseekV4MoEImpl::try_load_packed_fp4_experts`
- `DeepseekV4MoEImpl::ensure_packed_fp4_expert_storage`
- `DeepseekV4MoEImpl::maybe_preformat_flashinfer_fp4_experts`

支持内容：

- DeepSeek-V4 shared expert。
- DeepSeek-V4 routed expert。
- Expert parallel 下按 rank 切分 local experts。
- packed FP4 expert 权重：
  - `w13_packed`
  - `w2_packed`
  - `w13_scale`
  - `w2_scale`
  - `scale_fp8`
- fallback expert 计算：
  - unpack/dequant weight
  - matmul
  - clamped SwiGLU
  - top-k weighted combine
- EP allreduce。
- grouped FP4 MoE GEMM hook。
- flashinfer/Mate-style preformat hook。

实现方式：

- 最初版本：MUSA 自实现 MoE layer，按 expert fallback 执行。
  - 不是直接复用 NPU FusedMoE。
  - NPU FusedMoE 的 route/dispatch/combine 思路有参考价值，但接口和算子不能直接在 MUSA 上用。
- 后续增强：
  - `xllm/core/kernels/cuda/fp4_dequantize.cu`：FP4 unpack/dequant kernel。
  - `xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu`：xLLM ABI 的 FP4 grouped GEMM 路径。
  - `xllm/core/kernels/cuda/moe_fp4_preformat.cu`：FP4 preformat。
  - `xllm/core/kernels/cuda/moe_fp8_blockwise_grouped_gemm.cpp`：FP8 blockwise grouped GEMM 实验路径。
  - `tools/fp4_moe_ops/fp4_moe_ops.mu`：外部 `fp4_moe_ops.so` / Mate-style 实验实现。
  - `tools/fp4_moe_ops/mate_moe_gemm_device_cache.patch`：Mate MoE GEMM cache 相关实验 patch。

主要环境开关：

- `XLLM_DSV4_MUSA_FUSED_ROUTE`
- `XLLM_DSV4_MUSA_FUSED_FP4_UNPACK`
- `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM`
- `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND`
- `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS`
- `XLLM_DSV4_MUSA_FLASHINFER_PREFORMAT`
- `XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC`

当前状态：

- MoE 功能已经接通，DeepSeek-V4-Flash 可以跑。
- FP4 grouped GEMM 已有 correctness-first 和 Mate/Mutlass 实验路径。
- 最高优先级的后续工作仍是把 FP4/FP8 grouped GEMM 稳定替换成真正 tensor-core/Mutlass tiled kernel。

## 8. FP8 / E8M0 / Linear 权重适配

### 8.1 `xllm/core/framework/state_dict/state_dict.cpp`

支持内容：

- 补充 `Dtype::F8_E8M0` 到 torch dtype 的映射。

实现方式：

- 按 xLLM state dict 的 dtype 映射机制扩展。
- 解决 DeepSeek-V4-Flash checkpoint 中 E8M0 scale tensor 不能识别的问题。

### 8.2 `xllm/core/layers/common/linear.cpp/.h`

核心函数：

- `is_musa_dynamic_fp8`
- `load_musa_fp8_weight_scale`
- `load_musa_fused_fp8_block_scale`
- `expand_fp8_weight_scale`
- `dequantize_fp8_weight_for_musa`
- `materialize_musa_dynamic_fp8_weight`
- `musa_dynamic_fp8_linear_forward`

支持内容：

- MUSA 下识别 DeepSeek/VLLM-style FP8 dynamic weight。
- 加载：
  - `weight_scale`
  - `scale`
  - fused block scale
- 对 FP8/E8M0 相关 weight scale 做 fp32 化。
- 对 FP8 weight 做 dequant/materialize，再用常规 matmul 执行。

实现方式：

- 这是 xLLM common linear 层的 MUSA fallback 扩展。
- 不是直接把整个模型权重提前无条件转成 fp32。
- 对普通 linear 权重，MUSA fallback 会在加载或 forward 阶段根据 scale 把 FP8 weight materialize/dequant 到可 matmul dtype。
- 对 MoE packed FP4 expert，权重仍保留 packed 形式，推理时按 expert 或 grouped path 解包/反量化。

当前状态：

- 功能正确性已接住。
- 性能上仍需要 fused FP8 GEMM / blockwise GEMM 替换。

## 9. KV Cache 与 DSA Metadata

### 9.1 `xllm/core/framework/kv_cache/deepseek_v4_cache_policy.h`

支持内容：

- DeepSeek-V4 KV cache policy。
- 处理 c1/c4/c128 compressed cache 对应的 cache role 和布局。

实现方式：

- 复用/对齐 xLLM DeepSeek-V4 cache 框架。
- MUSA attention layer 按该 cache layout 进行 gather/scatter。

### 9.2 `xllm/core/framework/kv_cache/deepseek_v4_kv_cache_impl.cpp/.h`

支持内容：

- DeepSeek-V4 专用 KV cache 创建、shape、role 管理。
- 为 attention 的 compressed cache 读写提供框架对象。

实现方式：

- 这是 xLLM 框架级支持，不是单独 MUSA kernel。
- MUSA 侧 kernel 需要严格跟这个 layout 对齐。

### 9.3 `xllm/core/layers/common/dsa_metadata_builder.cpp/.h`

核心函数：

- `normalize_sequence_lengths`
- `resolve_query_lengths`
- `DSAMetadataBuilder::build_seq_lengths`
- `DSAMetadataBuilder::build_positions`
- `DSAMetadataBuilder::process_swa_group`

支持内容：

- 兼容 cumulative lengths 和 per-sequence lengths。
- 区分 query length 与 KV context length。
- 修正 sliding-window group 的 slot mapping。
- 支持 compact block table rows。

实现方式：

- 基于 xLLM 原有 DSA metadata builder 修改。
- 目的是让 MUSA fallback attention 和 cache gather 能拿到正确的 seq_len、slot_mapping、block_table。

当前状态：

- metadata 已能支持跑通和基础长上下文验证。
- DSA fused sparse/MLA kernel 还没有真正落地。

## 10. MUSA Custom Kernel 与 Ops API

### 10.1 `xllm/core/kernels/ops_api.h`, `ops_api.cpp`, `param.h`

新增/扩展的 DeepSeek-V4 相关接口：

- `deepseek_v4_dense_attention_decode`
- `deepseek_v4_paged_attention_decode`
- `deepseek_v4_gather_cache`
- `deepseek_v4_scatter_cache`
- `deepseek_v4_hc_pre_combine`
- FP4 grouped MoE GEMM 参数。
- FP4 unpack/preformat 参数。
- fused route/topk 参数。

实现方式：

- 继续使用 xLLM 的 `xllm::kernel` 统一 ops API。
- MUSA 当前通过 CUDA-compatible/MUSA-compatible 源文件接入，底层由 torch_musa/MUSA runtime 承接。
- 上层 layer 不直接调用 `.mu` 文件，而是通过 `xllm::kernel::*` 包装。

### 10.2 `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`

支持内容：

- `deepseek_v4_gather_cache`
- `deepseek_v4_scatter_cache`
- `deepseek_v4_hc_pre_combine`

实现方式：

- xLLM 自实现 MUSA-compatible kernel。
- 不是 NPU 实现迁移。
- 用于替换 torch gather/scatter fallback，减少 cache 读写开销。

当前状态：

- gather 默认启用。
- scatter 是 opt-in 路径，需要更多长上下文和多 batch 验证。

### 10.3 `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`

支持内容：

- dense decode attention。
- paged decode attention。
- warp fused short decode 路径。
- row index / block table / total length guard。

实现方式：

- xLLM 自实现 MUSA-compatible decode kernel。
- 主要目标是先替换 decode 阶段最慢的一部分 torch fallback。
- 长 total length 下有安全 guard，避免不稳定 fused 路径默认跑到风险区间。

当前状态：

- paged decode 默认打开。
- warp fused decode 只在短上下文安全范围默认打开。
- 还没有替换成 Mate MP31 FlashMLA。

### 10.4 `xllm/core/kernels/cuda/fp4_dequantize.cu`

支持内容：

- packed FP4 expert weight unpack/dequant。

实现方式：

- xLLM 自实现 MUSA-compatible kernel。
- 给 MoE fallback 和 grouped GEMM 路径提供权重展开能力。

### 10.5 `xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu`

支持内容：

- xLLM ABI 下的 FP4 grouped MoE GEMM。
- 支持 backend hook：
  - internal
  - external `.so`/TVM-FFI/Mate-style path

实现方式：

- xLLM 自实现 wrapper 和 fallback。
- Mate/Mutlass 路径通过动态 backend hook 实验接入。
- 当前仍保留 fallback guard，避免实验 backend 失败时直接影响正确性。

### 10.6 `tools/fp4_moe_ops/fp4_moe_ops.mu`

支持内容：

- 导出 `fp4_grouped_moe`，对接 xLLM 已加好的 ABI。
- Mate-style / Mutlass-style grouped MoE GEMM 实验。
- cached Mate16、Mate8 等实验路径。

实现方式：

- 这是外部实验 `.so` 路径，不是 xLLM core 默认强依赖。
- 目标是验证 Mate/Mutlass 实现是否能替代 xLLM correctness-first path。

当前状态：

- 有过 correctness 和性能方向尝试。
- 真实大 token/真实路由下仍需要继续定位稳定性和 illegal memory access 风险。

## 11. Activation 与 MoE Combine

### 11.1 `xllm/core/kernels/cuda/activation.cu`

支持内容：

- clamped SwiGLU。

实现方式：

- 扩展 xLLM 现有 activation kernel。
- 用于匹配 DeepSeek-V4 MoE 中 `swiglu_limit` 的语义。

### 11.2 `xllm/core/kernels/cuda/moe/moe_combine.cu`

支持内容：

- MoE combine reduce 行为与 SGLang reduce 思路对齐。

实现方式：

- 修改 xLLM 现有 MoE combine kernel。
- 不是直接复制 SGLang wrapper，而是把 reduce 语义和边界处理调整到一致。

当前状态：

- 可作为 gate/topk/align/reduce 继续对齐 SGLang 的基础。

## 12. Sampler 与输出稳定性

### 12.1 `xllm/core/framework/sampling/sampler.cpp`

核心函数：

- `should_suppress_deepseek_v4_bos`
- `suppress_deepseek_v4_bos`

支持内容：

- DeepSeek-V4-Flash decode 阶段默认禁止生成 BOS token。
- 可通过 `XLLM_DSV4_ALLOW_BOS_GENERATION=1` 关闭。

实现方式：

- xLLM sampler 层自实现保护逻辑。
- 不是模型结构改动，也不是 tokenizer 改动。

效果：

- 修复短 prompt 输出异常 token、提前结束、`Hello` 输出乱码片段等问题。

## 13. 多卡、Worker 与启动脚本

### 13.1 `xllm/core/distributed_runtime/spawn_worker_server/*`

支持内容：

- `spawn_worker` 参数增加：
  - `dp_size`
  - `ep_size`
  - `cp_size`
- worker 内构造 `ParallelArgs` 时使用真实 dp/ep/cp。

实现方式：

- 在 xLLM 原有分布式 worker 框架上补参数透传。
- 解决 DeepSeek-V4-Flash 多卡 EP 运行时 worker 仍按单卡参数初始化的问题。

### 13.2 `xllm/core/distributed_runtime/worker_server.cpp`

支持内容：

- 启动 `spawn_worker` 时传递 dp/ep/cp。
- 支持从 `/proc/self/exe` 推导 `spawn_worker` 路径。

实现方式：

- xLLM 分布式启动流程修补。

### 13.3 `xllm/core/distributed_runtime/comm_channel.cpp`, `remote_worker.cpp`, `worker_service.cpp`

支持内容：

- 补充多卡启动、worker 通信、同步和超时定位相关日志/处理。

实现方式：

- 主要是工程稳定性和 debug 适配。
- 用于定位 rank 未进入 executor、attention stage sync timeout 等问题。

### 13.4 `xllm/core/runtime/base_executor_impl.cpp`, `worker_impl.cpp`

支持内容：

- 增加 DeepSeek-V4 MUSA runtime trace 和调度稳定性相关逻辑。

实现方式：

- xLLM runtime 层增强，不改变模型数学逻辑。

### 13.5 `run_xllm_musa.sh`

支持内容：

- 支持命令行参数：
  - `--devices`
  - `--dp-size`
  - `--ep-size`
  - `--cp-size`
  - `--nnodes`
  - `--node-rank`
  - `--master-node-addr`
  - `--dry-run`
- 根据 `MUSA_VISIBLE_DEVICES` 自动生成 `musa:0,musa:1,...`。
- DeepSeek-V4 专用默认值：
  - `BLOCK_SIZE=128`
  - `MAX_SEQS_PER_BATCH=4`
  - `MAX_CONCURRENT_REQUESTS=1`
  - `MAX_MEMORY_UTILIZATION=0.8`
  - `ENABLE_SCHEDULE_OVERLAP=false`
- DeepSeek-V4 默认打开/配置：
  - fused cache gather
  - paged dense decode
  - output projection chunk
  - layer stage sync
  - short warp fused decode guard
- 跳过 Qwen FlashInfer op preflight。

实现方式：

- 在已有 MUSA 启动脚本基础上扩展。
- 不是模型代码，但对 DeepSeek-V4-Flash 多卡能否稳定跑起来很关键。

## 14. 精度与回归验证

### 14.1 `deepseek_v4_flash_accuracy_smoke.sh`

支持内容：

- 固定 accuracy smoke。
- 支持短问答、简单数学、长上下文检索、多事实检索。
- 支持 fused/fallback 组合验证。

实现方式：

- 新增验证脚本，通过 HTTP 请求 xLLM 服务进行端到端检查。

### 14.2 `tools/deepseek_v4_flash_accuracy_cases.py`

支持内容：

- 固化 accuracy case。
- 长上下文检索 case 中检查指定答案是否能被正确返回。

实现方式：

- Python case generator / checker。
- 用于每次替换算子后快速判断是否影响语义。

### 14.3 C++ kernel tests

相关文件：

- `tests/core/kernels/cuda/deepseek_v4_cache_ops_test.cpp`
- `tests/core/kernels/cuda/deepseek_v4_paged_attention_decode_test.cpp`
- `tests/core/kernels/cuda/scatter_by_slot_test.cpp`
- `tests/core/kernels/cuda/moe/moe_topk_test.cu`
- `tests/core/kernels/cuda/CMakeLists.txt`

支持内容：

- cache gather/scatter 单测。
- paged decode attention 对拍。
- scatter by slot 边界检查。
- MoE topk 检查。

实现方式：

- 在 xLLM C++ test 框架中新增 test target。
- 需要 MUSA runtime / torch_musa bridge 环境正确，直接跑 test 时要设置 `LD_PRELOAD`。

## 15. 最初跑通版本是怎么实现的

最初能跑通 DeepSeek-V4-Flash 的版本主要来自提交 `fe410da4 Add DeepSeek-V4-Flash MUSA fallback support`，核心特点如下：

- 模型层：
  - 使用 xLLM 已有 DeepSeek-V4 模型定义和注册机制。
  - MUSA 下引入 `deepseek_v4` 模型，不单独造一个新模型类型。
- Decoder 层：
  - 复用 DeepSeek-V4 decoder layer 的 HC + attention + gate + MoE 执行结构。
  - MUSA 下把 attention/gate/moe 替换成新增的 MUSA layer。
- Attention：
  - 自己写 MUSA `DSAttentionImpl`。
  - 主要计算先走 torch fallback。
  - 支持 compressed KV、RoPE、SWA、attention sink。
- Gate：
  - 自己写 MUSA `DeepseekV4GateImpl`。
  - 最初 topk 主要是 torch/native fallback。
- MoE：
  - 自己写 MUSA `DeepseekV4MoEImpl`。
  - 不调用 NPU FusedMoE。
  - packed FP4 expert 权重先按 expert unpack/dequant 后 fallback matmul。
- Linear/权重：
  - 在 common linear 里补 MUSA FP8/E8M0 dequant/materialize。
  - 解决 projection 权重加载和计算。
- HC pre/post：
  - 在 `ops_api.cpp` 增加 MUSA torch fallback。
- 多卡：
  - 补 `spawn_worker` 的 dp/ep/cp 参数透传。
  - 修改启动脚本支持 DeepSeek-V4 多卡。
- 精度修复：
  - sampler 抑制 BOS。
  - 修正 long-context prefill attention 的 sliding-window mask。
  - 默认关闭 schedule overlap，避免 fallback 状态机错位。

一句话总结：

```text
最初跑通版本不是直接使用 NPU kernel，也不是直接接入 SGLang/Mate kernel；
它是基于 xLLM DeepSeek-V4 模型结构，新增 MUSA attention/gate/moe layer，
用 torch fallback + 少量 xLLM 自实现 MUSA-compatible 逻辑先保证端到端正确。
```

## 16. 后续增强做了什么

在最初 fallback 跑通之后，后续提交主要围绕性能、稳定性和验证做增强：

| 方向 | 主要文件 | 做了什么 |
| --- | --- | --- |
| KV scatter | `reshape_paged_cache.cu`, `deepseek_v4_cache_ops.cu` | 增加 MUSA cache slot scatter，避免 slot id cast 问题 |
| KV gather | `deepseek_v4_cache_ops.cu` | 增加 DeepSeek-V4 cache gather kernel，默认启用 |
| Dense decode attention | `deepseek_v4_dense_attention_decode.cu` | 增加 decode attention kernel |
| Paged decode attention | `deepseek_v4_dense_attention_decode.cu` | 增加 paged decode kernel和短上下文 warp fused 路径 |
| FP4 unpack | `fp4_dequantize.cu` | FP4 packed weight unpack/dequant |
| FP4 grouped MoE | `moe_fp4_grouped_gemm.cu`, `tools/fp4_moe_ops/*` | 增加 grouped GEMM hook 和 Mate/Mutlass 实验路径 |
| Gate/topk | `moe_gating_top_k_hash.cu`, `moe_topk_sigmoid_kernels.cuh` | 增加 MUSA topk/hash route 路径 |
| MoE combine | `moe_combine.cu` | 对齐 SGLang reduce 思路 |
| Activation | `activation.cu` | 支持 clamped SwiGLU |
| 稳定性 | `run_xllm_musa.sh`, runtime/distributed files | sync、trace、barrier、worker 参数和启动默认值 |
| 验证 | `deepseek_v4_flash_accuracy_smoke.sh`, `tools/deepseek_v4_flash_accuracy_cases.py`, C++ tests | 固化 accuracy 和 kernel 对拍 |

## 17. 当前仍然需要继续优化的地方

按优先级：

1. FP4 grouped GEMM tensor-core / Mutlass 化。
   - 当前已有 ABI、fallback、Mate 实验路径，但还没有完全稳定成默认高性能路径。
   - 优先参考 SGLang W4A8 grouped GEMM 设计，再用 Mate MP31 Mutlass/MoE GEMM 框架落地。

2. FP8 blockwise grouped GEMM。
   - 当前 FP8/E8M0 主要是 dequant/materialize fallback。
   - 如果 FP8 精度和性能都可接受，可以作为 MoE 主优化路径之一。

3. Gate / MoE dispatch / align / reduce。
   - 继续优先对齐 SGLang MUSA kernel：
     - topk
     - align block size
     - sum reduce
     - dispatch/combine

4. KV cache transfer/layout。
   - 当前 gather/scatter 已有自实现 kernel。
   - 后续需要针对 DeepSeek-V4 c4/c128/compressed cache 做专门 transfer/layout kernel，减少通用 gather/scatter 开销。

5. Attention decode / DSA fused kernel。
   - 当前 dense/paged decode 已有 xLLM kernel。
   - 下一步应看 Mate MP31 FlashMLA 是否能映射 xLLM compressed KV ABI。
   - 如果不能直接映射，需要先写 DSA gather/index kernel。

6. Prefill fused attention。
   - 当前 prefill 主要还是 fallback。
   - 优先级低于 decode、MoE、KV cache，因为实现复杂且验证成本更高。

## 18. 建议看代码顺序

如果要快速理解这次适配，建议按下面顺序看：

```text
xllm/models/models.h
  -> xllm/models/llm/deepseek_v4.h
  -> xllm/core/layers/deepseek_v4_decoder_layer.cpp
  -> xllm/core/layers/musa/deepseek_v4_attention.cpp
  -> xllm/core/layers/musa/deepseek_v4_gate.cpp
  -> xllm/core/layers/musa/deepseek_v4_moe.cpp
  -> xllm/core/layers/common/linear.cpp
  -> xllm/core/kernels/ops_api.cpp
  -> xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu
  -> xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu
  -> xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
  -> run_xllm_musa.sh
  -> deepseek_v4_flash_accuracy_smoke.sh
```

这条路径基本覆盖了：

- 模型如何注册。
- 权重如何加载。
- layer forward 如何走。
- attention/gate/moe 如何从 fallback 逐步接入 kernel。
- KV cache 如何读写。
- 多卡如何启动。
- 精度如何验证。
