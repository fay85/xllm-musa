# DeepSeek-V4-Flash MUSA 适配与精度问题总结

本文总结 `/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa` 中 DeepSeek-V4-Flash 在 MUSA 上运行所做的主要改动，以及精度问题的定位、修复过程和验证结果。

当前结论：

- DeepSeek-V4-Flash 已能在 MUSA 8 卡 `ep_size=8` 配置下启动并完成推理。
- 短上下文、2k、5k、8k 级别上下文的检索类精度用例已验证通过。
- 当前实现主要是 MUSA fallback 路径，不是生产级 fused attention/MoE kernel，性能较慢。
- `xllm/core/layers/musa/deepseek_v4_*.cpp/.h` 是本次 DeepSeek-V4-Flash MUSA 适配的核心新增文件，提交时需要一起纳入 git。

## 1. DeepSeek-V4-Flash 适配说明

### 1.1 模型注册与模型参数

相关文件：

- `xllm/models/models.h`
- `xllm/models/llm/deepseek_v4.h`

主要改动：

- 在 MUSA 编译路径下引入 `llm/deepseek_v4.h`，让 `deepseek_v4` 模型能被模型注册系统看到。
- 在 `deepseek_v4.h` 中对 MUSA 路径跳过 NPU 专用 sparse-attention / quant-lightning metadata kernel。
  - MUSA 当前使用 torch fallback attention 路径。
  - MUSA 路径直接依赖 RoPE 表、KV cache 表和 fallback attention 逻辑。
- 补充 `pad_token_id` 读取逻辑。
  - 如果 config 中没有 `pad_token_id`，默认使用 `eos_token_id`。
- 调整 stop token 集合。
  - stop token 使用 EOS/PAD。
  - BOS 不作为 stop token，BOS 的生成抑制放在 sampler 层处理。

作用：

- 让 DeepSeek-V4-Flash 能进入 xLLM 的标准模型加载和推理流程。
- 避免 MUSA 路径误走 NPU 专用 metadata/kernels。
- 修正 tokenizer/config 中 PAD/EOS 对 runtime stop token 的影响。

### 1.2 构建系统接入

相关文件：

- `xllm/core/layers/CMakeLists.txt`
- `xllm/core/layers/musa/CMakeLists.txt`
- `xllm/CMakeLists.txt`

主要改动：

- `xllm/core/layers/CMakeLists.txt`
  - 在 `USE_MUSA` 或 `XLLM_TORCH_MUSA` 下编译 `deepseek_v4_decoder_layer.cpp/.h`。
  - 在 CUDA + torch_musa 兼容路径下也进入 `musa` 子目录。
  - 链接 `deepseek_v4_musa_layers`。

- `xllm/core/layers/musa/CMakeLists.txt`
  - 新增 `deepseek_v4_musa_layers` library。
  - 编译以下 MUSA DeepSeek-V4 layer：
    - `deepseek_v4_attention.cpp`
    - `deepseek_v4_attention.h`
    - `deepseek_v4_gate.cpp`
    - `deepseek_v4_gate.h`
    - `deepseek_v4_moe.cpp`
    - `deepseek_v4_moe.h`

- `xllm/CMakeLists.txt`
  - 当 `spawn_worker` target 存在时，给 `xllm` 增加对 `spawn_worker` 的构建依赖。
  - 避免只构建主 `xllm` binary 时缺少多进程 worker 程序。

作用：

- 使 DeepSeek-V4 MUSA layer 能被编译和链接。
- 保证多卡场景下主进程和 `spawn_worker` 一起构建。

### 1.3 Decoder Layer 切换到 MUSA 实现

相关文件：

- `xllm/core/layers/deepseek_v4_decoder_layer.cpp`
- `xllm/core/layers/deepseek_v4_decoder_layer.h`

主要改动：

- MUSA 路径下从 NPU 实现切换到 MUSA 实现：
  - `musa/deepseek_v4_attention.h`
  - `musa/deepseek_v4_gate.h`
  - `musa/deepseek_v4_moe.h`
- MUSA 下 `moe_mlp_` 使用 `DeepseekV4MoE`，不使用 NPU 的 `FusedMoE`。
- 增加 `XLLM_DSV4_MUSA_TRACE` trace 开关。
  - 可打印 layer 内各阶段 tensor shape、dtype、device。
  - 便于定位 attention、gate、moe 之间的问题。

推理主链路：

```text
DeepseekV4ModelImpl::forward
  -> DeepseekV4DecoderLayerImpl::forward
       -> hc_pre
       -> RMSNorm
       -> DSAttentionImpl::forward
       -> hc_post
       -> hc_pre
       -> RMSNorm
       -> DeepseekV4GateImpl::forward
       -> DeepseekV4MoEImpl::forward_with_selected_experts
       -> hc_post
```

作用：

- 保留 DeepSeek-V4 的 high-compression residual mixing 结构。
- 将 attention、gate、moe 三个关键模块落到 MUSA fallback 实现。

### 1.4 MUSA Attention 适配

相关文件：

- `xllm/core/layers/musa/deepseek_v4_attention.cpp`
- `xllm/core/layers/musa/deepseek_v4_attention.h`

核心类和函数：

- `DSAttentionImpl`
- `DSAttentionImpl::forward`
- `DSAttentionImpl::dense_attention`
- `DSAttentionImpl::compress_prefill_sequence`
- `DSAttentionImpl::compress_decode_step`
- `DSAttentionImpl::gather_cache`
- `scatter_by_slot`
- `apply_interleaved_partial_rope`
- `fp8_act_quant_roundtrip_inplace`

主要能力：

- 实现 DeepSeek-V4 attention 的 MUSA fallback 路径。
- 支持 Q/KV projection：
  - `q_a_proj`
  - `q_b_proj`
  - `kv_proj`
  - `o_a_proj`
  - `o_b_proj`
- 支持 DeepSeek-V4 的 compressed KV：
  - ratio 4
  - ratio 128
- 支持 prefill 阶段压缩：
  - `compress_prefill_sequence`
- 支持 decode 阶段增量压缩：
  - `compress_decode_step`
- 支持 sliding-window KV cache 写入和读取。
- 支持 RoPE：
  - base cos/sin
  - c4/c128 compressed RoPE 表
- 支持 attention sink。
- 增加调试开关：
  - `XLLM_DSV4_MUSA_TRACE`
  - `XLLM_DSV4_MUSA_CACHE_TRACE`
  - `XLLM_DSV4_MUSA_COMPRESS_FALLBACK`

当前实现性质：

- 这是可运行的 torch fallback attention。
- 没有使用生产级 fused MUSA attention kernel。
- 长上下文能跑通，但速度明显慢。

### 1.5 MUSA Gate 适配

相关文件：

- `xllm/core/layers/musa/deepseek_v4_gate.cpp`
- `xllm/core/layers/musa/deepseek_v4_gate.h`

核心类和函数：

- `DeepseekV4GateImpl`
- `DeepseekV4GateImpl::forward`
- `DeepseekV4GateImpl::select_experts_native`
- `DeepseekV4GateImpl::load_state_dict`
- `DeepseekV4GateImpl::score_func_to_norm_type`

主要能力：

- 加载 DeepSeek-V4 gate 权重。
- 计算 expert routing score。
- 选择 top-k experts。
- 对 top-k weights 做归一化。

作用：

- 替代 NPU 专用 gate 实现。
- 为 MUSA MoE fallback 提供 `topk_weights` 和 `topk_ids`。

### 1.6 MUSA MoE 适配

相关文件：

- `xllm/core/layers/musa/deepseek_v4_moe.cpp`
- `xllm/core/layers/musa/deepseek_v4_moe.h`

核心类和函数：

- `DeepseekV4MoEImpl`
- `DeepseekV4MoEImpl::forward_with_selected_experts`
- `DeepseekV4MoEImpl::apply_expert`
- `DeepseekV4MoEImpl::try_load_packed_fp4_experts`
- `DeepseekV4MoEImpl::load_experts`
- `DeepseekV4MoEImpl::load_state_dict`
- `unpack_fp4_weight`
- `swiglu`

主要能力：

- 支持 shared experts。
- 支持 routed experts。
- 支持 DeepSeek-V4-Flash 的 packed FP4 expert 权重 fallback。
- 对选中的 experts 按 token 逐个执行 fallback MoE。

当前实现性质：

- 功能优先，能跑通 DeepSeek-V4-Flash。
- packed FP4 path 是 fallback unpack，不是高性能 fused MoE kernel。

### 1.7 FP8/FP4 权重与 Linear 适配

相关文件：

- `xllm/core/layers/common/linear.cpp`
- `xllm/core/framework/state_dict/state_dict.cpp`

核心函数：

- `is_musa_dynamic_fp8`
- `dequantize_fp8_weight_for_musa`
- `materialize_musa_dynamic_fp8_weight`
- `musa_dynamic_fp8_linear_forward`
- `load_musa_fp8_weight_scale`
- `load_musa_fused_fp8_block_scale`

主要改动：

- `state_dict.cpp`
  - 补充 `Dtype::F8_E8M0` 到 torch dtype 的映射。

- `linear.cpp`
  - ColumnParallelLinear / RowParallelLinear / QKVParallelLinear / ReplicatedLinear 支持 MUSA FP8 dynamic fallback。
  - 加载 `weight_scale` 或 `scale`。
  - 对 fused 权重场景合并 scale。
  - 在 MUSA fallback 下把 FP8 权重按 scale 反量化到可 matmul 的 dtype。

作用：

- DeepSeek-V4-Flash 权重里存在 FP8/FP4 相关数据格式。
- 如果不补这部分，模型加载或 projection/MoE 计算会失败。

### 1.8 DSA Metadata 与 KV Cache 适配

相关文件：

- `xllm/core/layers/common/dsa_metadata_builder.cpp`
- `xllm/core/layers/common/dsa_metadata_builder.h`

核心函数：

- `normalize_sequence_lengths`
- `resolve_query_lengths`
- `DSAMetadataBuilder::build_seq_lengths`
- `DSAMetadataBuilder::build_positions`
- `DSAMetadataBuilder::process_swa_group`

主要改动：

- 兼容 host 侧传入 cumulative lengths 的情况。
- 统一把 cumulative lengths 转成 per-sequence lengths。
- 明确区分：
  - KV context length
  - query length
- 修正 sliding-window group 的 slot mapping。
- 支持 compact block table rows。

作用：

- DeepSeek-V4 的 DSA attention 需要准确的 query/KV 长度和 block table。
- 长上下文和 prefill/decode 混合场景对 metadata 对齐很敏感。
- metadata 错位会导致 KV 读取错、attention mask 错或输出异常。

### 1.9 HC Pre/Post MUSA Fallback

相关文件：

- `xllm/core/kernels/ops_api.cpp`

核心函数：

- `hc_pre`
- `hc_post`

主要改动：

- 在 `USE_MUSA` 或 `XLLM_TORCH_MUSA` 下增加 torch fallback 实现。
- `hc_pre` 完成 DeepSeek-V4 high-compression residual mixing 的 pre/post/comb 计算。
- `hc_post` 根据 `comb` 和 `post` 把 attention/ffn 输出混回 residual。

作用：

- DeepSeek-V4 decoder layer 依赖 HC 结构。
- 如果 MUSA 没有 `hc_pre/hc_post`，decoder layer 即使 attention/MoE 可用也无法完整执行。

### 1.10 Sampler 适配

相关文件：

- `xllm/core/framework/sampling/sampler.cpp`

核心函数：

- `should_suppress_deepseek_v4_bos`
- `suppress_deepseek_v4_bos`

主要改动：

- 对 DeepSeek-V4 模型默认抑制 BOS token 生成。
- 可通过环境变量 `XLLM_DSV4_ALLOW_BOS_GENERATION` 关闭该抑制。

作用：

- 避免 DeepSeek-V4-Flash 在 decode 初期生成 BOS token 造成异常输出。
- 这是短文本输出稳定性的一个关键修复。

### 1.11 多卡 / Spawn Worker 适配

相关文件：

- `xllm/core/distributed_runtime/worker_server.cpp`
- `xllm/core/distributed_runtime/spawn_worker_server/spawn_worker_server.cpp`
- `xllm/core/distributed_runtime/spawn_worker_server/spawn_worker_server.h`
- `xllm/core/distributed_runtime/spawn_worker_server/spawn_worker_server_process.cpp`

主要改动：

- `spawn_worker` 参数增加：
  - `dp_size`
  - `ep_size`
  - `cp_size`
- `SpawnWorkerServer` 构造 `ParallelArgs` 时不再把 dp/cp/ep 固定为 1。
- `worker_server.cpp` 启动 `spawn_worker` 时传递 dp/ep/cp。
- `worker_server.cpp` 支持从 `/proc/self/exe` 推导 `spawn_worker` 路径，避免路径为空时启动失败。

作用：

- DeepSeek-V4-Flash 需要多卡运行。
- 本次验证使用的是：

```text
dp_size=1
ep_size=8
cp_size=1
devices=musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
```

### 1.12 启动脚本适配

相关文件：

- `run_xllm_musa.sh`

主要改动：

- 支持以下参数：
  - `--devices`
  - `--dp-size`
  - `--ep-size`
  - `--cp-size`
  - `--nnodes`
  - `--node-rank`
  - `--master-node-addr`
  - `--dry-run`
- 根据 `MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 自动映射逻辑设备：

```text
musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
```

- 从 config 中识别 `model_type`。
- DeepSeek-V4 专用默认值：
  - `BLOCK_SIZE=128`
  - `MAX_SEQS_PER_BATCH=4`
  - `MAX_CONCURRENT_REQUESTS=1`
  - `MAX_MEMORY_UTILIZATION=0.8`
  - `ENABLE_SCHEDULE_OVERLAP=false`
- DeepSeek-V4 跳过 Qwen FlashInfer op preflight。

作用：

- 简化 DeepSeek-V4-Flash 在 MUSA 多卡上的启动。
- 避免默认 Qwen 检查逻辑干扰 DeepSeek-V4。
- 默认关闭 schedule overlap，避免 fallback 状态错位。
- 默认降低 KV cache 显存占用，给长上下文 attention 临时张量留空间。

推荐启动命令：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

env XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
  XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  MODEL_NAME=DeepSeek-V4-Flash \
  FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
  MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash run_xllm_musa.sh \
    --dp-size 1 \
    --ep-size 8 \
    --cp-size 1 \
    --port 8029 \
    --master-node-addr 127.0.0.1:9791
```

## 2. 精度问题原因与修复过程

### 2.1 初始现象

最初请求 DeepSeek-V4-Flash 时出现异常输出，例如：

```text
prompt: Hello
output: "\n    ##\n    ######"
```

之后进一步验证发现：

- 短上下文有时会提前结束或输出异常 token。
- 多次重复请求结果不稳定。
- 中长上下文检索问题明显，要求输出 `7429` 时，模型会输出无关内容或很快 EOS。
- 5k 级别长上下文请求还会触发 MUSA OOM。

### 2.2 问题一：DeepSeek-V4 生成 BOS token 导致短输出异常

原因：

- DeepSeek-V4-Flash 中 token id 0 是 BOS。
- BOS 不应该在 decode 阶段作为普通输出 token 被采样。
- 原 sampler 没有对 DeepSeek-V4 单独屏蔽 BOS。
- 当 BOS 被采样后，输出会表现为异常 token、格式碎片或过早结束。

修改：

- 文件：`xllm/core/framework/sampling/sampler.cpp`
- 新增：
  - `should_suppress_deepseek_v4_bos`
  - `suppress_deepseek_v4_bos`
- 在 sampler apply top-k/top-p 前，把 BOS token logits 置为 `-inf`。

效果：

- 短 prompt 输出恢复成自然语言。
- 例如北京问题可正常回答：

```text
北京是中国的首都、直辖市、国家中心城市以及政治、文化、国际交往和科技创新中心。
```

### 2.3 问题二：schedule overlap 导致 fallback 状态错位

原因：

- 当前 DeepSeek-V4 MUSA attention 是 fallback 实现。
- fallback attention 内部维护 per-layer compressor history / KV state。
- schedule overlap 会让请求的 forward/release 时序产生重叠。
- 对这个 fallback 状态机来说，overlap 可能导致序列状态提前释放或复用错位。
- 结果是重复请求被污染，短上下文有时输出 `北京<eos>` 或异常内容。

修改：

- 文件：`run_xllm_musa.sh`
- DeepSeek-V4 默认：

```bash
ENABLE_SCHEDULE_OVERLAP="${ENABLE_SCHEDULE_OVERLAP:-false}"
```

效果：

- 重复短请求稳定。
- `/v1/chat/completions` 连续 3 次请求都能完整生成。
- 这个改动解决的是短请求和重复请求稳定性，不是长上下文本身的 attention 精度问题。

### 2.4 问题三：长上下文 prefill attention 使用了错误的 KV 窗口

原因：

旧的 MUSA fallback `dense_attention` 在 prefill 长上下文时，使用的是全局裁剪后的最后 `window_size` 个 KV：

```text
global kv window = last 128 tokens
```

这对 decode 阶段通常可行，因为 decode 只有最后一个 query token。

但 prefill 阶段有很多 query tokens：

```text
q0, q1, q2, ..., qN
```

每个 query token 需要看的 sliding window 都不同：

```text
q100  应该看 [0..100] 或局部窗口
q1000 应该看 [873..1000]
q5000 应该看 [4873..5000]
```

如果所有 query 都只看全局最后 128 个 KV，那么早期 query 的 attention mask 会错，部分 query 甚至看不到任何正确上下文。这样 prefill hidden states 会在多层传播中被污染，最后 decode 阶段自然无法正确回答长上下文检索问题。

修改：

- 文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`
- 文件：`xllm/core/layers/musa/deepseek_v4_attention.h`
- `dense_attention` 增加参数：

```cpp
torch::Tensor dense_attention(const torch::Tensor& q,
                              const torch::Tensor& kv,
                              const torch::Tensor& compressed_kv,
                              const torch::Tensor& compressed_indices,
                              bool causal,
                              int64_t q_abs_start,
                              bool use_full_kv) const;
```

- prefill 阶段传入绝对 query 起点 `q_abs_start`。
- mask 使用绝对位置计算：

```text
q_abs = q_pos + q_abs_start
k_abs = k_pos + kv_start_abs
mask = k_abs <= q_abs
window_mask = k_abs >= q_abs - (window_size - 1)
```

- prefill 阶段使用 full KV，再按每个 query 的绝对位置构造 sliding-window mask。
- decode 阶段仍可裁剪最近窗口，避免不必要计算。

第一次修改效果：

- 384 prompt tokens：正确输出 `7429`
- 1104 prompt tokens：正确输出 `7429`
- 2184 prompt tokens：正确输出 `7429`

但 5k 级别上下文出现新问题：

```text
c10::OutOfMemoryError
MUSA out of memory. Tried to allocate 340.00 MiB.
GPU 1 has ... 199.21 MiB free.
```

结论：

- attention 精度方向修对了。
- 但 full KV fallback 在长上下文下临时张量显存太大，需要继续降峰值内存。

### 2.5 问题四：5k 级别长上下文 OOM

原因：

- full KV fallback 会构造较大的 attention score / exp / probability 临时张量。
- DeepSeek-V4 默认 `max_memory_utilization=0.9` 时，KV cache 占用过高。
- 实测 OOM 时只剩约 `199 MiB` 可用显存，但请求还需要额外分配约 `340 MiB`。
- 旧实现还会把 original KV 和 compressed KV 的 scores/value 直接 `cat`，进一步放大临时显存。

修改一：降低 DeepSeek-V4 默认 KV cache 显存比例

- 文件：`run_xllm_musa.sh`
- DeepSeek-V4 默认：

```bash
MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.8}"
```

效果：

- KV cache 从约 `44.02 GB` 降到约 `36.03 GB`。
- 给 prefill 临时张量留出更多空间。

修改二：减小 prefill attention chunk

- 文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`
- 默认 chunk 从 `256` 降到 `32`：

```cpp
XLLM_DSV4_MUSA_PREFILL_ATTENTION_CHUNK=32
```

效果：

- 每次只处理更少 query tokens。
- 降低 `scores = [heads, q_chunk, kv_len]` 的峰值显存。
- 代价是 prefill 速度变慢。

修改三：避免 scores/value 大张量拼接

- 文件：`xllm/core/layers/musa/deepseek_v4_attention.cpp`
- 旧逻辑：

```cpp
scores = torch::cat({ori_scores, cmp_scores}, -1);
value_fp32 = torch::cat({value_fp32, cmp_fp32}, 0);
probs = softmax(scores);
ctx = matmul(probs, value_fp32);
```

- 新逻辑：

```cpp
max_scores = max(max(ori_scores), max(cmp_scores));
exp_ori = exp(ori_scores - max_scores);
exp_cmp = exp(cmp_scores - max_scores);
denom = sum(exp_ori) + sum(exp_cmp) + sink;
ctx = matmul(exp_ori / denom, ori_value)
    + matmul(exp_cmp / denom, cmp_value);
```

效果：

- 不再把 original scores 和 compressed scores 拼成一个更大的 tensor。
- 不再把 original value 和 compressed value 拼成一个更大的 tensor。
- softmax 数学等价，但峰值显存更低。

最终验证效果：

| 用例 | prompt tokens | 期望 | 实际 | 结果 |
| --- | ---: | --- | --- | --- |
| short | 15 | 正常中文回答 | 正常中文回答 | 通过 |
| ctx_20_begin | 384 | `7429` | `7429` | 通过 |
| ctx_120_end | 2184 | `7429` | `7429` | 通过 |
| ctx_300_middle | 5424 | `7429` | `7429` | 通过 |
| ctx_450_middle | 8124 | `7429` | `7429` | 通过 |

对应日志中的性能大致为：

| 用例 | prompt tokens | TTFT |
| --- | ---: | ---: |
| short | 15 | 约 12s |
| ctx_300_middle | 5424 | 约 21.6s |
| ctx_450_middle | 8124 | 约 33.5s |

结论：

- 长上下文精度问题已经修到至少 8k prompt tokens。
- 5k OOM 已解决。
- 当前瓶颈是 fallback 性能，不是精度。

## 3. 验证命令与结果

### 3.1 编译

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa
bash _build_cuda_graph_musa.sh
```

结果：

```text
spawn_worker linked successfully
xllm linked successfully
```

### 3.2 启动

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

env XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
  XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  MODEL_NAME=DeepSeek-V4-Flash \
  FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
  MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash run_xllm_musa.sh \
    --dp-size 1 \
    --ep-size 8 \
    --cp-size 1 \
    --port 8029 \
    --master-node-addr 127.0.0.1:9791
```

启动成功标志：

```text
Application startup complete.
```

### 3.3 请求示例

```bash
curl http://127.0.0.1:8029/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Flash",
    "messages": [
      {
        "role": "user",
        "content": "北京是中国的什么城市？请用一句话回答。"
      }
    ],
    "max_tokens": 32,
    "temperature": 0
  }'
```

长上下文精度验证方式：

- 构造很多无关资料。
- 在开头、中间或末尾插入：

```text
关键资料: 校验码是 7429。
```

- 问：

```text
请问校验码是多少？只输出数字。
```

- 预期输出：

```text
7429
```

## 4. 当前限制和后续建议

### 4.1 当前限制

- `musa/deepseek_v4_attention` 是 torch fallback，不是 fused attention kernel。
- `musa/deepseek_v4_moe` 的 FP4 path 是 unpack fallback，不是 fused MoE kernel。
- 长上下文可用，但 TTFT 偏高。
- shutdown 末尾曾出现 segfault，但请求结果已返回、worker 正常退出；这更像退出清理问题，不是推理精度路径问题。
- DeepSeek-V4 MUSA 新增文件目前是 untracked，提交时必须显式加入。

### 4.2 后续建议

- 把 untracked DeepSeek-V4 MUSA 文件纳入 git：
  - `xllm/core/layers/musa/deepseek_v4_attention.cpp`
  - `xllm/core/layers/musa/deepseek_v4_attention.h`
  - `xllm/core/layers/musa/deepseek_v4_gate.cpp`
  - `xllm/core/layers/musa/deepseek_v4_gate.h`
  - `xllm/core/layers/musa/deepseek_v4_moe.cpp`
  - `xllm/core/layers/musa/deepseek_v4_moe.h`
- 如果要上生产性能，需要实现或接入：
  - DeepSeek-V4 MUSA fused attention kernel
  - compressed attention indexer/top-k kernel
  - packed FP4 fused MoE kernel
- 如果继续提高上下文长度，需要继续压低 prefill attention 临时显存，或实现分块/流式 softmax kernel。
- 单独排查 shutdown segfault，避免服务停止时 core dump。
