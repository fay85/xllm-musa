# DeepSeek-V4 MUSA 算子重新评估

日期：2026-07-23  
代码：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`  
参考源：

- SGLang：`/data/nfs_shared/jiaming.wang/test/workspace_ds/sglang`
- Mate：`/data/nfs_shared/jiaming.wang/test/workspace_ds/mate`
- TileKernels：`/data/nfs_shared/jiaming.wang/test/workspace_ds/tilekernels`

本文以 `workspace_ds` 下的版本为准，替代之前对旧 SGLang/Mate 目录的判断。
参考仓库本身没有被修改。

## 1. 参考版本和环境结论

| 组件 | 当前参考版本 | 结论 |
| --- | --- | --- |
| SGLang | branch `jom/dsv4_w4a8`，commit `9ba5bf96f` | 有专门的 DeepSeek-V4 MUSA 路径，包含 DSA、cache、C4/C128、routing、MoE prefill 和 norm/RoPE |
| Mate | branch `master`，commit `015b3643` | 有 MP31 FlashMLA、sparse MLA、Mubin grouped GEMM、S4FP8 MoE 和 FP8 MQA logits |
| TileKernels | `workspace_ds/tilekernels` | 主要覆盖 routing、TopK、quant、SwiGLU、compress/combine，不能替代 Mate grouped GEMM |
| MUSA runtime | torch 2.7.1、torch_musa 2.7.1、TileLang MUSA | Python 模块可导入 |

当前机器的 `mthreads-gmi` 显示多张卡有大量残留显存上下文，但进程列表为空，部分卡仍有高利用率。此次没有在该状态下启动真实 GPU 编译、算子对拍或服务压测；因此本文的“可接入”是源码/ABI 结论，不等于新的 runtime accuracy/performance pass。

## 2. 已完成的工程修正

之前 xLLM 的 AOT 构建入口存在参考源漂移：

- `build_mate_flashmla_ops.sh` 默认使用 `/workspace/mate`；
- `build_fp4_moe_ops.sh` 默认使用旧的 `/data/nfs_shared/jiaming.wang/test/mate/csrc`；
- DSA prefill/decode Python builder 没有固定 `mate` import 来源，可能使用环境中另一份 Mate。

本次修改：

- 新增 `tools/mate_dsa_ops/mate_source.py`；
- `build_mate_model1_dsa_ops.py`、`build_mate_model1_prefill_ops.py`、
  `build_mate_model1_c4_prefill_ops.py` 增加 `--mate-root`；
- 默认 Mate root 统一为：
  `/data/nfs_shared/jiaming.wang/test/workspace_ds/mate`；
- builder 会把指定 root 放到 `sys.path` 首位，并在 `manifest.json` 记录：
  `mate_source_root`、`mate_git_commit`、`mate_git_dirty`；
- FlashMLA、HC、FP4 shell builder 的默认 Mate/C++ source 路径同步切换到
  `workspace_ds/mate`，仍允许 `MATE_ROOT`、`MATE_CSRC` 覆盖。

已完成静态验证：

```text
python3 -m py_compile 通过
bash -n 三个 shell builder 通过
build_mate_model1_dsa_ops.py --help 通过
build_mate_model1_prefill_ops.py --help 通过
git diff --check 通过
```

## 3. SGLang 的真实算子链路

### 3.1 DSA indexer

主要文件：

- `sglang/python/sglang/srt/layers/attention/dsv4/indexer.py`
- `sglang/python/sglang/srt/hardware_backend/layers/deepseek_v4_musa/ops/cache_ops.py`
- `sglang/python/sglang/srt/hardware_backend/layers/deepseek_v4_musa/ops/routing_ops.py`
- `sglang/python/sglang/jit_kernel/deepseek_v4.py`

实际链路是：

```text
q_lora / indexer q
  -> FP8 q + q_scale
  -> Mate deep_gemm.fp8_paged_mqa_logits，或 TileLang paged MQA logits
  -> [B, max_seq_len] FP32 score
  -> topk_transform_512 / topk_transform_512_v2
  -> logical index -> physical page index
```

MUSA TopK 的实现位于 `jit_kernel/include/sgl_kernel/deepseek_v4/topk_musa.cuh`
和 `topk_1024_musa.cuh`，能够处理分页映射，但 score 和 TopK 仍是两个阶段。
`workspace_ds/sglang` 没有把 indexer score、反量化和最终 TopK 合成一个 kernel。

当前 xLLM 的
`xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu::dsv4_indexer_paged_score_fused_radix_kernel`
已经把 paged INT8 cache score 和 radix TopK 放在一个路径中。对 T=1 decode 来说，
它比直接照搬 SGLang 的完整 score tensor + TopK 更适合低延迟，因此不建议回退为
SGLang 的两阶段实现。

可移植部分：

1. SGLang 的 FP8 q/cache 读取和 page table metadata 组织；
2. `topk_musa.cuh` 的稳定 tie-break、无效 token 处理和 page index 转换；
3. graph-safe 的 workspace 生命周期和固定输出 buffer。

不应直接替换部分：

1. 当前 xLLM 已有的 fused score+radix TopK；
2. xLLM 已经验证过的 DSV4 权重/scale 解释；
3. 将 SGLang 的 full score tensor 重新引入 T=1 decode。

### 3.2 KV cache 和 C4/C128

主要文件：

- `.../deepseek_v4_musa/ops/cache_ops.py`
- `.../deepseek_v4_musa/kernels/cache_kernels.py`
- `.../deepseek_v4_musa/ops/compress_ops.py`
- `.../deepseek_v4_musa/kernels/compress_kernels.py`

SGLang 有独立的 MUSA TileLang cache pack/store：

- indexer cache：FP8 payload + scale，支持 decode x4/prefill x8 的写入；
- FlashMLA cache：直接产生 byte-addressed layout，避免 Torch view/cat/copy；
- C4/C128：有 decode、prefill、page、parallel reduce 和 vector write 变体；
- metadata/workspace 可以按 shape 复用，不需要每一层重新创建同样的临时对象。

Mate MODEL1 的硬 ABI 是每 token 584 bytes：

```text
576 bytes payload + 8 bytes scale = 584 bytes/token
[num_blocks, page_size, 1, 584] uint8
```

这部分是当前最值得从 SGLang 移植到 xLLM 的内容。xLLM 已有 584-byte pack 和
Mate FFI，但仍需要继续对齐 SGLang 的 page stride、resident metadata、固定 workspace
和当前 stream 执行方式。

### 3.3 Attention

`workspace_ds/sglang` 的通用 MUSA attention wrapper 位于：

```text
sglang/srt/hardware_backend/musa/attention/flashattention_backend.py
  -> flash_attn_with_kvcache
  -> Mate FlashAttention/FlashMLA wrapper
```

DeepSeek-V4 专用路径位于：

```text
DeepseekV4AttnBackend
  -> flash_mla.flash_mla_with_kvcache       decode
  -> flash_mla.flash_mla_sparse_fwd         sparse prefill
```

decode 通过 `extra_k_cache`、`extra_indices_in_kvcache`、`topk_length`、
`extra_topk_length` 把 SWA 和 C4/C128 compressed cache 合并到一次 softmax。
prefill 通过 packed query、combined indices 和 resident sparse workspace 走
MODEL1 pack kernel。

Mate 的 MODEL1 sparse MLA 约束包括：

- `q`/`kv` 为 BF16，head dim 512；
- `H_k=1`；
- cache 为 584-byte byte-addressed layout；
- TopK 必须是 64 的倍数；
- prefill 的 head/token pack 取决于 heads：8/16/32 对应 8/4/2；
- packed prefill 的序列长度需满足 token pack 对齐。

因此，Attention 的更优接入方向不是再引入一个通用 dense attention kernel，
而是把 xLLM 当前 `mate_sparse_attention` 的 ABI 改成接近 SGLang/Mate 的：

```text
q
main 584-byte cache + block table
extra cache (SWA/C4/C128)
physical indices
topk_length / extra_topk_length
attn sink
resident scheduler metadata/workspace
```

## 4. Mate 的真实能力和 xLLM 兼容性

### 4.1 Sparse MLA / FlashMLA

Mate 的可复用入口：

- `mate/sparse_mla/flashmla_sparse.py::flashmla_sparse_decode`
- `mate/sparse_mla/flashmla_sparse.py::flashmla_sparse_prefill`
- `mate/sparse_mla/tilelang/sparse_mla_model1_decode_fwd_scheduled.py`
- `mate/sparse_mla/tilelang/sparse_mla_model1_fwd_pack.py`
- `mate/sparse_mla/flashmla_checks.py`

这部分与 xLLM DeepSeek-V4 的目标硬件和 cache 格式最匹配，优先级最高。
Mate 本身没有“超过 1024 token 必然 fallback”的限制；只要 page table、topk、
cache stride 和 compiled shape 满足 ABI，长上下文可以保持 sparse attention。
过去 xLLM 的长上下文问题主要来自自身 route guard、metadata、cache mapping 或
FFI 同步，不应归因于 Mate 的固定 1024 限制。

### 4.2 DSA score

Mate `mate/deep_gemm.py::fp8_paged_mqa_logits` 可以做 indexer score，输入契约
与 DSV4 indexer 接近：q head dim 128、FP8 paged cache、page table、权重和完整 logits。
但它只产生 score，不做最终 TopK。因此：

- 可作为 xLLM fused score kernel 的性能参考或多序列 fallback；
- 不应在 T=1 默认路径中替换 xLLM 的 score+radix TopK；
- 后续可以把 Mate 的 FP8/TCE tile 读法嵌入 xLLM 自有 fused TopK kernel。

### 4.3 MoE/GEMM

SGLang 的 MUSA W4A8 adapter：

```text
sglang/srt/layers/moe/musa_w4a8_moe.py
  -> activation quant / reorder
  -> mate.gemm.ragged_moe_gemm_mixed_dtype
  -> mate.gemm.masked_moe_gemm_mixed_dtype
  -> post reorder / SwiGLU / combine
```

Mate 的混合 GEMM 当前公开契约是：

- `GemmMixedDType.S4FP8`；
- 权重为 signed int4 packed；
- activation 为 FP8；
- activation scale recipe `(1, -1)`；
- weight scale recipe `(1, 128)`；
- small-M 用 masked path，large-M 用 ragged path；
- backend 是 Mubin。

这不是 xLLM 当前 DeepSeek-V4 FP4 checkpoint 的等价格式。xLLM 当前格式是：

```text
weight: packed E2M1 FP4
scale:  E8M0 block scale
```

直接把 E2M1 nibble 当成 signed int4 会改变码表和数值，不能作为无损接入。
可选方案按正确性和性能排序：

1. **原生路径**：在 Mate/Mutlass GEMM 的 load/epilogue 内加入 E2M1 decode + E8M0
   scale，保留 xLLM checkpoint 语义；这是最终生产方案。
2. **实验路径**：加载时一次性转换为 S4 + BF16 scale，再使用 Mate S4FP8；需要
   对拍完整 MoE 输出，并评估转换损失和显存增加。
3. **实验路径**：加载时持久化转换为 FP8 blockwise weight，使用 Mate FP8 grouped GEMM；
   仅适用于转换开销不进入 decode，且误差/显存可以接受的场景。

`workspace_ds/tilekernels` 的 routing、group count、mapping、SwiGLU/FP8 quant
可以复用，但它没有完整 grouped GEMM，不能单独解决 xLLM 的 FP4 GEMM 瓶颈。

## 5. 建议的重新接入顺序

### P0-1：先重建并验收 Mate MODEL1 sparse decode

1. 使用新的 `--mate-root` 重新生成 h16 DSA decode AOT；
2. manifest 必须记录 `015b3643` 或实际 workspace_ds commit；
3. xLLM FFI 适配 current MUSA stream，减少独立 pooled stream 的 event/wait；
4. 固定 metadata、workspace、output 地址，避免 decode 每层 `empty`；
5. 对拍 SWA、C4、C128、sink、fragmented page、长上下文和四卡 MCCL；
6. 再开放 h8、batch>1、多 sequence。

### P0-2：保留 xLLM fused indexer，吸收 SGLang 的 cache/metadata

1. 不替换现有 `dsv4_indexer_paged_score_fused_radix_kernel`；
2. 把 SGLang 的 FP8 cache pack、page stride、logical-to-physical metadata 组织
   移植到 xLLM；
3. 将 Mate `fp8_paged_mqa_logits` 作为多序列或诊断 reference；
4. 仅在 profile 证明 score kernel 占主要时间时，才把 Mate 的 tile load 方式嵌入
   xLLM fused TopK；
5. 最终验收 TopK index 一致率，而不是只比较 attention 输出。

### P1：C4/C128 prefill 和 workspace 常驻

- 先接 SGLang 的 C4/C128 page/parallel reduce kernel；
- 将 host metadata 生成改成设备常驻或一次生成、多层复用；
- C4 使用 Mate MODEL1 pack prefill 时严格处理 token pack；
- C128 先做 fused vs fallback logits 对拍，再做单次执行和性能 A/B；
- prefill 仍保留 Torch fallback，但 MUSA graph capture 中应 fail-closed，不能
  静默调用会动态分配/同步的 Torch 路径。

### P1：MoE dispatch/layout 对齐，之后再做 GEMM

1. 先移植 SGLang 的 small-M masked / large-M ragged dispatch、assignment row、
   reorder 和 post-combine；
2. 用小矩阵 microbenchmark 对比 xLLM internal FP4、Mate S4FP8、Mate FP8；
3. 若 S4FP8 转换有明显误差，不能默认开启；
4. 最终把 E2M1/E8M0 解码放入 Mate/Mutlass GEMM load/epilogue，才算真正的 FP4
   tensor-core 化。

## 6. 当前不建议直接接入的路径

| 路径 | 原因 |
| --- | --- |
| SGLang full score + Torch TopK | 会重新生成完整 FP32 score tensor，T=1 延迟和显存都更差 |
| SGLang S4FP8 直接解释 xLLM FP4 | E2M1 与 signed-int4 码表不同，存在确定性精度错误 |
| 通用 Mate dense FlashAttention 替换 DSA | 不理解 C4/C128/SWA/physical TopK ABI，无法代替 compressed attention |
| 旧 `/workspace/mate` AOT | source provenance 不明，无法确认与 workspace_ds API/ABI 一致 |
| MUSA shape miss 后静默 Torch fallback | 会引入动态分配、host/stream 同步，Graph 和性能结论不可信 |

## 7. 验收矩阵

每个新 AOT 或 runtime route 必须至少完成：

| 维度 | case |
| --- | --- |
| 精度 | 短数学题、3815-token 检索 `7429`、256-token decode |
| cache | SWA、C4、C128、sink、fragmented page |
| shape | T=1、batch>1、多 sequence、h8/h16/h32 |
| attention | decode、prefill、长上下文、topk 512/1024 |
| 分布式 | 4 卡和 8 卡，MCCL，不使用 HCCL |
| 性能 | 单算子 latency、TTFT、TPOT、TGS、显存峰值、launch 数 |
| 稳定性 | 重复请求、256 输出、长输出、Graph capture/replay |

在设备恢复前只能完成源码、构建脚本和 ABI 检查；不能把旧 AOT 的结果冒充为
workspace_ds 新版本的验收结果。

## 8. 总结

新的参考源确实比之前使用的 SGLang/Mate 更适合 DeepSeek-V4 MUSA，但“全部直接
替换”不是正确方案：

- DSA：xLLM 保留 fused score+radix TopK，吸收 SGLang cache/metadata；
- Attention：优先接 Mate MODEL1 sparse MLA，统一 main/extra cache 和 workspace；
- KV cache/C4/C128：优先移植 SGLang MUSA TileLang pack/compress/transfer；
- MoE/GEMM：先复用 routing/layout 和 Mate grouped GEMM 框架，FP4 最终需要原生
  E2M1/E8M0 tensor-core 输入路径；
- 任何新默认路径都必须在 source pinned、AOT manifest、短数学题和长上下文检索
  通过后再打开。
