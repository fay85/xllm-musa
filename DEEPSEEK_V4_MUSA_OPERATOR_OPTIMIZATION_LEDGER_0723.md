# DeepSeek-V4-Flash MUSA 算子与优化尝试台账（2026-07-23）

## 1. 文档范围与当前快照

- 代码目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`
- 当前分支：`deepseek-v4-flash-musa-local-baseline`
- 当前已提交 HEAD：`391b428a Reduce DeepSeek V4 temporary tensor overhead`
- 相对远端：当前分支比 `origin/deepseek-v4-flash-musa-local-baseline` 超前 11 个提交。
- 通信后端：MUSA 使用 MCCL，不使用 HCCL。
- 默认执行模式：四卡 EP4、eager、Graph 关闭、custom allreduce 关闭、schedule overlap 关闭。
- 当前工作区还包含一条未提交的 shared-expert gate 融合实验路径，详见 4.10。

本文的状态定义如下：

1. **默认路径**：`run_xllm_musa.sh` 在 DeepSeek-V4 配置下会默认打开。
2. **opt-in 路径**：代码已接入，但必须显式设置环境变量才能进入。
3. **fallback**：shape、dtype、长度、AOT/FFI 加载或稳定性条件不满足时使用的保底路径。
4. **已验证**：至少有单算子对拍或明确的端到端 accuracy 日志。
5. **待验证**：只完成编译或静态接线，不能视为精度可用。

### 1.1 当前精度边界

最近一次完整固定精度集 `log/opt_to_mul_contig_0723/accuracy_fused.json` 覆盖并通过：

- 短问答：`首都`。
- 简单数学：`17`。
- 多事实检索：`3142` 和 `海松|Kim|3142`。
- 3815-token 长上下文检索：`7429`。
- 256-token decode：完整输出 `1..128`。
- 4229-token 长上下文 + 128-token decode：完整输出 `1..64`。

随后加入的 q RMSNorm 和 partial RoPE 分别通过了短问答、数学、`3815 -> 7429` 和
`1..128` 定向验收。`391b428a` 的 MoE combine/单 sequence 临时 tensor 改动通过了相关
kernel test，但受当前设备运行时异常影响，尚未在该提交后重新跑完整四卡 fixed smoke。
因此当前结论是：**已提交优化均有分项精度证据，但当前 HEAD 仍需在设备重启后补一次完整
四卡回归，才能形成新的最终精度签字。**

### 1.2 当前性能边界

当前可引用的 fresh eager 数据：

| case | TTFT | TPOT | TGS | 精度 |
| --- | ---: | ---: | ---: | --- |
| 64 prompt + 256 output | 8.440 s | 231.4 ms/token | 4.32 token/s | `1..128` 通过 |
| 512 prompt + 128 output | 4.444 s | 237.6 ms/token | 4.21 token/s | `1..64` 通过 |
| 3499 prompt + 1500 output | 服务日志约 31.5 s | 约 218.5 ms/token | 约 4.6 token/s | 性能请求生成 1500 token，但计数语义不能作为 accuracy pass |

这些数据距离 `TTFT < 1 s`、`TPOT < 50 ms`、`TGS >= 90` 仍很远。目标不能通过单个
小 kernel 达到，主要差距仍在 MoE T=1、43 层小算子调度、attention/DSA bridge、prefill
compressor/projection 和通信顺序。

## 2. 当前默认开关

以下值来自当前 `run_xllm_musa.sh`，是判断“实际走哪条路径”的依据。

| 模块 | 当前默认值 | 说明 |
| --- | --- | --- |
| schedule overlap | `false` | 避免 compressor/indexer sequence state 错位 |
| attention/layer/MoE 强制 sync | `0` | 全局 device fence 只用于 debug |
| compressed fallback/indexer | `1/1` | DeepSeek-V4 长上下文语义所需 |
| fused indexer TopK/score-radix | `1/1` | decode `q_tokens=1` 的 INT8 paged score + radix TopK |
| persistent compressor/indexer state | `1/1` | 避免每层重建状态 tensor |
| fused compressor pool | `1` | C4/C128 pooling custom kernel |
| Mate C128 prefill | `1` | heads=8/16、默认最大序列 4096 |
| Mate C4 prefill | `1` | h8 长序列默认借用 h16 ABI |
| Mate DSA decode | `1` | h16 单 sequence 可进入 |
| Mate DSA multi-sequence | `0` | 并发检索曾出现结果偏移 1 |
| Mate DSA h8 | `0` | 八卡长 decode 曾改变生成 token |
| paged dense decode | `1` | 最大总长 4096 |
| paged warp decode | `1` | 已验证安全范围最大 512 |
| Mate FlashMLA | 未设置，等价 `0` | opt-in |
| FP4 grouped max tokens | `1` | 默认只让 T=1 进入 xLLM grouped kernel |
| FP4 pair dequant/T1 route loop | `1/1` | 当前 T=1 主路径 |
| FP4 scale-group/warp-row/SGLang GEMV | `0/0/0` | 实验路径 |
| Gate GEMV | `1`，最大 token `4` | BF16 decode GEMV |
| fused partial RoPE | `1`，最大 token `4` | decode 小 token 路径 |
| q RMSNorm MUSA kernel | `1` | 替代 FP32 Torch 组合 |
| FP8 roundtrip fused | `1` | cache/activation roundtrip custom kernel |
| Mate FP8 Linear | `0` | 当前性能差于 BF16/MUDNN |
| fused HC pre decode | `1` | T=1 custom kernel |
| fused HC pre + norm | `1` | 当前 launcher 默认；保留显式回退 |
| Mate HC pre | `0` | opt-in |
| custom allreduce | `0` | 默认继续 MCCL |
| Graph | `ENABLE_GRAPH=0` | eager 基线 |

## 3. 算子状态总表

| 模块 | 当前主路径 | fallback 条件/路径 | 当前结论 |
| --- | --- | --- | --- |
| q RMSNorm | xLLM generic MUSA RMSNorm | 关闭开关后 Torch FP32 composition | 默认开启，分项精度通过 |
| HC pre/post | T=1 fused HC pre；HC post/combine MUSA kernel | 非 T=1、shape 不支持或关闭时 Torch MUSA | 可用，prefill 仍有 Torch 组合 |
| RoPE | T<=4 fused partial RoPE | token 超限、shape/dtype 不支持时 Torch split/rotate/cat | 默认开启，长短精度通过 |
| Q/K/V/O projection | common Linear + MUDNN/BF16；wo_a load 时 materialize | Mate FP8 Linear opt-in；不支持时 BF16 | 正确，仍是 to/mm/einsum 热点 |
| FP8 roundtrip | 单个 MUSA quant/dequant kernel | kernel 拒绝或关闭时 Torch max/scale/quant/mul/to | 默认开启，收益较小且波动 |
| Dense paged decode | xLLM paged compressed/dense MUSA kernel | 超长度/shape 后 gather + dense attention | 稳定主路径 |
| DSA indexer | INT8 paged cache + fused score/radix TopK | 不满足 topk/shape 时两阶段 radix 或 AIR | decode 主体已单 launch 融合 |
| DSA physical mapping | MUSA logical-to-physical + Mate indices prepare | 不支持时 gather/compressed dense | 已接入，仍是独立 launch |
| Mate sparse DSA | h16 single-sequence MODEL1 sparse MLA | h8、batch>1、ABI/.so 失败时 xLLM paged fallback | 默认候选，保护条件明确 |
| C128 prefill | Mate TileLang AOT + resident workspace | heads/长度/AOT 不支持时 xLLM/Torch compressed attention | 默认开启，但历史 AOT 非确定性仍需压力回归 |
| C4 prefill | Mate MODEL1，h8 可 pad 到 h16 ABI | unsupported shape/.so 失败时 xLLM/Torch | 默认开启，历史稳定性风险需保留记录 |
| KV cache | xLLM paged cache、FP8 packed DSA cache、INT8 index cache | vector scatter 关闭时通用写入 | 数据通路完整，transfer 仍可融合 |
| Gate logits | T<=4 BF16 MUSA GEMV | 大 token/无 BF16 权重时 FP32 Torch matmul | 默认开启，约 3.4x 单算子收益 |
| Gate TopK | fused hash 或 fused TopK | custom op 返回空后 native Torch | 默认开启，Gate 与 TopK仍是两次 launch |
| MoE T=1 | xLLM internal tiled FP4 pair-dequant route-loop | grouped kernel失败后 per-expert unpack + Torch matmul | 正确但仍是 TPOT P0 |
| MoE prefill | 当前 max-token guard 后多为 per-expert fallback | 可手动扩大 guard 进入 Mate/FlashInfer | 默认不是高性能 grouped GEMM |
| MoE combine | MUSA `moe_combine_result` | route op失败后 Torch index_add | 已接入，最近去掉 no-op to/contiguous |
| shared expert gate | Torch linear + sigmoid + mul + add | 当前即默认路径 | 新融合 kernel 仅编译，未完成 runtime 验证 |
| allreduce | c10d ProcessGroupMCCL | custom AR opt-in；不支持自动回 MCCL | MCCL 正确，custom AR 单算子快但服务限制多 |
| Graph | eager | `ENABLE_GRAPH=0` | 完整 Graph 实验因精度回归已回退 |

## 4. 各算子详细状态

### 4.1 q RMSNorm 与 HC pre/post

关键文件和函数：

- `xllm/core/layers/musa/deepseek_v4_attention.cpp`
  - `DSAttentionImpl::forward`
  - q path 的 generic MUSA RMSNorm 路由。
- `xllm/core/kernels/cuda/norm.cu`
  - 通用 RMSNorm kernel。
- `xllm/core/kernels/cuda/deepseek_v4_hc_pre.cu`
  - `deepseek_v4_hc_pre_decode`
  - `deepseek_v4_hc_rsqrt`
- `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`
  - `deepseek_v4_hc_pre_combine`
  - `deepseek_v4_hc_post`

当前接入：

- q path 原实现包含 `to(FP32) -> pow/mul/mean/rsqrt -> mul -> cast back`。当前默认调用
  xLLM 已有 generic MUSA RMSNorm，减少一串 `aten::to/mul/pow/mean`。
- T=1 HC pre custom kernel 在一个 block 内完成 RMSNorm、HC mix、stable sigmoid、softmax、
  Sinkhorn 迭代和 BF16 combine。HC post/combine 也已有 MUSA kernel。
- `XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE=0` 可退回 Torch MUSA；q RMSNorm 可用
  `XLLM_DSV4_MUSA_CUDA_RMS_NORM=0` 回退。

验证与尝试：

- q RMSNorm：短问答、数学、3815-token 检索和 256-token `1..128` 均通过。
- 早期 HC-only A/B：Torch HC fallback `TPOT=354.1 ms`，fused HC `309.2 ms`。
- 早期将 HC 与输出 RMSNorm进一步合并时，单轮为 `312.8 ms`，反而慢于 HC-only
  `309.1 ms`，当时默认关闭。后续为消除额外 norm/to 链又重新开放该开关；当前 launcher
  默认是 1，但还缺在最新 HEAD 上的独立重复性能 A/B。
- Mate HC pre 已有 FFI 接口，但默认关闭。原因是服务路径尚未证明优于当前 fused HC，且
  额外 FFI event/wait 会抵消 kernel 收益。

遗留问题：prefill 和非 T=1 仍包含 Torch MUSA 组合；HC/Norm 周边还有小 kernel launch，
最新完整 profile 应在设备恢复后重新采集。

### 4.2 Partial RoPE

关键文件：

- `xllm/core/kernels/cuda/deepseek_v4_rope.cu/.h`
- `deepseek_v4_attention.cpp::apply_interleaved_partial_rope`

当前接入：

- 对 T<=4 的 decode，将 NoPE passthrough、interleaved RoPE 正/反旋转和输出写入合并成
  一个 MUSA kernel。
- 原路径需要 `slice -> view -> mul/add -> stack/flatten -> cat`，会产生多次 `mul/cat` 和
  临时 tensor。
- token 数超过 `XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS`、dtype/shape 不支持或
  开关关闭时，自动使用原 Torch composition。

验证：fused 和 fallback 均通过短问答、数学和 `3815 -> 7429`；fused 还通过 256-token
`1..128`。当前没有观察到 RoPE 引入精度偏差。

遗留问题：prefill 仍走 Torch 路径；attention layout 的其他 `permute/view/contiguous`
没有被该 kernel 覆盖。

### 4.3 Attention Q/K/V/O projection 与 FP8 Linear

关键文件和函数：

- `xllm/core/layers/common/linear.cpp`
  - `musa_dynamic_fp8_linear_forward`
  - `materialize_musa_dynamic_fp8_weight`
  - `ColumnParallelLinearImpl::forward`
  - `RowParallelLinearImpl::forward`
- `deepseek_v4_attention.cpp::DSAttentionImpl::forward`
- `xllm/core/kernels/cuda/fp8_blockwise_linear.cu`

当前接入：

- checkpoint 的 FP8/E8M0 scale 在加载阶段转成 FP32 scale。默认 BF16/MUDNN 路径会把
  不支持直接参与 Torch matmul 的 raw FP8 权重 materialize 成可计算 dtype；不是每次
  forward 都把整模型重新转换。
- `wo_a` 由 grouped `einsum` 直接消费，不经过 common Linear，因此在
  `load_state_dict()` 后强制调用 `materialize_fp8_weight_for_musa()`。
- `5de07011` 对 Column/QKV/Row parallel linear 增加 no-op device cast 判断：tensor 已在
 目标 device 时不再调用 `.to(device)`。
- Mate blockwise FP8 Linear 已接入，但由 `XLLM_DSV4_MUSA_MATE_FP8_LINEAR=0` 默认关闭，
  可用 shape filter 单独测试某类 projection。

fallback：Mate op 未开启、scale shape 不匹配、dtype/shape 不支持、AOT/FFI 缺失时继续走
materialized BF16 + Torch/MUDNN matmul。

尝试结果：

- Mate FP8 Linear 精度 smoke 通过。
- 已测 projection shape 的性能只有 BF16 路径的约 `0.46x-0.72x`；完整组合 256 decode
  一度达到 `TPOT=339.3 ms`，差于约 285 ms 的较轻配置，因此没有默认开启。
- 根因不是 FP8 数学错误，而是 T=1 activation quant、workspace、FFI event/wait 和小矩阵
  kernel launch 成本高于节省的 GEMM 时间。

遗留问题：`wo_a` 每 token 每层仍有一次 `einsum`，profile 中恰好为 11008 次
（43层 x 256 token），累计约 844.9 ms CPU wrapper 时间。后续应比较 persistent
`bmm_out`/专用低-M projection，而不是直接默认打开当前 Mate FP8 Linear。

### 4.4 FP8 activation/cache roundtrip

关键文件：

- `xllm/core/kernels/cuda/deepseek_v4_fp8_roundtrip.cu/.h`
- `deepseek_v4_attention.cpp::fp8_act_quant_roundtrip_inplace`

当前接入：一个 MUSA kernel 内完成 64-element block max、scale、E4M3 roundtrip 和反量化，
替代 Torch 的 `abs/max/log2/ceil/clamp/pow/div/mul/to/copy` 链。默认开启。

fallback：dtype/shape/block size 不支持、kernel 返回 false 或显式关闭时，执行原 Torch
roundtrip，确保数值语义可回滚。

结果：fixed accuracy 通过；fused 与 fallback 的端到端 TPOT约为 228.5 与
231.1 ms/token，收益较小且在运行波动范围附近。它能减少 op 数，但不是 TPOT 主瓶颈。

### 4.5 Dense/paged attention decode

关键文件和函数：

- `xllm/core/layers/musa/deepseek_v4_attention.cpp`
  - `DSAttentionImpl::paged_dense_attention`
  - `DSAttentionImpl::dense_attention`
- `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`
  - `deepseek_v4_paged_attention_decode`
  - `deepseek_v4_paged_attention_decode_with_paged_compressed_kv`
  - `deepseek_v4_dense_attention_decode`

当前路由：

1. warp-fused paged decode：安全验证范围 `total_len<=512`。
2. 普通 paged decode：默认最大总长 4096。
3. shape、dtype、page table、长度或 kernel 条件不满足：gather KV/compressed KV 后走
   `dense_attention()`。

该路径支持 block table、SWA、compressed KV、attention sink 和 fragmented page。
`kv_len>1024` 不会自动 fallback；route trace 已在 `max_kv_len=3626` 时确认 layer 14..42
持续进入 Mate DSA/分页路径。512 是 warp kernel 的安全边界，4096 是当前 paged route 的
launcher guard，均不能误写成模型最大上下文长度。

失败尝试：早期放开 unsafe long warp kernel 后出现长序列精度和稳定性风险，后来增加
`XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN=512`；超限使用普通 paged
kernel，而不是强行走 warp kernel。

### 4.6 DSA indexer score、TopK 与 mapping

关键文件和函数：

- `deepseek_v4_attention.cpp`
  - `compress_indexer_prefill_sequence`
  - `compress_indexer_decode_step`
  - `build_indexer_topk`
- `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`
  - `deepseek_v4_indexer_cache_quant_scatter`
  - `deepseek_v4_indexer_cache_gather`
  - `deepseek_v4_indexer_topk`
  - `deepseek_v4_logical_to_physical_topk`
  - `deepseek_v4_prepare_mate_dsa_indices`

当前接入：

- index KV 以 INT8 写入 paged cache，FP16 scale 单独保存。
- decode `q_tokens=1` 时，fused kernel直接读取 paged INT8 cache，执行反量化、各 head dot、
  ReLU、head weighting，并由最后完成 score 的 block 在同一个 kernel 内执行 radix TopK。
- kernel 使用 completion counter + `__threadfence()`，不要求 cooperative grid barrier。
- TopK 固定优化 `topk=512`。若 causal valid_count<=512，直接输出全部合法 index，不做
  无意义 score。
- logical TopK 到 physical slot、compressed 与 SWA 两组 indices prepare 目前仍是后续
  独立 MUSA kernel，没有完全并入 score/TopK kernel。

fallback 顺序：

1. fused score+radix launch 条件或 occupancy 检查失败，退回 warp paged score + radix
   两个 kernel。
2. topk/shape 不满足 radix 特化时，退回 paged score + AIR TopK。
3. 外层 fused indexer 不满足 `q_tokens=1` 时，prefill 使用已有 Torch/xLLM 路径。

性能与失败尝试：

- 旧两阶段最快组合 `warp-score + radix` 在 `kv_len=1024, topk=512` 为约 0.0806 ms，
  相对最早 score+AIR 约 7.9x。
- 当前 completion-counter 单 launch 版本约比旧两 kernel 再快 22.4%，单算子精度通过。
- 更早的“每个 key block通过全局锁串行插入 topk”实现约 160.7 ms，比正确两阶段方案慢
  约 325 倍。该失败说明 single-kernel 本身不是目标，必须避免全局串行锁；该路径保持关闭。

遗留问题：prefill indexer projection/compressor 仍有 Torch 运算；physical mapping、Mate FFI
和 stream event/wait 仍未与 score/TopK 合并。

### 4.7 Mate MODEL1 sparse DSA decode

关键入口：

- `deepseek_v4_attention.cpp::DSAttentionImpl::mate_sparse_attention`
- `deepseek_v4_dense_attention_decode.cu::try_dsv4_mate_model1_sparse_decode`
- `kernel::deepseek_v4_mate_sparse_attention_decode`
- `tools/mate_dsa_ops/build_mate_model1_dsa_ops.py`

数据 ABI：

```text
indexer TopK
  -> logical/physical mapping
  -> 584-byte packed cache
     [FP8 NoPE448 + BF16 RoPE64 + E8M0 scales]
  -> compressed topk<=512 + SWA extra<=128 + sink
  -> Mate MODEL1 sparse MLA，一次 softmax
```

当前允许条件：BF16、head_dim=512、编译固定 softmax scale、page size=128、local heads=16；
heads=8 还需要显式开启保护开关。AOT `.so`、TileLang runtime、metadata function、cache、
indices 任一缺失都会返回空 tensor，上层继续 paged compressed/dense fallback。

当前默认只允许 single sequence。batch>1/multi-sequence 自动 fallback，因为并发两个
3815-token 检索时曾出现 `7428/2719`，而正确答案是 `7429/2718`。单独关闭 multi-sequence
Mate DSA 后 3 轮 6/6 通过，说明问题集中在 multi-sequence DSA metadata/workspace/stream
隔离，不是 C128 prefill 或 indexer 的单一错误。

heads=8 失败过程：单算子 batch=1/2 最大误差约 6.1e-5，看起来通过；但八卡 4229-token
长 decode 只能输出 `1` 或 `123456` 后提前停止。关闭 h8 Mate DSA 后同一 case 连续完整
输出 `1..64`，因此 h8 默认关闭。单算子小误差不能替代端到端 token 级验收。

性能：Mate AOT 单算子约 0.0288 ms，Torch reference 约 0.2485 ms，约 8.6x；但服务端
包含 mapping、metadata、FFI stream/event、MCCL 和 projection，端到端未证明更优。

### 4.8 C128/C4 prefill 与 compressor pool

关键入口：

- `try_dsv4_mate_model1_sparse_prefill`：C128。
- `try_dsv4_mate_model1_c4_sparse_prefill`：C4。
- `deepseek_v4_compress_pool`：C4/C128 compressor pooling。
- `tools/mate_dsa_ops/build_mate_model1_prefill_ops.py`。
- `tools/mate_dsa_ops/build_mate_model1_c4_prefill_ops.py`。

#### C128 当前路径

- 支持 heads=8/16、BF16、head_dim=512、默认 `seq_len<=4096`。
- 优先加载 exact compressed length AOT，缺失时退回固定 512-prefix AOT。
- query/KV/indices/row mask/sink/output/LSE 等 workspace 常驻并复用。
- 当前代码默认 `redundant_runs=1`；设为非 1 时执行 3 次 AOT 并用 MUSA median kernel
  逐元素取中值。

历史失败：同输入、同 AOT 在部分物理卡上出现低概率 output 漂移，主要在 128-dim
segment；heads=16 即使补同步仍偶发，heads=32 更不稳定。曾用三次 AOT + median 在问题卡
上重复 100 组通过，但代价从单次约 0.620 ms 增到约 2.356 ms。当前 clean baseline 又
恢复为单次执行并通过固定服务用例，但尚未在当前 HEAD/当前镜像上重做 100 组稳定性压力，
这是明确遗留风险。

fallback：heads=32、长度超 guard、compressed shape 不匹配、AOT/.so 缺失或 FFI 异常时
回 xLLM/Torch compressed attention。

#### C4 当前路径

- compressed top512 与 SWA 128 合并为 640 候选，Mate MODEL1 内共用一次 softmax。
- h8 长序列默认 pad 到 h16 ABI，返回后切掉无效 heads；若关闭兼容模式，h8 只允许
  `seq<=512`。
- metadata 由 MUSA kernel 生成，真实长度无需被 4 整除，padding 行不进入有效输出。

历史失败：旧 h16/h8 AOT 对相同输入重复执行会出现 0.00057 到约 0.046 的非确定 output
误差；重新生成 `.so` 后仍可复现，排除了旧产物和 xLLM metadata bridge 是唯一原因。
后续加入 h8->h16 ABI 和 workspace 修复后通过当前服务固定用例，因此 launcher 现已默认
开启；但完整最终 logits 逐元素对拍和更长重复压力仍应补做。

#### compressor pool 与同步尝试

- fused pool 将 layout、APE score、softmax 和 weighted sum 合并；C4 单算子约 2.41x，
  C128 约 1.22x。
- 首次接入使用 CUDA compatibility stream，与 Torch MUSA consumer stream 不一致。
- 改为 current stream 后，四卡仍出现 rank 提交偏斜；完全无同步会超过 300 秒，op 内
  `cudaDeviceSynchronize()` 又导致物理卡利用率出现 `100/0/100/100`。
- 最终把必要同步移到 compressor 和 indexer compressor 的 layer 边界。全局 attention
  stage sync 仍关闭，避免每个阶段都串行化。
- output projection 曾尝试原生 MCCL barrier、额外 allreduce 和 TCPStore barrier，均未
  通过单机长 prefill 验收；当前只保留可控的 chunk/local reduce 路径，多机 ordering 仍需
  单独设计。

### 4.9 Gate、TopK 与 routing

关键文件：

- `xllm/core/layers/musa/deepseek_v4_gate.cpp`
- `xllm/core/kernels/cuda/deepseek_v4_gate_gemv.cu`
- `xllm/core/kernels/cuda/moe/moe_gating_top_k_hash.cu`
- `xllm/core/kernels/cuda/moe/moe_fused_topk.cu`

当前调用：

1. checkpoint gate 权重原本为 BF16 时保留 BF16 副本。
2. T<=4 用 MUSA GEMV，FP32 累加，直接输出 FP32 expert logits。
3. hash layer 优先 fused hash route；普通 layer 用 fused score/TopK；custom op返回空时用
   native Torch。

fallback：大 token、没有 BF16 副本、dtype不支持或关闭 GEMV时，将 hidden 转 FP32 后
调用 `torch::matmul`。Gate GEMV 与 TopK仍是两个 kernel，不是完全单 kernel fusion。

结果：T=1,H=4096,E=256 单算子由 Torch 34.9-36.4 us 降到 MUSA 9.6-10.2 us，约
3.4-3.7x；完整 Gate stage 约降低 20.2%，短问答、数学、多事实和 256 decode 通过。

失败经验：把 256 experts 的 TopK直接塞到“每 expert 一个 block”的 GEMV kernel需要跨
block 全局同步，容易重新引入全局锁；当前没有采用这种实现。

### 4.10 MoE FP4 grouped GEMM、combine 与 shared expert

关键文件和函数：

- `xllm/core/layers/musa/deepseek_v4_moe.cpp`
  - `forward_with_selected_experts`
  - `apply_expert`
- `xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu`
  - `moe_fp4_grouped_gemm`
- `xllm/core/kernels/cuda/moe/moe_combine.cu`
  - `moe_combine_result`
- `tools/fp4_moe_ops/fp4_moe_ops.mu`

#### 权重和 dequant

- expert 权重保持 packed FP4，两个 E2M1 nibble/byte；E8M0 scale 在加载时保留 raw one-byte
  版本，同时生成 FP32 scale 供 internal fallback。
- 默认不会把所有 expert 永久展开成 BF16。T=1 kernel按选中 expert在计算中解包/dequant，
  避免全模型 materialize。

#### 当前 T=1 主路径

- `GROUPED_FP4_GEMM_MAX_TOKENS=1`，所以 decode T=1 进入 xLLM internal grouped kernel。
- pair-dequant 一次解两个 nibble并复用 scale；route-loop只遍历该 EP rank实际拥有的 route，
  避免为空 expert launch block。
- W13 -> SwiGLU -> W2 -> topk weight combine在自定义 kernel路径完成。
- scalar 0.685 ms、pair 0.440 ms、scale-group 0.426 ms、T1 route-loop 0.257 ms、SGLang
  GEMV 0.324 ms；当前 route-loop最快。
- `scale-group` 单算子略快于 pair，但四卡服务无稳定收益，默认关闭；one-warp-per-row更慢，
  默认关闭；SGLang-style GEMV也慢于 route-loop，默认关闭。

#### prefill 和外部 Mate/Mutlass 尝试

- 当前默认 max-token guard 为 1，因此 T>1 会跳过 grouped kernel，进入 MUSA route +
  per-expert `unpack_fp4_weight -> torch::matmul -> SwiGLU -> matmul`。这仍是 prefill TTFT
  的主要问题。
- 手动扩大 guard后可以尝试 Mate/TVM-FFI、FlashInfer TRTLLM ABI或 tools中的 Mate8
  FP8 grouped路径；任一 op、scale、dtype、metadata或 FFI失败都会返回空 tensor，再走
  internal/per-expert fallback。
- Mate8 曾修复 assignment offsets、空 expert、workspace cache、vectorized FP4->FP8、
  stream ordering 和真实路由下的 illegal memory access。修复后大 token单算子可对拍，
  但 active expert FP4->FP8 转换仍昂贵。
- Mate8 T=1 static route/persistent expert cache也做过实现。真实 T=1 shape一次 A/B仅
  `1.471 -> 1.415 ms`，约 1.04x；另一组服务 A/B反而慢约 18.4%。因此不默认使用。
- 基于 SGLang W4A8/Mutlass的真正 FP4 tensor-core模板在当前 MUSA 5.1 `mcc` 实例化阶段
  发生编译器崩溃，尚未生成可替换当前 T=1 kernel的生产 `.so`。这不是 timeout 参数问题，
  而是当前 compiler/template support 阻塞；应在 MUSA/mcc 5.2+ 环境继续。

#### combine 临时 tensor优化

`391b428a` 在 router weight已经是同 device FP32 contiguous时跳过
`to(device, FP32).contiguous()`，并在 single sequence attention/state persist中跳过
无意义 `cat`。相关 MoE combine 单测通过。

#### shared-expert gate 未提交候选

当前默认仍为：

```text
shared_experts(input)
  -> shared_gate linear
  -> sigmoid
  -> shared * gate
  -> routed + shared
```

工作区正在参考 SGLang MUSA `fused_share_gate_sigmoid_mul` 实现
`deepseek_v4_shared_expert_gate.cu`，并额外把 routed add融合到同一 store。当前状态：

- xLLM ABI、ops_api、MoE caller 和单测已接线。
- 完整 xLLM和测试二进制曾成功编译链接。
- 开关 `XLLM_DSV4_MUSA_FUSED_SHARED_EXPERT_GATE` 默认关闭。
- 已补 16-byte alignment guard，并按原 `mul` 后 `add` 的两次 BF16/FP16舍入顺序实现。
- runtime test进入 `[ RUN ] SharedExpertGateMatchesTorchReference` 后 60 秒超时；同一设备上
  SGLang原始 JIT op也在张量执行阶段卡住。当前无法判断新 kernel精度，不能提交为默认路径。

### 4.11 KV cache transfer/layout

关键文件：

- `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`
- `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`
- `deepseek_v4_attention.cpp::gather_cache`

当前已实现：

- 通用 paged KV cache和 fused gather。
- C4/C128/SWA 独立 state slots和 persistent state。
- indexer INT8 paged cache + FP16 scale quant scatter/gather。
- Mate MODEL1 584-byte packed DSA cache。
- logical-to-physical fragmented page mapping。
- FlashMLA 128-token xLLM page到两个64-token Mate page的 zero-copy解释和 prepare kernel。

fallback：vectorized cache scatter仍默认关闭；不满足 fused gather/scatter条件时用通用
Torch/xLLM cache写入或 gather。Mate layout和dense FlashMLA layout不能混用，compressed
DSA通过584-byte MODEL1 ABI，dense FlashMLA通过576 BF16 layout。

遗留问题：physical mapping、page-table准备、tail clear和Mate FFI尚未完全合并；batch>1、
八卡、sink/SWA/fragmented page服务压力覆盖仍需扩大。

### 4.12 Mate FlashMLA dense decode

关键入口：`try_dsv4_mate_flashmla_decode` 和 `tools/mate_flashmla_ops`。

当前状态：代码已支持 compact compatibility bridge和128/64 page zero-copy bridge，但
`XLLM_DSV4_MUSA_MATE_FLASHMLA` 默认关闭。shape、BF16/FP16、q_tokens=1、head_dim=512、
page size 64/128、`.so`/FFI、kv length任一不满足时返回空 tensor并走 xLLM paged decode。

验证：192..512 的 EP4 单算子/layout、fragmented page、NaN tail、sink、8/16 heads和服务
精度通过；zero-copy单算子在较长 KV 上有 2.6x-7.5x收益。

没有默认开启的原因：

- 旧服务组合 TPOT约慢 19.6%，kernel收益被 page table、FFI event/wait、metadata和周边
  projection抵消。
- 当前代码默认 max KV为4096，但实际充分验收区间仍是192..512；手动启用时应把 max显式
  设为512，不能把代码 guard当成性能/稳定性验收结论。
- batch>1、八卡 heads=8和kv_len>512仍未完成系统验收。
- compressed KV/DSA不能直接套dense FlashMLA ABI，必须继续使用MODEL1 sparse MLA。

### 4.13 MCCL 与 custom allreduce

关键文件：

- `xllm/core/framework/parallel_state/process_group.cpp`
- `musa_process_group.h`
- `musa_custom_all_reduce.cpp`
- `third_party/custom-all_reduce/`

当前默认：所有reduce走c10d/ProcessGroupMCCL。custom AR只有
`XLLM_USE_CUSTOM_ALLREDUCE=1` 时加载 `.so`；shape、dtype、world size、16-byte对齐、
size上限、group policy或`.so`不满足时自动回MCCL。

支持范围：单机IPC、world size 2/4/6/8、FP32/FP16/BF16、TP或moe_ep二选一。

结果：四卡 8 KiB/128 KiB/2 MiB为19.6/23.8/60.8 us，MCCL为
68.1/121.3/201.7 us，单算子约3.3x-5.1x；端到端3815-token TTFT曾从30.626 s降到
24.729 s，但短输入256 decode TPOT仅287.6 -> 285.5 ms，收益很小。

失败和保护：

- xLLM单进程多卡线程模式非确定性rank hang；改成每rank独立local worker后稳定。
- launcher在custom AR开启时强制`XLLM_FORCE_SPAWN_LOCAL_WORKERS=1`，显式关闭会直接报错。
- TP和moe_ep两个custom communicator同时开启曾死锁，因此当前只允许选择一个group，
  另一个继续MCCL。
- SGLang MP31 2-shot backend保留为实验构建；默认使用Qwen MUSA仓已验证的vLLM-style实现。

### 4.14 MUSA Graph

框架入口：

- `xllm/core/runtime/cuda_graph_executor_impl.*`
- `xllm/core/kernels/cuda/global_capture_instance.*`
- `piecewise_graphs.*`
- launcher：`ENABLE_GRAPH=1`。

尝试过程：

1. 参考可运行的Qwen MUSA Graph，补MUSA CUDA-compat build、persistent metadata和固定地址
   workspace。
2. 逐项排查HC pre、RMSNorm、RoPE、Gate、MoE、attention中的`torch::empty`、host item、
   dynamic shape、collective和stream sync。
3. capture/replay可以走到服务请求，短问答曾正确，说明并非完全无法capture。
4. Graph精度集结果：短问答通过；3815检索返回乱码/错误背景；256 decode变成
   `111112122122`。同一阶段eager也曾出现长检索错误，说明Graph实验改动污染了共享eager
   path，而不是只影响replay。
5. piecewise/global capture还存在每token重新准备/拷贝约99 KiB metadata的日志，固定开销
   没有真正消失；Graph性能没有形成稳定收益。
6. 最终用`0884fefa`和`ff2c3f44`回退Graph专用DeepSeek改动，恢复最后验证通过的eager
   accuracy baseline。当前Graph默认关闭。

根因归纳：DeepSeek-V4 decode含动态KV长度、indexer/DSA metadata、Mate FFI stream、MCCL、
per-layer workspace和host分支；仅让43层“能capture”不等于replay输入地址/metadata更新和
collective ordering正确。下一次应先做不含collective的固定shape子图，而不是直接恢复旧
完整Graph patch。

## 5. 其他已完成优化

### 5.1 DSA host metadata cache

`dsa_metadata.h/.cpp`保存host端q/kv长度，attention的`build_query_ranges/build_kv_lens`
优先复用，避免每层把device tensor转CPU再构造vector。该改动减少D2H、小copy和host同步。

### 5.2 no-op dtype/device conversion

- linear tensor已经在目标device时跳过`.to(device)`。
- Gate、MoE和attention中已经是目标dtype时不再重复`.to(dtype)`。
- MoE combine router weight已经FP32 contiguous时直接使用。
- 这些改动不改变数值，仅减少wrapper、copy和临时allocation；定向accuracy通过。

### 5.3 single-sequence临时tensor

- attention只有一个sequence时不再`torch::cat(outputs)`。
- persistent state只有一组slot/state时不再cat。
- 这些改动主要减少decode每层的`cat/contiguous/clone/empty`。

### 5.4 sync/trace策略

- 全局layer/attention/MoE device sync默认关闭。
- 仅保留历史上证明必要的特定compressor/FFI ordering。
- trace、verify和profile开关默认关闭，因为`.item()`、D2H和device sync会严重污染TTFT/TPOT。

## 6. Profile热点与当前解释

当前四卡256 decode trace：

| op/runtime | 累计时间 | 次数 | 解释 |
| --- | ---: | ---: | --- |
| `aten::to` | 35.63 s | 522076 | 嵌套CPU wrapper累计，不等于35秒纯device copy |
| `aten::mul` | 9.48 s | 231002 | Norm、RoPE、roundtrip、MoE/shared和attention组合 |
| `contiguous` | 4.60 s | 154933 | layout、cat、FFI输入和route临时tensor |
| `empty` | 3.88 s | 508215 | 大量小临时workspace |
| `einsum` | 0.845 s | 11008 | 每层每token的wo_a projection |
| MCCL allreduce annotation | 0.585 s | 11008 | 43层 x 256 token |
| `musaLaunchKernel` | 5.67 s | 1057406 | 每token每层大量小kernel |
| `musaStreamSynchronize` | 0.562 s | 137042 | wrapper/FFI/调试边界 |
| event record/wait | 0.237 s | 70955 | Mate FFI、collective、调度 |

`musaMemcpyAsync`的27.64 s是runtime API wrapper累计；trace中真实H2D+D2H仅约110 ms。
因此不能把27秒直接解释为PCIe带宽问题。真正问题是几十万次小API、小kernel和临时tensor，
需要融合/常驻workspace/Graph子图共同解决。

## 7. 失败尝试汇总

| 尝试 | 现象 | 已排除/定位 | 当前处理 |
| --- | --- | --- | --- |
| C4旧AOT | 相同输入output误差0.00057~0.046漂移 | 重编`.so`后仍复现，不是旧产物唯一原因 | h8借h16 ABI，保留fallback，继续压力验收 |
| C128单次AOT | heads=16低概率128-dim segment漂移 | 增加同步后仍偶发 | 曾用3次median保护；当前单次需补压力回归 |
| C128 heads=32 | 三次median仍不稳定 | TileLang schedule问题 | 直接fallback |
| h8 Mate DSA | 单算子小误差，但八卡长decode提前停止 | 关闭h8后端到端恢复 | 默认关闭 |
| multi-sequence Mate DSA | 并发答案7428/2719，正确应为7429/2718 | C128-only和fallback 6/6通过 | multi-sequence默认关闭 |
| global-lock TopK | 约160.7 ms，慢约325倍 | 串行锁插入是根因 | 永久不作为性能路径 |
| Mate8大token | 早期真实路由illegal memory access | 修assignment/empty expert/workspace/stream后单算子通过 | 默认guard不进入；仍需新编译器和服务A/B |
| Mate8 T=1 cache | 单算子约1.04x，服务慢约18.4% | quant/cache/FFI成本高 | 默认关闭 |
| SGLang FP4 GEMV | 单算子0.324 ms，慢于route-loop 0.257 ms | 当前shape不匹配其优势区间 | 保留opt-in |
| FP4 scale-group | 单算子略快，端到端无稳定收益 | 其他stage和波动抵消 | 默认关闭 |
| one-warp-per-row | 比pair-dequant慢1.2%-2.3% | block/occupancy收益不足 | 默认关闭 |
| Mate FP8 Linear | 精度通过但仅BF16的0.46x-0.72x | T=1 quant/workspace/FFI开销 | 默认关闭 |
| FlashMLA服务 | kernel快，服务TPOT慢约19.6% | bridge/event/metadata/projection开销 | 默认关闭，分段opt-in |
| fused compressor无sync | 四卡超过300秒/rank偏斜 | stream一致不等于rank提交一致 | 保留专用边界ordering |
| op内device sync | GPU利用率100/0/100/100 | 同步位置过早导致rank错位 | sync移到layer边界 |
| extra MCCL/TCPStore barrier | 长prefill未通过 | collective ordering未解决 | 多机方案待重做 |
| custom AR单进程线程模式 | 非确定性rank hang | spawn local workers稳定 | launcher强制spawn |
| custom AR双communicator | TP+moe_ep死锁 | stream/epoch ordering未验收 | 只允许二选一 |
| 完整Graph | 长检索和256 decode错误，eager也被污染 | 动态metadata/address/collective共享路径 | 回退到eager baseline |
| shared gate最新单测 | 进入test后60秒无进展 | SGLang原op同样卡，驱动状态异常 | 默认关闭、未提交、待重启验证 |

## 8. 当前设备环境阻塞

本轮四卡服务加载模型时发生OOM后，MUSA驱动未回收context。当前观测到：

- `mthreads-gmi`只枚举出6张卡，原8张中的两个PCI设备已消失。
- 多张卡显示约64-67 GiB显存占用或87%-100%利用率，但process列表为空。
- 空闲卡执行简单Torch MUSA bmm/einsum会长时间卡住。
- SGLang原始shared-gate JIT op和xLLM新增shared-gate test都在tensor runtime阶段卡住。
- timeout可以杀掉host进程，但显存残留继续增加。

这属于driver/device context残留，继续reset单卡会改变设备枚举并扩大问题。需要完整重启机器
或驱动后再做runtime验证。当前不能把该环境下的timeout归因到新kernel，也不能在此状态下
给出新的四卡accuracy或性能结论。

2026-07-23 本文收口时已执行以下增量构建：

```bash
ninja -C build/cmake.linux-x86_64-cpython-310 -j 16 \
  deepseek_v4_cache_ops_test xllm
```

`deepseek_v4_cache_ops_test` 和主 `xllm` 均成功链接。该结果只证明当前源码和新增
shared-expert gate ABI 可以编译、链接，不代表新增kernel已通过设备侧精度或性能验收。

## 9. 后续优先级与验收门槛

### P0：恢复环境并封闭当前HEAD

1. 重启后确认8张卡枚举、显存和process列表正常。
2. 重新编译当前worktree。
3. 跑fixed smoke全部8项，并跑4卡 64+256和3815检索。
4. 对未提交shared gate先做T=1/T=7单算子对拍和Torch/fused latency A/B；通过后独立commit。

### P0：MoE T=1真正低-M tensor-core化

1. 保留当前FP4/E8M0 ABI和route-loop作为reference。
2. 在MUSA/mcc 5.2+重新实例化SGLang W4A8设计 + Mate MP31 Mutlass框架。
3. 若原生FP4仍被编译器阻塞，比较selected-expert FP8/BF16 persistent cache低-M GEMV，
   但必须把weight conversion排除在steady-state计时之外。
4. 验收：逐元素/selected route对拍、空route、真实topk=6、四卡256 decode和长上下文。

### P0：attention/DSA bridge减法

1. 在当前single-launch score+radix后继续融合logical-to-physical mapping。
2. 缓存Mate metadata/workspace，减少FFI event/wait和host分支。
3. 对`wo_a einsum`实现persistent output + bmm/GEMV A/B。
4. 不扩大FlashMLA到>512，直到按192/512/1024/4096逐档通过精度和性能。

### P1：prefill

1. 对C128当前单次AOT做100组稳定性；失败则恢复3次median或修TileLang schedule。
2. 对C4 h16及h8->h16 bridge做最终logits对拍、重复请求和fragmented page。
3. 将prefill per-expert FP4 unpack+Torch matmul替换为稳定的大token grouped GEMM。
4. 重新定位compressor/output projection和MCCL前后的必要ordering，避免全局device sync。

### P1：Graph子图

先捕获固定shape且不含MCCL/Mate FFI的子图，逐项加入Gate、HC、MoE和attention；每增加一段
都做eager/Graph逐token logits或固定文本对拍。完整43层Graph不是第一验收目标。

## 10. 验收入口和证据文件

- fixed accuracy：`tools/deepseek_v4_flash_accuracy_cases.py`
- 一键smoke：`deepseek_v4_flash_accuracy_smoke.sh`
- 流式TTFT/TPOT/TGS：`tools/deepseek_v4_stream_benchmark.py`
- cache/indexer/Gate/FP4单测：`deepseek_v4_cache_ops_test`
- FlashMLA layout/decode：`deepseek_v4_flashmla_cache_layout_test`
- FP4/Mate microbenchmark：`tools/fp4_moe_ops/bench_fp4_moe_paths.py`
- custom AR benchmark：`third_party/custom-all_reduce/benchmark_custom_ar.py`
- 最近完整accuracy：`log/opt_to_mul_contig_0723/accuracy_fused.json`
- 最近decode profile：`log/profile_operator_summary_0723.txt`、
  `log/profile_runtime_top_0723.txt`
- q RMSNorm：`log/q_rms_generic_short_math_0723/`、`log/q_rms_generic_long_0723/`
- partial RoPE：`log/rope_verify_short_math_0723/`、
  `log/rope_verify_long_decode_limited_0723/`
- Graph失败对拍：`log_graph_iter/eager_accuracy_cases.json`、
  `log_graph_iter/graph_accuracy_cases.json`

## 11. 多 Codex 并行建议

当前会话没有可直接创建subagent的工具。可以并行启动多个Codex，但不能共享同一个可写
worktree：

1. 主worktree只做xLLM主线接入、四卡服务和commit。
2. 第二个git worktree只抽取/验证SGLang MUSA kernel，输出稳定C++ ABI、shape限制和单测。
3. 第三个git worktree只抽取/验证Mate AOT/Mutlass kernel，输出`.so`、manifest和microbench。
4. 每个候选算子通过单算子后，由主worktree以一个独立commit接入；禁止多个Codex同时修改
   `deepseek_v4_attention.cpp`或`deepseek_v4_moe.cpp`。

这样可以并行kernel研究，但不会把未验证实验、日志和主线精度baseline混在一起。
