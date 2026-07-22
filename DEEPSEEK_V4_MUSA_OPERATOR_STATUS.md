# DeepSeek-V4-Flash MUSA 关键算子适配状态

更新日期：2026-07-16  
代码目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`  
当前分支：`deepseek-v4-flash-musa`  
当前提交基线：`a39c7d85`（工作区包含尚未提交的 C4/C128 prefill、DSA mapping 和
Mate workspace 改动）

## 1. 总体结论

DeepSeek-V4-Flash 已经具备 MUSA 多卡运行能力，当前四卡 `ep_size=4`
稳定基线已经通过短问答、数学、多事实检索、约 3.8k token 长上下文检索和
256-token 连续 decode。现有实现不是纯 Torch fallback，Gate、MoE routing、
FP4 unpack、部分 grouped GEMM、paged attention decode、KV cache transfer 以及
部分 DSA 已经有 MUSA custom kernel 或 Mate kernel。

当前需要区分三类状态：

1. **稳定主路径**：已进入启动脚本默认配置，并完成四卡服务精度验证。
2. **已接入、默认关闭**：单算子或部分服务场景已通过，但仍有形状、长度或性能限制。
3. **本轮实验路径**：代码和 AOT 已完成，单算子已对拍；服务级结果只对明确记录的
   形状、长度和卡组负责，不能外推到所有配置。

因此，目前可以认为模型功能和已验证范围内的精度是正确的，但不能认为所有关键算子
都已经达到生产最优性能。

## 2. 算子状态总表

| 模块 | 当前实现 | 默认状态 | 验收状态 | 结论 |
| --- | --- | --- | --- | --- |
| Gate TopK | MUSA fused hash/topk，失败时回 Torch native | 开启 | 四卡固定精度集通过 | 已稳定接入 |
| MoE route/combine | MUSA `moe_compute_index`、`moe_combine_result` | 开启 | 四卡固定精度集通过 | 已稳定接入 |
| SwiGLU | MUSA `act_and_mul` fused activation | 开启 | 随 MoE 端到端通过 | 已稳定接入 |
| FP4 unpack/dequant | MUSA fused FP4/E8M0 解码 | 开启 | fused/fallback 精度通过 | 已稳定接入 |
| MoE grouped GEMM | 大 token 走 Mate FP8 tensor-core，小 token 走 xLLM tiled FP4 | 开启 | 四卡短/长上下文及 256 decode 通过 | 已优化，但仍有 FP4 转 FP8 成本 |
| Dense/paged decode attention | xLLM MUSA paged kernel，直接读取 page table | 启动脚本开启 | kernel test 和四卡全套用例通过 | 当前稳定 decode 主路径 |
| Mate FlashMLA decode | Mate MP31 FlashMLA；兼容 compact bridge，或 128-page 到 64-page 零拷贝视图 + 单次 prepare kernel | 显式开启；推荐范围 `192<=kv_len<=512`，zero-copy 需显式开启 | 7 项单测中 6 passed、1 benchmark skipped；四卡短/长/256 decode 及重复请求通过 | 已通过当前 EP4 精度验收，仍保留 opt-in |
| Compressed KV decode | xLLM paged compressed cache + dense tail | 随 paged decode 开启 | kernel test、四卡用例通过 | 已接入，未完全 fused 成 MLA |
| DSA index cache | INT8 paged cache、FP16 scale、MUSA quant scatter/gather | index cache 默认开启；完整 indexer 需显式开启 | fragmented page 单测通过 | 数据通路已接入 |
| DSA indexer score/TopK | warp-parallel paged score + SGLang 风格 MUSA radix TopK，旧 score/AIR 为回滚 | warp/radix 默认开启；外层 fused indexer仍需显式开启 | Torch/AIR 集合对拍、四卡长检索及 128-token decode 通过 | decode 主体已优化，尚未合并两次 launch |
| Mate MODEL1 sparse DSA decode | 584-byte FP8 packed cache + fused physical mapping + Mate sparse MLA | 关闭 | 单算子、fragmented page、batch=2，以及四卡短/长/256 decode 通过 | 已接入；端到端仍受 bridge 开销限制 |
| C128 fused prefill | Mate sequence-pack AOT + 三次冗余逐元素 median + resident workspace | 关闭；heads=8/16，默认 `seq<=4096` | 单算子坏卡重复 100 组及四卡 3.8k 服务重复通过 | 可继续性能验收；单次 AOT 仍不稳定 |
| C4 fused prefill | MUSA metadata kernel + Mate MODEL1 单 softmax + tail padding | 关闭；还需 `ALLOW_UNSAFE=1` | 128/512 token output 存在非确定性误差 | 当前不可用于服务精度路径 |
| C4/C128 compressor pooling | xLLM MUSA fused layout + APE + softmax + weighted sum | 显式开启 | FP32/BF16 长序列 Torch 对拍、四卡 smoke 和 3815-token 检索通过 | 已接入；需保留两个 layer 级提交边界 |
| KV gather | xLLM MUSA gather kernel | 启动脚本开启 | cache 单测和服务精度通过 | 已稳定接入 |
| KV scatter | xLLM MUSA vectorized scatter | 关闭 | roundtrip 单测通过 | 服务长上下文验收不足 |
| FlashMLA cache layout | xLLM 128-token page 零拷贝解释为两个 Mate 64-token page；尾部清零与 query prepare 合并 | 随 zero-copy FlashMLA 显式开启 | layout、NaN tail、fragmented page、增长 decode、8/16 heads 测试通过 | `192..512` 服务路径可用 |
| MODEL1 DSA cache layout | 584-byte `[FP8 NoPE448 + BF16 RoPE64 + E8M0 scales]` | 关闭 | pack/dequant 与 Mate layout 对拍通过 | DSA fused 路径可用 |
| HC pre/post | `hc_pre` 部分 MUSA custom combine，其余 Torch MUSA 运算 | 混合实现 | 端到端精度通过 | 仍有融合空间 |
| 普通 FP8/E8M0 Linear | load 时 scale 转 FP32，forward 时 materialize/dequant + Torch matmul | fallback | 模型精度通过 | 功能可用，性能未优化 |

## 3. Attention 与 DSA

### 3.1 当前稳定 decode attention

主要文件：

- `xllm/core/layers/musa/deepseek_v4_attention.cpp`
  - `DSAttentionImpl::forward`
  - `DSAttentionImpl::paged_dense_attention`
  - `DSAttentionImpl::dense_attention`
- `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`
  - `deepseek_v4_paged_attention_decode`
  - `deepseek_v4_dense_attention_decode`

启动脚本当前默认启用：

```text
XLLM_DSV4_MUSA_PAGED_DENSE_DECODE=1
XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN=4096
XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED=1
XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN=512
```

该路径直接读取 `block_table` 和分页 KV cache，支持 SWA、compressed KV、
attention sink，并避免先 gather 全量 history 再做 Torch attention。超过已验证长度、
形状不兼容或 kernel 拒绝时，会回退到 gather+dense 路径。

### 3.2 Mate FlashMLA decode

主要入口：

- `deepseek_v4_dense_attention_decode.cu` 中的 Mate FlashMLA FFI bridge。
- `tools/mate_flashmla_ops/build_mate_flashmla_ops.sh`。
- `$FLASHINFER_OPS_PATH/mla_ops/mla_ops.so`。

当前已经完成：

- 保留兼容 compact bridge，并新增 xLLM 128-token page 到两个 Mate 64-token page 的
  zero-copy 视图，不再复制整段 KV history。
- `dsv4_prepare_zero_copy_mate_cache_kernel` 在一次 launch 中完成 Mate physical page table、
  活跃末页未写行清零、query NoPE/RoPE 拆分和 `cache_seqlens` 写入。
- `Dsv4MateFlashMlaWorkspace` 按线程复用 page table、query、output 和 LSE workspace，
  避免每层重复分配。
- 8/16 local heads、fragmented page、67/128/193/256 边界、NaN tail、sink、重复增长
  decode 和 256-token 单算子测试均通过。
- 四卡 EP4 下固定 smoke 重复 2 次、3815-token 检索、4229-token + 128 decode、
  256-token decode 及其重复请求均通过。
- 同卡单算子 A/B 中，zero-copy 在 `kv_len=193/256/511/512` 相对 paged fallback
  约为 `2.60~2.94x / 3.37~3.87x / 6.56~7.60x / 5.98~7.50x`；`kv_len=64`
  收益不稳定，因此不纳入默认路由范围。

当前限制：

- 默认候选范围为 `XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN=192` 到
  `XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN=512`；范围外回退 xLLM paged kernel。
- zero-copy 仍由 `XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY=1` 显式开启；未开启时使用
  兼容 compact bridge。
- 当前只完成单 batch、local heads=8/16 和 EP4 服务验收；batch>1、八卡 heads=8、
  `kv_len>512` 仍需验证。
- compressed KV/DSA 继续走 Mate MODEL1 sparse MLA 或 xLLM paged 路径，不能直接复用
  dense FlashMLA ABI。

因此 FlashMLA zero-copy 已完成当前目标区间的功能、精度和性能闭环，但仍是 opt-in
分段优化，不能替代全部 dense/compressed decode。

### 3.3 DSA indexer

主要文件与函数：

- `deepseek_v4_attention.cpp`
  - `DSAttentionImpl::compress_indexer_prefill_sequence`
  - `DSAttentionImpl::compress_indexer_decode_step`
  - `DSAttentionImpl::build_indexer_topk`
- `deepseek_v4_cache_ops.cu`
  - `deepseek_v4_indexer_cache_quant_scatter`
  - `deepseek_v4_indexer_cache_gather`
  - `deepseek_v4_indexer_topk`

已完成的数据通路：

1. index KV 写入 INT8 paged cache，scale 以 FP16 单独保存。
2. score kernel 直接从分页 INT8 cache 读取并反量化，不需要完整 BF16 gather。
3. logical TopK 通过 MUSA kernel 映射到 fragmented physical page。
4. 外层 `XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK` 默认关闭，可显式启用。

稳定路径已调整为“warp-parallel paged score + SGLang 风格 radix TopK”两阶段实现。
score kernel 对每个 head 分配一个 warp，并行完成 INT8 cache 反量化、dot、ReLU 和
head 权重归约；当前支持不超过 32 heads，四卡 EP4 的 16 local heads 已验收。
`XLLM_DSV4_MUSA_INDEXER_WARP_SCORE=0` 可回退原先逐 head 串行 reduction。radix
kernel 固定优化 DeepSeek-V4 的 `topk=512`，不支持的形状自动回退 AIR；当
`valid_count<=512` 时直接输出完整 causal index 集合，不再执行无意义的 score 计算。
score、AIR workspace 和临时 value tensor 使用 thread-local 常驻 workspace，避免逐层
重复申请。`XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK=0` 可显式回退 AIR。

当前未完成项：

- 原“score + sorted TopK”单 kernel 使用全局锁维护结果，`kv_len=1024, topk=512`
  实测约 `160.7 ms`，保持显式 opt-in，仅用于回归，不进入性能路径。
- 同卡 `kv_len=1024, topk=512` A/B：旧 score+AIR `0.6385 ms`，旧 score+radix
  `0.5763 ms`，warp-score+AIR `0.1504 ms`，warp-score+radix `0.0806 ms`；最终组合
  相对旧基线约 `7.92x`。它仍是 score 与 TopK 两次 launch，不应描述成真正单
  kernel 融合。
- 四卡同配置 3815-token 检索：radix `39.36 s`，AIR `41.26 s`，均正确返回
  `7429`；该单次端到端结果约提升 `4.6%`，仍需多轮统计降低运行波动影响。
- radix 还通过 4229-token prompt + 128-token decode，完整返回 `1..64`，耗时
  `97.64 s`；日志确认 `kv_tokens=954..1089` 持续命中 fused indexer 和 Mate MODEL1。
- warp-score+radix 再次通过同两类四卡用例：3815-token 返回 `7429`，4229-token +
  128-token decode 完整返回 `1..64`。关闭 trace 时分别为 `39.73 s` 和 `87.86 s`；
  因 trace 配置不同，不用后一个数字和上面的 `97.64 s` 直接计算加速比。
- C4 prefill 的 indexer query/compressor/score 仍主要由 Torch MUSA 完成；当前 fused
  score+TopK 只支持 `q_tokens=1` decode。

### 3.4 Mate MODEL1 sparse DSA decode

当前 DSA decode 不再只是 Torch gather fallback，已经接入 Mate MODEL1 sparse MLA：

```text
indexer TopK
  -> logical_to_physical_topk
  -> compressed FP8 packed cache + SWA FP8 packed cache
  -> Mate MODEL1 sparse attention
  -> compressed、SWA、sink 共用一次 softmax
```

关键入口：

- `kernel::deepseek_v4_mate_sparse_attention_decode`
- `DSAttentionImpl::mate_sparse_attention`
- `tools/mate_dsa_ops/build_mate_model1_dsa_ops.py`

已验证 8/16 local heads、fragmented page、不同 main/extra 长度和 batch=2。
该路径仍默认关闭。显式打开后，四卡 `MUSA_VISIBLE_DEVICES=0,4,5,7`、`ep_size=4`
已经通过短问答、数学、多事实、约 3.8k token 检索、约 4.2k token 长上下文
`1..64` 和 256-token `1..128` decode。最新一次 4.2k 长上下文请求为
`prompt_tokens=4229`、`completion_tokens=128`、`TTFT=39.5s`、`TPOT=419.3ms`；
256-token 请求返回完整 `1..128`，`total_latency=102.9s`。

本轮还完成了两项 bridge 优化：

- `Dsv4MateModel1Workspace` 常驻 `topk_length`、`extra_topk_length`、metadata 和
  output buffer，避免每个 layer/request 重复分配和构造临时 tensor。
- 新增 `deepseek_v4_prepare_mate_dsa_indices` MUSA kernel，在一次 launch 中完成
  compressed TopK 与 SWA logical-to-physical 映射，直接生成 Mate 所需的两个物理索引
  tensor；fragmented-page 对拍通过。
- Mate AOT module 保持 thread-local，首次 `LoadFromFile` 使用进程级 mutex 串行化。
  这样既避免多个同 NUMA worker thread 并发初始化时丢失 `dsa_decode_kernel`，也避免
  错误共享同一个 FFI module 导致四卡 layer 0 停滞。

Mate AOT 单算子本身约为 `0.0288 ms`，Torch reference 约为 `0.2485 ms`，约
`8.63x`；但服务端仍包含跨 stream FFI、metadata、MoE、通信和调度开销，当前约
4.2k 长上下文端到端还没有超过 fallback。因此当前结论是“kernel 已接入且正确”，
不是“端到端性能已经最优”。

### 3.5 C128 fused prefill

本轮新路径使用 Mate sequence-pack AOT：

- `kernel::deepseek_v4_mate_sparse_attention_prefill`
- `tools/mate_dsa_ops/build_mate_model1_prefill_ops.py`
- `tools/mate_dsa_ops/smoke_mate_model1_prefill.py`

2026-07-16 进一步定位后确认，Mate 单次 AOT 在部分物理卡和 heads=16/32 上存在
低概率 output 漂移，主要落在 128-dim segment，max-logit/LSE 通常仍正确。增加 consumer
SQMMA completion 和 shared-V handoff 同步后，heads=8 在 512/3815 tokens 各重复
100 次通过，但 heads=16 仍有低概率漂移，heads=32 即使三次冗余也不能稳定。因此
C++ bridge 只允许 heads=8/16，并默认连续运行 3 次 AOT 后逐元素取中值；heads=32
直接回退 Torch。

三次冗余在曾复现漂移的物理卡 3/6 上对 3815-token heads=16 各重复 100 组通过。
当前 `XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN` 默认 `4096`，覆盖固定 3815-token
检索；`XLLM_DSV4_MUSA_MATE_PREFILL_REDUNDANT_RUNS=1` 仅用于诊断单次 AOT，不作为
服务配置。

本轮优化点：

- AOT URI 带真实 compressed prefix 长度，例如 `_c1`、`_c2`，不再强制按 512 行
  参与 kernel；缺少 exact AOT 时仍可回退旧 512-prefix module。
- indices、lengths、row mask、sink、combined KV、max-logit 和 LSE workspace
  按 device/shape 线程局部常驻。
- host metadata 只在 shape 或 device 变化时生成和上传一次，不再每层每次生成。
- 去掉每次调用的 `torch::cat` 和临时 padded compressed tensor。
- 对任意真实序列长度按 `token_pack` 补齐 query/KV，kernel 完成后只返回真实 token；
  compressed prefix 仍按 `floor(seq_len / 128)` 计算，不会把 tail 当作有效 C128 行。

单算子结果（heads=16）：

| 序列长度 | output max abs | max-logit abs | LSE abs | fused | Torch fallback | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512，单次 AOT | 通过时小于 0.02 | 已对齐 | 已对齐 | 0.076 ms | 0.925 ms | 12.18x |
| 3815，单次 AOT | 通过时小于 0.02 | 已对齐 | 已对齐 | 0.620 ms | 15.616 ms | 25.19x |
| 3815，三次 AOT + median | 小于 0.02 | 已对齐 | 已对齐 | 2.356 ms | 15.633 ms | 6.63x |

这些是相同输入下的 attention output、max-logit 和 LSE 对拍，不是完整模型最终
logits，也不包含服务调度、projection、MCCL 和 HTTP 开销。端到端四卡服务已在
物理卡 4/5/6/7 上让 3815-token 检索连续 3 次返回 `7429`，日志确认每个 C128
layer/rank 均命中 `redundant_runs=3`。

### 3.6 C4 fused prefill

本轮新路径将 C4 compressed TopK 与 128-token SWA 合并为 640 个候选，使用一个
Mate MODEL1 softmax：

- `kernel::deepseek_v4_mate_c4_sparse_attention_prefill`
- `dsv4_c4_prefill_metadata_kernel`
- `tools/mate_dsa_ops/build_mate_model1_c4_prefill_ops.py`
- `tools/mate_dsa_ops/smoke_mate_model1_c4_prefill.py`

当前 C4 AOT 不能作为精度稳定路径。persistent 与 non-persistent module 都出现
output 非确定性：相同 seed、heads=16、seq=128 的 max abs 会在约 `0.00057` 与
`0.046` 之间变化；seq=512 也出现过 `0.034~0.039` 的失败结果。使用当前 Mate
源码重新生成 AOT 后仍可复现，说明问题不在旧 `.so` 或 xLLM metadata bridge。
因此除 `XLLM_DSV4_MUSA_MATE_C4_PREFILL=1` 外，还必须显式设置
`XLLM_DSV4_MUSA_MATE_C4_PREFILL_ALLOW_UNSAFE=1` 才会进入该路径。

metadata 和 workspace 均在 MUSA 侧常驻/生成。由于当前 Mate non-pack kernel 内部
按 64 heads 执行，bridge 显式将 8/16/32 local heads pad 到 64，再切回有效 heads，
避免原 kernel 的 LSE writeback 越界。

真实序列不再要求被 4 整除：bridge 将 query/KV 补齐到 4-token 边界，metadata kernel
使用独立的 real/padded length，padding 行不会读取越界或进入最终输出。

单算子结果（heads=16）：

| 序列长度 | output max abs | max-logit abs | LSE abs | fused | Torch fallback | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.000572 | 0 | 0 | 0.046 ms | 0.899 ms | 19.53x |
| 256 | 0.019232 | 0 | 0 | 0.085 ms | 0.939 ms | 11.07x |
| 512 | 0.015703 | 0 | 0.000001 | 0.181 ms | 0.786 ms | 4.34x |

当前仅部署了 heads=16 的 C4 AOT；八卡 heads=8 和 heads=32 module 尚未构建验收。
历史服务运行曾偶发命中 C4 fused prefill 并返回正确结果，但重复单算子已经证明结果
不稳定，不能据此宣称端到端支持。C4 服务默认继续使用 Torch fallback；C128 的
triple-median 路径状态见上一节。

### 3.7 C4/C128 fused compressor pooling

`deepseek_v4_compress_pool` 将 compressor prefill 中的 candidate layout、APE score、
softmax、KV 加权和求和合并为一个 MUSA kernel，接入以下两个调用点：

- `DSAttentionImpl::compress_prefill_sequence`：主 C4/C128 compressor。
- `DSAttentionImpl::compress_indexer_prefill_sequence`：C4 indexer compressor。

C4 使用通用 block kernel，支持 `compressor_coeff=2` 的前一块/当前块候选布局；C128
使用 256-thread、8-warp tiled reduction，每个 warp 连续处理 4 个 feature，将原先
每个 warp 只处理一个 feature 的 block 数降低约 8 倍。projection、RMSNorm 和 RoPE
仍沿用现有 Torch MUSA 路径。开关 `XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1` 默认关闭，
Torch fallback 保留。

3815-token、head_dim=512 的单算子 A/B：

| 路径 | Torch fallback | fused kernel | 加速比 |
| --- | ---: | ---: | ---: |
| C4 | 0.169974 ms | 0.070445 ms | 2.41x |
| C128 | 0.066062 ms | 0.054234 ms | 1.22x |

首次接入使用 CUDA compatibility stream，和 Torch MUSA 消费侧不一致；新增 kernel
现已收窄为 `c10::musa::getCurrentMUSAStream()`。但四卡长 prefill 证明 stream 一致还
不足以保证 MP31 多 rank 提交稳定：完全无同步会超过 300 秒，current-stream sync 也
不能消除 rank 停滞。将 `cudaDeviceSynchronize()` 放在 custom op 内部同样过早，实测
物理卡利用率出现 `100/0/100/100` 的 rank 失配。

最终实现把同步移到两个所有 rank 粒度一致的 layer 边界：

- 主 compressor 的 `compress_prefill_fused_pool` 完成后。
- 完整 indexer compressor 的 `prefill_indexer_compress_seq` 完成后。

`XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1` 控制这两个专用 device-sync；fused pool 开启时
默认启用。它不依赖全局 `XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES`，也不在 CUDA op 内
同步。关闭全局 stage trace/sync 后，四卡 EP4 smoke 三项全部通过；3815-token 检索以
`prompt_tokens=3815`、`completion_tokens=3`、TTFT `116.0s`、总耗时 `122.0s`
正确返回 `7429`。完整 cache 测试结果为 11 passed、3 benchmark skipped。

上表 C4/C128 微基准只计 custom kernel，不包含生产配置所需的 layer 级 device-sync，
因此可用于判断 kernel 本体收益，不能直接外推端到端加速比。后续应使用 MUSA event
或 rank 对齐的轻量 event/barrier 替代 device-wide sync，再重新做 TTFT A/B。

最新四卡物理卡 4/5/6/7 验收已将 C128 上限扩大到 4096，并通过三次 AOT 逐元素
median 处理单次 kernel 的低概率漂移。3815-token 请求在 C128 fused prefill 下连续
通过，完整 Mate DSA 组合的两次耗时为 `39.1/38.5 s`，均正确返回 `7429`。该结论
只覆盖 heads=16、EP4 和当前 AOT；heads=32、C4 prefill 及八卡仍保持 fallback/待验收。

## 4. KV Cache

### 4.1 通用与 paged cache

主要文件：

- `xllm/core/framework/kv_cache/deepseek_v4_kv_cache_impl.*`
- `xllm/core/framework/kv_cache/deepseek_v4_cache_policy.h`
- `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`

当前已经支持：

- BF16 cache slot scatter/gather。
- INT32/INT64 slot 和 block table。
- fragmented physical pages。
- indexer INT8 cache + FP16 scale cache。
- compressed cache 直接 paged decode，并附加尚未落盘的小段 dense tail。
- logical TopK 到 physical index 的 MUSA 映射。

`run_xllm_musa.sh` 默认启用 fused gather，但 vectorized scatter 仍是 opt-in。scatter
单测已经通过，后续需要补服务级 fragmented page、重复请求和更长上下文后再默认开启。

对于 MODEL1 DSA，compressed/SWA 的物理页映射已经从 host 侧 `arange`、两次通用
mapping 调用改为 `deepseek_v4_prepare_mate_dsa_indices` 单 kernel。当前接口按单个
sequence 传入 sequence id，服务主路径为 batch=1；batch>1 的 metadata 复用仍需单独
设计和验收。

### 4.2 两种 Mate cache layout 不可混用

当前存在两套用途不同的 layout：

1. **FlashMLA layout**：每个 token 为 576 个 BF16 元素，内容是 `[V512,Kpe64]`。
2. **MODEL1 DSA layout**：每个 token 为 584 bytes，内容是 448 个 FP8 NoPE、
   64 个 BF16 RoPE（128 bytes）和 8 bytes E8M0 scales。

前者服务 dense MLA decode，后者服务 sparse MODEL1 DSA。两者 ABI、page stride 和
量化方式不同，不能直接复用同一个 cache tensor。

## 5. Gate、MoE 与量化 GEMM

### 5.1 Gate 与 routing

主要文件：

- `xllm/core/layers/musa/deepseek_v4_gate.cpp`
- `xllm/core/kernels/cuda/moe/moe_gating_top_k_hash.cu`
- `xllm/core/kernels/cuda/moe/moe_compute_index.cu`
- `xllm/core/kernels/cuda/moe/moe_combine.cu`

Gate 的 logits GEMM 当前仍使用 Torch matmul，但 hash routing、sigmoid TopK、route
index 生成和 weighted combine 已使用 MUSA fused kernel，语义与 SGLang MUSA 路径
对齐。`XLLM_DSV4_MUSA_FUSED_TOPK` 和 `XLLM_DSV4_MUSA_FUSED_ROUTE` 默认开启，
并保留 Torch/CPU fallback 作为回滚路径。

### 5.2 FP4/E8M0 权重处理

DeepSeek-V4 routed expert checkpoint 不是“整个模型都是 E8M0”。expert weight
保留 packed FP4 `int8`，对应的 E8M0 scale 在加载时转为 FP32；推理只处理当前活跃
expert，不在模型加载时把所有 expert weight 全量展开为 FP32。

当前实现包含：

- `fp4_dequantize.cu`：selected expert FP4 unpack/dequant。
- `moe_fp4_grouped_gemm.cu`：xLLM internal tiled grouped FP4 fallback。
- `tools/fp4_moe_ops/fp4_moe_ops.mu`：FP4 转 blockwise FP8，再调用 Mate
  `ragged_moe_gemm_8bit`。
- per-device FP8 weight workspace cache，减少大 token prefill 重复分配。

### 5.3 grouped GEMM 当前性能路径

当前默认策略：

- token 数达到 64：packed FP4/E8M0 转 blockwise FP8，调用 Mate MP31 FP8
  tensor-core grouped GEMM。
- 小 token decode：使用 xLLM internal tiled FP4 grouped kernel，避免 FP8 转换和
  padding 成本。

已验证数据：

- `T=64`：Mate FP8 路径相对 fallback 约 2.22x。
- `T=128`：约 4.44x。
- `T=1`：仅约 0.093x，因此不能用于 decode 小 token。
- packed FP4 vectorized conversion 在 `T=64` 为 2.52x，在 `T=1024` 为 1.75x。

S5000 是 MP31，当前 MUSA 工具链的原生 FP4 SQMMA 只暴露给 MP32，且不是需要的
FP8 x E2M1 形式。因此目前无法直接实例化真正的 MP31 packed-FP4 W4A8 Mutlass
kernel。当前可行的高性能方案就是保留 checkpoint packed FP4，按活跃 expert 转 FP8，
再使用 Mate FP8 tensor core。进一步优化重点是把转换融合进 mainloop 或减少转换频率。

## 6. 其他算子

### 6.1 HC pre/post

`deepseek_v4_hc_pre_combine` 已有 MUSA kernel，但 HC 的 projection、coefficient、
residual mixing 仍由多个 Torch MUSA op 组成。功能和精度已通过端到端验证，尚未形成
完整 fused HC kernel，属于后续 P2 性能项。

### 6.2 普通 Linear 的 FP8/E8M0

普通 attention/MLP linear 的 FP8 scale 在 load 时转为 FP32；forward 时按需
materialize/dequant 到可计算 dtype，再进入 Torch matmul。该路径解决了模型加载和
精度问题，但会增加显存带宽与临时 tensor，尚未接 blockwise fused FP8 GEMM。

### 6.3 output projection 与同步

`o_b` projection 已支持 split/chunk，默认 chunk 为 128 token，用于控制峰值显存和
异步稳定性。连续短请求后直接执行长 prefill 时，较快 rank 会先提交多批 chunked
`o_b` MCCL all-reduce，而较慢 rank 仍在 C128 dense attention 中，最终形成 rank
提交失配。仅做 `musaDeviceSynchronize()` 仍可能等待尚未由 peer 提交的 collective。

当前单机 EP 修复由 `XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1` 控制：所有
`tokens > 1` 的 prefill 先由四个 worker 在 host barrier 对齐，避免短请求中的快 rank
提前提交 `o_b` collective；当 token 数超过 chunk 阈值时，再做本卡 device sync，最后
进入 chunked MCCL。decode 的 `tokens=1` 不走该 fence。启动脚本在 `NNODES=1` 时默认
打开，多机默认关闭；decoder stage 和 MoE all-reduce 的全局 device-wide debug fence
仍保持关闭。该修改解决稳定性，不等价于 fused projection 优化。

跨节点替代方案已做过单机 EP4 验证，但均未达到可启用标准：TorchMUSA 原生 MCCL
barrier 和额外标量 all-reduce 会改变现有 collective 提交序列并卡住长 prefill；复用
MCCL rendezvous TCPStore、以及使用独立 TCPStore 的 barrier 虽能完成 43 层 rank 对齐，
仍可能在 layer 0 前或最后一层 projection 后出现 rank 停滞。上述实验路径已撤回，当前
只保留单机 host barrier。多机方案需要先修正 attention 到 output projection 之间的
collective 顺序，再设计分层 host/store barrier 或 MCCL event，不能直接替换当前 fence。

## 7. 当前验证边界

已经确认：

- 当前代码可完整编译 `xllm` 和 `deepseek_v4_cache_ops_test`。
- 本轮新增 kernel 编译通过。
- `deepseek_v4_cache_ops_test` 当前 14 项中 11 passed、3 benchmark skipped；新增真实
  BF16、3815-token 的 C4/C128 compressor pooling 回归，物理卡 4/5/6/7 分别重复
  20 次均与 Torch reference 对齐。
- C128 heads=8 的 512/3815-token 单次 AOT 各重复 100 次通过；heads=16 使用三次
  AOT + median 后，在曾复现漂移的卡上重复 100 组通过。heads=32 保持 fallback。
- C4 persistent/non-persistent AOT 均复现 output 非确定性，当前不通过服务验收。
- 四卡显式启用 Mate MODEL1 DSA 后，短问答、数学、多事实、3815-token 检索、4229-token
  长上下文 decode 和 256-token decode 均通过；固定脚本新增了
  `long_context_decode_count_1_to_64`。
- 物理卡 4/5/6/7 上启用 C128 triple-median、fused indexer、Mate MODEL1 DSA 和
  FlashMLA layout 后，短问答返回 `首都`、数学返回 `17`；3815-token 检索连续 2 次
  返回 `7429`，分别耗时 `39.1/38.5 s`。日志确认四个 rank 均命中 fused indexer
  和 Mate MODEL1。
- 同一完整配置下，短 prompt 的 256-token decode 用时 `99.1 s`，完整返回
  `1..128`；4229-token prompt + 128-token decode 用时 `137.0 s`，完整返回
  `1..64`。
- 新 fused compressor pooling 使用真实 MUSA current stream，并只保留两个专用
  layer boundary sync 后，在无 trace、无全局 stage sync 的四卡 3815-token 检索中
  以 122.0 秒返回 `7429`。
- 加入 output projection prefill host barrier 后，同一服务连续 2 次短问答，再连续
  2 次 3815-token 检索全部通过；两次长请求分别用时 43.8 秒和 42.0 秒，均返回
  `7429`。关闭该 barrier 的重复场景会在 C128 attention/MoE rank 偏斜后超时。
- 撤回未通过的跨节点 barrier 实验并重新构建 clean host baseline 后，同一服务短问答
  以 8.9 秒返回 `首都`，随后 3815-token 检索以 43.0 秒正确返回 `7429`。
- 将 host-only barrier 扩展到短 prefill 后，同一服务连续 2 次短问答和 2 次 3815-token
  检索全部通过，短请求耗时 `9.1/1.5 s`，长请求耗时 `43.9/42.2 s`，均正确返回。
- 同步扩展版本通过数学 case `17`，以及 4229-token prompt + 128-token decode，耗时
  `106.9 s` 完整返回 `1..64`。
- 同一版本继续通过 4229-token prompt + 128-token decode，105.0 秒完整返回 `1..64`。
- warp-score、SGLang 风格 radix TopK 与 Torch/AIR 的 selected index 集合对拍通过；
  四卡真实 DSA 路径在 3815-token 检索正确返回 `7429`，并在 4229-token +
  128-token decode 完整返回 `1..64`。
- Mate FlashMLA zero-copy 在物理卡 4/5/6/7 的 EP4 完整配置中通过：固定 smoke 6/6、
  extended 3/3；3815-token 检索 43.9 秒返回 `7429`；29-token prompt + 256-token
  decode 两次分别为 85.0/75.8 秒并完整返回 `1..128`；4229-token prompt +
  128-token decode 104.0 秒完整返回 `1..64`。

尚未确认：

- 全局锁 single-kernel indexer 性能不合格，继续保持关闭；当前生产候选为 paged score
  + radix TopK，尚未完成 score/TopK 的真正单 launch 融合。
- radix 与 C4+C128、Mate MODEL1 DSA 的四卡长上下文和连续 decode 已通过，仍需补
  batch>1、八卡及多轮服务稳定性统计。
- C128/C4 fused attention 对完整模型最终 logits 的逐元素对拍；C128 已有固定答案
  端到端验收，但仍缺逐元素 logits dump/compare。
- C4 heads=8/32 AOT、八卡服务和 batch>1 prefill。
- output projection prefill barrier 当前只完成单机 EP4 验收；原生 MCCL barrier、
  额外 all-reduce 和 TCPStore barrier 的单机模拟均未通过，多机仍需先解决 collective
  顺序问题，不能直接复用进程内 host barrier。
- FlashMLA 的 batch>1、八卡 heads=8、`kv_len>512` 和更长时间多轮稳定性。
- 服务收到退出信号后，worker 均完成 unregister，但进程 teardown 仍可能 segfault；
  运行阶段精度不受影响，退出资源释放逻辑需单独定位。

## 8. 后续优化与验收优先级

### P0：先完成最新组合的正确性与性能闭环

1. 保持 `kv_len=1024, topk=512` 的 AIR vs radix vs global-lock A/B 作为回归门槛；
   radix 必须同时满足 selected-set 精度和优于 AIR 的性能条件。
2. global-lock single kernel 永久保持 opt-in；下一步参考 SGLang
   `fast_topk_transform_fused`，将 radix TopK 与 logical-to-physical mapping 合并，
   而不是继续维护串行插入路径。
3. C128 triple-median + Mate DSA 的四卡固定 accuracy、重复请求和长 decode 已通过；
   下一步固定相同卡组和 MoE 配置，补 trace-off 的 fused prefill on/off 多轮 A/B。
4. 完成 C128 的模型最终 logits 逐元素对拍；C4 在解决 Mate output 非确定性前继续
   保持 unsafe，不进入组合性能测试。

### P1：DSA 与 KV cache 真正融合

1. warp-parallel paged score 与 radix TopK 已完成；下一步评估 cooperative launch、
   tile pipeline 或 persistent kernel。在没有可靠跨 block 同步方案前，保留已验收的
   两阶段实现。
2. 将 C4 prefill 的 indexer projection、compressor、score/TopK 从 Torch MUSA
   逐步融合。
3. 在现有 compressed+SWA mapping kernel 基础上继续合并 launch metadata，减少 pooled
   FFI/event 和 host bridge 开销；当前 mapping 本身已经完成并通过对拍。
4. 补 heads=8/32、batch>1、八卡 MCCL 和 fragmented page 服务验收。

### P1：FlashMLA cache transfer

1. 已用专用 MUSA prepare kernel 和 128/64 page 零拷贝视图替换主路径的
   `index_select + compact + clear`，兼容 compact bridge 仅作为回滚。
2. 保持当前已验收的 `192..512` 路由，补 batch>1、八卡 heads=8 和多轮压力测试。
3. 对 `kv_len>512` 单独做性能/稳定性分段验收；compressed KV/DSA 继续通过 MODEL1
   sparse MLA 优化，不强行映射 dense FlashMLA。

### P2：MoE 与其他算子

1. 继续降低 active expert FP4->FP8 转换成本，评估 layer/device 级缓存收益。
2. 对 Gate logits GEMM、HC pre/post、普通 FP8 linear 和 output projection 做融合。
3. 保留 small-token internal FP4 kernel；不要把 prefill 优势路径强行用于 decode。

## 9. 当前推荐结论

- **可作为正确性基线**：默认 Gate/MoE fused 路径、Mate8 大 token MoE、xLLM
  paged dense/compressed decode、fused gather。
- **可继续做性能验收的候选优化**：Mate MODEL1 sparse DSA decode 的端到端 bridge、
  C128 triple-median prefill、paged score + radix TopK、Mate FlashMLA zero-copy。
- **暂不应默认启用**：C4 fused prefill、heads=32 C128 prefill、global-lock
  single-kernel indexer、`kv_len>512` FlashMLA、vectorized cache scatter。
- **最大剩余性能空间**：无串行锁的 fused indexer、DSA/FlashMLA cache transfer、
  C4 prefill indexer fusion，以及 HC/普通 FP8 linear 的融合。
