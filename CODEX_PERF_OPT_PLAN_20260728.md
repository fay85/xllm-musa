# Codex 性能优化规划（xllm-musa，2026-07-28）

适用目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`

本文给 Codex 后续继续优化使用。当前阶段只根据仓内文档和历史日志做规划；不要把本文当作新 benchmark 结果。后续任何性能结论都必须在独占 8 卡、无 profiler 扰动、输出正确的前提下重新验收。

## 1. 目标和判定口径

用户当前目标是：

- TTFT `< 500 ms`
- TPOT `< 50 ms/token`
- TGS `> 25 tok/s`

注意：`TGS > 25` 比 `TPOT < 50 ms` 更严格。若 TGS 近似按 decode throughput 计算，TGS>25 需要有效 TPOT 低于约 40 ms/token，因此“TPOT 49 ms”不能宣称整体达标。

所有指标必须标清：

1. client TTFT 还是 server TTFT；两者不可混用。
2. cold / first-shape / warm；cold 和 first-shape 往往包含 AOT、workspace、buffer 初始化。
3. profiler 是否打开；profile 请求只用于归因，不可作为性能基线。
4. 输出是否完整正确；错误输出、少 token、timeout、no-content、被手动中断的请求都不能作为达标证据。

## 2. 当前可信状态

### 2.1 短请求：已经接近但未完全达标

可信短数学门禁来自 `DEEPSEEK_V4_MUSA_PRIORITY_OPT_0725.md` 中 Mate HC current-stream 与 TP custom allreduce 之后的三次 `137/7` client 流式结果：

| workload | TTFT | TPOT | TGS | 正确性 | 结论 |
|---|---:|---:|---:|---|---|
| `137/7` warm run 1 | 466.459 ms | 40.162 ms | 24.899 | 正确循环小数 | TTFT/TPOT 达标，TGS 略低 |
| `137/7` warm run 2 | 452.114 ms | 40.475 ms | 24.707 | 正确循环小数 | TTFT/TPOT 达标，TGS 略低 |
| `137/7` warm run 3 | 453.488 ms | 40.207 ms | 24.871 | 正确循环小数 | TTFT/TPOT 达标，TGS 略低 |

这说明短数学 happy path 已经非常接近 `TGS>25`，但还没有稳定越过 25。Codex 不能只围绕这个 case 做优化，因为同一文档还记录：

| workload | TTFT | TPOT | TGS | 结论 |
|---|---:|---:|---:|---|
| 64 prompt / 32 decode warm | 约 1.28–1.41 s client | 约 40–41 ms | 约 24–25 | TPOT 接近，但 client TTFT 不达标 |
| 64 prompt / 128 decode warm | 约 0.806 s | 约 55.8 ms | 约 17.9 | KV 长度增长后 TPOT/TGS 明显不达标 |

### 2.2 长序列：以正确 stream + 默认 Indexer 融合作为保守可信基线

主目录后续章节记录了长序列多轮实验。当前最稳妥的长序列正确基线是 stream accessor 修复后，默认 Indexer 融合开启、C4/C128 decode-compression fallback 保留的路径：

| workload | TTFT | TPOT | TGS | 正确性 | 来源/说明 |
|---|---:|---:|---:|---|---|
| 2.5K prompt + 1.5K decode warm | 约 2,476 ms | 71.09 ms | 14.07 | `1..750` 通过 | `DEEPSEEK_V4_MUSA_PRIORITY_OPT_0725.md` section 16.22 |

文档中也出现过更快但需要谨慎处理的实验线，例如 exact C4 prepare 后 `2.5K+1.5K` TPOT 约 48.5 ms 的记录、fused compression 后约 64–68 ms 的记录、split O_B 或 H64/mt32 的记录。Codex 必须先确认这些数字在同一二进制、同一权重、同一 launcher、同一严格 `1..750` 门禁下是否成立，不能把“错误输出的快结果”或“旧实验配置的快结果”直接提升为当前默认基线。

## 3. 已证明有效且应保留的路径

1. **Mate HC current-stream 修复**
   - 根因是 MUSA 默认/null stream 被当作“没有 stream”，导致 TVM FFI 仍可能沿用 TLS 中旧 pooled stream。
   - 修复后 Mate prenorm 与 xLLM fused HC finish 在同一 current stream 上顺序执行，消除约 49 ms/token 的 pooled FFI event handoff。
   - 后续不要回退到旧 pooled-stream HC 路径。若 AOT 缺失或 shape/dtype 不满足，应 fallback 到 xLLM fused HC，而不是同步整个 device。

2. **TP custom allreduce 仅用于 TP group**
   - repo-local `third_party/custom-all_reduce/build/libxllm_custom_ar.so` 可用时，为 TP group 启用，`moe_ep` 仍走 MCCL。
   - 必须保持 dtype、contiguity、world size、message size、single-node 等 gate。
   - 不要同时默认开启 `tp,moe_ep` 两个 custom communicator，历史有 deadlock 风险。

3. **out-of-place custom allreduce**
   - in-place 别名实验虽然单算子正确，但模型级 TPOT 比 out-of-place 慢约 19%–23%，已撤回。
   - 后续不要为了省 `empty_like` 把 input/output 指针合并为默认路径。

4. **默认 Indexer 融合在 stream 修复后可保留**
   - 保守 Indexer fallback 热态约 81.49 ms TPOT；默认 Indexer 融合热态约 71.09 ms TPOT，且完整 `1..750` 通过。
   - 新的主/indexer decode-compression gate 仍必须关闭，直到单独完成长精度门。

5. **h64 split64 保持默认**
   - split16/split32 单 kernel 正确，但模型级慢于 split64。
   - 不要继续把 split count 当作当前主要优化方向，除非有新的模型级瓶颈证据。

## 4. 已失败或不得默认开启的实验

| 实验/路径 | 结果 | Codex 处理 |
|---|---|---|
| in-place custom allreduce | 正确但模型级更慢 | 不再默认尝试；若重做必须说明新 kernel 读写依赖变化 |
| split16 / split32 h64 DSA | 单 kernel 通过，模型级短/长均慢 | 保持 split64 |
| `split_o_b_proj=0` | 2.5K+1.5K 输出错位/少 token | 默认保持 split=1；若优化 O_B，必须逐层对拍 local output、AR output、residual |
| fused main/indexer decode compression | 多次在第 293/331/342/419/442 等位置错位，或未完成 stream-fix 后完整验证 | 默认关闭；必须先做 state/cache 指纹和同 stream event 对比 |
| scheduler overlap | 首个 64+32 请求超过 3 分钟无 JSON | 保持关闭 |
| full-service 长 KV fine-grained attention profiler | 无 content token、无 profile 行、服务需 kill | 不作为 baseline；只允许低扰动 representative-layer 或 standalone harness |
| piecewise Graph warmup 大 shape | OOM/HWR，未进入有效 replay | Graph 仍为 P1，eager 稳定后再做 |
| broad Mate FP8 Linear | 多数真实 shape 慢于 BF16，部分精度失败 | 不开全模型默认；只允许 shape-specific gated 实验 |

## 5. 后续优化优先级

### P0-1：短请求 TGS>25 的最后缺口

目标：在保持 `137/7` 正确和 64/32、64/128 不回退的前提下，把短 warm TGS 从 24.7–24.9 稳定推到 25 以上。

Codex 应做：

1. 固定当前正确默认路径，先整理 baseline 表：`137/7`、64/32、64/128。
2. 不再只看 TPOT<50；计算 TGS 是否稳定 >25。
3. 排查短请求仍接近 40 ms/token 的组成：
   - attention prepare / sparse attention / O_A / O_B；
   - MoE stage1/stage2 / shared expert；
   - TP custom AR 的 local compute、collective、rank arrival；
   - host scheduler、HTTP/SSE 首 token 可见延迟。
4. 每次只改一个 gate。短请求通过后，立即跑 64/32 和 64/128，避免只优化 `137/7`。

验收：三轮以上 `137/7` warm client TGS 都 >25，且 64/32 client TTFT 不再明显高于 500 ms，64/128 TPOT 不高于 50 ms。

### P0-2：长 KV decode 的 attention / state / cache 路径

当前 2.5K+1.5K 的 TPOT 仍约 71 ms，主要差距在长 KV attention、compressed C4/C128、Indexer/cache state、MoE/EP rendezvous。下一步不要再泛泛优化 O_B 或 split 数，而要做可归因实验：

1. KV bucket A/B：512、1024、2048、4096。
2. C4 与 C128 分开统计。
3. sink/SWA 与 fragmented page 必须覆盖。
4. 对任何 compressor/indexer state 改动，必须在 128-token 物理页边界、token 300–500 附近、长 decode 1.5K 全程抓指纹。
5. stream/event 改动必须证明 producer/consumer 同 stream 或有明确 event wait；禁止用全局 device synchronize 掩盖 bug。

建议 Codex 输出的中间证据：

- fallback 与新 path 的 per-token state hash；
- `persist_sequence_state` 前后 cache 指纹；
- Indexer logical topk、main physical index、SWA extra physical index 对比；
- 第一个 mismatch token 前后 8–16 个 token 的 metadata dump；
- 无 profiler 的完整 `2.5K+1.5K` 性能和严格正确性。

### P0-3：MoE/EP dispatch-combine 与 rank rendezvous

Mate HC current-stream 后 attention 是第一瓶颈，但长序列和 prefill 仍受 MoE/EP rank 到达、expert skew、padding 和 host rendezvous 影响。Codex 不应只替换 custom allreduce kernel，而应拆 rank 等待边界：

1. route histogram：每层、每 rank、每 expert 的 token 数。
2. padding ratio：真实 token rows 与 padded rows。
3. stage1 arrival time、stage1 compute、stage2、combine、shared expert 分离。
4. EP collective wait boundary 单独记录。
5. 若考虑 `moe_ep` custom communicator，必须先解决 TP+EP 双 communicator 初始化顺序和资源隔离，不能直接默认开启。

### P1：Graph / piecewise Graph

Graph 只能在 eager 稳定后做。进入 Graph 前必须满足：

1. eager 默认路径完整通过短数学、64/32、64/128、2.5K+1.5K、3815 needle。
2. 新增 stream/state/cache path 没有靠同步规避正确性问题。
3. Graph warmup shape 不超过 token bucket 和显存峰值。
4. Graph replay 结果必须与 eager 同输出；Graph 不能被用来隐藏 stream lifetime bug。

## 6. Codex 补丁契约

每个 Codex patch 只能包含一个 kernel/runtime gate 的实质变化。每个 patch 必须写明：

- 改动文件和入口函数。
- runtime gate / env var，默认值，fallback 条件。
- shape、dtype、device、contiguity、world size、backend、ratio、M/batch-forward-type 约束。
- 预期命中的 workload。
- 不命中时的 fallback path。
- 正确性门禁和性能门禁。
- 若失败，如何自动或手动回滚。

禁止事项：

- 生产路径加入 CPU copy、`item()`、大日志、全局 synchronize。
- 把 profiler 请求数字写入 baseline。
- 把错误输出或少 token 的快结果写入“优化成功”。
- 同时改 attention、MoE、custom AR、Graph 多个 gate。
- 并发跑两套 TP8 服务或与其他会话共享 8 卡。

## 7. 推荐实验矩阵

| 阶段 | workload | 目的 | 晋级条件 |
|---|---|---|---|
| sanity | `137/7`，短数学 | 检查小数/采样/首 token | 答案正确，TTFT/TPOT/TGS 不回退 |
| short count | 64+32 | 检查短上下文计数和 client TTFT | `1..16` 完整有序，TTFT 接近 500 ms |
| KV growth | 64+128、2.5K+64 | 检查 KV 增长造成的 TPOT 回退 | TPOT 不超过 50 ms，输出完整 |
| long strict | 2.5K+1.5K | 主长 decode 正确性门 | 严格 `1..750`，1500 tokens 完整 |
| retrieval | 3815-token needle | 长 prefill 和检索正确性 | 返回 `7429` |
| stability | 重复 warm 请求 | 检查 stale allocation/teardown | 无 hang、无 HWR、无 partial stream |

任何阶段失败时，不允许继续把该 path 的性能数据用于目标结论。

## 8. 关键源码入口

- Attention / DSA：`xllm/core/layers/musa/deepseek_v4_attention.cpp`
- Decoder 编排：`xllm/core/layers/deepseek_v4_decoder_layer.cpp`
- Dense/paged decode：`xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`
- Indexer：`xllm/core/kernels/cuda/deepseek_v4_mate_indexer.cu`
- Cache/compression：`xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`
- HC pre/head：`xllm/core/kernels/cuda/deepseek_v4_hc_pre.cu`，`xllm/core/kernels/musa/deepseek_v4_hc_head.cu`
- MoE：`xllm/core/layers/musa/deepseek_v4_moe.cpp`，`xllm/core/kernels/musa/deepseek_v4_mega_moe_pre_dispatch.cu`
- Gate/TopK：`xllm/core/layers/musa/deepseek_v4_gate.cpp`，`xllm/core/kernels/cuda/moe/moe_fused_topk.cu`
- Custom AR / MUSA ops：`xllm/core/kernels/musa/musa_ops_api.h`
- Profile 工具：`tools/analyze_dsv4_deferred_profile.py`

## 9. Codex 下一步执行清单

1. 先只整理当前默认配置和 baseline，不改代码。
2. 选择一个 P0 方向：短 TGS closure、长 KV state/cache、或 MoE/EP arrival。不要同时做三个。
3. 为该方向加最小 instrumentation，不能扰动整模性能路径。
4. 通过 sanity 和短 count 后再跑长 strict。
5. 若完整正确性失败，先定位 mismatch token 和 state/cache 指纹，不要继续调性能。
6. 若完整正确性通过，再做至少两轮 warm no-profile A/B，并记录 exact env、commit、model、endpoint、端口、卡占用状态。
7. 只有所有门禁通过，才把 gate 候选加入默认配置。
