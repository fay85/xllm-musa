# DeepSeek-V4-Flash MUSA 状态与执行计划（2026-07-23）

代码目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`

分支：`deepseek-v4-flash-musa-local-baseline`

## 1. 当前基线

- 当前代码基线提交：`c4b5ff27 Stabilize four-card MUSA custom allreduce`。
- 当前工作区包含本轮待验收的算子改动；历史日志、trace 和 core dump 均为
  untracked，不纳入提交。
- 当前基线使用 MUSA + MCCL，四卡 `EP=4`，Graph 默认关闭。
- 2026-07-22 重新编译后完成四卡 fixed accuracy smoke：
  - 短问答正确返回“首都”。
  - 简单数学正确返回 `17`。
  - `3815 prompt_tokens` 长上下文检索正确返回 `7429`。
- 上述 fresh 验收报告：`log/rollback_accuracy_20260722/fused.json`。

这说明 `ff2c3f44` 是当前可继续开发的正确性基线。它不等于 Graph、custom
allreduce 和所有 opt-in Mate 路径均已验收。

## 2. 当前算子状态

| 模块 | 当前主路径 | 当前结论 | 本轮关注点 |
| --- | --- | --- | --- |
| Gate/TopK | MUSA fused gate hash/topk；不支持形状回退 Torch | 已通过端到端精度 | 本轮不改 |
| MoE route/combine | MUSA route/combine、SwiGLU、FP4 unpack；T=1 使用 xLLM tiled FP4 | 正确，但 decode 性能仍受 T=1 GEMM 限制 | 本轮只观察 Graph/通信影响 |
| Indexer score/TopK | INT8 paged index cache，MUSA fused dequant/score/radix TopK | decode `q_tokens=1` 已接入 | 验证 `kv_len>1024` 是否仍命中 |
| DSA decode | 单 sequence、四卡 heads=16 优先 Mate MODEL1 sparse MLA；不满足条件时走 xLLM paged compressed/dense fallback | 3815-token 检索已通过 | 检查是否存在长度阈值 fallback，并消除无必要回退 |
| DSA prefill | C128 Mate prefill 与 C4 Mate prefill 受环境开关控制；失败时回 Torch/xLLM compressed attention | 当前精度基线可通过 3815-token 检索 | 分清“prefill 路由限制”和“decode >1024” |
| Compressed KV cache | FP8 packed cache、INT8 index cache、page table/physical mapping | fragmented page 和长检索历史已验收 | 验证长序列 page mapping 日志 |
| Dense paged attention | xLLM MUSA paged decode，默认最大总长 4096 | 稳定 fallback | 避免把该稳定回退误判为 DSA 长度限制 |
| MCCL collective | `ProcessGroup::allreduce` 调用 Torch c10d/MCCL | 正确，但每层 EP allreduce 有调度开销 | 调研并接入可回退的 custom allreduce |
| Graph | 框架有 Graph 开关；DeepSeek-V4 之前的完整 Graph 改动因动态 metadata/地址和长 decode 精度问题已回退 | 当前生产基线关闭 | 仅在 eager 精度基线不变的前提下重新接入并 A/B |

## 3. DSA 长序列问题的判定标准

“序列长度超过 1024”需要区分三个阶段：

1. **Prefill**：`q_tokens>1`，使用 C4/C128 compressed prefill；不走 decode DSA kernel。
2. **首 token decode**：例如 prompt 为约 3.5K 时，`kv_len>1024`，应生成
   `topk<=512` 并进入 Mate MODEL1 sparse decode。
3. **后续 decode**：随着 KV 增长，应持续进入同一路径，不能因 `kv_len>1024`
   静默改成完整 gather + Torch dense attention。

当前代码中的 Mate MODEL1 ABI 固定的是 `topk=512`、SWA tail `<=128` 和 page
size `128`，不是把 KV 总长度限制为 1024。是否回退必须通过 route trace 和 kernel
返回状态实测，不能只根据输出正确推断。

验收要求：

- 使用 `kv_len>1024` 的请求开启 route trace。
- layer 级日志确认 indexer、logical-to-physical mapping、Mate DSA 命中。
- 与强制 fallback 配置对比最终文本/固定检索答案。
- 至少覆盖 `3815 + 短 decode` 和 `约 3.5K + 1.5K decode`。

## 4. 本轮执行顺序

### P0：固定并提交当前状态

1. 保留 `ff2c3f44` 作为精度基线。
2. 提交本状态文档，不提交日志、core dump、AOT 产物或临时文件。

### P0：3.5K 输入 / 1.5K 输出实测

1. 四卡、MCCL、eager 模式启动服务。
2. 使用确定性请求，记录服务返回的实际 `prompt_tokens` 和
   `completion_tokens`。
3. 流式记录首 token 时间和各 token 时间，计算：
   - `TTFT = first_token_time - request_start`
   - `TPOT = (last_token_time - first_token_time) / (output_tokens - 1)`
   - `TGS = 1 / TPOT`
4. 保存请求、响应、环境变量和服务日志，禁止引用旧机器或旧分支数据。

当前 fresh 结果（四卡 EP4，eager，3499 prompt tokens，1500 generated
tokens）：

- 服务日志：`TTFT=31.542 s`、`avg TPOT=218.5 ms/token`、
  `TGS=4.6 tokens/s`。
- 测试请求完整生成 1500 tokens，`finish_reason=length`。
- 该性能请求要求模型在重复英文背景后连续计数。模型输出到 `1..45` 后连续生成
  BOS special token，因此该请求只作为性能测量，不作为 accuracy pass。
- 测试工具：`tools/deepseek_v4_stream_benchmark.py`。流式响应没有 usage 时，工具在
  `finish_reason=length` 下使用请求的 `max_tokens` 计算 TPOT，并记录 token 计数来源。

### P0：DSA `kv_len>1024` 路由验证与修复

1. 用 trace 确认 indexer 和 Mate DSA 实际路由。
2. 若存在硬编码长度阈值，扩大到 cache/page-table 实际容量。
3. 若是 AOT ABI、metadata 或 physical index 失败，保留稳定 fallback，同时修复
   原因并增加边界测试。
4. 修复后重新跑 3815-token 检索、256-token decode 和 3.5K/1.5K。

当前结果：

- route trace 在 `max_kv_len=3626` 时确认 layer 14..42 均进入
  `DSV4_MATE_MODEL1`，未发现 `kv_len>1024` 的长度阈值 fallback。
- 当前 Mate MODEL1 的固定约束是 `topk<=512`、SWA tail `<=128`、page size
  `128`，不是 KV 总长度 1024。
- 关闭 Mate DSA、关闭 Mate C4、关闭 Mate HC Pre、完全关闭 Indexer 后，3499
  英文计数请求仍在同一位置转为 BOS；因此这些模块都不是该现象的单一根因。
- 完全关闭 paged dense decode 后该请求更差（只输出 `1`），说明通用
  gather+dense fallback 不是更准确的替代路径。
- 默认 eager 的固定精度基准 fresh 通过：`3815 -> 7429`；将
  `MAX_TOKENS_PER_BATCH` 恢复到 8192 后，`4229 prompt + 128 decode` 完整返回
  `1..64`。当前分支在既有 accuracy smoke 范围内精度正常。

### P1：custom allreduce

1. 先对比本仓库、可用 xLLM MUSA 参考仓和 SGLang MUSA 实现。
2. custom allreduce 必须位于 `ProcessGroup`/并行状态层，DeepSeek MoE 不直接绑定
   某个通信库私有接口。
3. MUSA 使用 MCCL；不得引入 HCCL 路径。
4. 新路径必须 opt-in，初始化或形状不支持时回退 c10d/MCCL。
5. 做四卡 BF16 不同元素规模 allreduce 数值对拍、连续调用稳定性和端到端 A/B。

当前结果：

- 已将 custom allreduce Torch dispatcher ABI 集成到
  `third_party/custom-all_reduce`，并接入原生 `USE_MUSA` 与当前实际使用的
  `XLLM_TORCH_MUSA` process group。默认 kernel 改为 Qwen MUSA 参考仓已验证的
  vLLM-style 实现；SGLang MP31 2-shot kernel 保留为实验编译后端。
- 新路径默认关闭；仅处理单个 TP 或 `moe_ep` process group、world size
  2/4/6/8、FP32/FP16/BF16、16-byte 对齐且不超过配置上限的 tensor，其余情况
  继续走 MCCL。当前默认选择 TP group。
- `.so` 已在 Torch 2.7.1 + TorchMUSA 2.7.1 环境成功编译和动态加载，xLLM 完整
  二进制也已重新链接成功。
- 早期 SGLang prototype 的两卡 BF16 单算子逐元素正确性通过。8 KiB/128 KiB/2 MiB 的 custom AR 延迟为
  15.5/18.3/75.7 us，MCCL 为 52.0/62.8/165.4 us，加速 2.18x~3.42x。
- 四卡 BF16 单算子逐元素正确性通过。vLLM-style kernel 在
  8 KiB/128 KiB/2 MiB 上为 19.6/23.8/60.8 us，MCCL 为
  68.1/121.3/201.7 us，加速 3.32x~5.10x。
- xLLM 单进程多卡线程模式会出现非确定性 rank hang；切换为每 rank 独立 local
  worker 后稳定。因此启动脚本在 custom AR 开启时自动设置
  `XLLM_FORCE_SPAWN_LOCAL_WORKERS=1`，并拒绝显式关闭该配置。
- 四卡端到端精度通过：短问答、数学、`3815 -> 7429`、256-token `1..128`、
  `4229 prompt + 128 decode` 的 `1..64` 均正确。同为 spawn-worker 配置时，
  3815-token TTFT 从 MCCL 的 30.626 s 降到 24.729 s（约 19.3%）；短输入
  256-token decode TPOT 从 287.6 ms/token 降到 285.5 ms/token，decode 收益有限。
- custom AR 仍保持 opt-in；`moe_ep` 可单独选择，但当前 service policy 禁止与 TP
  custom communicator 同时启用，直到完成多 communicator stream ordering 验收。

### P1：Graph

1. 参考已能运行的 xLLM MUSA Graph，但不直接恢复此前失败的完整 DeepSeek Graph
   patch。
2. capture 区间内禁止动态 `torch::empty`、host `.item()`、stream synchronize、
   MCCL collective 和随 `kv_len` 改变的 host 分支。
3. 优先把固定 shape、固定地址、无 collective 的 decode 子图纳入 Graph；DSA
   metadata/page table 在 replay 前更新。
4. 依次验收 eager vs Graph：短问答、3815-token 检索、256-token 输出、3.5K/1.5K。
5. 只有精度全部通过且 TPOT 有稳定收益，才允许进入默认路径；否则保持 opt-in。

当前结果：**待实现与验收回填**。

## 5. 回退与停止条件

- 任一优化出现短问答、数学、`7429` 检索或长 decode 精度回归，立即关闭该单一
  开关并定位，不叠加下一项优化。
- 任一 rank hang、MCCL timeout、illegal memory access 或 Graph replay 地址错误，
  保存最小日志后停止该路径，eager 基线必须保持可运行。
- 每个独立功能通过后单独 commit；不把 DSA、custom allreduce、Graph 混成一个
  无法单变量回退的提交。

## 6. 本轮结果记录

| 项目 | 精度 | TTFT | TPOT | TGS | 提交 |
| --- | --- | ---: | ---: | ---: | --- |
| eager 3.5K/1.5K | 固定 smoke 通过；英文计数 case 转 BOS | 31.542 s | 218.5 ms | 4.6 tok/s | `c4b5ff27` 基线 |
| DSA `kv_len>1024` | route 命中，无 1024 fallback；固定长精度通过 | - | - | - | 无代码修改 |
| custom allreduce | 四卡单算子及五项端到端精度通过 | 24.729 s（3815-token） | 285.5 ms（短输入 256 decode） | 3.5 tok/s | `ce69ed77` + 本轮稳定性修复 |
| Graph | 待测 | 待测 | 待测 | 待测 | 待定 |

## 7. 2026-07-23 Profile 与本轮优化

### 7.1 Profile 结论

在四卡 `EP=4`、MCCL、custom allreduce、eager、单请求配置下，使用 xLLM
online Torch profiler 对 3815-token 检索和 256-token decode 做了 profile。trace
中的 CPU operator duration 是嵌套累计值，不能直接相加为端到端耗时；它用于定位
调用数量和同步/拷贝热点。

- Prefill trace：`aten::to` 累计 `21705.7 ms / 34277` 次，`matmul` 为
  `378.8 ms / 7416` 次，`empty` 为 `315.9 ms / 30101` 次。
- Decode trace：`aten::to` 累计 `35629.1 ms / 522076` 次，`mul` 为
  `9479.6 ms / 231002` 次，`contiguous`/`clone` 为 `4598.0`/`4486.4 ms`，
  `matmul`/`mm` 为 `4139.6`/`2903.1 ms`，`empty` 为 `3879.5 ms / 508215`
  次。
- MUSA runtime 记录了 `musaMemcpyAsync 27638.0 ms`，但实际 trace 中 D2H/H2D
  数据传输仅约 `110.0 ms`；前者主要反映大量小拷贝 API 调用及 wrapper 开销，
  不能按 27.6 秒理解为 PCIe 带宽耗时。
- MCCL/custom allreduce 用户标注累计 `584.6 ms / 11008` 次；这是通信与调度
  的重要热点，但不是当前 decode TPOT 从约 228 ms 降到 50 ms 以下的唯一原因。

因此，当前最值得继续做的是：MoE T=1 的真实低-M tensor-core GEMM、压缩器和
attention projection 的 BF16/FP8 转换与临时张量消除、以及 decode 中每层的小
kernel/stream/event 调度合并。仅调整 allreduce 或 FP8 roundtrip 不能达到目标。

### 7.2 已实现并完成验收的改动

1. **DSA metadata host cache**：
   `xllm/core/layers/common/dsa_metadata.h` 和
   `dsa_metadata_builder.cpp` 保存 `kv_seq_lens_host/q_seq_lens_host`；
   `deepseek_v4_attention.cpp` 的 `build_query_ranges/build_kv_lens` 优先复用
   这些值，避免 decode 每层把长度 tensor 转 CPU 再转成 host vector。
2. **FP8 activation quantize/dequantize roundtrip fused kernel**：新增
   `xllm/core/kernels/cuda/deepseek_v4_fp8_roundtrip.cu/.h`，在一个 MUSA kernel
   内完成按 64 元素分组的 max/scale、E4M3 转换和反量化，并在
   `fp8_act_quant_roundtrip_inplace` 中保留环境开关和 Torch fallback。默认开关为
   `XLLM_DSV4_MUSA_FP8_ROUNDTRIP_FUSED=1`。
3. **SGLang GEMV 路径 correctness 修复**：
   `moe_fp4_grouped_gemm.cu` 修正 W13 GEMV 的 grid 和 output row 范围，避免 gate/up
   结果重复写入；该路径仍保持 opt-in。

### 7.3 本轮 fresh A/B

使用同一四卡配置、同一 fixed accuracy smoke：

| 配置 | 精度 | 3815 检索 | 256-token decode |
| --- | --- | --- | --- |
| metadata cache + FP8 fused | 三组均通过，检索返回 `7429` | TTFT `24.178 s`，TPOT `851.6 ms/token` | TTFT `1.008 s`，TPOT `228.5 ms/token`，TGS `4.4` |
| metadata cache + FP8 fallback | 作为前一轮 fresh control，三组通过 | TTFT `23.980 s`，TPOT `876.5 ms/token` | TTFT `1.012 s`，TPOT `231.1 ms/token`，TGS `4.3` |
| FP4 internal，decode threads=256 | 数学和 256-token 均通过 | 未重复长检索 | TTFT `1.005 s`，TPOT `229.9 ms/token`，TGS `4.4` |

FP8 fused 的收益在端到端请求上不稳定，当前不能宣称显著加速；但三组精度 smoke
均通过。Mate8 在独立真实形状 `T=1,H=7168,I=2048,E=64,topk=4` 上对拍通过，
`1.471 ms -> 1.415 ms`，约 `1.04x`，仍不足以替代当前默认路径。internal
T=1 kernel 的 microbenchmark 中 256 threads 约比 128 threads 快 5%，但端到端
256-token A/B 未体现稳定收益，因此默认仍保持 128 threads。

### 7.4 当前目标差距与下一步

当前实际服务指标仍为 TTFT 约 `1.0 s`（短输入）/`24 s`（3815 输入），TPOT
约 `228--230 ms/token`，TGS 约 `4.4 token/s`，尚未达到 `TTFT<1 s`、
`TPOT<50 ms`、`TGS>=90`。后续优先级：

1. **P0 MoE T=1**：继续把 internal tiled FP4 W13/W2 换成真正的 Mate/Mutlass
   low-M tensor-core GEMM；Mate8 目前只能作为 correctness/perf candidate，不能
   因 4% microbenchmark 收益直接默认启用。
2. **P0 decode attention/DSA**：继续消除 compressor、projection、indexer 周边
   `to/mul/empty/contiguous` 和 stream/event 传递；当前 fused indexer 已覆盖
   score/dequant/radix TopK，但仍有非融合周边开销。
3. **P1 prefill**：把 C128 metadata/workspace 完全常驻，减少重复 AOT/median、
   compressor 和 output projection 的临时 tensor；再验收长上下文 TTFT。
4. **P1 FP8 Linear/Graph**：先完成 Q/K/V/O projection 的 FP8 A/B；Graph 继续
   保持 opt-in，等动态分配、host 分支和 MCCL ordering 清理后再做完整 43 层
   capture/replay。
