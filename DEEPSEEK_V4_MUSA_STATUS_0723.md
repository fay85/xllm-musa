# DeepSeek-V4-Flash MUSA 状态与执行计划（2026-07-23）

代码目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`

分支：`deepseek-v4-flash-musa-local-baseline`

## 1. 当前基线

- 当前代码提交：`ff2c3f44 Restore last verified DeepSeek V4 accuracy path`。
- tracked 工作区在本轮开始时为 clean；历史日志和 core dump 均为 untracked，不纳入提交。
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

当前结果：**待本轮 fresh 实测回填**。

### P0：DSA `kv_len>1024` 路由验证与修复

1. 用 trace 确认 indexer 和 Mate DSA 实际路由。
2. 若存在硬编码长度阈值，扩大到 cache/page-table 实际容量。
3. 若是 AOT ABI、metadata 或 physical index 失败，保留稳定 fallback，同时修复
   原因并增加边界测试。
4. 修复后重新跑 3815-token 检索、256-token decode 和 3.5K/1.5K。

当前结果：**待 trace 验证回填**。

### P1：custom allreduce

1. 先对比本仓库、可用 xLLM MUSA 参考仓和 SGLang MUSA 实现。
2. custom allreduce 必须位于 `ProcessGroup`/并行状态层，DeepSeek MoE 不直接绑定
   某个通信库私有接口。
3. MUSA 使用 MCCL；不得引入 HCCL 路径。
4. 新路径必须 opt-in，初始化或形状不支持时回退 c10d/MCCL。
5. 做四卡 BF16 不同元素规模 allreduce 数值对拍、连续调用稳定性和端到端 A/B。

当前结果：**待实现与验收回填**。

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
| eager 3.5K/1.5K | 待测 | 待测 | 待测 | 待测 | `ff2c3f44` |
| DSA `kv_len>1024` | 待测 | - | - | - | 待定 |
| custom allreduce | 待测 | 待测 | 待测 | 待测 | 待定 |
| Graph | 待测 | 待测 | 待测 | 待测 | 待定 |
