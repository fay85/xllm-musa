# GLM-5.3-Flash 分离部署下的 Decode 并行对比

2026-12-02 在 sj7 做 Prefill、sj8 做 Decode，每台使用 8 张 X10000，三个服务按顺序独占同一组卡。模型目录为 `/data/nfs_shared/models/GLM-5.3-Flash`。测量范围是客户端到路由再到两端服务的完整流式请求。

同一负载下仅改变 SGLang Decode rank 分配策略，平均 TTFT 降至 1,829 ms。逐请求计时、实际命中和 xLLM Prefill graph 开关对照见[首 token 长尾诊断](SGLANG_TTFT_ROUTING_GRAPH_AB.md)。

## 结果

每组 3 轮，每轮同时发出 8 条请求。72 条正式请求均返回 20,000 个输入 token 和 1,024 个输出 token。延迟按每组 24 条请求汇总，P50 为中位数，P90 为最近秩。输出吞吐取 3 轮吞吐的算术均值，每轮吞吐为 8,192 个输出 token 除以该轮墙钟时间。

| Decode | 每条实际命中 token | 平均 TTFT (ms) | P50 TTFT (ms) | P90 TTFT (ms) | 平均 TPOT (ms/token) | 输出吞吐 (token/s) |
|---|---:|---:|---:|---:|---:|---:|
| xLLM TP8 基线 | 15,872 | 914.6 | 957.4 | 1,279.2 | 17.25 | 372.82 |
| xLLM DP8/EP8 | 15,872 | 994.1 | 1,118.5 | 1,522.9 | 17.27 | 375.79 |
| SGLang DP8/EP8 | 16,000 | 9,167.5 | 1,427.6 | 23,883.2 | 20.56 | 148.89 |

基线和新分支的平均 TPOT 相差 0.03 ms/token。DP8/EP8 的平均 TTFT 高 79.6 ms（8.7%），平均输出吞吐高 0.8%。DP8/EP8 的三轮吞吐从 327.18 到 420.00 token/s，这组样本未显示稳定的吞吐优势。

SGLang 的 TTFT 呈两组分布。24 条中 17 条约 1.0–1.5 秒，另 7 条为 20.3–47.7 秒。Decode 日志中每个 DP rank 的容量为 32,768 token，单条请求已占约 20,000，无法在同一 rank 同时容纳两条完整上下文。正式轮次可见部分 rank 已有 1 条运行，仍有请求等待预分配。该现象与 TTFT 长尾一致。本次没有把路由、KV 传输和排队对每条慢请求的耗时单独拆分。两组 xLLM 的平均 TPOT 均较 SGLang 低约 16%。[SGLang Decode 日志](results/pd_parallel_c8_prefix80_20261202/sglang_D_rank0_20261202_202006.log.gz)

| Decode | 轮次及原始 JSON | 平均 TTFT (ms) | 平均 TPOT (ms/token) | 输出吞吐 (token/s) |
|---|---:|---:|---:|---:|
| xLLM TP8 基线 | [1](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep1_1.json) | 909.3 | 16.46 | 381.21 |
| xLLM TP8 基线 | [2](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep1_2.json) | 909.2 | 17.19 | 361.86 |
| xLLM TP8 基线 | [3](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep1_3.json) | 925.2 | 18.09 | 375.38 |
| xLLM DP8/EP8 | [1](results/pd_parallel_c8_prefix80_20261202/xllm_dp8_ep8_1.json) | 907.6 | 16.66 | 420.00 |
| xLLM DP8/EP8 | [2](results/pd_parallel_c8_prefix80_20261202/xllm_dp8_ep8_2.json) | 885.8 | 17.50 | 380.18 |
| xLLM DP8/EP8 | [3](results/pd_parallel_c8_prefix80_20261202/xllm_dp8_ep8_3.json) | 1,189.0 | 17.67 | 327.18 |
| SGLang DP8/EP8 | [1](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_1.json) | 6,175.4 | 21.21 | 202.98 |
| SGLang DP8/EP8 | [2](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_2.json) | 11,415.8 | 20.10 | 122.64 |
| SGLang DP8/EP8 | [3](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_3.json) | 9,911.2 | 20.38 | 121.05 |

## 请求及缓存口径

- 三组都使用同一份无图 JSON、相同的流式 `/v1/chat/completions` 客户端和请求顺序。文件有 11 条输入，每轮取前 2 条顺序预热（各最多生成 8 token），随后取第 3–10 条并发测量。温度为 0，`ignore_eos=true`。每组先跑一个完整准备轮，表中只使用随后 3 轮。[数据文件](vl_prompts_isl20000_img0_prefix_cache_0.8.json)
- 共享前缀为 16,000 token，占输入的 80%。按每条响应的 `usage.prompt_tokens_details.cached_tokens` 核验，xLLM 命中 15,872（79.36%，256-token 块对齐），SGLang 命中 16,000（80.00%，实际页大小 64）。SGLang 每轮预热前先用 `curl -fsS -X POST 'http://10.121.34.85:30000/flush_cache?timeout=20'` 清除 Prefill radix cache，防止重复测量命中整条旧 prompt。xLLM 沿用运行中的前缀缓存，正式请求实际命中数三轮一致。
- TTFT 从发起 POST 到首个非空内容片段，TPOT 为（最后一个非空内容片段时间 − 首个内容片段时间）/ 1,023。吞吐包含 Prefill、Decode 和最后一条流结束前的耗时。样本量为每个后端 3 个并发批次。[逐轮 CSV](results/pd_parallel_c8_prefix80_20261202/rounds.csv)
- JSON 的 SHA-256 为 `25d71518c9ae6c0c06bdb020496b8754436c2f6023edaa394abcf02bf726101e`。

## 后端配置

| 条目 | xLLM 基线 | xLLM 新分支 | SGLang |
|---|---|---|---|
| 容器 | albert_train_suite | albert_train_suite | albert_sglang |
| Prefill | CP8/EP8 | CP8/EP8 | CP8/EP8 |
| Decode attention | TP8，DP1 | TP1，DP8 | TP1，DP8 |
| Decode routed experts | 按 TP8 组切分，每卡 36 个 | EP8，每卡 36 个 | EP8 |
| Decode 显存比例 | 0.80 | 0.85 | 0.85 |
| Graph / overlap | P、D 均启用 graph、prefill piecewise graph 和 schedule overlap | 同基线 | Decode graph 开启，DeepEP normal 自动关闭 Prefill graph，P、D overlap 开启 |
| KV / 投机解码 | FP8 E4M3、MTP 5 | 同基线 | FP8 E4M3、EAGLE 5 步、top-k 1、含验证共 6 token |

两个 xLLM 版本的 Prefill batch/chunk 上限都是 15,872 token，Decode 为 512 token，Decode 最大序列数为 8。新分支在图模式下使用 0.85 显存比例和 3 个 linear-state cache slots。SGLang Prefill 的 chunk 及 max-prefill-tokens 同为 15,872，Decode 启动脚本的全局 TP 组大小为 8，启用 DP attention 后单个 attention 副本占 1 卡。跨框架结果包含各自的路由、缓存与图实现差异。[xLLM 启动记录](results/pd_parallel_c8_prefix80_20261202/dp8_ep8_start_1.log) · [SGLang Prefill 日志](results/pd_parallel_c8_prefix80_20261202/sglang_P_20261202_202006.log.gz)

基线的实际 Decode 参数是 `dp_size=1, ep_size=1, cp_size=1`。GLM5 FP8 的 MegaMoE 会使用 8 卡 TP group，288 个完整 routed experts 按卡分片，每卡 36 个。把基线的 `GLM5_DECODE_EP_SIZE` 单独覆盖为 8 会在初始化命中 `XLLM_GLM5_PREFILL_EP` 检查，该启动尝试未计入成绩。[基线 Decode 运行日志](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep1_decode_xllm.worker34087.root.log.INFO.20261202-175754.47599.gz) · [基线实现](../../xllm/core/layers/musa/routed_moe.cpp) · [显式 EP8 启动日志](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep8_start_1.log)

## 版本与复现

sj7 容器内，功能分支 `albert/glm5.3-flash-decode-dp8-ep8` 的原提交是 `90cfc77e0`。rebase 后为 `c9f79c874ef5c46319778c4fa28dbab8d2e2bd4d`，直接父提交是基线 `albert/glm5.3-flash` 的 `f24da96dd2a213b6c9f9896ed74f8fcb28eca7ee`。功能分支已在 sj7 编译。本次仅更新 sj7 本地分支。SGLang 容器包版本为 `0.0.0.dev0`、PyTorch `2.9.0.post1`。

xLLM 在目标分支下用 `bash _build_cuda_graph_musa.sh` 构建。sj7 运行 `bash start_prefill.sh`，sj8 用 `GLM5_DECODE_GRAPH=true GLM5_ENABLE_PREFIX_CACHE=true bash start_decode.sh` 启动。SGLang 使用 `/data/nfs_shared/albert/Projects/scripts/LLM_inference/GLM-5.3-Flash/sglang_pd` 下的 `results/xllm_compare_20261202_1739/prefill.sh`（启用 Prefill radix cache）、`start_decode_service_8gpu.sh` 与 `start_router_service.sh`。两个后端分别通过各自的 P/D router 接收请求。

在 sj7 的本目录运行下列客户端。xLLM 使用端口 28888，SGLang 使用端口 32000。每次写独立的 JSON。`standalone` 仅选择客户端 wrapper 的参数读取方式，实际服务端由显式设置的 `GLM5_URL` 指定。

```bash
export GLM5_URL=http://10.121.34.85:28888
export GLM5_PROMPTS="$PWD/vl_prompts_isl20000_img0_prefix_cache_0.8.json"
# 客户端以流式响应 usage 统计命中数
export GLM5_LOG_DIR="$PWD/results/pd_parallel_c8_prefix80_20261202/no_server_stats"
bash bench.sh standalone 8 --warm 2 --shared 16000 --osl 1024 --timeout 420 --out round.json
```

原始 JSON 保留请求 ID、响应文本、首末片段时间及 token 用量，准备轮文件名含 `prep`。两个 xLLM Decode 日志均出现过 `V2 output missing attempt_seq`，这次 48 条 xLLM 正式请求均收到了完整输出。[测量目录](results/pd_parallel_c8_prefix80_20261202/)

## 测试后的服务状态

已切回 `albert/glm5.3-flash`，重新构建并启动 sj7/sj8 的基线 P/D 服务。恢复后的首个 C8 批次完成了首次图捕获。随后用相同数据、warm 2、20k/1,024 再跑 C8，8 条均成功，实际每条命中 15,872，测量期间新增图捕获 0 次，平均 TTFT 920.3 ms、TPOT 18.94 ms/token。这两批用于验证恢复状态，表中只统计切换服务前完成的 3 轮基线正式测量。[恢复后首次 C8](results/pd_parallel_c8_prefix80_20261202/restore_base_c8.json) · [恢复后热态 C8](results/pd_parallel_c8_prefix80_20261202/restore_base_c8_hot.json)
