# GLM-5.3-Flash 的 SGLang 首 token 长尾诊断

2026-12-02，sj7 Prefill、sj8 Decode，每端 8 张 X10000。同一份 20,000 token 无图输入，共享前缀 16,000，逐条生成 1,024 token，每轮两条顺序预热后发出 8 条并发请求。各配置排除一个完整准备轮，再计 3 个正式轮。每组 24 条的输入、输出与缓存命中已逐条核对。

## 两组对照

| 配置 | 平均 TTFT ms | P50 ms | P90 ms | 最大 ms | 平均 TPOT ms/token | 输出 token/s |
|---|---:|---:|---:|---:|---:|---:|
| SGLang 原脚本 | 9,167 | 1,428 | 23,883 | 47,716 | 20.56 | 148.89 |
| SGLang Decode 轮询 | 1,829 | 1,746 | 2,221 | 2,223 | 21.65 | 306.37 |
| xLLM 基线 Prefill graph 关 | 920 | 957 | 1,277 | 1,277 | 18.43 | 373.41 |
| xLLM 基线 Prefill graph 开 | 918 | 964 | 1,280 | 1,282 | 19.00 | 329.82 |

SGLang 两次测试的 Prefill 都是 CP8/EP8、radix cache 开、graph 关，Decode 都是 DP8/EP8、graph 开、每 rank KV 容量 32,768 token。对比实际 ServerArgs，除每次启动自动生成的种子，唯一改变的服务参数是 **Decode 进程内部**的 `--load-balance-method`，从 `follow_bootstrap_room` 改成 `round_robin`。两次外层 Router 都对同一个 Prefill 地址和同一个 Decode 地址做 round-robin。容器版 `server_args.py::_handle_load_balance_method` 的 auto 策略本就为 PD Decode 选 round-robin，原启动脚本显式覆盖了这个默认值。本次使用实验副本，生产启动脚本保留原值。轮询使平均 TTFT 下降 80.0%，平均吞吐提高到原来的 2.06 倍。每个正式轮都清除 Prefill cache 后再 warm 2。[实验 Decode 启动脚本](results/pd_parallel_c8_prefix80_20261202/routing_ab/decode_rr.sh)

xLLM 对照基于 `albert/glm5.3-flash`，两组均使用 TP8 attention 的 Decode 基线，Decode graph 与 P/D schedule overlap 全程开启。仅在 sj7 Prefill 端切换 `enable_graph` 与 `enable_prefill_piecewise_graph`。Prefill token 上限 15,872，Decode 为 512，两端 KV dtype 与投机解码参数保持一致。开启 Prefill graph 后平均 TTFT 从 920 ms 到 918 ms，相差 2 ms。这是两次运行的端到端均值差，包含排队与批次顺序，不能直接当成 GPU kernel 加速量。[关闭时 Prefill 参数](results/pd_parallel_c8_prefix80_20261202/routing_ab/xoff_prefill_flags.txt) · [关闭时 Decode 参数](results/pd_parallel_c8_prefix80_20261202/routing_ab/xoff_decode_flags.txt)

xLLM 开图组的 Prefill 日志记录了 15,872 及 4,128 token 的单序列图捕获，也记录了准备轮 C8 遇到未见形状时的 `entries=2 limit=2 ... execute unseen shape eager`。因此本对照反映现有脚本和图缓存上限下的真实开关效果，不能视为所有 C8 batch 都复用了图。[开图 Prefill 日志](results/pd_parallel_c8_prefix80_20261202/routing_ab/xon_prefill.log.gz)

## 为什么慢请求很晚才进入 Prefill

Gateway 的 `pd_types.rs::generate_room_id` 给请求生成随机 room ID，原 Decode 再按 `bootstrap_room % 8` 分发。8 个同时到达的请求可能多次选中同一张卡。Prefill 命中的共享 KV 可减少本端计算，原 Decode 仍须为完整 20k 上下文预留本地 KV。每 rank 的 32,768 token 能容纳一条 20k 请求。多条落在同一 rank 时，后来的请求进入 preallocation 队列，等待前一条释放容量。当前 Prefill 的 `optimistic_prefill_attempts=0`。Decode 预分配成功后发送 KV 接收页信息，Prefill bootstrap 就绪才进入可运行队列。这个等待发生在第一段内容之前，因此计入 TTFT。对应容器代码在 `sglang/srt/managers/data_parallel_controller.py` 的 `follow_bootstrap_room_scheduler`，以及 `disaggregation/decode.py` 的 `pop_preallocated` 和 `disaggregation/prefill.py` 的 `pop_bootstrapped`。

第三轮有 8 条请求在 5 ms 内发出。20:26:32，Prefill 的 1、2、3 条三个批次合计处理 6 条，另有 2 条停在 bootstrap。Decode DP0 的日志随后显示运行 1 条、等待预分配 2 条。20:26:55 和 20:27:19，Prefill 才分别调度剩余的两条，每批均记录命中 16,000。对应客户端 c2 和 c5 的 TTFT 分别为 23.883 s 和 47.716 s。各时刻的 Prefill 日志是调度批次时间，精度为秒。按请求 ID 独立匹配的是 Router 日志和客户端记录。[原 Prefill 日志](results/pd_parallel_c8_prefix80_20261202/sglang_P_20261202_202006.log.gz) · [原 Decode 日志](results/pd_parallel_c8_prefix80_20261202/sglang_D_rank0_20261202_202006.log.gz)

这也解释了 SGLang Prefill 日志中 20:27:19 的 `input throughput: 168.33 token/s`。本容器的 `scheduler_components/metrics_reporter.py` 用 `log_input_tokens / (now - last_prefill_stats_tic)` 计数，分母包含两次 Prefill 报数之间的空等。不能用这个数字反推单个 forward 执行了 24 秒。

原配置三轮中打印到运行批次的 Decode rank 分别有 6、5、6 个。轮询后三轮均有 8 个，正式测量区间内的 Decode batch 日志采样中 `#prealloc-req` 全为 0。原来的 7 条 20–48 秒长尾在轮询组全部消失。轮询下的 TPOT 仍约 21.65 ms/token，改善主要发生在请求首 token 之前。[轮询 Decode 日志](results/pd_parallel_c8_prefix80_20261202/routing_ab/d_launch.log)

## 缓存与计时核对

- SGLang 原路由与轮询两组共 48 条，每条响应都报 16,000 个 cached tokens。原第三轮慢请求所在的单条 Prefill batch 也报 `#cached-token: 16000`、`#new-token: 4032`。xLLM 两组每条实际命中 15,872，为 256-token 块对齐。
- 两框架都由同一个 `vl_bench.py::stream_chat` 在 POST 前用 `perf_counter` 开始计时，在首个非空 SSE `content` 或 `reasoning_content` 到达时记 TTFT。TPOT 统一用末个内容片段与首片段的时间差除以 1,023。将原 SGLang 的 24 个请求按 ID 与 Router 的 HTTP 响应开始耗时对齐，客户端比 Router 多 **0.70–2.82 ms**。20 秒和 47 秒的长尾在 Router 侧已存在。[24 条逐请求对齐](results/pd_parallel_c8_prefix80_20261202/routing_ab/router_vs_client.csv) · [Router 原始日志](results/pd_parallel_c8_prefix80_20261202/routing_ab/router_original.log.gz)
- 原 xLLM 基线的 24 个请求按同一 ID 对齐，Prefill rank 0 日志的内部 TTFT 平均 762 ms，而客户端平均 915 ms。原对比表用的是后者。两种计时的起点和终点不同。[xLLM Prefill 日志](results/pd_parallel_c8_prefix80_20261202/base_tp8_ep1_prefill_xllm.worker34085.root.log.INFO.20261202-175802.14072.gz)
- 两个框架的 Prefill、KV 传输、路由和 Decode 首包实现不同。即使使用相同的客户端，端到端 TTFT 仍包含这些路径。此次实验没有给 SGLang eager Prefill 的单独 GPU forward 做逐算子计时，剩余的跨框架延迟差不能全部归给某个 kernel，也不能从 xLLM 的 graph 开关差值推算 SGLang 自身开 graph 的收益。

## 逐轮数据

| 配置 | 原始 JSON | 平均 TTFT ms | 平均 TPOT ms/token | 输出 token/s |
|---|---:|---:|---:|---:|
| SGLang 原脚本 | [1](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_1.json) | 6,175 | 21.21 | 202.98 |
| SGLang 原脚本 | [2](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_2.json) | 11,416 | 20.10 | 122.64 |
| SGLang 原脚本 | [3](results/pd_parallel_c8_prefix80_20261202/sglang_dp8_ep8_3.json) | 9,911 | 20.38 | 121.05 |
| SGLang Decode 轮询 | [1](results/pd_parallel_c8_prefix80_20261202/routing_ab/rr_1.json) | 1,668 | 23.06 | 297.54 |
| SGLang Decode 轮询 | [2](results/pd_parallel_c8_prefix80_20261202/routing_ab/rr_2.json) | 1,694 | 21.47 | 310.68 |
| SGLang Decode 轮询 | [3](results/pd_parallel_c8_prefix80_20261202/routing_ab/rr_3.json) | 2,125 | 20.40 | 310.90 |
| xLLM 基线 Prefill graph 关 | [1](results/pd_parallel_c8_prefix80_20261202/routing_ab/xoff_1.json) | 910 | 17.03 | 417.35 |
| xLLM 基线 Prefill graph 关 | [2](results/pd_parallel_c8_prefix80_20261202/routing_ab/xoff_2.json) | 925 | 18.04 | 368.27 |
| xLLM 基线 Prefill graph 关 | [3](results/pd_parallel_c8_prefix80_20261202/routing_ab/xoff_3.json) | 924 | 20.23 | 334.62 |
| xLLM 基线 Prefill graph 开 | [1](results/pd_parallel_c8_prefix80_20261202/routing_ab/xon_1.json) | 928 | 20.41 | 299.14 |
| xLLM 基线 Prefill graph 开 | [2](results/pd_parallel_c8_prefix80_20261202/routing_ab/xon_2.json) | 909 | 18.33 | 334.49 |
| xLLM 基线 Prefill graph 开 | [3](results/pd_parallel_c8_prefix80_20261202/routing_ab/xon_3.json) | 918 | 18.28 | 355.82 |

延迟按每组 24 条汇总，P50 取中位数，P90 取最近秩。吞吐为每轮 8,192 个输出 token 除以整轮用时，再对三轮取算术均值。测试后运行的是开启 Prefill graph 的 xLLM 基线 P/D 服务。
