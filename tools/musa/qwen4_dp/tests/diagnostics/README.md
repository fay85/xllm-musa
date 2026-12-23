# Qwen4 MUSA 图回放诊断

在隔离的 1P(DP5)1D(DP3) 实例上使用。所有诊断默认关闭。设置 KV_DIAGNOSTICS=1 记录 PLE 槽号与请求关联。原始日志只留在测试机。

- XLLM_QWEN4_K2_DIAG=1 在 K=2 每次验证后，同步读取每行首个候选的目标分数、草稿峰值、目标峰值、top1 是否相同和推进量。可能影响时序。采样过滤后的候选分数允许是负无穷。多模态位置与 PLE 的缓存长度可以不同。
- XLLM_QWEN4_ROUTE_DIAG=1 在 27 个 token 的 Qwen4 FP8 通用 MoE 路径捕获图内的两处快照。每个进程在 TMPDIR 下创建仅属主可读写的映射文件 qwen4-route-PID.bin，大小约 40 MiB。记录最近 128 轮的 40 层路由和索引，运行中读取可能看到未完成的记录。服务启用前会有合成热身。检查时应比较同一实例测试前后的序号，禁止把环内存量相加。

设置 RUN 为独立的结果目录。在没有新请求时保存服务路径并分析。

```bash
readlink -f /workspace/qwen4-state/current >"$RUN/service"
python3 -B routes.py "$RUN" after
```

k2_report.py 仅用于 focus 和 burst 两组重放带 results.jsonl 的独立运行。未匹配的在线请求归入 c24，应在其他重放之前保存结果。脚本用请求标识在内存中关联，输出没有请求正文、标识或生成 token。

设置 `XLLM_QWEN4_STAGE_DIAG=1` 对 K=2 的目标模型逐层检查 BF16 输入、PLE、注意力、MoE 及层输出。在没有新请求时运行 `python3 -B stages.py "$RUN" "$RUN/after.json"`。每个 Decode 进程按阶段独立保留第一次观察到的非有限值。层、行、列、批内序列号从 0 开始。step 从 1 开始，包含热身和先前请求，按测试前后的差值计数。同一个 kernel 中多个线程同时发现异常时只记录首个完成登记的样本。形状和计数要与日志核对。诊断会改变执行时序，不能用于发布性能验收。

在同一阶段诊断下，可另运行 `python3 -B hc.py "$RUN" "$RUN/hc_after.json"`。仅记录第 0 层每个 token 行的统计量。输入为宽 8192 的四份重复 embedding 时，unequal 给出和首份不同的元素数，其他输入不作该项解释。normed 与 normed_after 分别在低秩投影前和门混合后读取同一归一化张量。小批次融合上投影与混合，不生成独立 gate。所有记录的 step 都应核对。首个 L0 数值异常触发后保留同一验证步内的观测，后续步不覆盖。frozen 为 0 表示尚未触发，显示各位置最近一次快照。BF16 的 invalid 包括 NaN 与 Inf，max_id_or_finite_magnitude 仅统计有限幅值。expert_ids 则记录越出 0 至 255 范围的编号数和最大编号。诊断不会对路由或 hidden 做替换。

### Prefill 的 MoE 专家并列检查

在已激活的 MUSA 环境下，指定一张空闲测试卡和服务实际使用的算子目录，然后运行 `prefill_topk.py`。脚本从环境变量 `MUSA_VISIBLE_DEVICES` 和 `FLASHINFER_OPS_PATH` 选择设备与库。它检查 2048 行边界两侧以及最大 16384 行的 BF16 打分，比较整批与分片、专家顺序、归一化权重和第 8 名并列时的取舍。输出中的 Torch 集合差异为对照数据。合成打分只覆盖路由算子。

端到端验证时可以在同一组 Prefill 卡上分别串行和合批写入公共前缀，随后逐条重放同样的请求。核对命中长度、实际分批、工具声明和生成 token。对照实验可将 temperature 设为 0。客户原始测试应保留全部请求参数，单独记录。
