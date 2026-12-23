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
