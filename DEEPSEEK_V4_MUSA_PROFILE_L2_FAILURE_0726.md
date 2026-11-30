# DeepSeek-V4 MUSA 长 KV attention profiler 试验记录

日期：2026-07-26 21:39--21:45

## 试验目的

在当前可信默认配置（8 卡 EP8、FP8 权重、prefill SP、eager、Mate HC、TP custom
allreduce、h64 MODEL1 max-splits=64）下，只选择 attention layer 2，尝试用已有的
`XLLM_DSV4_MUSA_PROFILE_DECODE=1`、
`XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER=2` 和 32 个 decode sample 拆解
qkv/cache、compressor、sparse attention、o_a、o_b 和 allreduce。

## 结果

服务和 8 个 worker 均能启动，模型初始化完成；提交 2.5K prefill + 64 decode 后，客户端
长时间没有收到首个 content token，日志没有产生任何
`[DSV4_MUSA_ATTENTION_PROFILE]` 行。benchmark 被终止，未生成可用 JSON；服务进程随后
无法响应 INT/TERM，只能 KILL，8 卡已释放。

这不是模型精度失败，也不是正常 TPOT 数据。它说明当前 attention 细分 profiler 在完整
长 KV、多进程 EP 场景仍可能改变 stream/event 等待关系；即使只选一个 layer，也不能把
该 profiler 当作低扰动性能基线。此前 decoder-layer mapped-stream profiler 的少量 layer
结果仍可用于粗粒度归因，但不能和本次失败的 attention breakdown 混用。

## 后续约束

1. 不再在 8 卡完整长请求中启用该 attention profiler。
2. 先用单层/单步 kernel harness，或在独立 rank/短 KV 输入上验证 event 生命周期，再考虑
   恢复服务级细分。
3. 本次服务没有留下新的性能结论；当前可信长基线仍为 2.5K+1.5K warm 约
   `2,476 ms TTFT / 71.09 ms TPOT / 14.07 tok/s`，完整 `1..750` 通过。
