# DeepSeek-V4-Flash FP8 MUSA 按优先级优化记录（2026-07-25）

## 1. 范围与顺序

本轮按性能复盘文档“4. 建议移植顺序”执行，Graph 暂不作为前置条件：

1. P0：mHC pre/post/head，消除 FP32 Torch composite 和小算子调度；
2. P0：MoE EP dispatch/combine，消除每层跨 rank 等待、临时 tensor 和多次 stream handoff；
3. P0：DSA metadata/cache，以及 C4/C128 attention 的正确 AOT 路径；
4. P1：eager 正确且稳定后，再做 Graph replay；
5. P1/P2：dense/shared expert、采样和其他零散小算子。

约束：厂商专用实现放在 `xllm/core/kernels/musa`；公共接口只增加 MUSA 分支；新路径必须有明确 shape/dtype gate 和 Torch fallback；失败实验不设为默认；一个基础能力一个 commit。

## 2. P0 mHC 基线与参考实现

### 2.1 SGLang 参考

参考代码：

- `workspace_fp8/sglang/python/sglang/srt/hardware_backend/layers/deepseek_v4_musa/kernels/hc_head_kernels.py`
- Mate cached ops：`workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops`

SGLang 的 HC head 使用两阶段 split-K：stage 0 一次遍历 4 路 residual，计算 4 个投影的局部点积和 residual 平方和；stage 1 做归约、RMS、sigmoid，再完成 4 路 residual 加权求和。它避免了原 xLLM 中 `to(fp32) + flatten + matmul + pow/mean/rsqrt + sigmoid + sum` 的 Torch composite。

### 2.2 独立算子验收

环境中 `/usr/local/cuda` 指向 `/usr/local/musa`，TileLang 自动检测会误选 CUDA `sm50`，因此单测必须显式选择 MUSA target。参考输出与 Torch reference 均通过。

| 算子 | shape | Mate/SGLang | Torch composite | 结果 |
|---|---:|---:|---:|---|
| prenorm split-K | T=1, H=4096, split=32 | 0.0305 ms | 1.6097 ms | 通过 |
| prenorm big-fuse | T=1, H=4096 | 0.0359 ms | 2.0673 ms | 通过 |
| 完整 HC pre API | T=1, H=4096 | 0.1018 ms | - | 通过 |

说明：独立 kernel 的收益不能直接等同端到端收益。当前 Mate AOT 运行在 TVM FFI stream，xLLM Torch 算子运行在 Torch stream，两者之间仍有事件交接和 rank 等待。

## 3. 已完成接入

### 3.1 HC post 默认启用

`dsv4_musa_fused_hc_post_enabled()` 改为默认返回 true，不再依赖额外运行时环境变量。原有 fused post 仍由 shape/dtype 检查保护，不满足条件时走原 Torch 实现。

8 卡 EP8、eager、custom allreduce 关闭、Mate HC pre + MegaMoE 配置下，短题 5/5 正确：

`137 / 7 = 19.571428571428571428...`

热请求结果：TPOT 143.0–143.8 ms，TGS 7.2 tok/s；历史相同主链路约 TPOT 145.3 ms、TGS 7.1 tok/s。收益约 1%–2%，说明 HC post 不是当前最大瓶颈。

### 3.2 MUSA native HC head

新增：

- `xllm/core/kernels/musa/deepseek_v4_hc_head.cu`
- `DeepseekV4HcHeadParams` 和公共 `deepseek_v4_hc_head` 接口；
- MUSA CMake source 注册；
- `DeepseekV4ModelImpl::hc_head` 的 MUSA dispatch。

实现细节：

1. stage 0：grid `[tokens, 32]`，每个 block 128 threads，同时累计 4 个 projection partial 和平方和；
2. stage 1：归约 32 个 partial，计算 RMS 和 4 个 sigmoid coefficient，并输出 BF16/FP16/FP32 加权和；
3. 使用当前 Torch MUSA stream，不引入外部 `.so`、绝对 donor 路径或新的环境变量；
4. 临时 partial 为 `[T, 32, 5]` FP32；后续可改为持久 workspace，供 Graph capture 使用。

启用条件：

- MUSA build；
- `1 <= T <= 64`；
- residual shape `[T, 4, 4096]` 且 contiguous；
- weight/scale/base 为 contiguous FP32。

任何条件不满足时，保留原 Torch composite fallback，prefill 大 token 不会误入 decode kernel。

8 卡端到端短题 5/5 正确，输出均为：

`137 ÷ 7 = 19.571428571428571428...`

| 请求 | TTFT | TPOT | TGS |
|---:|---:|---:|---:|
| cold | 9146 ms | 140.5 ms | 7.3 tok/s |
| warm 1 | 466 ms | 140.3 ms | 7.4 tok/s |
| warm 2 | 448 ms | 140.0 ms | 7.4 tok/s |
| warm 3 | 452 ms | 139.9 ms | 7.4 tok/s |
| warm 4 | 457 ms | 140.4 ms | 7.4 tok/s |

相对只启用 fused post 的 143.0–143.8 ms，HC head 再降低约 2%–3%；相对历史 145.3 ms，累计降低约 3%–4%。TTFT 已低于 1 s，但 TPOT/TGS 仍远未达到 50 ms/90 tok/s。

## 4. 失败实验：直接绑定当前 MUSA stream

### 4.1 尝试

为了消除 Mate prenorm 的 pre/post event handoff，曾新增 `bind_musa_tvmffi_current_stream`，尝试让 TVM FFI AOT 直接运行在 `at::cuda::getCurrentCUDAStream()`。

### 4.2 现象

8 个 rank 都反复报告：

`[tvmffi.stream] current MUSA stream handle is null on musa:N`

Torch 的默认 MUSA stream 合法句柄值为 0/null；实验代码把 null 当成无效并跳过绑定，导致 AOT 实际执行顺序没有被 Torch stream 正确约束。端到端输出出现重复和乱码，短数学题错误。该次约 95.2 ms TPOT、10.8 tok/s 的数字属于错误输出，禁止作为性能结果引用。

### 4.3 处理和结论

实验已完整撤回，恢复独立 FFI stream、pre/post event 和异常同步。恢复后精度重新通过。后续若优化 stream 交接，必须使用 TVM FFI/MUSA 对默认 stream 句柄 0 的正式语义，或将关键算子改为 xLLM native MUSA kernel；不能仅用“非空指针”判断 stream 是否有效。

## 5. 当前结论与下一步

mHC pre/post/head 已形成可工作的模型级主链路；短序列性能从历史约 145.3 ms 降到约 140.0 ms，但 mHC 不是主要卡点。

profile 显示 43 层/每 token 的 MegaMoE 路径约为：

| 阶段 | 43 层累计 |
|---|---:|
| quant | 0.288 ms |
| 4 次 symmetric D2D copy | 0.917 ms |
| stage1 + rank/stream handoff | 29.973 ms |
| stage2 kernel | 3.694 ms |
| handoff back | 8.229 ms |
| 总计 | 43.101 ms |

kernel 本体不是主要耗时，下一优先级必须是 MoE EP dispatch/combine 和 stream/rank arrival；仅继续优化单个 GEMM 无法把 TPOT 降到 50 ms。计划：先确认 SGLang/Mate dispatch/combine ABI 和通信语义，再将 quant + 4 路 copy 合并为写 symmetric buffer 的 MUSA native kernel；正确性不成立或出现 hang 时保留现有 MegaMoE fallback。

## 6. 构建与测试配置

- 模型：`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`
- 卡数：8，EP=8，DP=1
- Graph：关闭
- custom allreduce：关闭
- Mate FP8 MoE：开启
- Mate HC pre：开启
- 输出长度：32 tokens
- 精度题：`计算 137/7，给出小数结果。`

构建时显式设置本机 Torch 路径解决 `torch_python` 链接搜索；这只属于构建工具链参数，不是新的模型运行时依赖。
