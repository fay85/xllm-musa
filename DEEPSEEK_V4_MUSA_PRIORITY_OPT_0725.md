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

## 5. MegaMoE 当前流修复与结果

### 5.1 根因修正

上一节失败实验的根因不是“默认 MUSA stream 不能用于 TVM FFI”，而是实验实现错误地把默认 stream 的合法 `0/null` 句柄当成无效值，并因此跳过了 `TVMFFIEnvSetStream`。如果线程先前绑定过 pooled stream，跳过注册还会让旧 stream 残留在 TVM FFI TLS 中。

本轮改为：

1. 无条件读取当前 Torch MUSA stream；
2. 无论句柄是否为 null，都调用 `TVMFFIEnvSetStream(device_id, stream)`；
3. 先只让 MegaMoE stage1/stage2 使用当前 Torch stream，Mate mHC 继续保留原 pooled stream + event 交接，隔离实验变量；
4. MegaMoE profiler 的 FFI boundary event 也记录到当前 Torch stream。

该改动没有新增 CPU copy、设备同步或运行时环境变量；默认 stream 的 null 只表示 stream 0，不表示错误。

### 5.2 精度与稳定性

8 卡 EP8、eager 下分两轮验证：

- 32-token 数学题 5/5 正确；
- 随后 16-token 数学题 10/10 正确；
- 输出均包含 `137 / 7 = 19.571428571428571...`；
- 无重复输出、乱码、跨 rank 错误或 hang。

该结果只覆盖本节要求的短序列闸门；长序列和 needle 精度仍需在后续 P0 算子完成后统一回归。

### 5.3 性能

32-token 热请求：

| 请求组 | TTFT | TPOT | TGS |
|---|---:|---:|---:|
| HC head 基线 | 448–466 ms | 139.9–140.5 ms | 7.4 tok/s |
| 当前流首轮 4 个热请求 | 424–438 ms | 122.8–123.4 ms | 8.4 tok/s |
| 当前流连续 10 请求 | 422–438 ms | 122.3–123.5 ms | 8.4 tok/s |

16-token 连续 10 请求为 TTFT 426–444 ms、TPOT 121.1–122.4 ms、TGS 8.7–8.8 tok/s。相对 HC head 基线，32-token TPOT 降低约 12%，说明原 pooled-stream 两次 event handoff 是确定的 decode 瓶颈；但距离 TPOT 50 ms、TGS 90 tok/s 仍很远。

首个请求 TTFT 8951 ms 是 AOT/权重路径首次初始化，不作为热态性能。

### 5.4 fallback 与遗留项

MegaMoE 的原有 shape/dtype/EP8/AOT 可用性 gate 保持不变。当前流绑定只在已经进入 MegaMoE 路径时发生；MegaMoE 不满足条件或抛出异常时仍走 grouped FP8/reference fallback。

遗留项：

- 截至当前流实验阶段，量化和 4 次 symmetric-buffer D2D copy 仍是独立算子，约 1.2 ms/token；后续第 6 节已将其融合；
- rank arrival/EP 数据面仍未达到 SGLang DeepEP 的实现水平；
- Mate mHC 仍使用 pooled stream + event，本轮没有改动；
- 服务正常退出后的历史 shutdown segfault 仍存在，但 worker 已正常退出且不影响请求精度结果。

## 6. MUSA fused MegaMoE pre-dispatch

### 6.1 donor 与 ABI 差异

参考实现：

`workspace_fp8/sglang/python/sglang/jit_kernel/csrc/deepseek_v4/mega_moe_pre_dispatch.cuh`

SGLang donor 在一次 launch 中完成 activation quant、scale 写入和 top-k metadata copy，但它面向 FP4 MegaMoE，使用 group-32 UE8M0 scale。当前 xLLM 的 Mate FP8-FP8 stage1 使用 group-128 FP32 power-of-two scale，因此 donor 不能直接编译或复用 ABI。

本轮在 `xllm/core/kernels/musa/deepseek_v4_mega_moe_pre_dispatch.cu` 实现等价的数据流：

1. 每个 `[token, 128 hidden]` block 对 BF16 activation 做 absmax；
2. 按现有 `fp8_blockwise_quantize` 完全相同的规则生成 FP32 幂次 scale；
3. FP8 E4M3 结果直接写入 symmetric buffer，不创建量化临时 tensor；
4. 第一个 quant block 同时把 int32/int64 top-k id 写为 int64，并写 FP32 route weight；
5. kernel 使用当前 Torch MUSA stream，随后同流调用 Mate MegaMoE stage1/stage2。

### 6.2 启用与 fallback

仅在以下条件全部满足时使用 fused kernel：

- input 为 contiguous BF16 2D；
- hidden 是 128 的倍数；
- top-k id 为 contiguous int32/int64，weight 为 contiguous FP32；
- symmetric-buffer output 分别为 FP8 E4M3、FP32 scale、int64 id、FP32 weight；
- 所有 tensor 同一 device，容量与 shape 匹配。

任何条件不满足时函数返回 false，`forward_mega_moe` 原样执行 `fp8_blockwise_quantize + 4 copy`。新 kernel 没有新增环境变量、CPU copy或 device synchronize。

### 6.3 构建、精度和性能

完整 xLLM MUSA build 通过；日志确认 8 个 rank 均命中：

`[DSV4_MUSA_MEGA_MOE] fused pre-dispatch active tokens=14`

短题验证：32-token 5/5 正确，随后 16-token 10/10 正确；输出均包含 `19.571428571428571...`，无 hang、重复输出或跨 rank 错误。

| 配置 | TTFT | TPOT | TGS |
|---|---:|---:|---:|
| 当前流、旧 quant + copy，32 tokens | 422–438 ms | 122.3–123.5 ms | 8.4 tok/s |
| fused pre-dispatch，32 tokens | 420–436 ms | 121.1–121.5 ms | 8.5 tok/s |
| fused pre-dispatch，16 tokens | 420–445 ms | 119.5–120.5 ms | 8.9 tok/s |

32-token TPOT 再降低约 1–2 ms，符合旧 profile 中 quant + copy 约 1.2 ms/token 的量级。该结果证明迁移有效，也证明 pre-dispatch 已不是下一主瓶颈。

### 6.4 遗留项

- rank arrival、stage1 内通信和 combine 仍占主要时间；
- 目前没有可直接链接的 DeepEP MUSA data-plane 模块，需要继续分析 SGLang/Mate MegaMoE stage1 的 rank-arrival 协议或实现正式 DeepEP bridge；
- 本轮短序列闸门通过，长序列/needle 尚未回归；
- 退出阶段的既有 shutdown segfault 仍存在，worker 均先以 status 0 退出。

## 7. 当前结论与下一步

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

kernel 本体不是主要耗时。当前流修复和 fused pre-dispatch 已把 TPOT 从约 140 ms 降到约 121 ms；下一优先级仍是 MoE EP dispatch/combine 和 rank arrival。下一步评估可移植的 DeepEP 等价数据面，并继续分解 Mate stage1 中约 30 ms/token 的通信/等待；正确性不成立或出现 hang 时保留现有 MegaMoE fallback。

## 8. 构建与测试配置

- 模型：`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`
- 卡数：8，EP=8，DP=1
- Graph：关闭
- custom allreduce：关闭
- Mate FP8 MoE：开启
- Mate HC pre：开启
- 输出长度：32 tokens
- 精度题：`计算 137/7，给出小数结果。`

构建时显式设置本机 Torch 路径解决 `torch_python` 链接搜索；这只属于构建工具链参数，不是新的模型运行时依赖。
