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

## 9. P0 DSA C4/C128/h8 AOT 接入与验收

### 9.1 donor、构建修复与产物

本轮只参考用户指定的 donor：

`/data/nfs_shared/jiaming.wang/test/workspace_fp8/mate`

三个 builder 新增 `--mate-root`，并在 manifest 中记录 donor 根目录、Git commit 和 dirty 状态，避免 Python 环境中另一个 Mate checkout 被静默导入。MUSA 5.1 已内建 `__musa_lma_wait`，旧兼容头再次定义会报：

`definition of builtin function '__musa_lma_wait'`

`musa51_tilelang_compat.h` 改为通过 `__has_builtin(__musa_lma_wait)` 判断，仅在编译器没有 builtin 时提供兼容实现。以下产物已从 `workspace_fp8/mate` 成功构建到：

`/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops`

- `dsa_model1_prefill_h8_topk512_pack8.so`：C128 prefill；
- `dsa_model1_c4_prefill_h16_topk640.so`：C4 prefill，EP8 的本地 h8 通过 h16 ABI 执行；
- `dsa_model1_h8_topk512_extra128_bs128.so`：h8 sparse decode。

decode smoke 不再从当前 dirty Mate 源码现场重编 `mla_ops`，而是显式加载同一 ops root 下已经部署的 `mla_ops/mla_ops.so`。这使单测验证的是正式部署组合，也避免测试过程被 donor 的无关 JIT 编译失败阻断。

### 9.2 独立算子正确性与性能

所有数据均在 MUSA 设备上与 Torch reference 比较：

| 算子 | shape | 最大误差 | AOT | Torch reference | 加速比 |
|---|---|---:|---:|---:|---:|
| C128 prefill | seq=512, h8 | output 0.007773；logit 0.000005；LSE 0.000001 | 0.065 ms | 0.908 ms | 13.98x |
| C4 prefill | seq=512, h16 | output 0.000548；logit 0；LSE 0.000001 | 0.134 ms | 1.162 ms | 8.68x |
| sparse decode | h8, topk=512+128 | output 0.000061 | 0.02853 ms | 0.18686 ms | 6.55x |

h8 decode 额外执行了 C128 prefill AOT 预加载和 decode AOT 重复加载两次，未发现 URI registry 冲突。

### 9.3 模型级命中、精度与 fallback

8 卡 EP8、eager、custom allreduce 关闭、h8 decode 关闭时，使用 1219-token prompt 强制 compressed-attention prefill。日志确认 8 个 rank 的对应层均命中：

```text
[DSV4_MATE_C4_PREFILL_OK] seq=1219 heads=8 abi_heads=16 compressed=304
[DSV4_MATE_PREFILL_OK] seq=1219 heads=8 compiled_compressed_kv_len=512 redundant_runs=1
```

最终数学题答案为 `19.57142857142857`，说明 C4 与 C128 同时接入后的短 decode 输出正确。去掉 trace 后三个请求均正确；首个请求包含 AOT/工作区初始化，TTFT 16.85 s，后两个热请求 TTFT 8.03–8.09 s。

关闭 C4/C128 AOT 后，相同 1219-token 请求超过 120 s 仍未向客户端完成返回，并占住唯一并发槽；停止客户端后服务端请求也没有及时取消，只能终止本轮服务。该对照不能给出完整 fallback TTFT，但已证明 Torch composite compressed-prefill 不是可接受的性能路径。退出/取消 hang 作为独立运行时问题保留，不归因于 AOT。

当前 fallback/gate：

- C128：仅 BF16、contiguous、head_dim=512、本地 heads=8/16、`compressed_rows=floor(seq/128)` 且序列不超过验证上限；先查精确 compressed-length URI，再退到编译容量 512 的正式 URI；产物缺失、shape/dtype 不符或容量不足时返回原实现；
- C4：仅 BF16 q/kv、int32 contiguous indices、head_dim=512、`compressed_rows=floor(seq/4)`；EP8 默认用已验证的 h16 ABI，多出的 heads 清零并在输出时裁掉；不满足条件时返回原实现；
- h8 decode：AOT 和独立精度测试通过，但模型级默认仍关闭，必须显式设置 `XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1` 才进入；关闭时继续走现有 paged/compressed attention。

### 9.4 失败实验：移除 h8 decode 强制同步

为了消除每层 `pooled FFI stream -> event -> synchronize`，曾让 h8 metadata、AOT 和 Torch consumer 全部绑定当前 Torch MUSA stream，并去掉两次 event 与 `sync_musa_ffi_stream`。完整编译通过，独立 smoke 也通过，但模型短题连续 5 次只有 1 次正确，其余输出包括：

```text
19.714285714]
19″ indeed
19.571428571428)
19.714
```

这说明 h8 AOT 内部 robust async cache copy 的完成语义不能仅由当前 Torch stream 的提交顺序保证；独立 kernel 验收不足以证明多层 workspace/cache 重用安全。实验代码已撤回，没有提交，也没有设为默认。

恢复 pooled stream、双向 event 与 h8 强制同步后，`137/7` 连续 10/10 输出 `19.57142857142857`，无重复、乱码或 hang。但热态 TTFT 为 469–494 ms，TPOT 为 145.6–149.3 ms，TGS 约 7.7–7.8 tok/s；比 h8 decode 关闭时约 119.5–121.5 ms 更慢。因此当前正确决策是：C4/C128 prefill 保持开启，h8 decode 保持默认关闭。

### 9.5 Mate/MegaMoE 源码重编遗留问题

在评估 MegaMoE rank-arrival/MP 配置时，环境中的 editable TVM FFI 指向已删除的 `/workspace/tvm-ffi/python`；使用 wheel 版 tvm_ffi、临时 einops stub 并补齐 `_find_musa_home` 后，当前 dirty Mate 源码继续在 MUSA 编译期失败：

```text
no member named 'MP31_BLK_COPY_G2S' in namespace 'mute';
did you mean 'MP31_BULK_COPY_G2S'?
```

所以现有缓存 MegaMoE AOT 可以稳定运行，但当前 donor 不能生成新的 MP/rank-arrival 配置。未验证的新配置没有写入 xLLM 默认值；后续需要先修复 Mate 与当前 MUSA SDK 的 builtin 命名兼容，再继续通信调优。

## 10. 本轮优先级状态

1. mHC：模型级 native/fused 主路径已完成并通过短题；
2. MoE：MegaMoE 当前流和 fused pre-dispatch 已完成，剩余主瓶颈是 stage1 rank-arrival/EP 通信；
3. DSA：C4/C128 prefill AOT 已构建、独立验收并完成 8 卡模型命中；h8 decode 因正确性所需的逐层同步而继续 gate；
4. 下一步：在保持 h8 decode 关闭的可信 eager 配置上继续 Graph replay，优先消除 metadata host 调度和大量小 kernel launch；
5. 最后统一回归短题、长 decode、3815-token needle 与 3.5K+1.5K 性能。

## 11. P1 Graph replay 当前结果（2026-07-25 更新）

Graph C1/SWA 的动态 metadata 已完成一轮正确性修复。根因不是单一 attention kernel，而是 Graph batch、累计长度 ABI、capture 内 dtype 转换和 MegaMoE capture 前资源初始化共同造成。干净重编后的 EP8 短数学题连续 3/3 输出：

```text
19.571428571428571428571428571428
```

默认 custom all-reduce 关闭时，三次热请求为 TTFT 425–444 ms、TPOT 461.3–461.7 ms、TGS 2.4 tok/s。custom all-reduce 隔离仅把 TPOT 降到 443.0 ms、TGS 提到 2.5 tok/s，约 4% 收益，不能解决主要回退。

临时 MUSA event/host wall profile 已在完成后从源码删除。结果显示：input prepare 小于约 1.1 ms，packed metadata 约 1.2–2.0 ms，LM head 约 17–21 ms，sampler 小于 1 ms；主要时间位于 `musaGraphLaunch` 后的 completion wait，默认约 440–458 ms。device event 只记录约 176–179 ms，存在约 260 ms 的 host/device 观测缺口。下一优先级不再是继续压缩 metadata copy，而是隔离 Graph 内 43 层 MegaMoE 的 EP dispatch/combine、MCCL 节点和 rank arrival。

当前门禁状态：

- TTFT `<1 s`：短序列已达到；
- TPOT `<50 ms`：未达到；
- TGS `>90 tok/s`：未达到；
- 3.5K prefill + 1.5K decode：未验证；
- 3815-token needle：未验证；
- C4/C128/indexer Graph replay：未认证；
- 服务退出：请求和 worker 正常结束后 master 仍出现一次退出码 139，需要独立修复。

下一步按“Graph 通信隔离 -> Graph-compatible EP 或分段 decode Graph -> 同构 eager/Graph A/B -> 长序列 metadata 与精度闸门”推进。Graph 继续显式启用，eager 仍是当前生产可信默认。

## 12. FP8 prefill MoE 与输出投影优化（2026-07-25 晚间更新）

### 12.1 attention output projection 分块

DeepSeek-V4 attention 的 output projection 原先按 128 tokens 分块执行。固定 3815-token needle 对照结果如下：

| chunk tokens | TTFT | TPOT | 精度 |
|---:|---:|---:|---|
| 128 | 21.039 s | 401.1 ms | 返回 `7429` |
| 512 | 20.361 s | 403.1 ms | 返回 `7429` |
| 1024 | 20.379 s | 396.4 ms | 返回 `7429` |
| 4096 | 20.083 s | 398.5 ms | 返回 `7429` |

默认值改为 4096，主要减少长 prefill 的 projection launch 次数。相对 128，TTFT 下降约 4.5%；该参数不改善 T=1 decode。

TP8 下 `WO_A` 的 group 数为 1，新增 `torch::mm` 快路径替代 einsum。独立 shape 对照最大误差为 0，T=1/T=64/T=3499 分别获得约 1.71x/1.78x/1.21x，但该局部算子占比小，端到端未观察到稳定收益。

### 12.2 token-major fused quant-scatter prepare

原 Mate grouped FP8 MoE prefill 路径先生成 padded BF16 route tensor，再对整个 padded tensor 量化。新 MUSA kernel 使用 `route_to_padded`，每个原 token 只量化一次，并直接将 FP8 activation 和 block scale scatter 到各 route；metadata、量化和 route scatter 均保持设备侧执行，workspace 按 device/dtype/hidden 常驻。

同一二进制、3499-token、两轮服务端均值：

| 配置 | TTFT | TPOT | 结论 |
|---|---:|---:|---|
| fused prepare 开启 | 20.018 s | 400.0 ms | 默认开启 |
| fused prepare 关闭 | 20.343 s | 401.9 ms | fallback |

TTFT 改善约 1.6%，TPOT 改善约 0.5%。3499-token 计数与 3815-token `7429` 均通过。

### 12.3 fused SwiGLU + blockwise FP8 quant

参考 SGLang DeepSeek-V4 grouped MoE 的 activation/quant 数据流，在 xLLM MUSA 内实现单 kernel：读取 Mate W13 padded BF16 输出，应用 DeepSeek-V4 clamp + SwiGLU，并按 128 列生成 E4M3 activation 和 E8M0-compatible power-of-two FP32 scale。padding row 由 `ragged_tokens_info=-1` 跳过，输出和 scale 使用常驻 workspace。

启用条件：BF16/FP16 contiguous、hidden 满足 128 block、padded rows 不小于 `XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS`；否则回退到原 `swiglu + fp8_blockwise_quantize`。默认阈值 1024。

同一配置 A/B 的服务端两轮均值：开启 20.184 s / 404.0 ms，关闭 20.288 s / 403.9 ms。TTFT 约改善 0.5%，TPOT 无变化；短计数和 3815-token `7429` 通过，因此默认开启，但收益仅限 prefill。

### 12.4 fused restore + weighted combine 实验

新增 `route_to_padded` 反向映射输出和 MUSA restore-combine kernel，直接从 Mate W2 的 padded expert-major 输出按 token/topk 加权归约，避免先写 `[tokens*topk, hidden]` 再调用第二个 combine kernel。原 restore + combine 路径完整保留。

运行时确认 8 个 rank 均命中新 kernel；64-token 计数和 3815-token `7429` 正确。同一二进制的两轮服务端均值：

| 配置 | TTFT | TPOT |
|---|---:|---:|
| fused restore-combine 开启 | 20.365 s | 395.3 ms |
| fused restore-combine 关闭 | 20.212 s | 401.7 ms |

该 kernel 只参与 prefill，TPOT 差异属于运行抖动；TTFT 没有获得可复现收益，反而慢约 0.8%。实现保留用于后续单算子 profiler 和 persistent output 实验，但默认关闭：`XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE=0`。

### 12.5 当前默认状态和剩余瓶颈

当前可信 eager 默认：output projection chunk=4096、fused quant-prepare=1、fused SwiGLU quant=1、fused restore-combine=0、Mate h8 DSA decode=1、h8 sync=0。该 h8 结论由本轮短题、3499-token 计数和 3815-token needle 验收覆盖第 9.4 节的较早结论；但重复长 decode、多 sequence 和 fragmented page 仍需扩大回归。构建使用固定 TorchMUSA 2.9 脚本，`xllm` 和 `spawn_worker` 均完成全量编译链接。

已验证范围：64/3499-token 计数正确，3815-token needle 返回 `7429`。当前 3499-token + 20 completion tokens 的服务端量级仍约 TTFT 20.2 s、TPOT 400 ms、TGS 2.6 tok/s，远未达到 TTFT <1 s、TPOT <50 ms、TGS >=90 的长上下文目标。

下一阶段按收益排序：

1. T=1 MegaMoE stage1 rank arrival、EP 通信和 handoff，当前是 decode TPOT 的第一瓶颈；
2. Attention/DSA prefill 的 compressor、C4/C128 metadata、output projection 与 MCCL 前后同步；
3. h8 DSA decode 的 cache-copy 完成语义，消除当前为精度保留的逐层同步；
4. 经过 profiler 证明后再继续 restore-combine persistent workspace；
5. eager 主链路稳定后再处理 Graph 中 43 层 EP 节点，Graph 仍不作为默认。
