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

## 13. eager decode 二次 profile 与通信优化（2026-07-26）

### 13.1 Mate HC prenorm 当前流修复

第 4 节记录的是第一版失败实现，不是最终结论。失败根因是把 MUSA 默认 stream 的合法 `0/null` 句柄当成“没有 stream”，导致没有调用 `TVMFFIEnvSetStream`，AOT 仍可能沿用 TLS 中的旧 pooled stream。修复后，`bind_musa_tvmffi_current_stream` 无条件把当前 Torch MUSA stream（包括句柄 0）注册给 TVM FFI；Mate prenorm 和 xLLM fused HC finish 在同一 stream 上顺序执行，不再为 43 层逐层做 pooled-stream 双向 event handoff。异常路径只同步当前 stream 后进入既有 fused/Torch fallback。

同一 8 卡 EP8 eager 配置、custom allreduce 关闭时，64-token prompt/32-token decode 的热态结果为：

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| pooled FFI stream + event handoff | 约 1.31–1.33 s | 124.7–124.8 ms | 约 8.0 tok/s | 计数通过 |
| 当前 Torch MUSA stream | 1.307–1.329 s | 75.7–76.4 ms | 13.1–13.2 tok/s | 计数和 `137/7` 通过 |

这一修改消除了约 49 ms/token 的 stream/event 调度开销，是本轮最大的单项收益。若 AOT 文件不存在、shape/dtype 不满足或 AOT 抛异常，`deepseek_v4_hc_pre_decode` 仍回退到 xLLM fused HC 路径；不会把 Mate 产物缺失变成启动失败。

### 13.2 当前流后的层级 profile

日志：`log_fp8_0726_mate_hc_current_profile_0137/service.log`。稳定 decode 样本的单层均值约为：

| 阶段 | 单层耗时 |
|---|---:|
| attention prepare | 0.1164 ms |
| attention | 1.1018 ms |
| FFN prepare | 0.1040 ms |
| gate | 0.0402 ms |
| MoE | 0.3586 ms |
| HC post | 0.0093 ms |
| 总计 | 1.730 ms |

43 层关键 rank 外推约 77 ms/token，与端到端 TPOT 基本一致，说明 Mate HC 当前流以后不存在一个额外的几十毫秒 host 空洞。attention 已超过 MoE，成为第一瓶颈。

进一步的 attention profile（`log_fp8_0726_attention_profile_0111/service.log`，2064 行，即 6 个 decode step × 43 层 × 8 rank）为：

| attention 阶段 | 单层均值 | 43 层外推 |
|---|---:|---:|
| qkv/cache | 0.1018 ms | 4.38 ms |
| compressor | 0.0007 ms | 0.03 ms |
| sparse attention | 0.1921 ms | 8.26 ms |
| o_a projection | 0.0273 ms | 1.17 ms |
| o_b local GEMM + TP allreduce | 0.6447 ms | 27.72 ms |
| attention 总计 | 0.9666 ms | 41.56 ms |

因此下一步不是继续压缩 C4 metadata，而是减少 output projection 后的 TP allreduce 开销。

### 13.3 TP custom allreduce 接入与收益

xLLM 的 MUSA custom allreduce bridge 已通过 repo-local 构建产物接入：

`third_party/custom-all_reduce/build/libxllm_custom_ar.so`

本轮没有在模型代码里直接调用 donor 绝对路径，也没有改算子 ABI；修改的是运行时选择和安全默认值。单节点、EP 大于 1、repo-local `.so` 存在时，DeepSeek-V4 默认只为 `tp` group 启用 custom allreduce，最大消息 8 MiB。以下情况自动回退 MCCL：

- 多节点、未启用、`.so` 缺失或初始化失败；
- group 不在选择列表；
- dtype、连续性、对齐、world size 或消息大小不满足 custom kernel gate；
- 消息超过 `XLLM_CUSTOM_ALLREDUCE_MAX_BYTES`。

没有同时默认打开 `tp,moe_ep`，因为历史实验中两个 communicator 同时初始化出现过 deadlock；在通信初始化顺序和资源隔离完成前，正确性优先保留 `moe_ep -> MCCL`。

Mate HC 当前流 + TP custom allreduce、64-token prompt/32-token decode 的已验证结果：

| 请求 | 客户端 TTFT | 客户端 TPOT | TGS | 服务端 TTFT/TPOT | 精度 |
|---|---:|---:|---:|---:|---|
| cold 64/16 | 10.145 s | 34.24 ms | 29.2 tok/s | cold，49.9 ms TPOT | 1..8 通过 |
| warm 64/32 #1 | 1.412 s | 40.26 ms | 24.8 tok/s | 0.859 s / 48.6 ms | 1..16 通过 |
| warm 64/32 #2 | 1.345 s | 41.32 ms | 24.2 tok/s | 0.890 s / 49.1 ms | 1..16 通过 |
| warm 64/128 | 0.806 s | 55.79 ms | 17.9 tok/s | 0.803 s / 55.8 ms | 1..64 通过 |

短 decode 已达到 TPOT `<50 ms`，但 128-token decode 随 KV 长度增长到 55.8 ms，说明 attention/KV 路径仍需优化。客户端 TTFT 包含 HTTP/SSE、tokenizer 和首个可见 chunk 等开销；服务端 TTFT 是调度器内部统计，两者不能混作同一指标。

本轮短序列目标 `TGS >18 tok/s` 已达到。更早提出的 `TGS >90 tok/s` 等价于
TPOT `<11.1 ms`，当前 24–25 tok/s 尚未达到，不能把两个目标混为一谈。

最终 out-of-place 默认路径又用 21-token 的 `137/7` 做了三次完整客户端流式门禁；这里的
TTFT 从 HTTP 请求发出计到第一个非空 SSE content，不使用服务端内部 TTFT 代替：

| run | client TTFT | client TPOT | client TGS | answer |
|---:|---:|---:|---:|---|
| 1 | 466.459 ms | 40.162 ms | 24.899 tok/s | `19.571428...` |
| 2 | 452.114 ms | 40.475 ms | 24.707 tok/s | `19.571428...` |
| 3 | 453.488 ms | 40.207 ms | 24.871 tok/s | `19.571428...` |

三次答案均为完整循环小数 `19.571428571428...`，同一请求同时满足 TTFT `<1 s`、TPOT
`<50 ms`、TGS `>18 tok/s`。对照的 35-token/32-token 计数客户端 TTFT 仍为
1.13–1.16 s，虽然服务端 TTFT 为 0.67–0.68 s；因此达标范围明确限定为已约定的短数学题，
不能外推到更长 prompt。日志位于 `log_fp8_0726_final_short_gate_0133/`。

### 13.4 失败实验：custom allreduce 原地覆盖 input

为了消除 `torch::empty_like(input)`，曾把 custom allreduce 的 input/output 指针改成同一 tensor。短计数和 `137/7` 均正确，但连续热态 64/32 结果为：

| 请求 | TTFT | TPOT | TGS |
|---|---:|---:|---:|
| warm #1 | 856.8 ms | 49.49 ms | 20.2 tok/s |
| warm #2 | 809.3 ms | 49.23 ms | 20.3 tok/s |
| warm #3 | 841.5 ms | 49.02 ms | 20.4 tok/s |

相对 out-of-place 的 40.26–41.32 ms，原地别名慢约 19%–23%。“省一次 tensor 分配”没有转化成端到端收益，并改变了 custom kernel 的读写/同步行为；仅凭端到端数据还不能区分具体是 alias memory dependency、cache 行为还是 kernel 内部路径选择，因此不把推测写成根因。

恢复独立 output tensor并重新编译同一份代码后，默认参数解析实例的验证结果如下：

| 请求 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| cold | 9.876 s | 42.90 ms | 23.3 tok/s | 1..16 通过 |
| warm #1 | 1.288 s | 41.06 ms | 24.4 tok/s | 1..16 通过 |
| warm #2 | 1.317 s | 40.33 ms | 24.8 tok/s | 1..16 通过 |

`137/7` 同时返回 `19.57142857142857...`。恢复结果与早先 40.26–41.32 ms 的 out-of-place 实例一致，证明约 9 ms 的回退来自原地别名实验，而不是服务随机抖动。原地修改已撤回，不进入默认路径。

### 13.5 portable AOT 与默认配置

DeepSeek-V4 的已验证 Mate AOT bundle 已部署到：

`/root/.cache/mate/0.2.4/mp31/cached_ops`

启动脚本按模型类型解析 ops root：DeepSeek-V4 要求至少存在 `gemm_ops.so` 和 `mhc_prenorm_ops.so`，优先显式路径，其次使用上述 portable cache，再考虑 `/workspace/mate_cached_ops`。Qwen 的解析顺序保持原逻辑，没有为这次 DeepSeek 优化改变 Qwen graph 路径。

当前安全默认值为：Mate HC pre 有产物时启用、TP custom allreduce 有 repo-local `.so` 时启用、Mate h8 DSA decode 关闭、attention 人工 delay 为 0。`run_xllm_musa.sh --dry-run` 已确认用户侧只需显式 `USE_MUSA=1` 和普通的模型/并行参数即可得到该组合；脚本内部仍需在后续独立清理中把历史 `XLLM_*` 控制面进一步收敛为正式配置项。

### 13.6 当前验证边界与下一步

本节的精度结论仅覆盖短计数、`137/7` 和一次 128-token decode 稳定性，不等同完整认证。out-of-place custom allreduce 已完成重复短 A/B；后续按以下顺序继续：

1. 在 TP custom allreduce 基线上重新 profile `o_b local GEMM` 与 `TP allreduce`，把二者拆开计时；
2. profile MegaMoE stage1/stage2 和 `moe_ep` MCCL，评估是否能安全初始化第二个 custom communicator；
3. 优化 KV 长度增长造成的 128-token decode 回退；
4. 再跑 2.5K+1.5K、3.5K+1.5K、3815-token needle 和长 decode hang/stale allocation；
5. eager 精度和性能稳定后再恢复 Graph 工作。

## 14. custom all-reduce 独立验收与测试误判补充（2026-07-26）

第一次运行独立 benchmark 在 `torch.ops.load_library` 阶段失败：

```text
OSError: lib_ext_musa_kernels.so: cannot open shared object file
```

这不是 kernel 错误，而是独立 Python 进程没有继承服务脚本的 Torch/TorchMUSA library path。
加入容器内正式安装目录
`/usr/local/lib/python3.10/dist-packages/{torch,torch_musa}/lib` 后，8 卡 BF16 精确值校验通过：

| shape | bytes | custom AR | MCCL | speedup |
|---:|---:|---:|---:|---:|
| 4096 | 8 KiB | 33.53 us | 65.05 us | 1.94x |
| 65536 | 128 KiB | 38.01 us | 79.07 us | 2.08x |
| 1048576 | 2 MiB | 64.29 us | 185.94 us | 2.89x |

日志位于 `log_fp8_0726_custom_ar_microbench_0120/`。算子支持输入输出同地址；据此
曾实验性去掉每层 `empty_like + copy_`。单算子原地数值正确，但模型级结果比独立 output
慢约 19%–23%，详见 13.4；因此最终实现仍使用独立 output tensor，不能用单算子正确性
替代模型级性能验收。

custom AR 的启用与 fallback 条件保持明确：仅单机 TP group、world size 2/4/6/8、
FP32/FP16/BF16、weak-contiguous、字节数 16 对齐且不超过配置上限时命中；SO 缺失、初始化
失败、shape/dtype/group 不满足时继续走 MCCL。TP 与 `moe_ep` 双 custom communicator 的
历史死锁风险未解除，本轮只启用 TP，EP dispatch/combine 仍使用原路径。

测试中曾两次出现
`stream completed without a content token`，复查确认一类来自并发客户端撞到
`MAX_CONCURRENT_REQUESTS=1`，另一类是把 benchmark 的 `--url` 错传为服务根路径而不是
完整 `/v1/chat/completions`；直接 SSE 和修正 URL 后均通过，不归因于算子精度。

服务停止时还观察到一次 master 析构阶段的
`MUSA_ERROR_INVALID_CONTEXT (201)`；7 个 spawn worker 均先以 status 0 退出，推理请求和精度
结果已完整落盘。该问题属于 custom AOT/IPC 资源释放顺序，不是推理 hang，但在生产化前
仍需修复。custom AR `.so` 也仍是仓内构建产物并依赖 TorchMUSA 动态库目录；需要改成正式
CMake 安装/RPATH，才能继续收敛运行时环境变量。

## 15. EP8 sequence-parallel local sparse prefill（2026-07-26）

### 15.1 接入目的与代码路径

2.5K prefill 开启 sequence parallel 后，每个 EP8 rank 只投影约 309/313 行 query，
但 attention 仍需读取 2500 行全局 KV。原有 Mate C4/C128 prefill 入口要求
`q_tokens == kv_tokens`，因此 SP 请求不能进入该入口，大量 attention 继续经过 Torch
composite fallback。

本轮在 `DSAttentionImpl::dense_attention` 增加 local-query/global-KV 路由，并调用已有
`deepseek_v4_mate_local_sparse_attention_prefill` bridge。Mate AOT 的固定 ABI 是
`[q_rows, 64, 512]`，因此少于 64 个本地 head 时补零到 64，AOT 返回后裁回原 head；当前
EP8 SP 实际已经是 64-head projected ABI，不产生 head padding copy。任何 artifact 缺失、
dtype/shape/index 不满足或 AOT 返回 undefined 的情况，仍继续进入原 C4/C128/Torch 路径，
不会把实验算子设成无 fallback 的强制路径。

### 15.2 首轮失败：短 prefill 携带 nominal ratio 但没有 compressed cache

第一版在短 prefill 上持续出现 `compressed_kv_layout` reject。根因不是 AOT 数值错误：短序列
合法地跳过了 compressed-cache materialization，但 layer 仍携带 nominal C4/C128 ratio；
bridge 因此按 C4/C128 ABI 校验一个 undefined `compressed_kv` 并拒绝请求。

修复方式是仅在 compressed KV 未定义或为空时把本次 local AOT 的 effective ratio 设为 C1，
直接使用完整 KV；长序列存在 compressed KV 时仍保持真实 C4/C128 ratio 和 int32 contiguous
indices。修复后短序列不再因该条件 fallback，长序列的压缩语义不变。

### 15.3 AOT 命中与精度证据

无 profile 服务日志：
`log_fp8_0726_sp_local_mate_prefill_padded_1020/service.log`。该服务的多次短/长请求累计记录：

| effective ratio | `DSV4_MATE_LOCAL_PREFILL_SPLIT_OK` 次数 | 作用 |
|---:|---:|---|
| C1 | 872 | 短 prefill 或无 compressed cache 的 full-KV local query |
| C4 | 504 | C4 compressed TopK + SWA local sparse prefill |
| C128 | 480 | C128 compressed rows + SWA local sparse prefill |

日志中没有 `DSV4_MATE_LOCAL_PREFILL_REJECT`，也没有此前 grouped metadata 路径出现过的
`index_copy_(): Expected a long tensor for index, but got Float`。2.5K+1.5K 连续计数完整输出
`1..750`，说明该请求口径下没有重复、跳号或错误数字；这仍不代替 3815-token needle 和并发
长上下文认证。

### 15.4 无 profile 端到端结果

固定模型 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、8 卡 EP8、SP prefill、eager、
TP custom allreduce、Mate HC/MegaMoE 和同一 2.5K+1.5K 计数口径：

| 配置 | TTFT | TPOT | TGS | E2E | 精度 |
|---|---:|---:|---:|---:|---|
| 本轮前 FP8 baseline | 15.063 s | 99.654 ms | 10.035 tok/s | 164.445 s | `1..750` 通过 |
| C128 MODEL1 decode 阶段结果 | 11.466 s | 71.553 ms | 13.976 tok/s | 118.724 s | `1..750` 通过 |
| local sparse prefill 最新结果 | 2.878 s | 83.105 ms | 12.033 tok/s | 127.453 s | `1..750` 通过 |

local sparse AOT 将最新 warm TTFT 相对本轮前 baseline 降低约 80.9%，但 TPOT 相对此前
C128 MODEL1 实例回退约 16.1%。因此本轮只接受 prefill 路由和正确性，不把 83.105 ms
声明为 decode 优化；后续必须在同一二进制和同一启动配置重复 A/B，区分服务抖动、长 KV
attention 路由和通信等待。

### 15.5 同步逐层 profile

profile 日志：`log_fp8_0726_sp_local_profile_1024/service.log`；请求结果：
`profile_2500_8.json`。profile 在各阶段插入 MUSA event/synchronize，因此该次客户端
TTFT/TPOT 不能作为正常性能数字，只用于阶段归因。共采集 344 条 prefill layer 记录
（43 layers × 8 ranks）；排除一次性初始化污染严重的 layer 0，layers 3..42 的 rank 样本
中位数为：

| 阶段 | 单层样本中位数 | 40 层逐层中位累计 |
|---|---:|---:|
| attention prepare | 2.796 ms | 111.841 ms |
| attention | 5.431 ms | 215.035 ms |
| FFN prepare | 33.456 ms | 1364.390 ms |
| gate | 0.539 ms | 75.642 ms |
| MoE | 12.094 ms | 435.602 ms |
| HC post | 0.339 ms | 13.710 ms |
| layer total | 58.195 ms | 2305.716 ms |

MegaMoE 的 313-token/rank prefill 样本中位数为：quantize 2.835 ms、stage1+handoff
3.266 ms、stage2 1.290 ms、完整 MegaMoE 9.089 ms；外层 routed MoE 中位数
9.391 ms，总 MoE 9.789 ms。由此可见 Mate grouped/MegaMoE 已进入真实计算路径，但当前
TTFT 第一瓶颈已经转为 FFN prepare，而不是 local sparse attention 或 MoE GEMM 本体。

decode profile 的 kernel event 只覆盖约 4--5 ms/layer，而无 profile 端到端 TPOT 为
83--85 ms；该数据还不能证明存在额外 100 ms host 空洞，因为逐 rank event、通信和同步会
改变调度。下一轮需用低扰动的层级边界 A/B 拆开 output projection TP allreduce、MegaMoE
EP dispatch/rank arrival 和长 KV sparse attention，不能直接用 profile 请求的 198 ms TPOT
替代无 profile 结果。

### 15.6 下一步

1. 拆开 `FFN prepare` 内部的 projection、SP gather/reduce-scatter、metadata 和等待边界，
   优先处理累计约 1.36 秒的部分，使 2.5K TTFT 继续向 1 秒以内收敛；
2. 在完全相同二进制和启动参数下重复 2.5K+128/1.5K，确认 71.6 -> 83 ms 回退是否稳定；
3. 对稳定回退只做单变量 A/B：C128 decode、h8 DSA、TP custom allreduce、MegaMoE EP；
4. TTFT/TPOT 达标后再跑 3815-token needle、长 decode hang/stale allocation 和 Graph，
   当前仍不能宣称 `TTFT <1 s`、`TPOT <50 ms` 或 `TGS >25` 已达到。

## 16. Mate HC 默认值纠错与 2.5K+1.5K 当前基线（2026-07-26）

### 16.1 测试前提

本轮开始时 `mthreads-gmi` 确认 8 张 MTT S5000 均为 0 MiB、0% GPU，且系统中没有
`xllm`、`spawn_worker` 或占卡程序。定向构建
`cmake --build build/cmake.linux-x86_64-cpython-310 --target xllm spawn_worker -j 8`
成功；直接构建默认 `ALL` 曾因 cpprestsdk 测试缺少
`boost/locale/encoding_utf.hpp` 失败，该错误没有进入 xLLM/spawn_worker 目标，也不是
MUSA kernel 编译失败。

固定测试条件如下：

- 权重：`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`；
- 8 卡、EP8、prefill SP、eager；
- Mate DSA h8=1、TP custom allreduce=1、fused HC+norm=1；
- 相同二进制、相同服务脚本、相同 64+32 或 2.5K+1.5K 计数 prompt；
- 仅改变 `XLLM_DSV4_MUSA_MATE_HC_PRE` 做开关 A/B。

### 16.2 纠正此前 Mate HC 判断

此前把 Mate HC 默认关掉的依据不成立：用于比较的所谓“BF16-HC”日志同样显示
`XLLM_DSV4_MUSA_MATE_HC_PRE=1`，因此不是 on/off A/B。代码复查还确认该开关不只影响
prefill：`deepseek_v4_hc_pre.cu` 在 `tokens == 1` 时也由它选择 Mate/Mutlass split-K
TF32 prenorm，然后调用 xLLM fused HC finish。关闭开关会让每个 decode layer 回到 xLLM
HC kernel。

同一新二进制的实测结果：

| 64+32 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| Mate HC off | 742.710 ms | 181.951 ms | 5.496 tok/s | `1..16` 通过 |
| Mate HC on | 570.540 ms | 41.078 ms | 24.344 tok/s | `1..16` 通过 |

Mate HC on 将短 decode TPOT 降低约 77.4%，吞吐提高约 4.43 倍。因此启动脚本默认值恢复为
1；缺失 AOT、URI/函数不存在或 AOT 报错时，`deepseek_v4_hc_pre.cu` 仍会记录原因并进入
xLLM fallback，不会把错误算子作为无回退的强制路径。

### 16.3 当前完整 2.5K+1.5K 性能和精度

Mate HC on 的第一次 2.5K shape 会初始化每 rank 313-token workspace/AOT，冷请求为：

| 请求 | TTFT | TPOT | TGS | E2E | 精度 |
|---|---:|---:|---:|---:|---|
| cold 2.5K+1.5K | 9670.699 ms | 71.906 ms | 13.907 tok/s | 117458.165 ms | `1..750` 通过 |
| warm repeat | 2448.882 ms | 71.824 ms | 13.923 tok/s | 110113.287 ms | `1..750` 通过 |

结果文件：

- `log_fp8_0726_current_matehc_on_1237/long_2500_1500.json`；
- `log_fp8_0726_current_matehc_on_1237/long_2500_1500_repeat.json`；
- `log_fp8_0726_current_matehc_on_1237/short_64_32.json`。

当前稳态相对目标仍有明确差距：TTFT 需再降低约 59.2% 才能小于 1 秒；TPOT 需降低约
30.4% 才能小于 50 ms；TGS 需从 13.923 提升约 79.6% 才能超过 25 tok/s。不能把短序列
41 ms TPOT 外推为 2.5K+1.5K 已达标。

### 16.4 profiler 归因纠错与低扰动 prefill profile

原 decode profile 同时开启 decoder-layer event 和 attention 内部 event；attention 细分 profile
会在热路径同步。本轮已改成只有同时显式设置已有的
`XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER` 才启用 attention 细分，没有增加新环境变量。
后续代码复查和同二进制 A/B 还确认：decoder-layer decode profile 原本就是下一 token 延迟
`musaEventQuery`，不会执行 `musaEventSynchronize`；先前约 182 ms 的结果实际来自
`XLLM_DSV4_MUSA_MATE_HC_PRE=0` 后 decode 回退到慢 HC 路径，不是 layer profiler 本身的
扰动。该错误结论已撤回。

prefill layer profile 原先同步等待 event。本轮将 prefill 也改为异步记录，在下一个请求到达时
查询上一请求 event。`MAX_CONCURRENT_REQUESTS=1` 下 event 生命周期和采样归属明确。三次
2500+4 请求的客户端 TTFT 分别为 11273.896 ms（冷初始化）、2527.629 ms、2425.150 ms；
后两次与无 profile 的 2448.882 ms 基线一致，说明该采集方式的端到端扰动很低。

热态 sample 共 344 条（43 layers x 8 ranks）。每个 rank 的 43 层总时间均约
1951.7--1952.4 ms，说明 TTFT 主要是设备执行/跨 rank 等待，不是约 500 ms 的纯客户端空洞。
8 rank 阶段平均累计为：attention 552.753 ms、FFN prepare 706.804 ms、gate
339.130 ms、MoE 336.077 ms、attention prepare 3.500 ms、FFN post 13.739 ms。
这些阶段的等待会在不同 rank、不同边界间移动，因此不能把各阶段的 rank 最大值相加；但它
明确把下一步范围收敛到 attention/output projection、FFN 边界和 MegaMoE/EP rank-arrival，
而不是继续优化已经约 0.08 ms/layer 的 Mate HC prepare。

### 16.5 本轮测试误用与边界失败记录

第一次重测误把 URL 写成 `/v1/completions`，而 benchmark payload 使用 chat `messages`；
客户端因此报 `stream completed without a content token`。历史和正确命令均使用完整
`/v1/chat/completions`，修正后请求正常。这不是模型或算子精度失败。

诊断期间另发了一个 13-token curl prompt。prefill SP 把它切成每 rank 2 rows，尾 rank 仅
1 valid row；`dsv4_musa_sp::pad_local` 为尾 rank 创建 1-row padding 时，TorchMUSA
`torch::zeros` 的 muDNN Fill 报：

```text
FillOp MUDNN failed in: Run
musa runtime failed fill.mu:864: err 9 = invalid configuration argument
```

符号化调用栈落在 `dsv4_musa_sp::pad_local -> torch::zeros`，不是 Mate HC、custom
allreduce 或 decode profiler。64-token（可被 EP8 整除）和 2500-token（尾部补 4 rows）的
正式测试均通过；该错误当前限定为极短、不均匀 SP padding 边界，后续应以 MUSA 自研 zero
padding kernel 或已初始化 persistent padding buffer 代替 Torch composite Fill，并增加
8..16 token 的逐长度单测。

### 16.6 下一步优先级

1. 保持 Mate HC 和 TP custom allreduce 打开，避免已确认的 4.4 倍 decode 回退；
2. 将 profiler 改成无同步延迟采集，量化 `attn_prep`、`ffn_prep` 中的 host metadata、copy、
   allocation 与通信等待；
3. 优先消除 decode 每层 HC/attention/FFN 的临时 tensor 和 host dispatch，并继续拆分 C1、
   C4、C128 长 KV 增量；
4. 修复极短不均匀 SP padding Fill 边界；
5. 达到性能门槛后再跑 3815-token needle、长 decode hang/stale allocation 与 Graph。

### 16.7 清卡后的无 profile 复测（2026-07-26 13:00）

复测前停止上一轮 profiler 服务，`mthreads-gmi` 确认 8 卡无任何进程，然后重新启动同一
二进制和同一快路径配置：EP8、prefill SP、Mate HC=1、h8 DSA=1、TP custom allreduce=1，
且清除所有 layer/decode/attention profile 环境变量。

| 请求 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 4254.428 ms | 41.647 ms | 24.011 tok/s | `1..16` 通过 |
| 64+32 warm | 579.613 ms | 41.037 ms | 24.368 tok/s | `1..16` 通过 |
| 2.5K+1.5K first shape | 9579.020 ms | 69.748 ms | 14.337 tok/s | `1..750` 通过 |
| 2.5K+1.5K warm | 2559.341 ms | 71.274 ms | 14.030 tok/s | `1..750` 通过 |

结果文件位于 `log_fp8_0726_clean_cards_perf_1300/`。首轮 TTFT 包含对应 token shape 的
Mate AOT/workspace 初始化，不代表稳态。热态长序列与清卡前的 2448.882 ms / 71.824 ms /
13.923 tok/s 基本一致，说明当前性能差距不是外部占卡或 GPU 竞争造成的。

以热态长序列计，当前仍未达到目标：TTFT 比 1 s 高 155.9%，TPOT 比 50 ms 高 42.5%，
TGS 距 25 tok/s 低 43.9%。短序列已经达到 TTFT<1 s、TPOT<50 ms，但 TGS 仍略低于 25；
不能将短序列结果外推为长 KV 已达标。

### 16.8 输出投影 Mate FP8 单形状 A/B（2026-07-26 13:55）

为验证 profile 指出的最大 decode attention 子阶段 `o_b local GEMM + TP allreduce`
是否可以直接用 Mate FP8，使用与 16.7 完全相同的二进制、权重、8 卡配置，只增加：

```text
XLLM_DSV4_MUSA_MATE_FP8_LINEAR=1
XLLM_DSV4_MUSA_MATE_FP8_LINEAR_SHAPE=4096x1024
```

日志确认 8 个 rank 均实际命中 `Mate path shape=4096x1024 input_m=1 input_k=1024
scale=[32,8]`；因此这不是“只接了开关但仍 fallback”的测试。该形状对应 decode 的
输出投影，`M=1` 是关键工作点。短数学序列 `64+32` 的结果如下，结果文件位于
`log_fp8_0726_ob_fp8_1455/`：

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| Mate FP8 `4096x1024` cold | 4066.558 ms | 92.108 ms | 10.857 tok/s | `1..16` 通过 |
| Mate FP8 `4096x1024` warm | 590.295 ms | 86.258 ms | 11.593 tok/s | `1..16` 通过 |
| 16.7 默认路径 warm | 579.613 ms | 41.037 ms | 24.368 tok/s | `1..16` 通过 |

单形状 Mate 路径的 warm TPOT 约为默认路径的 2.10 倍，TGS 下降约 52.4%；精度没有
失败，但性能失败。原因判断为：当前 Mate blockwise FP8 GEMM 的 `M=1,K=1024,N=4096`
路径包含 FP8 scale/quant 处理和 AOT launch 开销，未针对单 token 输出投影做 GEMV/融合；
默认 BF16 local matmul 加 TP custom allreduce 反而更快。因此该 A/B 不应设为默认，且不应
继续跑 2.5K+1.5K。当前优先级改为：针对 `o_b` 的 M=1 专用 fused GEMV/通信重叠，或
持久化输出缓冲区，之后再重新测试，而不是扩大 Mate FP8 shape 白名单。

### 16.9 输出投影 BF16 单 token GEMV 实验（2026-07-26 14:13）

继续针对同一 `o_b` 热点做了一个严格限定在 MUSA 目录的 BF16 GEMV 原型：输入仅接受
连续 `[1,1024]` BF16、权重仅接受连续 `[4096,1024]` BF16；每个输出行启动一个 block，
256 threads 使用 FP32 累加并写回 BF16。`DSAttentionImpl::forward` 只在该精确 contract
命中时调用，任何 dtype、shape、device 或 contiguous 条件不满足均回到原有
`o_b_proj_->forward_local`，没有增加运行时环境变量。

构建后的服务日志确认 8 个 rank 均打印
`[DSV4_MUSA_OUTPUT_GEMV] TP8 M=1 BF16 fast path active`，排除了未实际命中的假阳性。
同一 8 卡配置下的短数学序列结果位于 `log_fp8_0726_output_gemv_1412/`：

| 配置 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| BF16 GEMV cold | 4381.247 ms | 41.144 ms | 24.305 tok/s | `1..16` 通过 |
| BF16 GEMV warm | 594.241 ms | 41.113 ms | 24.323 tok/s | `1..16` 通过 |
| 16.7 默认路径 warm | 579.613 ms | 41.037 ms | 24.368 tok/s | `1..16` 通过 |

该实现精度闸门通过，但 warm TPOT 回退 0.076 ms（约 0.19%），属于测量波动范围内的
无收益实现；TTFT 和 TGS 也没有改善。可能原因是一个 block 只计算一个输出行，无法在
block 间复用同一输入向量，同时 4096-block kernel 的 launch/调度开销抵消了 GEMV
带来的收益。由于短序列已经证明无收益，没有继续消耗时间跑 2.5K+1.5K；实验旁路已从
源码撤除，默认仍使用已验证的 BF16 local matmul + TP custom allreduce。后续若继续此方向，
必须先用独立 microbenchmark 验证多输出行/block、BF16x2 向量化或 persistent GEMV，达到
明显优于 Torch matmul 后才能重新接入模型。

### 16.10 清卡后当前默认脚本复测与 DSA-H8 A/B（2026-07-26 14:38--14:51）

本轮先停止所有旧服务并用 `mthreads-gmi` 确认 8 张卡均为 0 MiB，然后重编译
`xllm`/`spawn_worker`，再启动同一权重和 EP8 服务。需要特别区分两套配置：16.7 的历史
可信长序列基线显式使用 `MATE_FUSED_DSA_H8=1`，而当前 `run_xllm_musa.sh` 的默认值已经是
`MATE_FUSED_DSA_H8=0`（H8 曾出现长 decode token 偏移风险）。因此下面的 H8=0 数据代表
当前脚本默认行为，不能直接与 16.7 的 H8=1 数据混为同一基线。

H8=0 的当前默认配置为：prefill SP、Mate HC=1、C4/C128、FP8 MoE、TP custom allreduce=1、
Graph off、`ENABLE_PREFILL_SP=true`。结果文件位于
`log_fp8_0726_current_baseline_1438/`：

| 请求 | TTFT | TPOT | TGS | 计数精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 3963.836 ms | 40.361 ms | 24.776 tok/s | `1..16` 通过 |
| 64+32 warm | 569.040 ms | 41.395 ms | 24.157 tok/s | `1..16` 通过 |
| 2.5K+1.5K first | 9295.625 ms | 98.058 ms | 10.198 tok/s | `1..750` 通过 |
| 2.5K+1.5K warm | 2508.226 ms | 97.115 ms | 10.297 tok/s | 计数输出为 749 个，闸门失败 |

最后一项的响应从 `: 1 ...` 开始、结尾为 `749`，服务确实生成了请求的 1500 个 token，
但 benchmark 的严格 `1..750` 文本闸门只解析出 749 个数字；这次不能标记为精度通过，也
不能仅凭解析失败断言算子数值错误。它说明在 H8=0 的当前脚本默认配置下还没有新的完整
2.5K+1.5K 精度证据。TPOT 约 97 ms 也明显劣于 16.7 的 H8=1 结果。

随后保持同一已重编译二进制、同一权重和同一 8 卡服务，只将
`XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1` 打开，做短长 A/B；结果位于
`log_fp8_0726_h8_current_1450/`：

| H8=1 请求 | TTFT | TPOT | TGS | 计数精度 |
|---|---:|---:|---:|---|
| 2.5K+64 cold | 11223.265 ms | 75.580 ms | 13.231 tok/s | `1..32` 通过 |
| 2.5K+64 warm | 2647.337 ms | 73.174 ms | 13.666 tok/s | `1..32` 通过 |
| 2.5K+128 warm | 2555.856 ms | 72.508 ms | 13.792 tok/s | `1..64` 通过 |

这确认 H8 AOT 在当前环境实际命中并可将长 decode TPOT 从约 97 ms 降到约 72--73 ms，
但仍高于 50 ms；2.5K+1.5K 的 H8=1 完整精度尚未在本轮重跑，不能把 H8 直接改回默认。
历史 16.7 的 H8=1、2.5K+1.5K 结果（TPOT 71.274 ms、`1..750` 通过）仍是当前最长的
可复用可信记录，但需要在当前重编译二进制上重新确认后才能作为发布基线。

本轮结论：清卡本身没有解决长序列瓶颈；短序列仍约 41 ms TPOT，长 KV 的主要差距来自
DSA/attention 数据面和 rank 间等待。H8=1 是一个有明确收益但尚未完成长序列精度认证的
候选路径，H8=0 保持正确性优先的默认回退。下一步应移植/启用经过验证的 full-head DSA
（或 Graph/piecewise 的通信隔离），再在同一二进制上复跑完整 2.5K+1.5K、needle 与
长 decode hang/stale-allocation 闸门。

## 16.11 Full-head H64 MODEL1 DSA 实验（2026-07-26 15:06--15:12）

### 16.11.1 实验目的与接入方式

`xllm-musa_0721` 的 Mate DSA 主要验收的是 EP4/h16；当前 checkout 的默认 EP8 decode
每个 rank 只有 8 个 query heads。为了验证 SGLang 使用的“每个 rank 复制完整 64-head
attention、只在 MoE/输出投影做并行”的结构，使用已有的
`XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8` 开关作为实验门，不增加新的运行时环境变量：

1. `tools/mate_dsa_ops/build_mate_model1_dsa_ops.py` 增加 heads=64、可配置
   `max_num_splits` 和 URI；从 workspace_ds/Mate 编译
   `dsa_model1_h64_topk512_extra128_bs128`。
2. 初次构建被 Python editable `tvm_ffi` 指向不存在的 `/workspace/tvm-ffi` 阻断，
   不是算子代码错误。使用容器内已安装的 tvm_ffi wheel、TileLang vendored TVM Python
   和 `/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so` 后构建成功。
3. 生成 AOT：
   `/root/.cache/mate/0.2.4/mp31/cached_ops/dsa_model1_h64_topk512_extra128_bs128/`
   下的 `.so` 与 `manifest.json`。
4. `tools/mate_dsa_ops/smoke_mate_model1_dsa.py --heads 64` 对拍通过：
   `max_abs=0.000061`；100 次 microbenchmark 为 fused `0.029160 ms`、reference
   `0.185897 ms`、`6.375x`。
5. `deepseek_v4_dense_attention_decode.cu` 放宽 MODEL1 heads 检查并为 h64 使用当前
   MUSA stream；`deepseek_v4_decoder_layer.cpp` 在 decode 且 H8 开关打开、
   `prefill_attention_` 已建立时选择完整 64-head attention。缺少 h64 AOT、ABI 不匹配
   或运行时调用失败时仍返回空 Tensor，由上层保留原有 xLLM attention fallback。

### 16.11.2 当前二进制端到端结果

固定 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、EP8、prefill SP、Graph off、清空 8
张卡后重编译的同一二进制，启动 `XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1`。服务第一次因客户端
错误地使用模型名 `DeepSeek-V4-Flash` 返回 HTTP 500 `Model not supported`，改为服务实际
注册名 `DeepSeek-V4-Flash-FP8` 后所有请求正常。结果位于
`log_fp8_0726_h64_replicated_1505/`：

| 请求 | TTFT | TPOT | TGS | 计数精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 4331.485 ms | 73.620 ms | 13.583 tok/s | `1..16` 通过 |
| 64+32 warm | 580.803 ms | 44.446 ms | 22.499 tok/s | `1..16` 通过 |
| 2.5K+64 cold | 9493.869 ms | 75.506 ms | 13.244 tok/s | `1..32` 通过 |
| 2.5K+64 warm | 2660.619 ms | 70.365 ms | 14.212 tok/s | `1..32` 通过 |
| 2.5K+1.5K warm | 1990.121 ms | 68.427 ms | 14.614 tok/s | `1..750` 通过 |

相对同一 checkout 之前的 H8 AOT 参考（2.5K+64 warm 约 73.174 ms、2.5K+1.5K 历史
warm 约 71.274 ms），H64 长 decode 只带来约 3--4% 的 TPOT 改善；短请求从约 41.4 ms
变为 44.4 ms，反而略慢。完整 1.5K decode 未出现重复/偏移，严格 `1..750` 计数通过。
服务退出时仍复现已有的 teardown segfault，但请求期间无 hang，8 张卡均已释放。

### 16.11.3 结论与限制

H64 AOT 本身和端到端长序列精度均通过，但它没有把 TPOT 降到 50 ms 以下，说明仅复制
attention heads 不能消除当前主要瓶颈。当前差距仍来自 full-head DSA 的 cache/indexer
bridge、每层 MoE/EP dispatch/combine 和 rank 间等待；H64 只减少了 attention TP 的一部分
通信。该路径仍是 H8 开关下的实验配置，尚未改为默认值；下一步应优先做 Graph-compatible
EP/通信隔离或 fused indexer/DSA cache bridge，并在同一二进制上补 3815-token needle 和
长 decode 稳定性回归。

## 16.12 Decode MegaMoE mt32 buffer 与 scheduler-overlap A/B（2026-07-26 15:20--15:57）

### 16.12.1 mt32 的接入

当前 `/data/nfs_shared/jiaming.wang/test/workspace_fp8/mate` 提供了
`stage1_native_l1`/`stage2` 的 `mt32` AOT（`mps60`、`topk6`、`h4096`、`ih2048`）。
`xllm/core/layers/musa/deepseek_v4_moe.cpp` 的 `DeepseekV4MegaMoeBuffer` 增加了动态
`max_tokens`，并按 `input.size(0) <= 32` 选择独立的 32-token buffer 和 mt32 FFI；较大的
输入仍选择 mt512 buffer。构建命令为：

```bash
ninja -C build/cmake.linux-x86_64-cpython-310 -j8 xllm spawn_worker
```

8 个 rank 均打印 `symmetric buffer ready ... bytes=23595520`，表明 decode buffer 确实
使用了 mt32 布局，而不是只改了 URI 后继续使用 mt512。缺少任意 mt32 `.so`、FFI 符号或
buffer 创建失败时仍会回到原有 MegaMoE/fallback 路径；本轮 xLLM 服务内没有触发该回退。

### 16.12.2 端到端结果

固定 FP8 权重、EP8、prefill SP、H64 DSA、Graph off，结果位于
`log_fp8_0726_mega_mt32_153212/`：

| 请求 | TTFT | TPOT | TGS | 计数精度 |
|---|---:|---:|---:|---|
| 64+32 warm | 599.726 ms | 43.928 ms | 22.765 tok/s | `1..16` 通过 |
| 2.5K+64 warm | 2487.183 ms | 77.028 ms | 12.982 tok/s | `1..32` 通过 |
| 2.5K+128 warm | 1962.885 ms | 76.625 ms | 13.051 tok/s | `1..64` 通过 |
| 2.5K+1.5K | 1976.093 ms | 68.681 ms | 14.560 tok/s | `1..750` 通过 |

和上一节相同配置的 H64/mt512 结果（完整 decode `68.427 ms`）相比，长序列 TPOT 仅
变化约 `+0.37%`，在测量噪声内；2.5K+128 也没有改善。因此 mt32 虽然正确、并且减少了
buffer 常驻显存（约 0.022 GiB 对 0.254 GiB），不是当前端到端瓶颈。

### 16.12.3 Mate 独立 microbench 与失败尝试

在正确的 `workspace_fp8/mate` AOT 环境中，8-rank、1 token、3 次测试得到：

| buffer | stage1 | stage2 |
|---|---:|---:|
| mt32 | 94.49 us | 97.72 us |
| mt512 | 120.29 us | 98.48 us |

mt32 只把独立 stage1 降低约 21%，stage2 基本不变；端到端没有对应收益，说明 rank
同步、host 调度、attention/cache bridge 或输出通信占据了主要差值。另有两次不可作为
性能证据的 donor 失败：`workspace_ds/mate` 的 editable `tvm_ffi` 指向不存在的
`/workspace/tvm-ffi`；改用其 native-l1 路径后又因 `MP31_BLK_COPY_G2S` 拼写错误编译失败。
使用 `workspace_fp8/mate` 的 `MP31_BULK_COPY_G2S` 实现并显式加入 tvm_ffi include/lib
后才得到上表结果，xLLM 源码没有为绕过这些环境问题增加依赖。

### 16.12.4 scheduler overlap 失败

在同一二进制、同一权重、EP8/H64 配置打开 `ENABLE_SCHEDULE_OVERLAP=true`，服务启动并
打印 `Schedule overlap: true`，但首个 64+32、`count-to=16` 请求运行超过 3 分钟仍未
生成 benchmark JSON（默认路径同类请求通常约 0.6 s TTFT、44 ms TPOT）。随后主动停止
服务，rank 日志出现 socket reset/connection refused；这是 overlap 实验的调度/退出失败，
不是正确性通过或性能提升。该开关保持关闭，不进入默认基线。

### 16.12.5 当前性能状态

清理 overlap 进程后，`mthreads-gmi` 显示 8 张卡均为 `No running processes found`。
当前可复用的正确性基线是 H64 + mt32/mt512（Graph off）：短 warm 请求约
`TTFT 0.58--0.60 s / TPOT 43.9--44.4 ms / TGS 22.5--22.8`；2.5K+1.5K 长请求约
`TTFT 1.98--1.99 s / TPOT 68.4--68.7 ms / TGS 14.6`，`1..750` 通过。故短序列已
达到 `TTFT<1 s`、`TPOT<50 ms`，长序列仍未达到目标；长序列 TTFT 约为目标的 2 倍，TPOT
高出约 37%，TGS 只有目标 `>25` 的约 58%。下一步应集中在 Graph-compatible EP/通信
隔离、DSA indexer/cache metadata bridge 和减少 rank/host rendezvous，而不是继续只替换
MegaMoE buffer 大小。

## 16.14 清卡后 live 性能复测（2026-07-26 16:14--16:22）

### 16.13.1 口径与启动配置

本轮先确认 `mthreads-gmi` 的 8 张 MTT S5000 均为 `0 MiB`、无运行进程，然后在同一
工作区和同一已构建二进制上启动服务。配置为：

```bash
MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
MODEL_NAME=DeepSeek-V4-Flash-FP8 \
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 EP_SIZE=8 DP_SIZE=1 CP_SIZE=1 \
ENABLE_PREFILL_SP=true ENABLE_SCHEDULE_OVERLAP=false ENABLE_GRAPH=0 \
XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1 \
bash run_xllm_musa.sh
```

服务日志确认 custom allreduce、prefill SP、H64 DSA、Mate HC prenorm、Mate FP8 MoE
以及 `DeepseekV4MegaMoeBuffer` 的 32-token buffer 均已启用；Graph 保持关闭。测试脚本为
`tools/deepseek_v4_stream_benchmark.py`，使用同一 `DeepSeek-V4-Flash-FP8` tokenizer、
`temperature=0`、`ignore_eos=true` 和严格连续整数输出校验。

### 16.13.2 实测结果

结果文件位于 `log_fp8_0726_live_session_1622/`。冷请求只用于触发初始化，表中重点列出
热请求；每一项均生成了完整的目标 token 数且计数校验通过。

| 请求 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---|
| 64+32 warm | 583.827 ms | 44.355 ms | 22.546 tok/s | `1..16` 通过 |
| 2.5K+64 warm | 2506.787 ms | 75.626 ms | 13.223 tok/s | `1..32` 通过 |
| 2.5K+1.5K | 1969.459 ms | 71.204 ms | 14.044 tok/s | `1..750` 通过 |

相对 16.12 的 mt32 结果，短请求处于同一波动范围；完整长 decode 的 TPOT 从
`68.681 ms` 变为 `71.204 ms`，TGS 从 `14.560` 变为 `14.044`，不能视为优化收益。清卡
本身没有消除 2.5K prefill 或长 KV decode 瓶颈。当前目标状态仍是：短 warm 满足
`TTFT<1 s` 和 `TPOT<50 ms`，但 `TGS>25` 未满足；2.5K+1.5K 的三个指标均未满足。

### 16.13.3 探针与收尾

曾用同一服务发送一次 `stream=false` 的 `137/7` 数学请求。该请求在当前
`max_concurrent_requests=1` 服务中超过 120 秒没有返回，客户端随后被取消；由于没有得到
完整响应，本轮不把它当作数学精度结论，也不把这段等待计入流式性能。此前严格流式整数
回归通过，仍不能替代 `137/7` 小数精度闸门。停止服务时 rank 间出现预期的 socket reset/
connection refused teardown 日志；之后再次确认 8 张卡均为 `No running processes found`。

本轮结论：性能数字可信，但优化目标尚未完成。下一步优先处理 Graph-compatible EP/通信
路径、长 KV 的 DSA indexer/cache bridge，以及非流式请求的取消/返回路径，再重新做同一
配置 A/B；不应继续仅调整 MegaMoE buffer 大小。

## 16.13 清卡后的实时性能复测（2026-07-26 16:14--16:20）

### 16.13.1 测试条件

本轮开始前 `mthreads-gmi` 确认 0--7 号卡均为 0 MiB、无运行进程。使用当前工作区已经
编译的同一 `xllm`/`spawn_worker` 二进制和 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`
权重，启动参数为：

```bash
USE_MUSA=1 \
MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
MODEL_NAME=DeepSeek-V4-Flash-FP8 \
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 EP_SIZE=8 DP_SIZE=1 CP_SIZE=1 \
ENABLE_PREFILL_SP=true ENABLE_SCHEDULE_OVERLAP=false ENABLE_GRAPH=0 \
XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1 \
bash run_xllm_musa.sh
```

启动日志确认 custom allreduce、prefill SP、H64 DSA、Mate HC prenorm、Mate FP8 MoE 和
H64/mt32 MegaMoE 路径均打开，Graph 关闭。服务实际加载约 67 GiB/卡，8 个 rank 均成功
初始化；第一次短请求和第一次长 prefill 包含 AOT/工作区初始化，不能作为热态基线。

### 16.13.2 实时结果

结果文件在 `log_fp8_0726_live_session_1622/`，benchmark 使用与历史相同的 tokenizer、
`ignore_eos=true` 和连续整数精度闸门：

| 请求 | TTFT (ms) | TPOT (ms) | TGS (tok/s) | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 3882.492 | 73.352 | 13.633 | `1..16` 通过 |
| 64+32 warm | **583.827** | **44.355** | **22.546** | `1..16` 通过 |
| 2.5K+64 cold | 9578.808 | 76.299 | 13.106 | `1..32` 通过 |
| 2.5K+64 warm | 2506.787 | 75.626 | 13.223 | `1..32` 通过 |
| 2.5K+1.5K | **1969.459** | **71.204** | **14.044** | **`1..750` 通过** |

与 16.12 的 mt32 热态结果相比，短请求 TTFT 处于同一范围；长请求 TPOT 从 68.681 ms
变为 71.204 ms，属于同一量级的运行抖动，不能视为 mt32 带来端到端收益。清卡没有改变
长上下文瓶颈：长请求相对 `TTFT<1 s` 仍高 96.9%，TPOT 相对 `<50 ms` 高 42.4%，TGS
只有目标 `>25` 的 56.2%。短请求虽然满足 TTFT/TPOT 两项，但 TGS 仍低于 25。

### 16.13.3 退出与稳定性说明

完整 1.5K 请求返回 1500 个 completion tokens，严格 `1..750` 校验通过；随后前台服务
进程退出、8010 端口关闭，复现此前已有的 teardown/worker 退出异常。请求生成期间没有
hang、重复数字或 stale allocation 证据，但由于服务未能在请求结束后保持运行，长 decode
的“连续多请求稳定性”仍未通过，不能宣称整体运行时稳定。该问题与本轮性能数字分开记录，
后续需要在不改变同一二进制和权重的条件下抓取退出信号、rank 日志和 core dump。请求退出
后再次查询 `mthreads-gmi` 曾出现 `Error: failed to load driver`，说明本轮 teardown 还
可能把 MUSA 驱动置于需要外部 reset 的状态；这不是性能改善证据，后续实验必须先确认
驱动恢复且 8 卡重新为空闲。

### 16.13.4 当前结论

当前最新可信状态仍是：短热请求 `583.827 ms / 44.355 ms / 22.546 tok/s`，2.5K+1.5K
`1969.459 ms / 71.204 ms / 14.044 tok/s`，长序列精度通过但三个目标均未同时达到。清卡
排除了显存被外部进程占用这一因素；下一优化重点仍应是长 prefill 的 attention/FFN
prepare，以及 decode 的长 KV attention、EP dispatch/combine 和 rank/host rendezvous，
而不是继续只调整 MegaMoE buffer 大小。

## 16.15 当前流 FP8 grouped-GEMM 实验（2026-07-26 16:29--16:39）

### 16.15.1 改动与构建

为减少每个 FP8 projection 通过 TVM-FFI pooled stream 的两次 event handoff，本轮在
`xllm/core/kernels/cuda/fp8_blockwise_linear.cu` 的 MUSA grouped-FP8 AOT 路径中，将
`bind_musa_tvmffi_stream()` + 前置等待改为 `bind_musa_tvmffi_current_stream()`，并移除
调用后的反向等待。异常仍保留原有 correctness fallback；非 MUSA 编译路径没有改变。

为验证/运行这个改动，补充了三个 MUSA 构建链修复：独立
`deepseek_v4_cache_ops_test` 和 `spawn_worker` 显式加入 `${TORCH_INSTALL_PREFIX}/lib`，
并在 cache-ops gtest 的 `SetUp` 中调用 `at::detail::getMUSAHooks()` 完成 standalone
backend hook 初始化。重新配置后 `xllm` 和 `spawn_worker` 均成功链接；这只证明构建链路，
不等于设备运行时正确性。

### 16.15.2 运行验证结果

构建完成时 `mthreads-gmi` 曾显示 8 张卡均为 `0 MiB` 且无进程，但启动服务后所有 rank
在 `torch_musa::SetDevice` 阶段收到：

```text
CreatePlatform failed!
MUSA error: initialization error
```

随后 `mthreads-gmi` 本身也变为 `Error: failed to load driver`。独立 gtest 同样只能跳过
（`MUSA not available, skipping test`），所以本轮没有 current-stream 改动的 live TTFT、
TPOT、TGS 或精度结果，不能将它宣称为性能提升。最近一次仍可信的服务基线仍是
`16.13` 的 `64+32 warm = 583.827/44.355/22.546`、`2.5K+1.5K =
1969.459/71.204/14.044`（TTFT/TPOT/TGS），并非本轮新测数据。

### 16.15.3 结论与下一步

当前阻塞点是 MUSA 驱动在 teardown 后未恢复，而不是 FP8 算子已经证实错误。需要在重新
获得健康驱动后，使用同一权重、同一二进制先跑 `64+32` 精度闸门，再做 current-stream
与 pooled-stream A/B；若出现数值差异、hang 或 stale allocation，应立即关闭该旁路并保留
pooled-stream fallback。驱动恢复前不应采集或发布新的性能数字。

## 16.16 FP8 Linear 独立 M=1/8/313 A/B（2026-07-26）

### 16.16.1 standalone MUSA backend 与正确性

驱动恢复后，独立 `deepseek_v4_cache_ops_test` 已能通过 Python backend 初始化加载
`torch`/`torch_musa`，不再因为 PrivateUse1 backend 未注册而跳过设备测试。使用
`FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.4/mp31/cached_ops` 运行
`Fp8BlockwiseLinearMateMatchesDequantReference`，M=2、N=256、K=256 的 Mate FP8 输出与
dequant-BF16 reference 对拍通过，测试耗时约 7.9 秒。这证明基础 FFI/stream/backend 链路
可调用，不代表所有模型 shape 的数值和性能已经验收。

为覆盖真实 projection 量级，性能用例扩展到 M=1、8、313。M=313 对应 2.5K prefill 在
EP8 sequence-parallel 下每 rank 的最大本地 token 数。当前
`fp8_blockwise_linear.cu` 已使用 MUSA current-stream FFI，因此下表不是 pooled-stream
旧实现的结果。

| M | N x K | BF16 matmul | Mate FP8 | Mate/BF16 |
|---:|---:|---:|---:|---:|
| 1 | 1024 x 4096 | 22.870 us | 30.417 us | 0.752x |
| 8 | 1024 x 4096 | 22.384 us | 29.991 us | 0.746x |
| 313 | 1024 x 4096 | 39.747 us | 70.407 us | 0.565x |
| 1 | 8192 x 1024 | 52.314 us | 76.629 us | 0.683x |
| 8 | 8192 x 1024 | 49.826 us | 78.701 us | 0.633x |
| 313 | 8192 x 1024 | 37.870 us | 45.123 us | 0.839x |
| 1 | 512 x 4096 | 119.321 us | 80.319 us | 1.486x |
| 8 | 512 x 4096 | 47.153 us | 81.181 us | 0.581x |
| 313 | 512 x 4096 | 46.318 us | 66.850 us | 0.693x |
| 1 | 4096 x 2048 | 40.215 us | 36.919 us | 1.089x |
| 8 | 4096 x 2048 | 45.729 us | 43.049 us | 1.062x |
| 313 | 4096 x 2048 | 37.034 us | 71.830 us | 0.516x |
| 1 | 4096 x 4096 | 59.689 us | 64.407 us | 0.927x |
| 8 | 4096 x 4096 | 37.544 us | 51.749 us | 0.726x |
| 313 | 4096 x 4096 | 57.903 us | 86.650 us | 0.668x |

扩展用例最终返回失败，而不是完整验收通过：随机大 shape 在 `rtol=atol=0.10` 下出现
最大绝对误差约 0.120--0.144，涉及 1024x4096、512x4096 和 4096x4096 等 shape。即使
暂不考虑这些精度失败，15 个点中只有 3 个快于 BF16，M=313 的 5 个真实 prefill 点全部
更慢。因此不能打开全模型 `XLLM_DSV4_MUSA_MATE_FP8_LINEAR`；当前默认保持关闭，后续只有
在按 shape 建立更严格的量化 reference、误差阈值和模型精度闸门后，才可考虑仅放行明确
快于 BF16 的低 M shape。

本轮构建还有一个工程限制：普通 Ninja 重新配置会进入缺失的 FetchContent/libtorch
下载；此次测试对象使用现有生成命令手工重编译/链接，并显式补充 torch lib 搜索路径。
这足以产生上述实验数据，但正式提交前仍需把 standalone gtest 的链接依赖固化到 CMake，
不能把手工链接命令当成可复现构建流程。

## 16.17 输出投影 split 路径 A/B 与 0721 checkout 对比（2026-07-26 16:37--16:44）

### 16.17.1 `split_o_b_proj=0` 实验

早期聚合 profile 曾把 attention 的 `o_b` local projection + TP allreduce 记录为约
0.6447 ms/layer（约 27.7 ms/43 层），因此用同一 FP8 权重、同一二进制和同一 EP8/H64 配置，仅将
`XLLM_DSV4_MUSA_SPLIT_OB_PROJ` 从默认 1 改为 0。结果文件位于
`log_fp8_0726_split_ob0_1637/`：

| 请求 | split=1 正确基线 | split=0 | 结论 |
|---|---:|---:|---|
| 64+32 warm TTFT/TPOT/TGS | 583.827 / 44.355 / 22.546 | 563.149 / 44.969 / 22.237 | 基本持平，`1..16` 通过 |
| 2.5K+64 warm TTFT/TPOT/TGS | 2506.787 / 75.626 / 13.223 | 2498.214 / 71.662 / 13.954 | TPOT 改善约 5.2%，`1..32` 通过 |
| 2.5K+1.5K TTFT/TPOT/TGS | 1969.459 / 71.204 / 14.044 | 1936.073 / 70.827 / 14.119 | 性能近似，但严格精度失败 |

单位分别为 ms、ms/token、token/s。完整 1.5K 请求的 `split=0` 只返回 1490 个 completion
tokens，`finish_reason=stop`；计数序列虽然最后到达 750，但实际只有 745 个整数，第一处
错位在索引 403。默认 `split=1` 的同一闸门生成完整 1500 token 且 `1..750` 通过。因此
短请求看到的约 4 ms TPOT 波动不能换取长 decode 精度，`split=0` 不进入默认配置。后续若
继续优化此处，应对拍每层 `o_b` local output、allreduce output 和 residual，而不是绕过
split 路径。这个早期聚合值包含当时的计时扰动，不能直接当作当前 steady-state 瓶颈；
见 16.18 的拆分 profile。

### 16.17.2 `xllm-musa_0721` 与当前 checkout 的边界

`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa_0721` 确实做过大量 DeepSeek-V4 优化，
但其最近可追溯的 8 卡服务日志加载
`/data/nfs_shared/cmz/DeepSeek-V4-Flash`；该目录的 `config.json` 是
`expert_dtype=fp4`，而本章当前基线加载
`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`，为 `expert_dtype=fp8`。两者权重大小、MoE
执行后端和 prefill/decode 路径不同，不能把数值当作同模型 A/B。

0721 checkout 的 `opt_dsa_h8_fp8_linear_ep8_20260726` 日志还显示 prefill SP 关闭、Graph
关闭、Mate FP8 Linear 打开。其 2512+32 强制 decode 请求的服务端记录约为 TTFT
17.013--35.256 秒、TPOT 171.3--174.8 ms、generation speed 5.9--6.0 token/s；这是 FP4
checkpoint 加上普通 projection Mate FP8 Linear 的特定实验，不是当前 FP8 checkpoint 的
公平基线。更早的 8 卡 3815-token needle 日志约 30.0--30.8 秒返回 `7429`，也只记录
端到端 latency，没有同口径的 1.5K decode TPOT。

当前 checkout 相比 0721 主要新增或重做了：FP8 expert 的 native MegaMoE/EP8 路径和
fused metadata/quant prepare、prefill SP、本地 custom allreduce、Mate HC current-stream、
H8/H64 DSA 与持久 metadata/workspace，以及 Graph 动态 KV/SWA 和 capture-safe FP8 MoE。
当前正确性基线仍关闭 Graph 和全模型 Mate FP8 Linear。故当前 `2.5K+1.5K =
1969.459/71.204/14.044` 比 0721 的可追溯日志明显快，但收益同时包含权重格式、运行参数和
后端差异，不能全部归因于某一个 commit。若需要严格版本结论，应在两个 checkout 使用同一
FP8 权重、同一 benchmark、EP8、prefill SP、H64 DSA 和完全相同环境开关重新跑 A/B。

实验结束后服务和所有 `spawn_worker` 已停止，`mthreads-gmi` 再次确认 8 张卡均为 0 MiB、
无运行进程。

## 16.18 新一轮低扰动 decode profile：`o_b` 不是当前主要瓶颈（2026-07-26 16:48--16:56）

为确认 16.17 中早期聚合计时是否误归因，在默认正确路径
`XLLM_DSV4_MUSA_SPLIT_OB_PROJ=1` 上重新开启仅 16 个 decode step 的 layer-0 attention
拆分 profile。profile 请求本身会增加 host/event 记录开销，因此只用于阶段归因，不能用来替换
无 profile 的端到端性能。请求结果是 `log_fp8_0726_ob_split_profile_1652.json`，过滤后的
服务输出位于 `log_fp8_0726_ob_split_profile_bg_1650/`。

| 阶段（layer 0，steady sample 1--15） | 典型耗时 |
|---|---:|
| `qkv_cache` | 0.14--0.20 ms |
| compressor | 0.0005--0.001 ms |
| sparse attention | 0.30--0.38 ms |
| `o_a` local projection | 0.10--0.11 ms |
| `o_b` local projection | 0.056--0.067 ms |
| `o_b` reduce | 0.0006--0.0012 ms |
| layer-0 attention total | 0.60--0.74 ms |

sample 0 包含首次 workspace/kernel 初始化，单独出现约 714--883 ms 的 `o_a`/total，不能
作为 steady-state。该 profile 请求的短序列结果为 TTFT 4384.946 ms、TPOT 73.504 ms、
TGS 13.605，`1..16` 通过；与无 profile 的 583.827/44.355/22.546 不可直接比较。

当前 `o_b` local GEMM 和 TP reduce 在拆分后分别只有约 0.06 ms/层和 0.001 ms/层，不是
把长序列 TPOT 从 71 ms 降到 50 ms 以下的主要单点。下一轮应优先追踪随 KV 长度增长的
sparse attention、MoE/EP dispatch-combine 和 rank rendezvous/host metadata；不能再把早期
聚合 profile 的 27.7 ms 全部归因给 `o_b`。`split=0` 已因 1.5K decode 计数错位而被拒绝，
默认仍保持 `split=1`。

## 16.19 `fused_compress_decode_1745` 实验：TPOT 改善但长 decode 精度失败（2026-07-26 17:43--17:56）

### 16.19.1 实验数据

实验结果文件位于 `log_fp8_0726_fused_compress_decode_1745/`。同一目录没有留下有效的
`xllm_DeepSeek-V4-Flash-FP8.log`，因此本轮实际环境开关没有被完整记录；目录名只能说明
这是 fused-compress/decode 方向的实验，不能据此断言具体算子或环境变量已生效。

| 请求 | TTFT (ms) | TPOT (ms/token) | TGS (tok/s) | 精度 |
|---|---:|---:|---:|---|
| 64+32 warm | 592.928 | 44.043 | 22.705 | `1..16` 通过 |
| 2.5K+64 warm | 2432.253 | 71.261 | 14.033 | `1..32` 通过 |
| 2.5K+1K，`count=500` | 1930.832 | 65.767 | 15.205 | `1..500` 通过 |
| 2.5K+1.5K | 1991.819 | 64.693 | 15.458 | 第 331 个数字错位 |

相对 16.13 的正确基线，完整 1.5K decode 的 TPOT 约下降 9.1%，但输出在第 331 个
数字处发生错位，故该配置不能进入默认路径，也不能作为目标达成证据。`count=500` 通过
只能说明错误尚未在前 500 个数字内出现，不能替代完整 1.5K 精度闸门。

### 16.19.2 失败原因与后续要求

当前证据只能定位为“某个 fused compress/decode 组合在长 decode 中产生 stale 或错误的
attention/cache/indexer 状态”，尚未足以区分 C4/C128 cache replay、indexer metadata、
压缩 attention 或 Graph/stream 依赖中的哪一层。下一次重跑必须同时保存启动命令、完整
环境变量、服务端 rank 日志，并在第 331 个 token 前后抓取 KV/cache metadata 和 attention
输出指纹。该旁路保持 gated/fallback，默认继续使用 16.13 的 `split=1` 正确路径。

## 16.20 decode compression kernel 隔离：main/indexer 均未通过长精度门（2026-07-26 18:00--18:31）

### 16.20.1 接入边界和默认策略

为复现 16.19 的长序列错位，新增两个彼此独立的运行时 gate：

* `XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE`：DeepSeek 主 C4/C128 compressor decode；
* `XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE`：indexer C4 compressor decode。

两个变量在 `run_xllm_musa.sh` 中默认均为 `0`。这与 prefill 的
`XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1` 分开，避免未经长精度验收的 decode kernel
进入默认路径。接入点为 `xllm/core/layers/musa/deepseek_v4_attention.cpp` 的
`compress_decode_step` 和 `compress_indexer_decode_step`；底层 API/参数位于
`xllm/core/kernels/param.h`、`ops_api.{h,cpp}` 和
`xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu`。

最初 kernel 在一个 launch 中完成 state write、APE add、boundary softmax pool 和 C4
history rotation；合成单测通过，但长 decode 出现不同位置的错位。随后增加
`DeepseekV4CompressDecodeParams::compute_boundary_output`：整模路径设置为 `false`，只
融合每 token 的 state write，boundary 仍执行原有 Torch pool/shift，以避免 boundary
`expf`/reduction 顺序改变模型轨迹。

### 16.20.2 构建和 standalone 单测

增量构建成功：

```bash
cmake --build build/cmake.linux-x86_64-cpython-310 --target xllm -j8
cmake --build build/cmake.linux-x86_64-cpython-310 --target deepseek_v4_cache_ops_test -j8
```

单测需要显式补充 TVM-FFI 和 torch/MUSA 动态库路径：

```bash
USE_MUSA=1 MUSA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH} \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
--gtest_filter='DeepseekV4CacheOpsTest.CompressDecodeMatchesTorchStateAndBoundaryOutput'
```

结果为 `PASSED`（约 14.1 s），覆盖 C4 12 steps 和 C128 128 steps；state-update-only
在每一步（包括 C4 history rotation）与 Torch reference 状态逐元素相等。这证明合成
state layout/索引不是单独的算术错误，但不等价于整模长序列精度已通过。

### 16.20.3 两侧独立 A/B 结果

服务均使用同一 FP8 权重、EP8、prefill SP、Graph=0、custom allreduce=1、H64 Mate DSA；
warm 指标都在同一服务先完成短请求和 2.5K+64 请求后测得。结果文件位于
`log_fp8_0726_fused_compress_main_only_1810/`、
`log_fp8_0726_fused_compress_indexer_only_1810/` 和
`log_fp8_0726_fused_compress_state_update_1825/`。

| 配置 | 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度结果 |
|---|---|---:|---:|---:|---|
| main full fused=1, indexer=0 | 64+32 warm | 577.684 | 44.420 | 22.512 | `1..16` 通过 |
| main full fused=1, indexer=0 | 2.5K+64 warm | 2,477.993 | 63.937 | 15.640 | `1..32` 通过 |
| main full fused=1, indexer=0 | 2.5K+1.5K | 2,003.897 | 67.839 | 14.741 | 第 442 项错位 |
| main=0, indexer full fused=1 | 64+32 warm | 565.952 | 45.050 | 22.198 | `1..16` 通过 |
| main=0, indexer full fused=1 | 2.5K+64 warm | 2,585.826 | 70.521 | 14.180 | `1..32` 通过 |
| main=0, indexer full fused=1 | 2.5K+1.5K | 1,967.247 | 69.373 | 14.415 | 第 419 项错位，1480 token 后 stop |
| 两侧 state-update-only=1 | 64+32 warm | 580.995 | 44.351 | 22.547 | `1..16` 通过 |
| 两侧 state-update-only=1 | 2.5K+64 warm | 2,438.245 | 72.276 | 13.836 | `1..32` 通过 |
| 两侧 state-update-only=1 | 2.5K+1.5K | 2,011.030 | 68.561 | 14.586 | 第 342 项错位 |

旧可信 fallback（16.13）的 2.5K+64 warm 是 2506.787/75.626/13.223；state-only 的
TPOT 约改善 4.4%，但完整 1.5K 仍失败。两侧 full fused 的早先两次实验分别在第 331
和第 293 项失败（见 16.19），因此不是单个偶发 token。

### 16.20.4 fallback 冷长请求异常

同一新 binary、两个 decode gate 都为 0 的 2.5K+1.5K 冷请求在客户端 300 s timeout
后仍占满 8 卡，服务进入 shutdown 但 worker 一度未退出；清理后 8 卡恢复 0 MiB。它
没有有效 TTFT/TPOT/精度结果，只记录为 `fallback cold long decode timeout/hang`，不能
当作性能基线。后续长 gate 必须先完成短 warmup 和 2.5K+64 warm，并保存完整 rank 日志。

### 16.20.5 当前结论和下一步

1. 主 compressor、indexer full fused 和 state-only 都保持默认关闭；失败配置均有明确
   gate 与原始 Torch fallback。
2. 合成 state kernel 已通过逐元素单测，但整模在 342/419/442 等不同位置错位，仍需查
   persistent state 的 stream ordering、`persist_sequence_state` scatter/replay、跨层
   indexer metadata 和 request/cache 生命周期。
3. 在长精度通过前，可引用性能仍是正确 fallback：短 warm 约
   `583.827 ms / 44.355 ms / 22.546 tok/s`，2.5K+64 warm 约
   `2506.787 ms / 75.626 ms / 13.223 tok/s`；本节低 TPOT 只能算 gated 实验数据。
4. 下一轮先加 state/cache 指纹和同 stream event，逐 token 对比 fallback 与 state-only 的
   compressor/indexer state 及 `persist_sequence_state` 前后 cache；确认无 stale allocation
   后再做 boundary AOT/融合优化。TTFT<1 s、TPOT<50 ms、TGS>25 的 2.5K+1.5K 目标仍未达到。

为下一轮因果实验，`compress_indexer_decode_step` 也已加入
`compress_indexer_decode_fused_pool` stage 名；可通过
`XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES=compress_decode_fused_pool,compress_indexer_decode_fused_pool`
选择性同步两个 fused launch。该变量不在 launcher 默认配置中，不能用于正式性能数字。

## 16.21 清卡后新 binary 的 H8/custom-allreduce 基线复测（2026-07-26 18:52--18:57）

### 16.21.1 配置和有效结果

本轮在 8 卡均恢复 0 MiB 后启动同一 FP8 checkpoint，使用 EP8、prefill SP、Graph=0、
`XLLM_USE_CUSTOM_ALLREDUCE=1`、`XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1`，并明确关闭主/indexer
两个新 decode-compression gate 和 MoE shared-allreduce overlap。结果保存在
`log_fp8_0726_h8_custom_baseline_1852/`。

| 请求 | TTFT (ms) | TPOT (ms/token) | TGS (tok/s) | 精度/状态 |
|---|---:|---:|---:|---|
| 64+32 cold | 4,271.657 | 70.930 | 14.098 | `1..16` 通过 |
| 64+32 warm | **600.821** | **43.723** | **22.871** | `1..16` 通过 |
| 2.5K+1.5K first shape | 9,566.799 | 72.225 | 13.846 | 750 个数字，但第 448 项开始错位 |
| 2.5K+1.5K warm（被外部停止） | 2,452.079 | 71.799 | 13.928 | 943/1500 token；已输出 `1..472` 连续正确 |

first-shape 长请求在首次进入 2500-token shape 时将 MegaMoE symmetric buffer 扩到
273,076,480 bytes/rank，因此 9.57 s TTFT 包含一次性 shape/workspace 初始化，不能代表
steady-state prefill。warm 长请求已经去除该项，TTFT 回到约 2.45 s，但仍没有低于 1 s。
其 TPOT/TGS 与历史正确 fallback 的约 71.2 ms/14.0 tok/s 一致，说明当前新 binary 并没有
把长 KV decode 推进到 50 ms 以下。

### 16.21.2 warm 长请求为何不算完整精度结果

warm 请求进行到 943/1500 token 时，服务日志记录的是正常的
`xllm_server.cpp:176 Shutting down`，没有 `Fill::Run`、MUDNN、MCCL、worker exception 或
设备错误；8 卡随后全部回到 0 MiB。该服务由另一个外部会话主动停止，不是模型/算子
自然结束，所以 71.799 ms TPOT 可作为中途 steady-state 观测，但不能作为完整性能和精度
验收。被中断前计数为 `1..472`，未出现错位。

相反，first-shape 完整 1500-token 请求虽然正常结束，但计数在第 448 项（零基
`mismatch_index=447`）错位，故本轮当前 binary 的长序列精度门明确未通过。由于两个新
decode-compression gate 均为 0，这次错误不能归因给 16.20 的 fused kernel；优先检查
H64 replicated decode/Mate DSA、persistent indexer/cache request 生命周期，以及连续请求后
KV/cache slot 的复用和释放。

### 16.21.3 当前目标状态

短 warm 已满足 TTFT<1 s 和 TPOT<50 ms，但 TGS=22.871 仍低于 25；2.5K+1.5K 的
steady 观测为约 2.45 s/71.8 ms/13.9 tok/s，三个目标均未达到，而且完整精度失败。
下一轮必须在不被其他会话清卡的独占窗口中完成同一服务的第二次完整 2.5K+1.5K；先判断
第 448 项错误能否稳定复现，再在该 token 附近抓取 C4/C128/indexer cache 指纹。

## 16.22 MUSA cache stream 对齐后长序列复测：精度恢复，Indexer 默认融合可保留（2026-07-26 19:00--19:15）

### 16.22.1 根因修复和单测

16.21 的长请求在两个新 decode-compression gate 都关闭时仍于第 448 项错位；同时，当前
checkout 的周边 MUSA kernel 通过 musamapping 使用 `c10::cuda::getCurrentCUDAStream()`，而
`deepseek_v4_cache_ops.cu` 的共享 helper `current_dsv4_cache_stream()` 却使用原生
`c10::musa::getCurrentMUSAStream().stream()`。这会让 cache compression/state write 与其
producer/consumer 处在不同的 stream 上，破坏事件顺序；短请求可能看不出来，长 KV replay
会在数百 token 后出现 stale state/重复输出。

本轮将该 helper 统一改为 musamapping 对应的 Torch CUDA-stream accessor（仍由 MUSA backend
执行），没有新增同步、CPU copy 或环境变量。增量构建 `xllm` 和
`deepseek_v4_cache_ops_test` 成功；独立测试命令仍为：

```bash
USE_MUSA=1 MUSA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH} \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
--gtest_filter='DeepseekV4CacheOpsTest.CompressDecodeMatchesTorchStateAndBoundaryOutput'
```

结果：`PASSED`，耗时约 14.3 s。该测试只证明 cache state kernel 与 Torch reference
逐元素一致，不替代整模长序列验收。

### 16.22.2 保守 Indexer 与默认 Indexer A/B

两组服务使用同一新 binary、同一 FP8 权重、EP8、prefill SP、Graph=0、Custom AllReduce=1、
H8 DSA=1；主/indexer decode-compression gate 均为 0。保守组额外关闭
`FUSED_INDEXER_TOPK`、`MULTI_SEQUENCE_INDEXER_PREFILL`、`INDEXER_FUSED_SCORE_RADIX` 和
`FUSED_COMPRESS_POOL`，默认组恢复 launcher 的四个默认融合开关为 1。结果文件分别在
`log_fp8_0726_safe_indexer_1900/` 和 `log_fp8_0726_stream_default_indexer_1910/`。

| 配置/请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 保守 Indexer，64+32 cold | 4,252.3 | 74.06 | 13.50 | `1..16` 通过 |
| 保守 Indexer，64+32 warm | 570.3 | 44.73 | 22.36 | `1..16` 通过 |
| 保守 Indexer，2.5K+1.5K first shape | 9,749.2 | 82.34 | 12.15 | `1..750` 通过 |
| 保守 Indexer，2.5K+1.5K warm | 2,622.1 | 81.49 | 12.27 | `1..750` 通过 |
| 默认 Indexer 融合，64+32 cold | 3,944.1 | 73.57 | 13.59 | `1..16` 通过 |
| 默认 Indexer 融合，64+32 warm | 569.6 | 44.60 | 22.42 | `1..16` 通过 |
| 默认 Indexer 融合，2.5K+1.5K first shape | 9,650.9 | 68.79 | 14.54 | `1..750` 通过 |
| 默认 Indexer 融合，2.5K+1.5K warm | **2,476.3** | **71.09** | **14.07** | **`1..750` 通过** |

### 16.22.3 结论和限制

1. 统一 stream accessor 后，默认 Indexer 融合在完整 1.5K decode 中连续通过；因此 16.21
   的第 448 项错位主要由 stream 混用/排序问题触发，而不是默认 Indexer 融合必然错误。
2. 恢复默认 Indexer 相比保守 fallback，热态 TPOT 从 81.49 降到 71.09 ms，改善约 12.8%，
   首次长 shape 的 TPOT 从 82.34 降到 68.79 ms；这四个开关应继续保留默认开启，但新
   C4/C128 decode-compression gates 仍必须关闭，直到其自身通过长精度门。
3. 该修复没有达到目标：2.5K+1.5K 热态仍为约 2.48 s TTFT、71.1 ms TPOT、14.1 tok/s，
   与 TTFT<1 s、TPOT<50 ms、TGS>25 的要求分别差约 2.5 倍、42% 和 44%。短请求只达到
   TTFT/TPOT 门，TGS=22.4 仍未达到 25。
4. 当前可以把“正确 stream + 默认 Indexer 融合 + C4/C128 decode fallback”作为新的可信基线。
   后续应在该基线上做 MoE/EP dispatch-combine、prefill workspace/metadata 和 Graph-compatible
   通信的 profile；不要回到保守 Indexer 作为性能基线，也不要把未通过精度门的 fused decode
   kernel 设为默认。

## 16.23 mapped-stream profiler 试验与 fused compression 重测记录（2026-07-26 19:15--19:36）

### 16.23.1 低扰动 layer profile 的有效结果

上一轮新增的 profiler event bridge 最终使用与 MUSA custom kernel 相同的
`c10::cuda::getCurrentCUDAStream()`，由 `ops_api` 转发到
`deepseek_v4_cache_ops.cu` 的 `deepseek_v4_record_profile_event()`。在
`log_fp8_0726_correct_stream_layer_profile_1920/server.log` 中，2.5K 长 KV、8 rank、
selected layers 2/3/42、sample 0..60 的有效输出证明该 bridge 能工作；客户端
`long_2500_32.json` 的 `1..16` 计数也通过。

sample 60 各 rank 中位数如下（单位 ms）：

| layer | total | attn prep | attention | FFN prep | gate | MoE | FFN post |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.305 | 0.095 | 0.780 | 0.106 | 0.024 | 0.289 | 0.008 |
| 3 | 0.997 | 0.096 | 0.499 | 0.107 | 0.057 | 0.231 | 0.009 |
| 42 | 1.563 | 0.094 | 0.803 | 0.105 | 0.051 | 0.495 | 0.008 |

这组数据不能直接把三个 layer 相加当成整模 TPOT，但说明长 KV 的主要设备时间仍在
compressed attention（约 0.5--0.8 ms/layer）和 MoE（约 0.23--0.50 ms/layer）；gate、
FFN prep/post 单层通常不足 0.11 ms。该 profile 没有开启 attention profiler，因此未引入
每 token 的同步栅栏。

### 16.23.2 全层 profile 的失败尝试

`log_fp8_0726_correct_stream_all_layer_profile_1930/` 使用了
`PROFILE_DECODE_LAYERS=all`，同时误带了 `PROFILE_ATTENTION_LAYER=2` 和 12 个 sample。
2.5K 请求没有产生 content token，客户端在等待 chunk 时被 KeyboardInterrupt；flush 请求
返回 `stream completed without a content token`，服务随后被停止，profile 行数为 0。
这不是模型精度或性能结果，不能与 16.22 的数字混用。原因目前只能确定为“全层采样加
额外 attention profiler 的高扰动/挂起组合”，不能证明单独的 mapped-stream bridge 有问题。
后续 profile 必须一次只启用一种 profiler，并限制到少量代表 layer。

### 16.23.3 fused decode compression 的 stream-fix 复验未完成

旧 stream 配置下，两个 decode-compression kernel 的历史结果是：

| 配置 | 2.5K+64 warm TPOT | 2.5K+1.5K 结果 |
|---|---:|---|
| main fused=1, indexer=0 | 63.94 ms | 第 442 项错位 |
| main=0, indexer fused=1 | 70.52 ms | 第 419 项错位、1480 token 后 stop |
| 两侧 state-update-only=1 | 72.28 ms | 第 342 项错位 |
| 两侧 full fused=1 | 约 64--66 ms | 早先第 331/293 项错位 |

这些错误发生在 current-stream 修复之前，不能继续作为 fused kernel 的最终判断。19:15
以后尝试在同一新 binary、同一 FP8 权重上重测“两侧 full fused=1”，但 8 卡同时受到另一
实验会话和 MUSA 驱动 HWR 影响：部分启动发生端口/卡争用，另一次启动在 worker/model
load 期间被驱动 reset 清理，均没有 content token 或完整长请求 JSON。因此当前 fused
decode-compression 仍保持默认关闭，不能宣称 stream-fix 后已经通过精度。

### 16.23.4 环境/HWR 记录

本轮 `mthreads-gmi` 曾记录 8 卡全空，但 dmesg 同时出现
`mtgpu_job_list_cleanup ... terminate command not successful because of a HWR` 以及
`force destroy app memory context`。这是设备/同机并发实验造成的 driver recovery 信号；
对应进程退出和空日志不作为算子 hang、精度失败或性能数字。再次跑长 gate 前必须确认
`mthreads-gmi` 的 8 卡均为 0 MiB、没有残留 xllm/spawn_worker，并给服务使用独立 master
端口。

### 16.23.5 下一步

1. 在独占且 driver 已恢复的窗口，只开启 decoder layer 2/3/42 的 layer profiler，不开启
   attention profiler，采集一次 2.5K+32 warm；
2. 先单独重测 main fused、再单独重测 indexer fused，最后两侧同时开启，每组都必须完成
   2.5K+1.5K `1..750`/`1..1500` 计数门；
3. 只有完整精度通过的 gate 才能进入默认性能 A/B；若两侧仍正确但 TPOT 仍大于 50 ms，
   优先进入 Graph-compatible EP/DeepEP 或 piecewise decode Graph，而不是继续叠加小
   host-side kernel；
4. 当前可信长基线仍为 16.22 默认 Indexer 融合：约 2,476 ms TTFT、71.09 ms TPOT、
   14.07 tok/s，完整已测到 1..750 通过；目标 TTFT<1,000 ms、TPOT<50 ms、TGS>25
   尚未达到。

## 16.24 piecewise Graph 启动与 Graph warmup 限制（2026-07-26 19:58--20:07）

### 16.24.1 失败尝试：Graph 尚未进入 capture/replay

使用新 binary、FP8 权重 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、8 卡 EP8、
独立端口 18027/9898 启动 `--decode-piecewise-graph`。服务完成模型加载并进入 Graph
warmup，但默认的 Graph prefill warmup 仍按 `max_tokens_per_batch` 选择了 10,240 token，
而不是 Graph token bucket 上限 2,048。日志显示多层重复执行 `native FP8 weights ready`，
随后所有 rank 出现 `weight transform failed; fallback: MUSA error: out of memory`，
并伴随一张卡的 illegal memory access；20:01:29 dmesg 记录 MTGPU HWR 和
`force destroy app memory context`。服务在产生任何 content token 或 capture 结果前退出。

这次没有有效的短序列性能、精度或 Graph replay 数字，不能据此判断 piecewise Graph
本身错误，也不能把 OOM/HWR 归因于 KV replay stale metadata。根因是 Graph warmup 的
prefill 形状超过可用 Graph bucket，并在 FP8 MoE 权重转换/临时 workspace 峰值上触发
设备内存压力；另一个并发实验同时占用过卡，进一步放大了风险。

### 16.24.2 已实施的独立修复

在 `xllm/core/scheduler/profile/profile_manager.cpp` 的
`ProfileManager::warmup_prefill_for_graph()` 中，将 warmup token 数限制为：

```text
min(max_tokens_per_batch, max_context_len, ExecutionConfig.max_tokens_for_graph_mode)
```

因此 Graph warmup 不会再以 10,240 token 形状启动；默认上限为 2,048，且仍受实际
context length 限制。该改动已在当前 MUSA binary 编译通过（`xllm` 和 `spawn_worker`
链接完成，20:05:54/20:05:42），尚未完成重启后的 capture/replay 验证。

### 16.24.3 验证约束与下一步

1. 独占 8 卡、确认无残留进程和 0 MiB 后，用新 master 端口重启 piecewise Graph；先确认
   日志出现 `Prefill warmup completed: tokens=2048` 且无 OOM/HWR。
2. 只跑 64-token prefill + 32-token decode 两次，要求生成 token 数完整、两次输出一致，
   再与 eager 做 logits/文本对比；短请求未通过前不跑 2.5K+1.5K。
3. 若 2,048 仍触发内存峰值，将测试上限临时降到 32，仅用于验证 capture/replay 链路，
   不宣称长序列性能已改善。
4. 只有 piecewise Graph 短序列精度稳定后，才重新跑 2.5K+1.5K 长 gate；HWR 重现时
   立即停止重试并记录 dmesg，避免把驱动恢复事件误判为算子精度/性能结论。

## 16.25 Graph bucket=32 capture/replay 验证与长序列失败（2026-07-26 20:10--20:18）

### 16.25.1 capture 成功

在 16.24 的 warmup 限制基础上，将 `MAX_TOKENS_FOR_GRAPH_MODE=32` 作为实验参数，
以 8 卡 EP8、同一 FP8 权重、custom allreduce/off、fused decode compression/off、
overlap/off 启动 `--decode-piecewise-graph`。所有 rank 完成了 prefill warmup
`tokens=32`，并成功懒捕获 decode buckets 4/2/1；每个 bucket 都报告
`num_graphs=87, attention_runners=0, eager_runners=86`。本轮没有 OOM 或 HWR，证明
“小 bucket 可以进入 piecewise capture”以及 warmup 上限修复有效。

### 16.25.2 短序列精度与性能

`tools/deepseek_v4_stream_benchmark.py` 必须使用 `/v1/chat/completions`；误用
`/v1/completions` 会收到 `Prompt is empty`，不是模型错误。正确 URL 下两次
64-token prefill + 32-token decode 结果如下：

| run | TTFT | TPOT | TGS | 内容/精度 |
|---:|---:|---:|---:|---|
| 1 | 1069.077 ms | 339.525 ms | 2.945 tok/s | `1..16`，32 output token 的 tokenizer 预算，计数目标误设为 32 |
| 2 | 891.069 ms | 339.350 ms | 2.947 tok/s | `1..16`，`count_to=16` 通过 |

两次 replay 内容一致，说明短 decode 的输出没有重复/明显 stale cache；但 piecewise
路径的 339 ms TPOT 远慢于历史 eager/正常 Graph 短请求，不能用于性能目标。另用同一
服务的非流式数学请求验证 `137 / 7` 返回
`19.571428571428571428571428571428571428...`，小数部分正确。

### 16.25.3 2.5K+1.5K 长请求失败（性能，不是精度）

随后按正式口径启动 2,500-token prefill + 1,500-token decode（`ignore_eos=true`，
`count_to=750`）。prefill 日志显示 `chunked prefill EP active ... chunk_tokens=512`；
但由于 piecewise replay 每 token 要执行 86 个 eager runner，服务在约 170.8 s 时仅生成
411 个 token，服务统计为 `ttft=16,338 ms`、`avg tpot=376.6 ms`、约 2.7 tok/s。
客户端在继续等待时主动中止，未产生完整 JSON，也没有得到 1..750 精度结论；停止时
服务正常 teardown，随后没有把该次 socket reset/最终 segfault 当作算子精度或驱动 HWR。

结论：当前 piecewise Graph 只证明 capture/replay 链路能启动和短输出一致，不能降低
长序列 TPOT；`eager_runners=86` 暴露出“每层结束 Graph、host 调度/同步再回 Graph”是
主要开销。该实验参数不应设为 DeepSeek 默认路径。下一步应恢复普通 decode Graph 或
做 Graph-compatible 的 attention/MegaMoE/EP 通信融合，减少 eager runner 数量后再测
2.5K+1.5K；当前可信长基线仍是默认 Indexer 融合约 TTFT 2.48 s、TPOT 71.09 ms、
TGS 14.07，目标尚未达到。

## 16.26 普通 decode Graph 对照（2026-07-26 20:18--20:22）

在同一 binary、同一权重和 `MAX_TOKENS_FOR_GRAPH_MODE=32` 下去掉
`--decode-piecewise-graph`，只启用普通 Graph。8 个 rank 均完成 buckets 4/2/1 capture，
没有 piecewise 的 87 graphs/86 eager runners；decode warmup 总耗时约 3.30 s。

两次 64+32、`count_to=16` 流式回归均通过且输出完全一致：

| run | TTFT | TPOT | TGS | 精度 |
|---:|---:|---:|---:|---|
| 1 | 1055.584 ms | 302.024 ms | 3.311 tok/s | `1..16` 通过 |
| 2 | 892.074 ms | 301.844 ms | 3.313 tok/s | `1..16` 通过 |

普通 Graph 比 piecewise 的约 339 ms TPOT 好约 11%，但仍远慢于 eager 短序列基线。
结合 5.15 的历史 event profile，当前普通 Graph 的主要问题仍是 Graph completion 等待和
Graph 内 MegaMoE/EP 通信节点；不是约 0.1--0.2 ms 的 host launch，也不是本轮已验证正确的
C1/SWA 动态 metadata。由于短 TPOT 已明确失败，本轮没有浪费时间跑普通 Graph 的
2.5K+1.5K。服务 Ctrl-C teardown 时 worker 均退出 0，master 仍复现既有析构 segfault。

## 16.27 current-stream 后 main fused compression 复验（2026-07-26 20:22--20:27）

恢复 eager 后单独开启 `XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE=1`，Indexer fused 保持
关闭，其他配置与当前正确基线一致。服务启动正常，2,500-token prefill 完成，MegaMoE
prefill/decode buffer 和 FP8 权重均初始化成功；进入首个 decode 后，8 张卡持续 100%，
超过 70 秒没有新 content token、request completion 或 worker 日志。客户端主动中止后，
master 的 Ctrl-C/TERM 仍无法结束，只能 SIGKILL；8 卡随后释放为 0 MiB。本次 dmesg 没有
新增可归因给该 PID 的 HWR。

这次是 main fused compression 的 hang/无进展失败，不是历史的第 442 项数值错位，也没有
产生可用 TPOT/精度 JSON。它说明 current-stream 修复并未使该 kernel 可作为默认路径；
main fused 继续保持关闭。下一次定位必须先用单层/单步 kernel harness 检查 persistent
state epoch、C4 ring write index 和跨 rank launch progress，不能继续用完整长请求盲试。

随后直接运行已有 `deepseek_v4_cache_ops_test` 的
`CompressDecodeMatchesTorchStateAndBoundaryOutput`。第一次因缺少运行时
`libtvm_ffi.so` 搜索路径未启动；补齐
`/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib` 后测试通过（14.377 s，包含 MUSA
初始化）。该 case 覆盖 C4/C128、boundary output 和 update-only state update，证明单 kernel
参考数值/基本边界可用；它没有复现模型级多层、2.5K prefill 后的 stream/状态交互，因此
不能推翻上面的集成 hang 结论。

### 16.27.1 短 prefill 隔离结果

在新的独占服务上先跑 64+32，再跑 2,500+4：64-token 两次都输出 `1..16`，warm
TPOT=71.772 ms；2,500+4 也输出正确的 `1 2`，但 TTFT=21,339.976 ms、TPOT=1,160.880
ms。它没有复现无限 hang，却证明长 KV 状态下 main fused 路径会引入数量级性能回退，
不是可接受的优化。该 JSON 为 `log_fp8_0726_streamfix_main_fused_2500_4.json`；main
fused 仍不可默认启用。

## 16.28 `wo_a` split-K M=1 实验：单算子正确但未形成端到端收益（2026-07-26 20:00--22:18）

### 16.28.1 接入范围与回退规则

参考 `/data/nfs_shared/jiaming.wang/test/workspace_fp8/sglang` 的
`python/sglang/srt/hardware_backend/layers/deepseek_v4_musa/kernels/wo_a_kernels.py`，
先用 `python -S` 隔离验证 SGLang TileLang split-K `M=1, K=4096, N=1024`，再在
xLLM 的 MUSA kernel 层实现对应的 BF16 C++/MUSA kernel：

```text
xllm/core/kernels/musa/deepseek_v4_wo_a_m1.cu
xllm/core/kernels/musa/musa_ops_api.h
xllm/core/kernels/ops_api.{h,cpp}
xllm/core/kernels/param.h
xllm/core/layers/musa/deepseek_v4_attention.cpp
```

集成条件严格限制为 decode `num_tokens == 1`、`n_local_groups == 1`、连续 BF16 输入
`[1,1,4096]` 和权重 `[1,1024,4096]`。任一条件不满足时 API 返回未定义结果标记，
调用方继续原有 `torch::mm` fallback；prefill、batch decode、非连续 tensor 和其它
投影形状均不走新 kernel。该实现已加入 CUDA CMake 的 `XLLM_TORCH_MUSA` 分支和
MUSA CMake，未改变 CUDA 厂商路径。

### 16.28.2 单算子验证

SGLang TileLang 隔离基准与 `torch.mm` 输出完全一致（mean/max absolute error 为 0）：

```text
TileLang split-K: 17.269 us
torch.mm:         27.502 us
相对加速:          1.59x（约 37%）
```

xLLM 自研 MUSA kernel 的 gtest 为
`DeepseekV4CacheOpsTest.WoAM1MatchesTorchMm` 和
`WoAM1PerformanceAB`，两项均通过；当前编译版本测得：

```text
xLLM wo_a:        20.688 us
torch.mm:         22.196 us
相对加速:          1.073x（约 7%）
```

因此 xLLM 版本的数值正确性已确认，但距离 SGLang TileLang 的 37% 单算子收益仍有
明显差距，可能来自 TileLang 的更细粒度 split-K、MUSA 编译参数和 workspace 复用。
Mate/SGLang 通用 FP8 linear 也做过 A/B：低 M 形状大多慢于当前路径，部分随机形状
误差达到约 0.12--0.144，故 `Mate FP8 Linear` 仍保持关闭，不能用它替代当前投影。

### 16.28.3 模型级短序列与数学精度

使用新 binary、FP8 权重 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、8 卡 EP8、
prefill-SP、eager、custom all-reduce、Mate h64 DSA、Indexer fused、decode
compression 关闭，短请求 `64+32`（`count_to=16`）两次结果：

| run | TTFT | TPOT | TGS | 精度 |
|---:|---:|---:|---:|---|
| 首次服务 | 4312.184 ms | 71.594 ms | 13.968 tok/s | 16/16 通过（冷启动） |
| warm | 563.378 ms | 44.745 ms | 22.349 tok/s | 16/16 通过 |
| 干净服务 warm | 590.064 ms | 44.173 ms | 22.638 tok/s | 16/16 通过 |

独立数学 case `simple_math_result_extract`（`9+8=17`）通过；此前同一配置的
`137/7` 非流式请求因服务单请求槽残留而未得到可引用结果，不能把该次 HTTP 500/并发
限制当成模型精度失败。数学 case 需使用干净服务，并优先采用已有 accuracy script，
不要在客户端提前断开非流式请求。

### 16.28.4 2.5K+1.5K 长序列结果

同一干净服务连续两次运行正式口径 `2500` prefill + `1500` decode，要求输出
`1..750`，两次均完整正确：

| run | TTFT | TPOT | TGS | 精度 |
|---:|---:|---:|---:|---|
| 首次形状 warm-up | 9751.677 ms | 72.186 ms | 13.853 tok/s | 750/750 通过 |
| 稳定 warm | 2449.777 ms | 70.815 ms | 14.121 tok/s | 750/750 通过 |

稳定 warm 结果与此前当前基线约 `1975--2000 ms / 68--71 ms / 14.1--14.6 tok/s`
相比没有可确认的收益，TTFT 还有约 0.45 s 的运行间波动。新增 `wo_a` 只覆盖每层
decode 的一个 `M=1` 投影，不能解决压缩 attention 的 cache/indexer/compressor wrapper
开销，也不能解决 MoE/EP rank arrival；因此该路径目前应标记为“正确、实验性接入、
端到端收益未证明”，不应宣称满足 `TTFT<1s`、`TPOT<50ms`、`TGS>25`。

### 16.28.5 运行时现象与下一步

长序列完成后服务正常释放 8 卡，但 master 在 worker 已退出后仍复现既有析构
segmentation fault；本轮没有 HWR，8 卡最终均为 0 MiB。该析构问题与 `wo_a` 数值和
TPOT 无直接因果，需另开生命周期问题记录。

结论与后续优先级：

1. 保留新 kernel/gtest 和严格 gate/fallback 作为后续优化基线，但不把它作为主要性能
   结果；若后续更改导致长序列回归，应优先移除默认调用，保留隔离测试。
2. 下一项应定位压缩 attention 的 C4/C128/indexer 状态更新及 wrapper/同步开销，目标是
   把每层约 0.5--0.8 ms 的 attention 路径压到 AOT 计算时间附近。
3. 随后处理 MoE/EP 数据面（Graph-compatible 通信或 MUSA DeepEP 等价路径）；当前
   每层约 0.23--0.50 ms 的 MoE/通信阶段仍远高于 `wo_a` 可节省的约 0.06 ms/token。
4. 只有上述路径有正确性闸门后，才重新评估 Graph replay；当前普通/piecewise Graph
   的短 TPOT 仍约 302/339 ms，不能作为加速方案。

## 16.29 C4/C128 decode state-update 复验与默认启用（2026-07-26 22:38--23:31）

### 16.29.1 为什么第一次整模对拍没有日志

第一次把状态对拍临时挂在 layer 0，长请求虽然已经走到 `kv_lens=2850`，却没有任何
`DSV4_MUSA_STATE_COMPARE`。这不是 fused gate 没有进入，而是诊断层选择错误。KV cache
初始化日志明确给出各层压缩率：

```text
[1,1,4,128,4,128,...,4]
```

layer 0/1 都是 ratio-1 SWA，根本不会调用 C4/C128 `compress_decode_step`；首个 C4 层是
layer 2。将仅用于实验的诊断点移动到 layer 2 后，8 个 rank 在绝对位置 2803、2807、
2811、2815 等 C4 boundary 均得到：

```text
kv_max_abs=0 score_max_abs=0
```

因此当前 `deepseek_v4_compress_decode` 的单步 state update 与 Torch `index_put_` reference
严格一致。该对拍只证明 state update，不证明 fused exp/reduction；生产配置继续设置
`compute_boundary_output=false`，boundary pooling、norm 和 RoPE 仍走原来的精确路径。
一次性 clone、device synchronize 和日志代码在定位完成后已经删除。

### 16.29.2 main-only 完整长序列结果

固定 FP8 权重、EP8、prefill SP、Graph=0、TP custom allreduce、Mate HC、H64 MODEL1
DSA、默认 Indexer top-k，只开启 main compressor state-update：

```text
XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE=1
XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE=0
```

带少量状态对拍同步的一次 2.5K+1.5K 为
`2743.268 ms / 73.486 ms / 13.608 tok/s`，`1..750` 通过。移除 trace 后，同一服务连续
两次完整长请求为：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| first shape | 9593.542 | 70.452 | 14.194 | `1..750` 通过 |
| warm | 2438.420 | 69.596 | 14.369 | `1..750` 通过 |

结果位于 `log_fp8_0726_main_fused_notrace_2300/`。这说明 16.19/16.20 中发生在第
331/442 项的旧错位，在统一 MUSA cache stream accessor 后不再复现；main-only
state-update 可以作为正确性候选，但收益仍不足以解决长 KV 瓶颈。

### 16.29.3 两个失败对照

1. **main=0、indexer=0 的冷长请求 hang**：同一 binary 的 fallback 对照在首次 2.5K
   请求运行超过 6 分钟仍没有首 token，8 卡持续 100% 利用率，无 benchmark JSON。客户端
   和服务被手动停止，显存随后释放。该次不能作为性能样本；它复现了 16.20.4 的
   Torch-composite fallback cold-long hang。
2. **main=1、indexer=1 的冷长请求 hang**：两侧同时启用 state-update kernel 后，首次
   2.5K 请求超过 3 分钟仍无首 token，8 卡持续 100%，无有效 JSON。唯一新增变量是
   Indexer fused gate，因此 Indexer state-update 继续默认关闭。不能因为 generic kernel
   的 standalone C4 单测通过，就推断模型级 Indexer persistent-state/cache 链也安全。

失败日志分别在 `log_fp8_0726_main_fallback_ab_2315/` 和
`log_fp8_0726_both_state_fused_notrace_2320/`。停止 hang 服务时 master/worker 仍复现既有
teardown 异常，短暂出现“无进程但显存尚未归零”；轮询后 8 卡均恢复 0 MiB，没有把该
状态当作精度或性能结论。

### 16.29.4 生产默认回归

`run_xllm_musa.sh` 现在默认 main state-update=1、Indexer state-update=0；用户仍可显式把
main 设为 0 做回退 A/B。清理诊断代码并重新构建 `xllm`/`spawn_worker` 后，不再显式传
main 开关，实际默认配置的结果为：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| `9+8` | 4900 左右（冷请求） | — | — | 输出 `17` |
| 64+32 warm | 600.982 | 44.065 | 22.694 | `1..16` 通过 |
| 2.5K+1.5K first shape | 9621.083 | 69.243 | 14.442 | `1..750` 通过 |
| 2.5K+1.5K warm | **2529.863** | **68.039** | **14.697** | **`1..750` 通过** |

结果位于 `log_fp8_0726_default_main_fused_2350/`。相对 16.28 的最新正确默认 warm
`2449.777/70.815/14.121`，TPOT 下降约 3.9%，TGS 提升约 4.1%；TTFT 增加约 80 ms，属于
当前运行波动，不能宣称有 prefill 收益。

当前距离目标仍很明确：TTFT 还需降低约 60.5%，TPOT 还需降低约 26.5%，TGS 还需提升
约 70.1%。main state-update 默认启用只是小幅、正确的基础优化。下一步必须重新采样长 KV
代表层的 compressed attention 与 MoE/EP rank-arrival；不再继续投入已低于约
0.1 ms/layer 的 state update 本体。

## 16.30 长 KV 嵌入式 event profiler 失败边界（2026-07-27 00:40--00:52）

为了在 16.29 的新默认配置下重采样长 KV 代表层，先尝试沿用模型内部 MUSA event
计时器，目标层为首个 C4 层 2、首个 C128 层 3 和后段 C4 层 42。第一次配置覆盖
2/3/42 三层、最多 64 个 decode step；服务完成启动，但 2,500-token 请求一直没有首
token，8 卡持续 100%，日志中也没有任何 `DSV4_MUSA_PROFILE` 结果。第二次进一步缩到
仅 layer 2、仅 1 个 step，仍在 50 秒以上没有首 token，也没有一条 profiler 结果。

| 实验 | 范围 | 观察结果 | 可得结论 |
|---|---|---|---|
| `log_fp8_0727_main_fused_layer_profile_0040/` | layer 2/3/42，64 steps | 无首 token、无计时行、8 卡 100% | 该模型级计时配置不可用 |
| `log_fp8_0727_main_fused_layer2_profile_0048/` | layer 2，1 step | 同样无首 token、无计时行 | 缩小采样范围仍不能消除扰动 |

两次均由客户端/服务主动停止，最后确认没有残留进程且 8 卡显存回到 0 MiB。由于计时
结果根本没有生成，这不是有效的性能样本，也没有执行完输出，不能给出精度结论。
`XLLM_TORCH_MUSA` 下的通用 Torch profiler 也因当前 profiler headers 与 libtorch ABI
不兼容而在 `torch_profiler.cpp` 中显式禁用，因此本轮不继续反复尝试相同计时链路。

这里最重要的归因边界是：正常无 profiler 的同一 binary 已完成 2.5K+1.5K 且
`1..750` 正确；只有加入模型内部 event 采样后才无进展。所以现有证据首先指向 profiler
对 stream/event 调度的侵入或等待环，而不是证明 main compression kernel、attention 或
MoE 中某一个算子自身挂死。后续优化使用 16.23 的低扰动代表层数据和 SGLang 的独立
trace 来选择方向，并通过端到端 A/B 量化，不再把这两次失败计时当作 kernel 时间。

## 16.31 Gate prefill BF16->FP32 Mate AOT 接入（2026-07-27 00:55--01:36）

### 16.31.1 原路径与接入方式

DeepSeek-V4 Gate 的 decode 小 M 已有自研 BF16->FP32 GEMV，但 prefill `M>4` 仍执行
`hidden_states.to(fp32) + torch::matmul(fp32_weight) + sigmoid/softmax + topk`。2.5K
prefill-SP 时每 rank 的典型形状为 `M=313,K=4096,N=256`；16.4 的低扰动统计中，43 层
Gate 累计约 339.130 ms/rank，是明确的 TTFT 热点。

参考 SGLang `linear_bf16_fp32` 的 BF16 输入、FP32 累加/输出语义，当前容器没有可直接
import 的 DeepGEMM Python 包，因此使用已安装 Mate bundle：

```text
/root/.cache/mate/0.2.4/mp31/cached_ops/gemm_ops/gemm_ops.so
symbol: gemm_ops::bmm_fp16
```

接入文件为：

```text
xllm/core/kernels/musa/deepseek_v4_gate_bf16_fp32.cpp
xllm/core/kernels/musa/musa_ops_api.h
xllm/core/kernels/param.h
xllm/core/kernels/ops_api.{h,cpp}
xllm/core/layers/musa/deepseek_v4_gate.cpp
xllm/core/kernels/cuda/CMakeLists.txt
```

新 wrapper 保持权重和激活为 BF16，以 `[1,M,K] x [1,K,N] -> [1,M,N]` 调用 AOT，输出
FP32 logits，再复用原来的 sigmoid/softmax/topk。由于当前构建是
`XLLM_TORCH_MUSA=ON, USE_MUSA=OFF` 的 MUSA-as-CUDA 模式，单独的 MUSA kernel target
不会被构建；因此在 CUDA CMake 的 `XLLM_TORCH_MUSA` 分支中只显式加入这一 MUSA source，
没有把 CUDA 实现搬入公共路径，也没有引入新的运行时环境变量。

运行时条件为：原有 Gate 快路径打开、`M>4`、输入/权重均为可用的 BF16 2D tensor、
shape/device 一致且 Mate `.so`/symbol 可用。任一条件不满足，或者 FFI 抛出 c10/std
异常，wrapper 返回 undefined，模型层继续原 Torch FP32 matmul。MUSA FFI 使用独立 pooled
stream，并通过 event 建立 current->FFI->current 的依赖，不做 host synchronize。

### 16.31.2 单算子验证

在真实 MUSA 卡上对同一 `K=4096,N=256` 形状比较 Mate AOT 和 Torch FP32 matmul：

| M | Mate 相对 Torch 加速 |
|---:|---:|
| 1 | 32.43x |
| 4 | 32.89x |
| 313 | 24.25x |
| 2500 | 11.44x |

全部形状完成；最大绝对误差不超过 `0.00143433`。该误差来自 BF16 operand 与 FP32
operand reference 的输入精度差异，模型级结果仍需以下端到端精度闸门确认。

### 16.31.3 模型级命中、精度与性能

新 binary 固定 FP8 权重、EP8、prefill-SP、Graph=0、TP custom allreduce、Mate HC、H64
DSA、main compressor state-update=1、Indexer state-update=0。日志目录为
`log_fp8_0727_gate_bf16_0118/`。8 个 rank 均实际打印：

```text
[DSV4_MUSA_GATE] Mate bmm_fp16 active: M=8 N=256 K=4096 output=fp32
```

日志没有 Gate AOT fallback。短精度结果为：`9+8` 输出 `17`；64+32 两次都完整输出
`1..16`，分别为 `581.040/44.743/22.350` 和 `573.353/44.903/22.270`
（TTFT ms / TPOT ms / TGS tok/s）。

第一次 2.5K shape 初始化为 `9664.846/74.635/13.399`，随后正式 2.5K+1.5K 完整结果：

| TTFT ms | TPOT ms/token | TGS tok/s | E2E ms | 精度 |
|---:|---:|---:|---:|---|
| **1982.180** | **70.336** | **14.217** | 107415.760 | `1..750` 全部通过 |

同一服务继续跑两个 2.5K+4 prefill 样本，TTFT 分别为 `2006.734 ms` 和
`1996.208 ms`，都输出正确的 `1 2`，说明热态 TTFT 稳定在约 2.0 s。相对 16.29 的最近
可信默认基线 `2529.863/68.039/14.697`，TTFT 降低约 **21.6%**；TPOT/TGS 没有改善且
处于运行波动范围，因为新 AOT 只覆盖 `M>4` prefill，decode 仍走已有小 M GEMV。

### 16.31.4 fallback A/B 失败边界

做了两种关闭实验，都没有得到可用性能数字：

1. 设置原有 `XLLM_DSV4_MUSA_FUSED_GATE_GEMV=0` 会同时关闭 decode GEMV 和新 prefill
   AOT。2.5K 请求约 10 秒后进入首个 decode，此后超过 100 秒无 token 推进；该实验同时
   改动两个变量，不能归因于 prefill AOT。
2. 为隔离 prefill-only，在代码中临时令 `M>4` AOT predicate 为 false，保留 decode GEMV。
   2.5K+4 请求进入首个 decode 后仍无推进，客户端最终 `TimeoutError`；请求总时长超过
   180 秒，8 卡始终 100%，没有 JSON。服务停止后 master 的既有健康检查退出问题再次出现，
   最终用 SIGKILL 清理，8 卡均恢复 0 MiB。

第二项说明当前 Torch composite prefill fallback 与这组长 shape/stream 组合会触发模型级
hang，不能作为可靠的负向 A/B；它不推翻 16.29 历史 fallback 成功样本，但证明当前二进制
不应默认回到该路径。临时 false 已删除，最终 binary 已重新编译，恢复 Mate AOT 正式路径。

### 16.31.5 结论与下一步

Gate prefill AOT 是本轮首个在完整长序列正确性下确认有显著 TTFT 收益的算子接入，但
`1982.180/70.336/14.217` 仍未达到 `TTFT<1s、TPOT<50ms、TGS>25`。16.4 的剩余
prefill 热点按旧数据约为 FFN prepare 706.804 ms、attention 552.753 ms、MoE
336.077 ms；下一步优先拆解 FFN prepare 中的 projection、SP collective、metadata 和
rank-arrival，并检查 SGLang 的 prefill memory-bound kernels/DeepGEMM 接入。decode 目标
仍需从 compressed attention、MoE/EP 数据面和 Graph-compatible 调度取得至少约 30 ms/token
的收益；仅继续优化 Gate 不可能达到最终指标。

## 16.32 SGLang half-warp MegaMoE pre-dispatch A/B（2026-07-27 01:36--01:51）

### 16.32.1 动机与实验改动

SGLang 提交 `781be9f60` 优化了 DSV4 prefill 的 memory-bound FP8 quant kernel：一个
16-lane half warp 负责一个 128 元素量化组，每个 128-thread CTA 同时处理 8 个组。xLLM
现有 `deepseek_v4_mega_moe_pre_dispatch.cu` 是一个 128-thread CTA 只处理一个量化组。
在 prefill-SP 的典型 `M=313,K=4096` 形状下，原实现发射 `313*32=10016` 个 CTA；实验
实现降为 `313*4=1252` 个 CTA，同时保持 power-of-two scale、FP8 输出和 MegaMoE ABI
不变。TopK id/weight 仍只由每个 token 的第一个 CTA 搬运。

### 16.32.2 独立正确性验证

为真实形状增加临时 MUSA gtest：`M=313,capacity=512,K=4096,topk=6`，逐元素对比：

- scale 与 Torch reference 完全相等；
- FP8 转为 FP32 后完全相等，即量化字节语义一致；
- TopK id 和 weight 完全相等。

`DeepseekV4CacheOpsTest.MegaMoePreDispatchMatchesReference` 在卡 0 上通过，耗时约 5.9 s
（主要为独立进程的 MUSA backend 初始化）。因此该实现没有单算子精度问题。

### 16.32.3 模型级性能结果

实验 binary 使用与 16.31 相同的 FP8/EP8/prefill-SP/eager 配置，日志目录为
`log_fp8_0727_predispatch_halfwarp_0210/`。精度闸门中 `9+8 -> 17`，64+32 输出完整
`1..16`。实测结果：

| 场景 | TTFT ms | TPOT ms/token | TGS tok/s | 输出 |
|---|---:|---:|---:|---|
| 64+32 | 574.635 | 44.811 | 22.316 | `1..16` 正确 |
| 2.5K+64 首次 shape | 9583.588 | 73.743 | 13.561 | `1..32` 正确 |
| 2.5K+4 稳态 A | 2441.586 | 69.010 | 14.491 | 正确，transition/outlier |
| 2.5K+4 稳态 B | 2012.034 | - | - | `1 2` 正确 |

稳态 TTFT `2012.034 ms` 与 16.31 原实现的 `1996.208--2006.734 ms` 等价，没有可确认
收益；64-token TPOT 也仍为约 44.8 ms。由于优化目标是严格端到端性能而不是 CTA 数量，
没有再消耗约两分钟跑无收益版本的完整 1.5K decode。

### 16.32.4 结论与处理

该优化单算子正确、理论 launch 数减少 8 倍，但端到端没有收益，说明 MegaMoE
pre-dispatch quant 已被更重的 MegaMoE compute/EP、attention 或跨 rank 到达等待掩盖，
不是当前 2.5K TTFT 的主瓶颈。实验 kernel 和临时 gtest 已撤销，最终构建恢复原
pre-dispatch；失败原因和实测数据保留在本文档，不把无收益实现留在默认路径。

后续 profile 不能直接把同步边界处的 `FFN prepare` 时间当作 HC 或 quant kernel 时间：
历史分 rank 数据已显示异步工作/通信等待会在下一计时边界落账。下一步优先检查 attention
内部的 KV gather、cache pack、C4/C128 prefill reduce，并用独立 microbenchmark 与
端到端 A/B 双重确认；decode 则聚焦长 KV 相比短序列额外增加的约 25 ms/token。

## 16.33 H8 恢复、长序列基线与细粒度 device profile（2026-07-27 07:28--08:20）

### 16.33.1 H64 实验失败与 H8 恢复

为尝试去掉 attention TP all-reduce，曾将 replicated prefill attention 模块复用于 decode，
使每个 EP rank 执行 64-head Mate MODEL1 DSA。两种 H64 stream 方案都没有通过模型级闸门：

1. H64 AOT 改用当前 mapped MUSA stream 后，长 decode 在约第 338 个 token 开始重复，随后
   下一请求 hang；这不是单纯性能退化，而是 cache/stream 可见性或 AOT ABI 的正确性问题。
2. 恢复 H64 的 TVM-FFI event stream 后，吞吐更慢且长请求仍 hang，不能作为 fallback。

因此新增的 replicated-H64 route 被硬关闭。`XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8` 只继续控制
已经验证的 TP-sharded 8-head MODEL1 路径，不能复用为 H64 gate。恢复 H8 后，8 rank 均确认
调用 H8 AOT，`logs/h8_sharded_restore_0727_1110/long_2500_1500.json` 得到当前可信 eager
基线：

| TTFT ms | TPOT ms/token | TGS tok/s | E2E ms | 精度 |
|---:|---:|---:|---:|---|
| **2567.108** | **68.254** | **14.651** | 104879.638 | `1..750` 全部通过 |

同一服务随后短请求为 `130.715/48.568/20.590`（TTFT ms / TPOT ms / TGS tok/s），输出
正确。长 KV 相比短 KV 多出的约 19.7 ms/token 仍主要落在 C4 compressed attention。

### 16.33.2 layer 2 细粒度 profile

`logs/profile_layer2_fine_0727_0820/` 使用 mapped current stream 的异步 MUSA event，只采样
layer 2，避免每层同步扰动。非 C4 boundary 的代表性 decode 时间为：

| layer 2 子阶段 | device 时间 |
|---|---:|
| attention 模块总计 | 0.66--0.67 ms |
| q/kv projection、rope、cache 写入 | 0.21--0.22 ms |
| sparse DSA / attention compute | 0.36--0.38 ms |
| `wo_a` | 0.033--0.036 ms |
| `wo_b` local | 0.016--0.020 ms |
| attention TP reduce | 0.02--0.05 ms |
| attention HC prepare | 0.093--0.100 ms |
| FFN HC prepare | 约 0.10 ms |
| gate | 0.022--0.026 ms |
| MegaMoE / EP | 0.22--0.27 ms |
| FFN post | 约 0.008 ms |

C4 compression boundary 的 attention 总计约 0.91 ms，即每 4 token 增加约 0.25 ms。按 43 层
外推，已记录 device work 约 45--48 ms/token；客户端 TPOT 为 68.254 ms，剩余约 20 ms/token
是 host launch、rank rendezvous、Python/C++ 调度和 device idle gap。结论是：单独再削减一个
0.02--0.2 ms 的小 kernel 无法满足 TPOT<50 ms；必须减少调度边界，或在 eager 中用正确的
多流流水覆盖独立 projection/indexer/compressor 工作。

## 16.34 仅隔离 MegaMoE/EP 的 piecewise Graph 实验（2026-07-27 08:20--08:34）

### 16.34.1 改动与首次启动失败

旧 piecewise decode 把 attention 和 MegaMoE 都移出 Graph，每层两个 eager runner，共
`86` 个 runner/token。实验改为保留完整 attention/TP all-reduce 在 Graph 内，仅把
capture-sensitive 的 MegaMoE/EP 数据面移到 eager；每个 bucket 的统计变为
`num_graphs=44, attention_runners=0, eager_runners=43`。

首次启动在 prefill capture 阶段失败：

```text
q_seq_lens_host.size() == 1 (32 vs 1)
DeepSeek-V4 replicated prefill attention initially supports one request per SP batch
```

原因是 `--decode-piecewise-graph` 当前复用了 `enable_prefill_piecewise_graph`，使 DeepSeek-V4
误入通用 padded prefill Graph；bucket 32 会呈现 32 个 dummy 单 token sequence，与当前
replicated prefill-SP 只支持单序列的 ABI 冲突。实验在 executor 中仅对
`model_->requires_graph_forward_metadata()` 的 MUSA 模型禁用这条通用 prefill capture，保留
eager prefill + sequence parallel；其他模型/后端行为不变。修复后 8 rank、bucket 4/2/1 均
成功 capture。

### 16.34.2 短序列结果

日志为 `logs/piecewise_moe_only_0727_0830/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 输出 |
|---|---:|---:|---:|---|
| 64+32 run 1 | 575.663 | 288.433 | 3.467 | `1..16` 正确 |
| 64+32 run 2 | 600.383 | 288.175 | 3.470 | `1..16` 正确 |

相对旧 piecewise 的约 339 ms/token，去掉 43 个 attention eager boundary 改善约 15%；相对
normal Graph 的约 302 ms/token 改善约 4.6%。但它仍比同二进制 eager 短序列的
44--49 ms/token 慢约 6 倍。剩余 43 次 `Graph -> MegaMoE/EP eager -> Graph` 边界仍会引入
stream synchronize、host callback 和 rank 到达等待，因此当前 piecewise 架构不是性能路径。

短序列已经明确失败，故没有继续消耗约两分钟运行 2.5K+1.5K；这不是缺少精度验证，而是
性能闸门先失败。功能默认仍关闭，不能把该结果宣称为 Graph 加速完成。

## 16.35 DeepEP low-latency 数据面独立验证（2026-07-27 08:25--08:36）

### 16.35.1 找到的实现与预期收益

参考仓库 `/data/nfs_shared/jiaming.wang/test/workspace_fp8/sglang` 中
`_DeepEPDispatcherImplLowLatency`：decode 通过 `buffer.low_latency_dispatch` 和
`buffer.low_latency_combine` 完成 token dispatch/combine，并把 hook/event 传入 MoE core，
从而保持 Graph-compatible。SGLang trace 中 43 层合计 dispatch phase1/phase2 约
`3.046/0.590 ms`，combine phase1/phase2 约 `2.455/2.223 ms`，这是其不需要每层退出 Graph
的重要原因。

本机发现可导入的运行时：

```text
/data/nfs_shared/jiaming.wang/test/deep_ep_runtime_a89b18e/site-packages/
  deep_ep_cpp.cpython-310-x86_64-linux-gnu.so
```

### 16.35.2 8 卡独立测试失败

使用旧 DeepEP 的 `tests/test_low_latency.py`，形状为 8 进程、1 token、hidden=4096、
topk=6、experts=256。Python import、buffer 大小计算（8.52224 MiB）均成功，但在任何
dispatch/combine kernel 启动前失败：

```text
Bootstrap unable to load 'nvshmem_bootstrap_uid.so.3'
nvshmem_bootstrap_uid.so.3: cannot open shared object file
Bootstrap library dlopen failed
free(): double free detected in tcache 2
```

已在 `/usr/local`、`/opt`、相关测试目录、缓存和共享盘搜索
`nvshmem_bootstrap_uid.so*`、`libnvshmem*`、`libmtshmem*`，当前容器均不存在。double-free
是 bootstrap 失败后的清理缺陷，不是已进入 DeepEP kernel 后的计算错误。因此当前证据既
不能证明 kernel 精度，也不能给出性能数字。

### 16.35.3 接入结论与 fallback

不能把这份绝对路径 Python `.so` 直接硬编码到 xLLM：它缺少对应 MTShmem/NVSHMEM
bootstrap 和公开 C++ dev ABI，也违反正式 CMake/库依赖要求。后续有两条可行路线：

1. 取得与该 SGLang 运行时完全匹配的 DeepEP/MTShmem 开发包、bootstrap plugin 和源码，
   先完成独立 8 卡 correctness/performance，再以 MUSA CMake feature 正式接入；
2. 在依赖补齐前保持 xLLM 原有 EP 数据面，先移植 SGLang attention/indexer 的 eager
   multi-stream 调度，减少约 20 ms/token 的设备空洞。任何 DeepEP 初始化或 shape 条件
   不满足时必须明确回退原 EP；绝不能静默加载 donor 绝对路径 `.so`。

## 16.36 Q/KV eager 多流重叠实验：正确但性能回退（2026-07-27 08:50--08:59）

### 16.36.1 接入方式与首个失败

参考 SGLang 的 projection overlap，实验在 `DSAttentionImpl::forward` 的 C1 eager decode
中尝试把 KV projection、KV norm、RoPE 和 FP8 roundtrip 放到辅助 stream，同时在当前
stream 计算 Q；两条 stream 之间用 MUSA event 连接。由于 host MUSA translation unit 不能
直接 include 原生 `c10/cuda/CUDAStream.h`（会在 mcc host-only 编译中出现
`cudaError_t`/`musaError_t` 类型冲突），曾增加过一个 opaque stream bridge，让 CUDA-compat
编译单元访问 `c10::cuda` stream registry。

首次启动在首个 decode token 失败：

```text
deepseek_v4_attention.cpp:3423
Check failed: current_stream_handle != uintptr_t{0} (0 vs. 0)
```

根因是默认 stream 的合法原始句柄就是 `nullptr/0`，实验错误地把它当成无效句柄。允许
默认 stream 并显式恢复 `getDefaultCUDAStream()` 后，8 rank 均可运行，数学题
`137 / 7 = 19.571428571428...` 正确，`1..16` 和 `1..32` 短序列计数也正确。

### 16.36.2 性能结果

实验服务日志和 benchmark JSON 位于 `logs/decode_qkv_overlap_fix_0727_0900/`：

| 配置 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32，warm 后 | 588.5 | 70.55 | 14.17 | `1..16` 通过 |
| 2500+64，第二次 | 2161.5 | 88.51 | 11.30 | `1..32` 通过 |
| 64+32，2500 形状后 | 154.6 | 77.86 | 12.84 | `1..16` 通过 |

相比同口径 eager TPOT 约 41--49 ms，实验每层额外的 event record/wait、两个 stream
registry 切换和 Torch/MUSA stream guard 使 TPOT 增加约 29--47 ms。Q/KV projection 的
可重叠工作不足以抵消 43 层的 host/kernel 边界开销；该旁路没有进入默认路径，已从
`deepseek_v4_attention.cpp`、`ops_api.*` 和 `deepseek_v4_cache_ops.cu` 完整撤回。

### 16.36.3 恢复后的基线复测

恢复服务日志和结果位于 `logs/decode_qkv_overlap_reverted_0727_0910/`。相同权重、二进制、
EP8、H8 DSA、C4 fused decode、Graph off 配置下：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32，第二次短测 | 591.392 | 41.052 | 24.360 | `1..16` 通过 |
| 2500+64，第二次 | 2588.508 | 72.272 | 13.837 | `1..32` 通过 |
| **2500+1500，完整** | **2127.197** | **69.574** | **14.373** | **`1..750` 全部通过** |

完整长测生成 1500 token，耗时 106.419 s，无 hang、stale allocation 或请求中断。该结果
是当前可信 eager 基线；仍未达到目标 `TTFT<1000 ms`、`TPOT<50 ms`、`TGS>25`。其中长
测相对短测的主要差距仍是 C4 boundary/compressed attention、EP/rank rendezvous 和
host scheduling，而不是 Q/KV projection 单个 kernel。

### 16.36.4 后续约束

不能再用“每层创建/切换 auxiliary stream + event”的方式移植 SGLang 调度。后续若重试，
必须把 stream/event 作为 worker 生命周期资源，并把多个独立阶段合并到少数 persistent
launch，且先用 device-side metadata 或 Graph-compatible EP 验证没有每层 host callback；
否则保持当前 eager fallback。

## 16.37 MoE routed all-reduce/shared expert overlap 实验失败（2026-07-27 10:11--10:15）

### 16.37.1 实验范围

本轮没有修改源码，只在与 16.36 相同的 8 卡 EP8、FP8 权重、prefill-SP、Graph=0、
Mate HC、Mate H8 DSA、TP custom all-reduce 和 main compressor state-update 配置上，
将单个开关改为：

```text
XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED=1
```

该开关对应的实现位于 `deepseek_v4_moe.cpp::forward_mega_moe`：routed MegaMoE
stage1/stage2 绑定 pooled FFI stream，独立的 shared expert 分支在当前 Torch stream
执行，最后由 `finish_mega_moe_async` 插入 FFI->current stream 依赖。初始化、prefill
chunk、profile 和 piecewise Graph 路径显式不进入该 overlap。

### 16.37.2 结果

- 服务成功加载同一 FP8 权重，启动日志确认 `MoE overlap: allreduce_shared=1`。
- 64-token prompt/32-token decode 的 benchmark 启动后约 2 分钟仍没有生成结果 JSON；正常
  baseline 短请求通常在几十秒内完成。
- 本轮没有 TTFT、TPOT、TGS 或精度结果，不能将其记为性能数据。
- 为避免 rank/stream hang 持续占用 8 卡，停止 benchmark 和全部 xLLM worker。

### 16.37.3 结论与处理

当前现象说明“routed/shared 分支逻辑上独立”不足以证明跨进程 FFI stream、MCCL/EP
rank-arrival 和 shared expert 当前 stream 的 ordering 已正确。该 overlap 可能在
MegaMoE 首次 decode epoch 或 `finish_mega_moe_async` 的事件链上等待未完成的 rank，具体
等待点还需要低扰动的 device event/epoch trace 才能进一步定位。

因此：

1. `XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED` 继续保持默认 `0`；
2. 不把这次实验作为性能或精度改进；
3. 后续若重试，必须先增加 rank epoch/FFI event 状态诊断，并把通信数据面与 shared
   expert overlap 分开验证；
4. 当前正确路径仍为同步/顺序 MegaMoE + 原有 EP/MCCL fallback。

## 16.38 DSA indexer TopK 与物理地址映射合并（2026-07-27 10:15--10:48）

### 16.38.1 改动范围

此前 C4 长 KV decode 的 fused score/radix TopK 只输出 logical index，随后还要单独调用
`deepseek_v4_prepare_mate_dsa_indices`，将 TopK logical index 映射成 MODEL1 compressed
cache physical index，并另外生成 128 个 causal SWA tail physical index。本轮把这两步映射
写入同一个 fused radix kernel，目标是从每层长 decode 热路径中去掉一次独立 mapping
launch，同时继续保留原 prepare kernel 作为完整 fallback。

主要改动为：

1. `DeepseekV4IndexerTopkParams` 增加可选的 compressed/SWA block table、KV 长度及两个
   physical output；
2. `dsv4_indexer_paged_score_fused_radix_kernel` 在 TopK 完成后，由最后一个 block 直接写
   MODEL1 main physical indices 和 128 个 SWA tail indices；
3. `Dsv4MateDsaIndexWorkspace` 常驻 logical/main/extra 三组 tensor，避免 decode 重复分配；
4. `DSAttentionImpl::build_indexer_topk` 仅在 C4、单 sequence、单 token eager decode、
   非 compact speculative 且 Mate cache/table 完整时请求融合输出；
5. `mate_sparse_attention` 优先消费预计算 physical indices，任一条件不满足时继续调用原
   `deepseek_v4_prepare_mate_dsa_indices`。selected-all、无 selected、AIR、独立 radix、
   C128、prefill、batch decode 和 multi-sequence 都保持明确 fallback。

没有新增运行时环境变量；int32/int64 block table 的组合由 kernel dispatcher 内部处理。

### 16.38.2 构建与单测

`xllm`、`spawn_worker` 和 `deepseek_v4_cache_ops_test` 均完成编译链接。新增
`IndexerTopkMatePhysicalOutputsMatchPrepareFallback`，覆盖：

- `valid_count=777`：进入 fused score/radix 分支；
- `valid_count=384`：进入 selected-all fallback；
- fragmented compressed/SWA page table；
- main TopK 与 128 个 SWA tail 均和独立 prepare reference 完全一致。

首次运行 gtest 在加载阶段因 `libtvm_ffi.so` 不在动态库搜索路径而失败，尚未进入测试
逻辑；补充现有 TVM FFI wheel 的 `lib` 目录后，相关 5 个测试 5/5 通过。这是独立测试
运行环境依赖，不是新 mapping kernel 的数值错误。

### 16.38.3 端到端结果

配置保持 EP8、FP8 权重、eager、H8 Mate DSA、C4 fused decode、MoE overlap 关闭。日志和
JSON 位于 `logs/dsa_indexer_map_fused_0727_1045/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32，warm | 593.040 | 40.966 | 24.411 | `1..16` 通过 |
| 2500+64，第二次 | 2599.359 | 68.975 | 14.498 | `1..32` 通过 |
| **2500+1500，完整** | **2093.592** | **69.037** | **14.485** | **`1..750` 全部通过** |

完整长测生成 1500 token，E2E 105.580 s，无 hang、stale allocation 或请求中断。相对
16.36 恢复基线 `2127.197/69.574/14.373`，TTFT 降低 33.605 ms，TPOT 仅降低
0.537 ms/token，TGS 提升 0.112 tok/s。收益接近运行波动，但至少证明融合没有破坏长 decode
语义，并去掉了满足 gate 时的独立 mapping launch。

### 16.38.4 结论

该融合可以保留，但它不是当前主瓶颈。layer 2 profile 已表明整个 attention 只有约
0.66--0.67 ms/layer，而客户端与43层 device work 之间仍有约20 ms/token的 host、rank
rendezvous 和调度空洞。下一步转回 P0 MegaMoE/EP：先拆开 stage1 rank-arrival、通信和
FFI handoff，再决定正式 Graph-compatible EP/DeepEP 数据面；不能再靠继续融合单个
mapping 小 kernel 期望达到 `TPOT<50 ms`。

## 16.39 Schedule-overlap device token/padding 与多 rank 失败边界（2026-07-27 10:49--13:50）

### 16.39.1 原始 host round-trip 与极短 SP padding 失败

schedule-overlap 会为下一步 decode 预先写入负 token placeholder，等上一轮采样完成后再由
`WorkerImpl::update_input_by_last_step_output` 替换。MUSA 分支原实现把 placeholder index
搬到 CPU，再搬回 MUSA 做 `index`，每步都有 host round-trip。第一版 device kernel 因只检查
`USE_MUSA`，而当前 binary 实际定义 `XLLM_TORCH_MUSA`，没有进入新路径；修正编译 gate 后，
新增 `xllm/core/kernels/musa/replace_token.cu`，在当前 stream 上直接解析负 placeholder 并
写入 sampled token，不再做 CPU copy 或 host synchronize。

诊断时 13/14-token 极短 prompt 还暴露了另一条独立边界：EP8 sequence-parallel 的尾 rank
需要 padding 时，`torch::zeros` 经 TorchMUSA muDNN Fill 报：

```text
FillOp MUDNN failed in: Run
musa runtime failed fill.mu:864: err 9 = invalid configuration argument
```

新增 `xllm/core/kernels/musa/deepseek_v4_sp_pad.cu`，在当前 stream 上使用异步 device copy
写前缀、device memset 清零尾部，避免 muDNN Fill 和 host 同步。对应 gtest：

- `ScheduleOverlapTokenReplacementStaysOnDevice`；
- `SequenceParallelPadStaysOnDevice`。

在补齐 TVM FFI/TorchMUSA 动态库路径后的独立 MUSA gtest 中，两项均通过。该测试只证明
device kernel 语义，不证明多进程 schedule-overlap 链路正确。

### 16.39.2 首次 8 卡模型失败：只有 driver 拿到 sampled token

`logs/schedule_overlap_sp_pad_0727_1121/server.log` 使用 FP8 权重、EP8、prefill-SP、eager、
TP custom all-reduce、Mate HC/H8 DSA，唯一额外变量为
`ENABLE_SCHEDULE_OVERLAP=true`。64+32 请求完成 prefill 后，8 rank 都进入首个 decode 的
HC、`wo_a` 和 Gate，但只有 rank 0 打印：

```text
[MUSA_SCHEDULE_OVERLAP] device token replacement active
```

请求超过两分钟无 content/JSON。根因不是 SP padding，也不是 replacement kernel 数值错误：
spawned worker 的 schedule-overlap RPC 会立即返回 fake output；真实 sampled token 只保存在
driver worker，非 driver worker 的 `last_step_output_` 仍是负 placeholder。于是各 rank 在
首个 decode 的 embedding/MegaMoE epoch 进入不同输入状态，并在 layer 0 附近的 EP/collective
ordering 中 hang。

### 16.39.3 sampled-token all-reduce 尝试与撤回

曾在 `LLMWorkerImpl::step_internal` 采样后增加 DP1/8-rank device all-reduce：driver 提供
sampled token，其他 rank 提供零；为绕开部署环境中整型 MCCL/custom-AR 支持差异，用 FP32
传输 token id，再转回 INT64。第一次实现错误地要求 `batch_forward_type.has_decode()`，因此
prefill 产生的首个 decode token 没有同步，日志仍只有 rank 0 replacement。

去掉该错误条件后，`logs/schedule_overlap_prefill_token_sync_0727_1348/server.log` 的 64+32
请求仍然只有一个 worker/PID 打印：

```text
[MUSA_SCHEDULE_OVERLAP] sampled token synchronized across 8 ranks
[MUSA_SCHEDULE_OVERLAP] device token replacement active
```

其余 7 个 worker 没有进入同一分支，请求无 content、无 benchmark JSON并持续挂起。这里的
“synchronized across 8 ranks”只表示该 worker 调用了 world-size=8 的异步 collective，
不表示 8 个进程都参加；随后 device consumer 等待 unmatched collective，形成新的 hang。

结构性原因是非 driver worker不执行等价采样，且其
`sampling_params.selected_token_idxes`/`sample_output.next_tokens`不保证定义。因此不能把要求
所有 rank 参与的 collective 放在 driver-only sampling 分支之后。该 all-reduce 实验已从
`llm_worker_impl.cpp`完整撤回，没有保留为 fallback 或默认路径。

### 16.39.4 当前结论与正确修复位置

1. device token replacement 与 SP device padding 可以作为独立基础能力保留，单测通过，
   且不改变默认 `ENABLE_SCHEDULE_OVERLAP=false` 的 eager 路径；
2. schedule-overlap 多 rank 链路仍未修复，不能给出 TTFT/TPOT/TGS，也没有精度结论；
3. 正确修复应位于 scheduler/WorkerService 的上一轮输出分发边界：driver 取得 sampled token
   后，把同一 device token显式广播/下发到所有 worker，再允许各 worker记录 next-step
   ready event；不能在 sampler 后临时插入 unmatched process-group collective；
4. 修复后必须先确认 8 rank 都打印 replacement，再跑64+32逐token一致性；任何单 rank缺失、
   无 content 或 collective epoch 不一致都立即回退；
5. schedule-overlap 继续保持默认关闭。P0 性能工作回到可信 eager 路径的 MegaMoE stage1
   rank-arrival、EP通信和 FFI handoff，避免这段未闭环调度实验污染 profile。

## 16.40 MegaMoE stage1 rank-arrival 低扰动复核（2026-07-27 13:55）

### 16.40.1 采样方法

为区分“8 个 rank 到达 stage1 的时间不一致”和“stage1 内通信/计算本身耗时”，在
`DeepseekV4MoEImpl` 中记录 layer id，并只对 layer 2 的单个 decode step 采集以下 host
时间戳：

- 进入 stage1 前的 `rank_ready_us`；
- stage1 返回后的 `stage1_done_us`；
- 两者之差 `stage1_wall_us`。

采样沿用已有 MegaMoE profile gate，不在所有层逐层插入 device synchronize。日志和短请求
结果位于 `logs/mega_rank_arrival_l2_0727_1355/`。

### 16.40.2 结果与结论

8 个 rank 的 layer 2 样本中：

| 阶段 | 8-rank 范围 |
|---|---:|
| quant/pre-dispatch | 约 0.0056--0.0064 ms |
| symmetric input copy | 约 0.00036--0.00048 ms |
| stage1 + FFI handoff | 约 0.098--0.155 ms |
| stage2 | 约 0.141--0.194 ms |
| MegaMoE 内层总计 | 约 0.296--0.306 ms |

`rank_ready_us` 的最早/最晚值为 `3772888972652/3772888972662`，8 rank 到达 spread 只有
约 **10 us**；stage1 host wall 为约 100--160 us。因此当前不能再把 decode 主瓶颈归因于
“某个 rank 晚到 stage1 数百微秒或数毫秒”。

同一轮外层 layer 2 MoE 边界仍约为 0.52--0.88 ms/layer，说明 MegaMoE 内层之外尚有约
0.22--0.58 ms/layer 落在 shared expert、gate/combine、collective/FFI 边界或未覆盖的
device idle gap。下一步需要对完整 EP 数据面和 shared expert 做结构性优化，而不是继续只
压缩 pre-dispatch 或调整 stage1 rank-arrival 参数。

## 16.41 DeepEP MUSA 数据面补齐依赖后的独立验证（2026-07-27 14:00--14:16）

### 16.41.1 对 16.35 旧结论的更正

16.35 记录的是第一次测试：运行时缺少 `nvshmem_bootstrap_uid.so.3`，因此尚未进入任何
DeepEP kernel。随后在本机 MUSA 5.1.0 驱动包中找到：

```text
/data/nfs_shared/tools/drivers/5.1.0/mtshmem/mtshmem.PH1.tar.gz
```

为避免修改系统 `/usr/local`，将其只读解包到：

```text
/data/nfs_shared/jiaming.wang/test/deep_ep_deps/5.1.0/mtshmem
```

并把该目录的 `lib` 加入本次独立测试的 `LD_LIBRARY_PATH`。DeepEP 源码为
`/data/nfs_shared/jiaming.wang/test/DeepEP`（`develop@b739c14`），Python 扩展来自
`/data/nfs_shared/jiaming.wang/test/deep_ep_runtime_a89b18e/site-packages`。这些路径目前
只属于实验依赖，尚未硬编码到 xLLM，也未作为正式 CMake 依赖接入。

### 16.41.2 normal/ACE/low-latency 独立结果

统一形状为 8 进程、每 rank 1 token、hidden=4096、topk=6、experts=256：

| DeepEP 路径 | dispatch | combine | correctness | 结论 |
|---|---:|---:|---|---|
| normal intranode FP8 best | 235.13 us | 300.86 us | 通过 | 仅通信约 536 us/layer，慢于当前完整 MegaMoE |
| normal intranode BF16 best | 271.84 us | 300.86 us | 通过 | 不作为 T=1 性能路径 |
| ACE | 约 755.15 us | 约 797.12 us | 通过 | 明显更慢，不采用 |
| **low latency** | **24.08 us** | **30.61 us** | **通过** | 通信合计约 **54.69 us/layer**，值得继续接入评估 |

low-latency 测试同时覆盖 BF16/FP8、round-scale、UE8M0、event/hook 和 zero-copy combine；
8-rank 平均细分为 dispatch send/recv 约 19.96/11.74 us，combine send/recv 约
14.54/20.58 us。本轮没有再出现 bootstrap、double-free 或 kernel correctness 错误。

### 16.41.3 为什么还不能直接替换当前 MegaMoE

DeepEP 的 54.69 us 只覆盖 dispatch/combine，不包含专家计算。SGLang low-latency 路径的
完整数据流为：

```text
DeepEP low_latency_dispatch
  -> packed [local_experts, max_m, hidden] activation + masked_m
  -> masked grouped FP8 W13 GEMM
  -> masked SwiGLU + FP8 quant
  -> masked grouped FP8 W2 GEMM
  -> DeepEP low_latency_combine
```

Mate 的 `tests/test_mega_moe.py::run_deepep_deepgemm_reference` 已给出同一流水，并用它对拍
fused MegaMoE。现有 `gemm_ops.so` 也导出了 `masked_moe_gemm_8bit`，但 xLLM 当前只包装了
面向 flattened padded layout 的 `ragged_moe_gemm_8bit`，不能直接消费 DeepEP packed layout。

此外，xLLM 的 spawned worker 是独立 C++ 可执行程序，没有初始化 Python interpreter；
DeepEP `Buffer` 的公开初始化接口仍含 `pybind11::bytearray/object`，不能在模型热路径中干净
调用 Python `deep_ep.Buffer`。正式接入需要：

1. 为 DeepEP 提供不依赖 Python object 的 native byte/vector 初始化和同步 API；
2. 通过可选 MUSA CMake feature 链接 DeepEP/MTShmem，不能加载绝对路径 donor `.so`；
3. 在 xLLM MUSA 层增加 packed/masked workspace、masked W13/W2 wrapper 和 masked
   SwiGLU quant；
4. 只对 EP8、E256、H4096、topk6、T=1 decode 严格放行，初始化、shape、AOT 或通信任一
   失败时回退当前 fused MegaMoE；
5. 在整模接入前先比较“DeepEP + 两次 masked GEMM + activation”的完整流水与当前约
   0.30 ms/layer fused MegaMoE，不能把 54.69 us 通信时间直接当作整层收益。

当前结论是：DeepEP MUSA low-latency kernel 和依赖已经独立验证可用，但 **尚未接入 xLLM**；
是否替换 eager MegaMoE，取决于完整计算流水 microbenchmark。即使单独流水没有更快，它仍
可作为后续 Graph-compatible EP 数据面的候选，因为其 event/hook 接口比当前每层退出 Graph
更适合固定子图 capture。

## 16.42 DeepEP packed expert 计算积木与 native ABI 审计（2026-07-27）

### 16.42.1 native ABI 边界

代码审计确认 `deep_ep::Buffer::low_latency_dispatch/combine` 本身是 C++/Torch Tensor API，
热路径不要求 Python；真正阻止 xLLM spawned worker 直接使用的是初始化接口：

- `get_local_ipc_handle/get_local_nvshmem_unique_id` 返回 `pybind11::bytearray`；
- `sync` 接收 `pybind11::bytearray/object`；
- DeepEP CMake 只生成 Python extension `deep_ep_cpp`，没有可安装的纯 native target/config；
- xLLM worker 没有初始化 Python interpreter，不能安全构造这些 pybind object。

低延迟 EP8 路径设置 `num_nvl_bytes=0`，实际只需要一次 root NVSHMEM unique-id 交换，不需要
IPC handle。因此正式 native bridge 的最小修改不是嵌入整套 Python，而是给 DeepEP 增加
`std::vector<uint8_t>` unique-id 和 low-latency sync API，再由 xLLM `ProcessGroup` 在启动阶段
交换固定字节。初始化允许一次 host copy/barrier，decode 热路径不能出现 host metadata、GIL
或 Python callback。

### 16.42.2 xLLM 新增的 MUSA-only 计算接口

在通信桥接前先补齐完整流水缺失的两段专家计算，均放在 `xllm/core/kernels/musa`：

1. `deepseek_v4_masked_fp8_moe_gemm`：包装 Mate
   `gemm_ops::masked_moe_gemm_8bit`，消费 `[local_experts,max_m,K]` FP8、column-major FP32
   scale 和 device `masked_m`；只支持 block-128 FP8，AOT/shape/dtype不满足时返回 undefined；
2. `deepseek_v4_masked_swiglu_quantize`：直接对 packed W13 BF16 输出执行 DeepSeek-V4
   clamp + SwiGLU，并按128列生成E4M3和raw FP32 scale；只读取 `row < masked_m[expert]`，
   workspace按device/dtype/expert/hidden常驻，不构造CPU metadata。

对应文件：

```text
xllm/core/kernels/musa/deepseek_v4_masked_fp8_moe_gemm.cpp
xllm/core/kernels/musa/deepseek_v4_masked_swiglu_quant.cu
xllm/core/kernels/musa/musa_ops_api.h
```

当前 `XLLM_TORCH_MUSA` 兼容构建只在 CUDA CMake 的 MUSA gate 中登记这两个 MUSA source；
纯 `USE_MUSA` 构建仍由 MUSA目录的source收集覆盖。没有修改CUDA模型逻辑，没有新增运行时
环境变量，也没有把该路径接入默认MoE。

### 16.42.3 编译结果和首次失败

第一次增量编译时，masked SwiGLU MUSA kernel成功，但host wrapper报TVM-FFI不能把
`std::tuple<Tensor,Tensor>`和`std::tuple<int64_t,...>`装入PackedArgs。原因是新文件遗漏
现有ragged wrapper使用的`<tvm/ffi/extra/stl.h>`，不是Mate symbol或kernel错误。补齐该头后：

```text
cmake --build build/cmake.linux-x86_64-cpython-310 \
  --target cuda_kernels -j8
```

增量编译和`libcuda_kernels.a`链接通过。按本阶段“暂不测试”的要求，尚未释放占卡程序，
没有运行单算子数值/性能或模型请求；因此这两段代码目前是 **编译通过、未验收、未接默认
路径** 的实验基础能力，不能宣称已经带来TTFT/TPOT收益。

下一步验收顺序固定为：masked SwiGLU逐元素/量化字节对拍；两次masked GEMM与dequant
reference对拍；DeepEP+W13+SwiGLU+W2+combine完整流水与fused MegaMoE精确对拍和计时；只有
完整流水正确且更快，才接入`DeepseekV4MoEImpl`并保留严格EP8/E256/H4096/topk6/T=1 gate。

## 16.43 DeepEP native bridge 与 xLLM 可选整链接入（2026-07-27，暂未运行模型）

### 16.43.1 DeepEP donor 的纯 C++ 接口

在 `/data/nfs_shared/jiaming.wang/test/DeepEP` 增加了独立 native target 和包装层：

```text
csrc/deep_ep_native.hpp
csrc/deep_ep_native.cpp
build-native/libdeep_ep_native.so
```

`deep_ep::native::LowLatencyBuffer` 固定保存 rank、EP world size、每 rank 最大 dispatch token、
hidden 和 expert 数；对 xLLM 只暴露 `std::vector<uint8_t>`、Torch Tensor 和普通 C++ 类型，
不暴露 `pybind11::object/bytearray`。它完成以下映射：

```text
get_local_unique_id + sync
  -> Buffer::get_local_nvshmem_unique_id_bytes/sync_low_latency
dispatch
  -> low_latency_dispatch(use_fp8=true)
combine
  -> low_latency_combine(out=预分配输出)
```

原 Python extension 的 API 保持不变；`DEEP_EP_DISABLE_PYTHON_BINDINGS` 只在 native target 中
去掉 `PYBIND11_MODULE` 入口。`libdeep_ep_native.so` 已构建成功，xLLM object 对它的所有未定义
`LowLatencyBuffer` 符号与 `.so` 的导出符号逐项一致。

### 16.43.2 donor 编译失败、修复和边界

native target 首次构建依次暴露了四类工具链问题：

1. `config.hpp` 的两个 host `for` 循环带 `#pragma unroll`，MUSA host 编译器不接受；仅移除
   这两个无意义的 host pragma；
2. 当前 MUSA 5.1 不识别 donor 原有的 `-rdc=true` link option，改为该工具链支持的
   `-fgpu-rdc`；
3. `config.hpp/event.hpp` 中多个非模板 header function 在 `deep_ep.cpp` 和
   `deep_ep_native.cpp` 同时实例化，链接时报 multiple definition；将它们标为 `inline`；
4. donor 使用的六参数 `__lsu_ld_cache_hint` 与当前头文件签名不兼容，恢复源码注释中已有的
   `.mtx ld1.relaxed.sys` 实现，保持跨 rank volatile load 语义。

修复后 `deep_ep_native` target 完成编译和共享库链接。第一次产物的动态依赖中仍有
`libtorch_python.so`、`libpython3.10.so.1.0`，RUNPATH 也包含本机 MTShmem 绝对路径；继续审计
后确认原因不是native热路径需要Python，而是donor的 `TorchMusaConfig.cmake` 把Python
extension和核心C++依赖混在同一个list，且 `deep_ep.cpp` 即使关闭module入口仍编译pybind方法。

随后增加独立 `TorchMusaCore_LIBRARIES`，在native编译中条件移除pybind声明、实现和GIL对象，
并关闭build-tree RPATH。重新构建后：

- `libtorch_python`、`libpython3.10` 和全部 `Py*/THP*` 未定义符号已经消失；
- MTShmem host/device以既有static archive链接，native `.so` 不再带本机绝对RPATH；
- 保留 `libmusa_python.so.2`、`libtorch/libtorch_cpu/libc10`：这里的
  `libmusa_python` 名称虽含Python，但它同时承载 TorchMUSA stream/device C++实现，本身没有
  Python动态依赖，也是当前xLLM已有依赖；
- 原 `deep_ep_cpp` Python extension重新编译和链接通过，条件编译没有破坏donor原接口。

当前产物仍缺正式 install/export 和可重定位 CMake package；单独用 `ldd` 检查时也需要提供
Torch/TorchMUSA loader路径，而xLLM进程会预先加载这些库。最终PR不能依赖 donor build目录，
应将 native library、header和MTShmem依赖纳入统一安装/打包流程。

### 16.43.3 xLLM 的接入位置和执行流程

xLLM 新增 CMake option `XLLM_ENABLE_MUSA_DEEP_EP`，默认 `OFF`。只有显式打开该 option 并
提供 `XLLM_MUSA_DEEP_EP_ROOT` 时，才查找 native header/library，并只给
`deepseek_v4_musa_layers` target 定义 `XLLM_MUSA_DEEP_EP`；没有新增运行时环境变量，也没有
修改其他厂商实现。

模型侧新增：

```text
xllm/core/layers/musa/deepseek_v4_deep_ep.h
xllm/core/layers/musa/deepseek_v4_deep_ep.cpp
DeepseekV4MoEImpl::forward_deep_ep
```

第一次进入 decode 时，各进程创建一个按 `ProcessGroup* + device` 注册的共享 buffer。rank 0
取得128-byte MTShmem unique id，打包为32个INT32，通过现有 ProcessGroup MUSA all-gather
交换；初始化阶段允许一次 device/host copy 和 MTShmem sync。初始化完成后的目标热路径为：

```text
global topk ids + BF16 hidden
  -> DeepEP FP8 low-latency dispatch
  -> Mate masked FP8 W13
  -> MUSA masked DeepSeek clamp+SwiGLU+FP8 quant
  -> Mate masked FP8 W2
  -> DeepEP weighted combine
  -> xLLM shared expert/gate
```

DeepEP combine 已产生原 token 所需的全局 routed-expert和，因此该分支会跳过 xLLM 原有的
EP all-reduce；shared expert 仍按原逻辑执行和相加。

### 16.43.4 gate、fallback 与通信失败策略

该实验路径同时满足以下条件才会尝试：

- 编译时 `XLLM_ENABLE_MUSA_DEEP_EP=ON`；
- eager decode，`enable_graph=false`，每 rank 当前输入恰好1 token；
- EP8、E256、每 rank 32 expert、H4096、intermediate 2048、topk6；
- BF16 activation、block-128 FP8权重/FP32 scale和连续 workspace；
- Mate `masked_moe_gemm_8bit` AOT 文件与 symbol 可用。

默认 option 为 `OFF`，所以当前可信运行路径没有改变。打开后，初始化失败、shape/dtype不符、
AOT预检失败都发生在 dispatch 之前，可以安全返回 undefined，并在该 layer 永久回退现有
MegaMoE。dispatch 已经开始以后，单 rank 回退会破坏8 rank通信 epoch，因此 W13/W2 错误
采用 `CHECK` fail-fast，不伪装成可恢复 fallback。Graph 和 prefill 暂不进入 DeepEP 分支。

### 16.43.5 本轮编译结果与两个已修复的 xLLM 问题

第一次把 feature 宏放在 top-level `add_compile_definitions`，导致所有 target 的命令行变化，
触发约789个 build step的无关重编；该做法已撤回，改成
`target_compile_definitions(deepseek_v4_musa_layers PRIVATE ...)`。第二次只编译新增对象时，
发现 `ModelInputParams` 没有直接的 `batch_forward_type`：正确字段为
`input_params.meta.batch_forward_type`，已修复。

随后 feature 开启态的两个关键对象均实际生成：

```text
deepseek_v4_deep_ep.cpp.o  112352 bytes
deepseek_v4_moe.cpp.o      755280 bytes
```

关闭 feature 后重新配置并单独编译原 MoE 对象也通过；当前 CMake cache 已恢复
`XLLM_ENABLE_MUSA_DEEP_EP=OFF`。尝试构建整个 `deepseek_v4_musa_layers` 静态库时，CMake 的
传递依赖又拉起563个历史 target重编，为避免无关构建已中止；这不是新增 DeepEP 源码错误，
但完整 xLLM binary link仍需在正式验收时完成。

### 16.43.6 尚未完成和性能风险

按本阶段“先不用测试”的要求，没有释放占卡程序，也没有执行单算子、8卡模型、精度或性能
测试。因此当前状态只能描述为 **native library与feature开/关关键对象编译通过，整模未验收，
默认关闭**，不能宣称 DeepEP 已经生效或带来TPOT收益。

验收前仍有以下明确风险：

1. DeepEP `low_latency_dispatch` 当前每层仍创建 packed activation、scale、count、src-info和
   layout-range tensor；需要测出 caching allocator/host dispatch开销，并评估增加可复用输出
   workspace，不能只看54.69 us通信kernel；
2. topk ids若不是INT64，当前会在每层执行一次device dtype转换；应在 gate输出端统一dtype或
   增加无分配转换路径；
3. native `.so` 的Python动态依赖和绝对RUNPATH已经清理，但正式install/export尚未完成，
   另一台机器仍需匹配的Torch/TorchMUSA与MTShmem版本，不能只复制单个 `.so`；
4. 初始化 collective 任一 rank在all-gather前异常，其他rank可能等待；需要8rank统一preflight
   和带阶段号日志；
5. 当前只编译检查，尚未验证 DeepEP FP8 column-major scale、masked SwiGLU量化字节、两次
   GEMM输出、combine权重和共享expert最终结果；
6. 一个process-global buffer被所有MoE layer复用，串行 eager语义合理，但MTP/并发请求是否
   会重叠访问同一双缓冲尚未证明；未完成并发安全验证前不能默认启用；
7. 尚未完整链接xLLM binary，也未执行64+32数学题、逐token对拍和2.5K+1.5K性能A/B。

后续允许测试时，顺序应为：先用独立短形状对拍masked SwiGLU和W13/W2；再运行一次完整
DeepEP流水microbenchmark；然后8卡整模只跑64+32数学题并逐token对比默认MegaMoE；正确后
才跑2.5K+1.5K。若完整流水不快于约0.30 ms/layer的MegaMoE内核，不把它设为默认decode
路径，改为继续作为Graph-compatible/piecewise EP数据面的候选。

### 16.43.7 install root 验证和 CMake cache 修复

donor native target已增加标准 `install(TARGETS/FILES)`，本机生成的实验安装树为：

```text
/data/nfs_shared/jiaming.wang/test/deep_ep_native_install_5.1/
  include/deep_ep_native.hpp
  lib/libdeep_ep_native.so
```

只复制源码仓库或 `build-native` 不再是唯一接入方式；xLLM的
`XLLM_MUSA_DEEP_EP_ROOT` 可以直接指向上述 `include+lib` 安装根。第一次从donor root切换到
install root时，CMake仍打印旧的 `DeepEP/build-native/libdeep_ep_native.so`。原因是
`find_path/find_library` 结果默认写入cache，修改root不会自动重新查找，存在误链接旧产物的
风险。xLLM现在保存 `XLLM_MUSA_DEEP_EP_RESOLVED_ROOT`；root变化时显式清除旧的include/library
cache再解析。

修复后配置日志和cache都指向install tree，`deepseek_v4_deep_ep.cpp.o`也使用
`deep_ep_native_install_5.1/include`重新编译通过。随后再次关闭feature并编译默认MoE对象通过，
最终cache仍为 `XLLM_ENABLE_MUSA_DEEP_EP=OFF`。这完成了header/library安装根的构建期可重定位
验证，但还没有完成整个xLLM binary link，也没有验证最终binary RUNPATH；后者必须在模型
验收构建中检查，不能把本机实验install路径写入提交或启动脚本。

### 16.43.8 整库链接失败：native MUSA fatbin 尚未完成设备链接

在不启动模型、不占用测试卡的前提下，使用安装根开启
`XLLM_ENABLE_MUSA_DEEP_EP=ON`，完整构建 `xllm` target。DeepEP bridge、MoE接入以及其余
270个编译/静态库步骤均能完成，但最终可执行文件链接失败：

```text
/usr/bin/ld: .../libdeep_ep_native.so: undefined reference to `__mt_fatbin'
collect2: error: ld returned 1 exit status
```

这进一步收窄了当前边界：

1. 不是xLLM侧header、shape gate或C++ ABI的编译错误；
2. donor `.so` 虽能生成并安装，但MUSA device code的fatbin注册/设备链接没有以可被普通
   `g++` 最终链接消费的形式封装完整；
3. xLLM最终链接命令已经找到install tree中的 `libdeep_ep_native.so`，同时自动把该实验
   `lib` 目录写入RUNPATH。即使先解决 `__mt_fatbin`，正式提交也必须避免固化本机绝对安装
   路径；
4. 当前feature必须保持默认关闭；不能宣称DeepEP已接入可执行程序，更不能宣称有精度或
   TPOT收益。

后续修复应优先检查DeepEP native target的MUSA device-link产物和链接驱动：确认生成的
fatbin/device-link object是否被装入 `.so`，并让native共享库自身不再导出未解析的
`__mt_fatbin`。完成后先做 `readelf/ldd -r` 与整库链接，再按前述短序列精度闸门测试；不能
通过在xLLM启动脚本里补绝对路径或忽略未解析符号来绕过。

### 16.43.9 `__mt_fatbin` 根因修复与整库链接通过

继续对比本机 donor `develop@b739c14` 与已独立验证可运行的 `a89b18e` 构建实现，确认
16.43.8的根因是 donor CMake 的一次简化回归，而不是xLLM最终链接器本身：

- develop版把每个 `.cu` 直接编译成host+device bundle后装入普通 `libkernels.a`；
- 最终 `mcc -fgpu-rdc` 没有对archive内的MUSA bundle执行device-link；
- host registration stub被抽取进 `.so`，但合并fatbin未生成，因而留下全局未解析
  `__mt_fatbin`；
- 仅把STATIC target改成OBJECT target仍不能修复，因为MUSA 5.1 link driver对这种已生成
  host object也不会自动展开offload bundle。

恢复并适配 `a89b18e` 的正式流程：

1. 对六个kernel分别生成 `--musa-device-only` 和 `--musa-host-only` object；
2. 使用MUSA `lld + LLVMgold.so`，把全部device object和
   `libnvshmem_device.a`以`--whole-archive`合并为 `all_in_one.fatbin`；
3. 用 `-fcuda-include-gpubinary` 将fatbin嵌入单独的host wrapper；
4. host-only objects和fatbin wrapper组成 `libkernels.a`，供Python与native target共同使用；
5. 保留develop新增的alloca/vector优化参数和 `internode_ll` 特定编译参数。

第一次恢复构建在自定义CMake脚本处失败，lld收到带字面双引号的路径：

```text
lld: error: cannot open "/.../libdevice_object.a": No such file or directory
```

archive实际存在；原因是custom command同时使用 `VERBATIM` 和
`-DOBJECTS="$<TARGET_FILE:...>"`，双引号被作为参数内容保留。删除字面引号后，device link、
fatbin嵌入、native `.so` 和原Python extension均构建通过。

修复后的native库由约2.25 MB增至44,479,968 bytes，`readelf`包含：

```text
.mt_fatbin
.mtFatBinSegment
```

`__mt_fatbin`现在是 `.mt_fatbin` 内的LOCAL OBJECT，不再出现在动态未解析符号表。重新安装
到 `deep_ep_native_install_5.1` 后，开启xLLM CMake feature完成主程序和spawn worker的
整库链接；两者均以SONAME `libdeep_ep_native.so`记录NEEDED，而不是记录donor绝对文件名。
在补齐xLLM原有TorchMUSA/TVM FFI动态库搜索路径后，`ldd -r`没有未解析符号。

build-tree RUNPATH仍会由CMake自动包含本次实验install root；正式发布需要通过安装布局或
部署时的标准library path提供 `libdeep_ep_native.so`，不能把本机install root写进启动脚本。
本节仍然只证明**设备链接、整库链接和动态符号闭包**；按用户要求没有启动模型或执行GPU
测试，因此DeepEP完整MoE流水的数值、collective初始化、多rank稳定性和性能收益仍未验证，
feature继续保持默认关闭。

### 16.43.10 DeepEP 8卡运行时修复过程（2026-07-27）

完成device link后释放占卡程序，用8卡逐级验证DeepEP初始化和整模短序列。首次启动不是算子
数值错误，而是部署链路不完整：spawn worker动态加载时找不到native库和它依赖的MUSA
plugin。实验阶段把同一install root通过标准loader路径提供给主进程和spawn worker后，8个
rank均能进入native bridge；没有把本机绝对路径写入源码或默认启动脚本。

随后依次定位并修复了以下运行时问题：

1. **transport status 27**：DeepEP依赖的MTShmem plugin没有随native install tree完整提供，
   主库可加载但transport初始化失败。实验install tree补齐匹配当前MUSA 5.1的plugin后进入
   unique-id bootstrap；这说明只复制`libdeep_ep_native.so`仍不足以部署。
2. **ODR/对象布局不一致**：native header里的feature宏影响`LowLatencyBuffer`成员布局，而
   donor library与xLLM translation unit的宏值不一致，构造后成员读回异常。把公共header的
   class layout改成宏不变、仅在实现文件选择Python/native入口后，布局问题消失。
3. **预分配workspace误判**：为排除陈旧buffer和双缓冲复用，先改成每次dispatch新分配；
   错误仍存在。恢复预分配workspace后继续排查，证明allocator复用不是初始化失败根因，且
   避免把临时tensor分配永久留在热路径。
4. **top-k数据误判**：增加一次性诊断，将各rank的global top-k id拷回host；8个rank取值均
   合法且一致。此诊断会引入D2H和同步，结论确认后已经从
   `deepseek_v4_deep_ep.cpp`移除，不能留在性能路径。
5. **fatbin preload误判**：显式预加载fatbin相关library没有改变故障，结合独立Python donor
   低延迟通信测试通过，进一步排除了kernel未注册和基本通信实现错误。
6. **最终根因：bootstrap环境变量设置时序**。native封装原先在取得unique id之后才设置
   NVSHMEM/MTShmem bootstrap环境，而donor Python路径是在第一次调用任何bootstrap API之前
   设置。把相同配置前移到unique-id生成之前后，8卡`sync_low_latency`、dispatch和combine
   均完成，整模可以返回正确结果。

这里得到的可迁移结论是：DeepEP bootstrap配置必须在进程第一次触碰unique-id/transport API
前完成，不能在`sync`函数中补设；否则后续无论更换workspace、top-k或preload都不会修复。

### 16.43.11 DeepEP 整模正确性与性能结论

DeepEP流水真正跑通后，在与默认路径相同权重、EP8和数学计数口径下得到：

| 配置 | 测试 | TTFT | TPOT | TGS | 正确性 |
|---|---:|---:|---:|---:|---|
| DeepEP，custom AR关闭 | 2.5K+1.5K | 8505.879 ms | 157.264 ms | 6.359 tok/s | 1..750通过 |
| DeepEP，custom AR开启 | 64+32 run1 | 598.171 ms | 62.422 ms | 16.020 tok/s | 通过 |
| DeepEP，custom AR开启 | 64+32 run2 | 619.757 ms | 61.132 ms | 16.358 tok/s | 通过 |
| DeepEP，custom AR开启 | 64+32 run3 | 607.140 ms | 61.681 ms | 16.213 tok/s | 通过 |
| DeepEP关闭，默认MegaMoE | 64+32 hot run1 | 590.893 ms | 40.895 ms | 24.453 tok/s | 通过 |
| DeepEP关闭，默认MegaMoE | 64+32 hot run2 | 603.330 ms | 40.903 ms | 24.448 tok/s | 通过 |

证据目录分别为：

```text
logs/deep_ep_async_prealloc_0727_1721/
logs/no_deep_ep_baseline_0727_1738/
```

DeepEP首个请求还承担约5.4 s的一次性buffer/transport初始化。排除冷启动后，短序列TPOT仍比
默认MegaMoE多约20.7 ms。根因不是DeepEP通信kernel单点太慢，而是xLLM当前按层串行执行：

```text
dispatch -> W13 -> SwiGLU/quant -> W2 -> combine -> shared expert
```

SGLang通过hook/event把dispatch、expert计算、combine与shared expert编排重叠；xLLM bridge
目前没有这套调度数据面，直接替换原MegaMoE等价于把通信全部加在critical path上。因此本次
实验证明了native DeepEP的**功能可用性**，也证明了“只移植collective算子”会显著回归。

最终处理：CMake重新配置为`XLLM_ENABLE_MUSA_DEEP_EP=OFF`并完成`xllm`和`spawn_worker`
重建；DeepEP仍保留严格编译期/运行时gate作为后续重叠调度候选，不设默认。下一次接入必须把
SGLang的dispatch/combine hook、event和shared-expert overlap作为一个整体完成，再做A/B；不能
重复测试当前串行流水。

## 16.44 schedule-overlap 子rank传播修复与组合失败（2026-07-27）

### 16.44.1 根因和修改

此前只在主进程打开`--enable_schedule_overlap`时，rank 0进入overlap，而MUSA模式强制由
`spawn_worker`承载rank 1..7。审计发现
`spawn_worker_server.cpp`硬编码了两处`enable_schedule_overlap(false)`，并且父进程启动
child时没有传这个字段。因此过去“只有driver rank拿到sample token”的现象不只是设备token
替换问题，根本上还是8个rank执行模式不一致。

本轮在以下四个公共runtime文件中增加一个显式bool argv并向下传播：

```text
xllm/core/distributed_runtime/worker_server.cpp
xllm/core/distributed_runtime/spawn_worker_server/spawn_worker_server_process.cpp
xllm/core/distributed_runtime/spawn_worker_server/spawn_worker_server.{h,cpp}
```

child解析后同时设置`runtime::Options`和`SchedulerConfig`。`xllm`与`spawn_worker`目标均构建
通过；启动日志确认7个child和rank 0都打印`enable_schedule_overlap=1`。

### 16.44.2 H8关闭时的短序列收益

在`ENABLE_SCHEDULE_OVERLAP=true`、Mate DSA H8关闭时，64+32计数题结果为：

| 请求 | TTFT | TPOT | TGS | 正确性 |
|---|---:|---:|---:|---|
| cold | 4575.161 ms | 47.318 ms | 21.134 tok/s | 通过 |
| hot run2 | 598.536 ms | 39.483 ms | 25.327 tok/s | 通过 |
| hot run3 | 588.233 ms | 39.934 ms | 25.041 tok/s | 通过 |

证据：`logs/schedule_overlap_spawn_fix_0727_1745/`。这是第一次8 rank一致进入schedule
overlap并正确完成，也首次在短序列热请求达到25 tok/s。与同轮非overlap短基线约40.90 ms
相比，净收益只有约1.0--1.4 ms，说明它修复了调度空隙的一小部分，不能单独解决长序列目标。

同一服务随后跑了2.5K+64，得到112.515 ms和101.204 ms TPOT。该结果**不能用于判断overlap
回归**：启动日志明确显示`h8=0`，而当前可信2.5K+1.5K基线使用`h8=1`，两者attention路径不
同。此项记录为配置错误/无效A-B，不用于性能结论。

### 16.44.3 schedule overlap + H8 的长prefill hang

重新以`ENABLE_SCHEDULE_OVERLAP=true`和
`XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1`启动后，直接进入2.5K请求。8卡在第一个MegaMoE prefill
epoch打印完fused pre-dispatch日志后持续100%占用，不产生首个content，最终没有JSON结果。
精确终止本次服务和benchmark后卡恢复空闲；证据目录为
`logs/schedule_overlap_h8_spawn_fix_0727_1748/`。

这不是“已完成但精度错误”，而是**请求在prefill阶段hang，完全没有可评价输出**。当前可以
确认的边界为：

- 子rank overlap选项传播修复本身在H8关闭的短decode正确；
- H8+2.5K prefill组合存在collective/epoch顺序不一致，不能默认开启；
- overlap默认仍保持关闭；在定位prefill的rank阶段号之前，不运行完整1.5K decode；
- 后续调试需在MegaMoE dispatch前后增加rank/epoch/event阶段号，区分scheduler提前发下一批、
  H8 attention stream未完成以及MoE collective次序错位，不能用无限同步掩盖hang。

## 16.45 MTP历史实验复盘与当前边界（2026-07-27）

系统汇总`logs/mtp_*_0727_*/*.json`后，当前唯一完整通过2.5K+1.5K计数题的MTP配置是：

```text
logs/mtp_per_token_k1_0727_0630/long_2500_1500.json
TTFT=3189.175 ms, TPOT=72.856 ms, TGS=13.726 tok/s, 1..750通过
```

另一条完整长度记录
`logs/mtp_batch_clean_k1_0727_0623/long_2500_1500.json`为3061.785/71.880/13.912，
但第606个数错误地输出600，不能作为正确性能。对比当前H8 eager可信基线
2093.592/69.037/14.485，MTP k=1在严格口径下既没有提速，TTFT也更差。

短序列最佳MTP记录是compact C1 paged k=1热请求：614.299/41.248/24.244，仍低于本轮正确
schedule-overlap eager的25.327 tok/s。多个compact方案在64-token上下文能通过，却在2.5K
上下文从第一个数字就发生粘连、重复或错位，说明它们没有正确维护长KV/C4/indexer metadata，
不能通过短题结果外推长序列。

现阶段MTP的性能瓶颈是：每步先跑一层draft，再对k+1行跑完整43层target validation；当前
M=2 target路径没有获得接近两token合并执行的成本，同时还承担validation、embedding cache和
host调度。即使接受率较高，有效TPOT也约等于甚至略差于单token eager。下一步必须同时记录
`speculative_num_accepted_tokens_total/speculative_num_draft_tokens_total`和target/draft/
validation分段时间；只有确认接受率后，才决定优化M=2 target算子还是提高draft命中率。

因此MTP保持默认关闭。后续优先顺序为：

1. 同一短请求前后抓取speculative metrics，算出真实接受率；
2. profile M=2 target每层，重点检查DSA、MegaMoE/EP和HC是否错误回退到逐token执行；
3. 修复compact target的动态KV/C4/indexer metadata并做逐token logits对拍；
4. 只有compact长上下文正确后再试k=1/k=2，且必须以2.5K+1.5K全长结果验收。

### 16.45.1 MTP接受率实测与当前正确性回归

使用完整启动参数（必须同时设置`NUM_SPECULATIVE_TOKENS=1`、`DRAFT_MODEL_PATH`和8卡
`DRAFT_DEVICES`）重新启动。第一次漏设`DRAFT_MODEL_PATH`时，主进程虽然打印k=1，但7个
child日志明确为`enable_speculative_decode=0`，该次18.692 tok/s实际是eager冷请求，已经
判为无效结果。正确启动后，所有child均打印：

```text
enable_speculative_decode=1 num_speculative_tokens=1
num_decoding_tokens=2 speculative_algorithm=MTP
```

通过BRPC `/vars/speculative*`在请求前后读取计数，64+128两次请求的累计值分别从0变为64、
再变为128：

```text
speculative_num_accepted_tokens_total = 128
speculative_num_draft_tokens_total    = 128
```

即当前计数prompt上draft接受率为100%，性能问题不是draft命中率。热请求为
TTFT=619.992 ms、TPOT=44.474 ms、TGS=22.485 tok/s，比同服务eager短基线约40.9 ms仍慢约
3.6 ms。分段累计counter也显示validation很小，而draft阶段包含了validate input准备，target
包含43层完整验证，两段host/设备调度才是主要附加成本。

更重要的是，两次MTP输出都在`1..62`后跳到`64 65`，第63个数缺失；`skip_special_tokens`
开关不改变该错误。证据：

```text
logs/mtp_acceptance_diag_0727_1754/short_64_128_mtp.json
logs/mtp_acceptance_diag_0727_1754/short_64_128_mtp_warm.json
logs/mtp_acceptance_diag_0727_1754/metrics_before_warm.txt
logs/mtp_acceptance_diag_0727_1754/metrics_after_warm.txt
```

这说明draft和target在已污染的compact状态上可以“共同同意错误token”；100%接受不能证明
target KV/attention正确。代码审计同时确认compact q_len=2在每层做多处host循环：C1 paged
decode逐token调用，C4/C128 indexer逐token构造top-k，Mate MODEL1 DSA逐token调用并复制到稳定
workspace。Mate AOT本身支持batch>1，但当前为了两个token不同动态KV长度而拆分。修复顺序必须
是先定位第一个logit/attention分叉，再做batched dynamic-length DSA；不能先追求接受率/TGS。

## 16.46 0726 FFI TLS cache 移植实验：无稳定收益，已撤回（2026-07-27）

只读参考`xllm-musa0726`后，选取其最可能对应当前约20 ms host gap的局部优化：

- 缓存`FLASHINFER_OPS_PATH`；
- 给TVM-FFI `get_function(uri, func_name)`增加same-function TLS fast path；
- 再增加per-thread多entry map，避免每次AOT调用进入全局mutex/map。

该改动只落到target的`xllm/core/kernels/cuda/utils.cpp`，0726未修改；`xllm`和
`spawn_worker`完整重建通过。64+32热请求为577.579/41.390/24.160，较历史短基线
593.040/40.966/24.411没有收益。2.5K+64热请求高度波动：

| run | TTFT | TPOT | TGS | 正确性 |
|---|---:|---:|---:|---|
| hot1 | 2882.713 ms | 66.052 ms | 15.140 | 通过 |
| hot2 | 2113.075 ms | 76.415 ms | 13.087 | 通过 |
| hot3 | 2099.204 ms | 79.984 ms | 12.503 | 通过 |

不能用hot1单点声称约3 ms收益。最终用完整2.5K+1.5K平滑边界效应：

```text
logs/ffi_tls_cache_0727_1802/strict_2500_1500.json
TTFT=2107.305 ms
TPOT=69.512 ms
TGS=14.386 tok/s
accuracy=1..750 passed
```

对比可信基线2093.592/69.037/14.485，完整结果没有收益，TPOT反而慢0.475 ms（噪声范围）。
因此本实验源码已完整撤回、重新构建默认binary，不提交。结论是FFI function查表和env/string
helper不是当前量级瓶颈；0726后续大量同类static env/string微优化也不应逐项搬运。下一轮只做
能够减少kernel launch、collective串行或整层host调度的结构性优化。

## 16.47 MTP compact validation 首个分叉与 local-prefill 路由修复（2026-07-27 18:15--20:15）

### 问题与定位过程

`MTPWorkerImpl::prepare_validate_inputs` 对 DeepSeek-V4 使用 compact verify，把当前 token 和
proposal 组织成 `q_len=k+1` 的一个 query range。修复前，64-token 计数 prompt、128-token
输出预算在第 48 个数后错误生成特殊 token：

| 实验 | 关键变量 | TTFT | TPOT | TGS | 输出 |
|---|---|---:|---:|---:|---|
| `logs/mtp_bracket_0727_1815/out_128.json` | 原 compact 路径 | 188.567 ms | 46.619 ms | 21.450 | `1..48` 后错误特殊 token |
| `logs/mtp_diag_dsaoff_0727_1830/out_128.json` | fused DSA 关闭 | 9674.712 ms | 66.613 ms | 15.012 | 同样在 48 后错误 |
| `logs/mtp_diag_torchcompress_0727_1845/out_128.json` | fused compressor 关闭 | 9730.576 ms | 45.023 ms | 22.211 | 同样在 48 后错误 |
| `logs/eager_short_diag_0727_1905/out_128.json` | eager 对照 | 3983.657 ms | 53.169 ms | 18.808 | 正确前缀 `1..64` |

两组消融排除了 fused DSA 与 fused compressor 本身。首个确定的路由错误位于
`DSAttentionImpl::dense_attention`：compact decode 的 `q_len=2`、`causal=true`、
`use_full_kv=true` 恰好满足 Mate local sparse-prefill AOT 的旧条件，导致 decode validation
误调用只为 sequence-parallel prefill 设计的算子。该算子的 query/KV 布局、可见长度语义与
compact decode 不同，因此产生错误 logits。

### 修复

在 `xllm/core/layers/musa/deepseek_v4_attention.cpp` 给 local sparse-prefill 路由增加
`sequence_parallel_context_ != nullptr` 前置条件。现在它只会服务真正的 SP prefill；
compact decode 会进入原有按 token 动态 KV 的 C1/Mate MODEL1 路径。缺失 AOT 或 ABI 不支持时
仍保持原 fallback，不改变 eager 单 token 默认路径。

构建命令：

```bash
cmake --build build/cmake.linux-x86_64-cpython-310 -j8 --target xllm spawn_worker
```

### 修复后结果

| 实验 | 配置 | TTFT | TPOT | TGS | 正确性 |
|---|---|---:|---:|---:|---|
| `logs/mtp_diag_localprefill_guard_0727_1940/out_128.json` | k=1，DSA/compressor 消融 | 9290.405 ms | 54.898 ms | 18.216 | 与 eager 相同的正确前缀 `1..64` |
| `logs/mtp_diag_compactfix_default_0727_2000/out_128.json` | k=1，默认算子 | 9926.836 ms | 56.175 ms | 17.802 | 与 eager 相同的正确前缀 `1..64` |
| `logs/mtp_compactfix_strict_0727_2015/long_2500_1500.json` | k=1，2.5K+1.5K | 3102.921 ms | 97.865 ms | 10.218 | `1..750` 严格通过 |

严格长序列的 metrics 为 accepted=814、draft=814，即 k=1 接受率 100%。这证明 compact
correctness 已修复，但不是性能优化：C1、C4、C128/indexer 仍按 validation position
逐 token 调用 attention，单个服务 token 实际执行两套目标模型 attention，TPOT 比 eager
约 69 ms 明显更差。

### k=3 尝试及失败原因

`logs/mtp_k3_h8_compactfix_0727_2035` 在 H8 Mate DSA 下得到：

| 输出预算 | TTFT | TPOT | TGS | 输出前缀 |
|---:|---:|---:|---:|---|
| 128 | 9507.989 ms | 52.330 ms | 19.110 | 正确到 `1..64` |
| 256 | 636.933 ms | 51.324 ms | 19.484 | 正确到 `1..128` |

累计 accepted=194、draft=570，接受率只有约 34%。虽然热请求 TTFT 已降到 637 ms，低接受率
加上 q_len=4 的逐 token attention 使 TGS 仍低于 20，因此 k=3 不能作为默认优化。下一步必须
先按 SGLang 的 per-row device metadata 方式，给 Mate MODEL1 DSA 和 C1 paged attention 提供
每行动态 KV 长度，消除 compact verify 的 C1/C4/C128/indexer 逐 token host 调度，再重新评估
k=1/k=3；没有通过逐 token/logit 闸门时必须退回当前正确的 per-token route。

## 16.48 当前阶段结论（2026-07-27 20:15）

- correctness：MTP k=1 已在同一 2.5K prefill + 1.5K decode 口径严格通过 `1..750`；
- performance：MTP k=1 为 3102.921/97.865/10.218，远差于可信 eager 基线
  2093.592/69.037/14.485，不能启用为默认；
- k=3：热短序列约 51.3 ms TPOT、19.5 tok/s，但接受率约 34%，没有长序列性能价值；
- 下一个结构性工作项：batched dynamic-length DSA/C1、Graph-compatible EP/MoE 调度；不再投入
  FFI 字符串缓存等微优化。

## 16.49 完整 AOT 缓存、MegaMoE cold-long 与当前 H8 eager 基线（2026-07-27 20:20--21:45）

### 16.49.1 两套 Mate AOT 目录不能互换

本轮最初显式设置了：

```text
FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops
```

该目录只有 13 个 `.so`，虽然包含 H8 MODEL1、GEMM 和 HC AOT，但缺少当前 MegaMoE
`stage1_native_l1` 模块。8 个 rank 均在 `load_aot` 处回退，并打印：

```text
mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt512_topk6_h4096_ih2048_mps60_fm1.so: No such file
```

因此此前约 300 ms TPOT 的结果属于 per-expert correctness fallback，不能用于判断 DSA 或
MTP 回归。完整运行时目录是：

```text
/root/.cache/mate/0.2.4/mp31/cached_ops
```

其中有 20 个 `.so`，同时包含 mt32/mt512 MegaMoE、H8 MODEL1、GEMM 和 HC。本轮后续所有
有效实验都显式使用该完整目录。`workspace_fp8/mate` 仍作为源码参考，不能把其不完整 working
cache 当作已部署的运行时 artifact bundle。

### 16.49.2 冷启动首个 2.5K 请求的 MegaMoE hang

完整缓存、MTP k=1、H8 关闭的服务启动后，首个请求直接使用 2.5K prompt。prefill-SP 把每
rank 输入分为约 313 行；8 rank 都在首个 `fused pre-dispatch active tokens=32` 后停止推进，
GPU 利用率保持 100%，两分钟内没有 `first kernel epoch complete` 或客户端 token。该请求没有
精度和性能结果，属于首次 MegaMoE IPC/AOT epoch hang，而不是 decode DSA 失败。

历史成功服务在长请求前先跑 64-token prompt，每 rank 以 8 行完成首次 epoch。复现相同顺序
后，64+32 warmup 正确完成，随后 2.5K 请求不再 hang。当前约束是：正式 benchmark 前必须先
完成短 warmup；生产化仍需把首次 epoch 初始化移到受控 worker warmup，不能依赖用户先发短
请求。

### 16.49.3 MTP k=1 完整缓存复测

配置为完整 AOT、短 warmup、H8=0、compact batched DSA=0：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 2.5K+128 | 3190.594 | 99.661 | 10.034 | `1..64` 通过 |
| **2.5K+1.5K** | **3133.178** | **101.316** | **9.870** | **`1..750` 通过** |

证据位于 `logs/mtp_k1_h8off_fullcache_warm_0727_2040/`。这恢复并再次证明 compact MTP k=1
的长序列正确性，但性能显著差于 eager；MTP 不能作为当前达标路径。

### 16.49.4 mt512 prefill 实验失败并回退

为减少 313-row SP prefill 被切成约 10 个 mt32 collective，曾将 prefill chunk 临时改为
mt512，decode 仍使用 mt32。实验结果位于：

```text
logs/eager_prefill_mt512_0727_2115/
logs/eager_prefill_mt512_h8_0727_2120/
```

结果没有降低首次 2.5K TTFT（仍约 9.48--9.60 s，包含新形状/AOT warmup），且出现重复数字：

- H8=0：第 46 项期望 46，实际再次输出 45；
- H8=1：第一轮短门通过，但同服务第二轮在第 37 项重复 36。

热态 TTFT 可回落到约 2.54 s，但数值不稳定，不能接受。mt512 prefill 已回退为 mt32；该失败
说明减少 collective 数不能以破坏 MegaMoE rank/epoch 或 AOT 数值语义为代价。

### 16.49.5 当前可信 H8 eager 长基线

恢复 mt32 prefill，完整 AOT，Graph/MTP/schedule-overlap 均关闭，H8 MODEL1 开启；服务先跑
64+32 warmup，再跑 2.5K+128 和正式长门。完整结果：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold/warmup | 4168.980 | 42.008 | 23.805 | `1..16` 通过 |
| 2.5K+128 | 9560.489 | 71.530 | 13.980 | `1..64` 通过；首次 2.5K shape |
| **2.5K+1.5K hot** | **2654.681** | **68.242** | **14.654** | **`1..750` 全通过** |

证据位于 `logs/eager_batched_h8_0727_2140/`。该 eager 请求是 q_len=1，实验性的 compact
batched DSA 开关没有实际参与；结果只证明 H8 scalar MODEL1 当前长门正确。

与目标相比，当前仍差约 1.655 s TTFT、18.242 ms/token 和 10.346 tok/s。历史 layer/device
profile 已显示 attention 约 0.66--0.67 ms/layer、整模型 device work 约 45--48 ms/token，而
客户端 TPOT 约 68 ms；约 20 ms host/rank 调度空洞仍是 P0。后续优先普通 decode Graph 或
Graph-compatible EP/MegaMoE 分段，目标是消除 host gap；继续只压缩单个 metadata/index
kernel 不足以达到 TPOT<50 ms。

## 16.50 当前普通 Graph replay 复核（2026-07-27 22:00）

为排除动态 KV/SWA metadata、H8 MODEL1 和完整 AOT cache 更新后普通 Graph 已经恢复性能的
可能，本轮用当前同一 binary 重新 capture。配置为：

```text
ENABLE_GRAPH=1
ENABLE_GRAPH_VMM_POOL=0
MAX_TOKENS_FOR_GRAPH_MODE=4
XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1
XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA=0
FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.4/mp31/cached_ops
```

bucket 4/2/1 均完成 capture，custom allreduce 也正常启用；两次 64-token prompt、32-token
输出的结果均严格通过 `1..16`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| `short_64_32_run1.json` | 631.989 | 299.838 | 3.335 | `1..16` 通过 |
| `short_64_32_run2.json` | 582.699 | 299.586 | 3.338 | `1..16` 通过 |

完整日志位于 `logs/graph_current_h8_b4_0727_2200/`。当前结论不是 Graph 精度失败，而是 Graph
内包含的通信/ordering 路径使 replay 约 300 ms/token，远慢于 eager 短序列约 42 ms/token。
该结果与此前普通 Graph 约 302 ms、piecewise Graph 约 288 ms 的观察一致，说明问题不在 H8
动态长度 metadata 本身。piecewise 仍需每层跨越 Graph/eager 边界，不能消除 43 层调度开销。

因此普通 Graph 暂不继续做长序列测试，也不能设为默认路径。下一项 P0 改为修复 eager
schedule-overlap 的跨 rank sampled-token 同步：collective 必须位于所有 rank 都会执行的公共
step 边界，不能再放在仅 driver rank 进入的 sampler 分支。通过短序列逐 token 正确性门后，
再测其是否能覆盖约 20 ms 的 host/rank 空洞；失败时保留默认关闭并详细记录。

## 16.51 0726 只读证据核对与 H8 schedule-overlap 长门（2026-07-27 22:20--22:40）

### 16.51.1 `xllm-musa0726` 的 `TGS>18` 不是同口径长门

只读扫描 `/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa0726` 的所有 JSON 后，找到的
2.5K prefill + 1.5K decode 结果如下：

| 记录 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| `log_fp8_0726_long_2500_1500_baseline_0144` | 15062.983 | 99.654 | 10.035 | 通过 |
| `log_fp8_goal_20260726_exp002_mt512_aot` | 24548.822 | 99.282 | 10.072 | 通过 |
| `log_fp8_goal_20260726_exp007_h8_dsa` | 2618.165 | 69.233 | 14.444 | 通过 |
| `log_long_2500_1500_graph_b4096_0725` | 15159.060 | 496.641 | 2.014 | 通过 |

该参考树已有落盘证据中不存在同口径 `TGS>18`；大于 18 的数字来自短序列或极少 decode token，
不能与 1.5K decode 对比。参考树的 `worker_service.cpp` 与当前目标树没有可搬运的关键差异，
其 `worker_impl.cpp` 反而还保留旧 CPU placeholder index 路径。当前目标树 14.654 tok/s 的可信
eager 长门已略好于其 H8 长门。整个核对过程只读，没有修改 `xllm-musa0726`。

### 16.51.2 重新解释此前 H8 + overlap hang

16.44.3 的失败服务启动后直接发 2.5K 请求，恰好命中 16.49.2 已独立复现的 MegaMoE cold-long
首 epoch hang。它不能证明 H8 与 schedule-overlap 本身不兼容。本轮使用完整 AOT cache，先做
64+32 warmup，再进入长上下文：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 4582.294 | 50.098 | 19.961 | `1..16` 通过 |
| 64+32 hot | 581.852 | 40.103 | 24.936 | `1..16` 通过 |
| 2.5K+128 shape warmup | 7409.779 | 68.868 | 14.521 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2593.300** | **62.880** | **15.903** | **`1..750` 全通过** |

证据位于 `logs/schedule_overlap_h8_warm_0727_2230/`。与同 binary、H8 eager 关闭 overlap 的
2654.681/68.242/14.654 对比，schedule-overlap 将 TPOT 降低 **5.362 ms（7.9%）**、TGS 提高
8.5%，并保持长门精度；但 TTFT 只降低 61.381 ms，仍离 1 s 很远。

该结果推翻“overlap+H8 必然 hang”的旧判断，但没有达到默认启用门槛：TPOT 仍比目标高
12.880 ms，且生产首请求仍需受控短 warmup。下一步在同一 overlap 配置下做长上下文 layer/device
profile，区分剩余 62.9 ms 中 C4/C128 attention、MegaMoE/collective 与 host gap；只有重复长门
稳定且 cold-long 初始化被修复后，才考虑把 DeepSeek 默认 overlap 从 false 改为 true。

## 16.52 H8 overlap 的 layer/attention profile（2026-07-27 22:45--23:05）

在 16.51 的同一 H8 + schedule-overlap 配置上增加 device event profile，先做 64+32 warmup，
再以 2.5K+128 建立长上下文。为了避开事件初始化与 shape warmup，只统计 decode sample
40--95，并对 8 个 rank 求平均。证据位于：

```text
logs/schedule_overlap_h8_profile_0727_2245/
logs/attention42_overlap_h8_profile_0727_2255/
```

选定层的平均耗时如下（单位 ms/token/layer）：

| layer | layer total | attention | MoE |
|---:|---:|---:|---:|
| 2（C4） | 1.2053 | 0.7280 | 0.2475 |
| 3（C128） | 0.8928 | 0.4038 | 0.2242 |
| 42（C4） | 1.7196 | 1.1834 | 0.2717 |

layer 42 的 attention 进一步拆分为：

| 口径 | total | qkv | compressor | DSA/indexer | wo_a | wo_b local | wo_b reduce |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8-rank 平均 | 1.5585 | 0.2427 | 0.0019 | 0.5017 | 0.0322 | 0.0192 | 0.7608 |
| rank 0 | 1.5514 | 0.5190 | - | 0.9028 | - | - | 0.0423 |
| ranks 1--7 典型值 | - | 约 0.203 | - | 约 0.444 | - | - | 约 0.863 |

这不是 collective kernel 自身在 rank 0 上只需 0.04 ms、其他卡却需 0.86 ms，而是 rank 0
同时承担 HTTP/scheduler/driver 工作，进入每层 collective 较晚；其余 7 个 rank 在
`wo_b_reduce` event 中等待。attention 已成为被测层的主耗时，且到达 collective 的 rank
不平衡比 MegaMoE/Gate 更优先。

## 16.53 所有 rank 独立 worker 进程（2026-07-27 23:05--23:25）

### 16.53.1 改动

`xllm/core/distributed_runtime/dist_manager.cpp` 的 MUSA 本地 worker 创建逻辑原来只对
rank 1--7 使用 `spawn_worker`，rank 0 与 API server、scheduler 共进程。本轮将 MUSA 分支
改为所有本地 rank（包括 rank 0）均进入现有 spawn worker 链路；CUDA/其他厂商逻辑不变，
没有引入新环境变量。构建 `cmake --build build/cmake.linux-x86_64-cpython-310 -j8 --target xllm`
通过，日志确认 rank 0--7 均为独立 worker PID。

### 16.53.2 正确性和性能

配置仍为完整 AOT、H8 MODEL1、schedule-overlap 开、Graph/MTP 关、fused indexer state update
关。结果位于 `logs/all_spawn_overlap_h8_0727_2315/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5310.516 | 40.236 | 24.853 | `1..16` 通过 |
| 64+32 hot | 583.931 | 40.127 | 24.921 | `1..16` 通过 |
| 2.5K+128 shape warmup | 7303.891 | 60.858 | 16.432 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2529.144** | **57.903** | **17.270** | **`1..750` 全通过** |

相对旧 rank 0 拓扑的 62.880 ms，TPOT 降低 **4.977 ms（7.9%）**，证明 profile 对 rank 0
调度干扰的定位有效。TTFT 只降低约 64 ms，因此 prefill 仍是独立的大瓶颈。当前改动尚未提交，
需要补充 profile 和回归后再作为一个独立基础功能 commit。

## 16.54 全独立 worker 并不能修复普通 Graph（2026-07-27 23:30）

为验证此前约 300 ms/token 的 Graph 是否只是 rank 0 与 driver 共进程导致，在全独立 worker
binary 上再次 capture bucket 4/2/1。64+32 输出仍正确，但性能为：

| TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---:|---:|---:|---|
| 631.745 | 300.436 | 3.328 | `1..16` 通过 |

证据位于 `logs/all_spawn_graph_h8_b4_0727_2330/`。因此 Graph 慢不是 rank 0 进程隔离问题，
更可能是 Graph 内通信/ordering 或被 capture 的同步路径；普通 Graph 继续保持关闭。

## 16.55 fused indexer 压缩状态更新长门（2026-07-27 23:45--00:00）

在 16.53 的全独立 worker + overlap 基础上打开已有实验开关
`XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE=1`，其余保持一致。该开关把 C4 decode 的
indexer 压缩/state update 从 Torch composite 小算子链改为已有 MUSA fused kernel；任何不满足
dtype/shape/cache 条件的情况仍回退原路径。结果位于
`logs/all_spawn_overlap_indexer_compress_0727_2345/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5124.606 | 38.891 | 25.713 | `1..16` 通过 |
| 64+32 hot | 619.178 | 39.195 | 25.514 | `1..16` 通过 |
| 2.5K+128 shape warmup | 7280.409 | 58.881 | 16.983 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2561.390** | **56.329** | **17.753** | **`1..750` 全通过** |

服务端同一严格请求记录为 TTFT 约 2119 ms、TPOT 56.5 ms；本文目标和横向对比继续采用客户端
统一流式脚本的 2561.390/56.329/17.753。相对 16.53，TPOT 再降低 **1.574 ms**，TGS 从
17.270 提升到 17.753，但 TTFT 在运行噪声内略退化 32 ms。该配置是截至本节的最佳严格正确
长门，但仍未达到 TTFT<1 s、TPOT<50 ms；更重要的是 TGS>25 实际要求 TPOT<40 ms，当前还差
约 16.3 ms。该开关在 needle/重复长门完成前不改成默认开启。

## 16.56 SGLang/Mate FlashMLA 与 attention-TP 通信审计（2026-07-28 00:00）

对只读参考树的调用链核查后，修正两个可能误导后续工作的假设：

1. 当前容器没有安装可直接导入的 `sgl_kernel.flashmla_ops`。参考 SGLang 的 DeepSeek-V4
   backend 虽写为 `import flash_mla`，但 MUSA 工作区配套的
   `mate/wrappers/FlashMLA/flash_mla/flash_mla_interface.py` 会把同一 API 转发给
   `mate.flashmla.flash_mla_with_kvcache`，稀疏 FP8 decode 最终仍进入 Mate TileLang
   `flashmla_sparse_decode`。xLLM 当前 H8 MODEL1 AOT 与其属于同一内核家族，不能靠简单换一个
   Python 模块消除差距；真正要比较的是 scheduler metadata 生命周期、cache/index layout、
   AOT ABI 调用开销和每层 host 调度。
2. SGLang `DeepseekV4.MQALayer` 的 `wo_b` 同样构造为
   `RowParallelLinear(..., reduce_results=attn_tp_size > 1)`，forward 每层都会调用 attention-TP
   group all-reduce。此前从 trace 摘要中推断“SGLang decode 只做一次 all-reduce”不成立；trace
   很可能只归类/标出了一种 custom-AR 调用。xLLM 的关键问题是各 rank 到达 collective 不齐，
   不是可以直接删除每层 `wo_b` reduce。

下一步在全独立 worker + fused indexer 配置上重做 layer/attention profile，量化 rank 0 隔离后
`wo_b_reduce`、DSA/indexer 和 host gap 的新占比；随后优先复用 SGLang 请求级 C0/C4/C128
scheduler metadata，并以 standalone A/B 确认是否减少每层 host/AOT 开销。所有新路径继续保持
显式 capability gate 和正确性 fallback。

## 16.57 H8 MODEL1 standalone 内核验收（2026-07-28 00:10--00:25）

使用仓库现有 `tools/mate_dsa_ops/smoke_mate_model1_dsa.py`，在单卡上直接加载与模型一致的
`dsa_model1_h8_topk512_extra128_bs128.so`，固定 batch=1、H=8、main TopK=512、SWA=128，
完成 Torch 参考对拍和 1000 次 device benchmark：

```text
MATE_MODEL1_DSA_SMOKE_PASS max_abs=0.000061
MATE_MODEL1_DSA_BENCH fused_ms=0.022580 reference_ms=0.182778 speedup=8.095x
```

第一次直接运行失败于容器里损坏的 editable TVM-FFI Python 安装：其 finder 将
`tvm_ffi/__init__.py` 绝对指向不存在的 `/workspace/tvm-ffi/python`，报
`FileNotFoundError`。这不是 AOT 或数值失败。为不改系统环境，本次只在 `/tmp` 解开公开的
同 ABI 0.1.9 wheel，使用 `python -S` 跳过坏的 `.pth`，Python API 从临时目录加载，模型运行时
继续使用当前 MUSA/TileLang 库和已有 AOT；随后测试通过。该临时方法仅服务 standalone 诊断，
没有加入启动依赖，也没有修改参考树。

结论很明确：模型内 C4 layer 42 的 `attention_ms` 约 0.6--1.2 ms，而包含 Python/TVM-FFI
调度的纯 H8 AOT 仅约 **0.0226 ms**。因此当前大头不是 MODEL1 数学 kernel，而是 indexer、
physical-index/cache state、跨 rank 到达差异、输出 projection/reduce 及模型级小算子/调度。
继续改 DSA TileLang schedule 本身最多只能回收几十微秒；下一轮 profile 必须在模型层把
`attention_ms` 再拆成 indexer TopK、物理索引、AOT、state persist 和 rank wait。

## 16.58 全独立 worker 配置的 layer 42 attention 细分（2026-07-28 00:35--01:10）

为避免此前宽粒度 `attention_ms` 把 indexer、cache metadata、Mate AOT 和状态持久化混在一起，
在 `deepseek_v4_attention.cpp` 中补充了仅由现有 decode profile 选择器触发的 device event：

```text
XLLM_DSV4_MUSA_PROFILE_DECODE=1
XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER=42
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=96
```

默认服务不设置这些变量时不创建/记录 profile 样本；因此诊断同步不会进入正常性能路径。
统计 2.5K 上下文 decode sample 40--95、8 个 rank 共 448 条记录，证据位于：

```text
logs/attention_detail_layer42_0728_0045/
logs/attention_detail_split_layer42_0728_0105/
```

两轮细分结果如下（单位均为 ms/token/layer，8-rank 平均）：

| 口径 | attention detail total | indexer prepare | cache commit | Mate H8 wrapper | post attention | state persist |
|---|---:|---:|---:|---:|---:|---:|
| 第一轮 | 0.486365 | 0.376910 | 0.002586 | 0.084490 | 0.000756 | 0.021623 |

第二轮继续把 `indexer prepare` 拆为压缩状态链和 query/TopK：

| total | compress/state | query + weights + TopK | cache commit | Mate H8 wrapper | post attention | state persist |
|---:|---:|---:|---:|---:|---:|---:|
| **0.483074** | **0.172571** | **0.205224** | 0.002444 | 0.080095 | 0.000803 | 0.021938 |

第一轮 detail total 0.4864 ms 与宽粒度 attention event 0.4882 ms 几乎相等，证明边界覆盖完整；
它不是只测到某个异步 launch 的 host 时间。`qkv_cache_ms` 另为约 0.2325 ms，`wo_b_reduce`
约 0.5061 ms，因此 layer 42 主要剩余项已经是：C4 主/indexer compressor 与 state 更新、
indexer 两个投影和变换、以及 rank 对齐后的输出 all-reduce。

## 16.59 fused indexer TopK 独立性能验收（2026-07-28 01:15）

运行仓库现有 `DeepseekV4CacheOpsTest.IndexerPagedScoreTopkPerformanceAB`。第一次启动因动态链接器
找不到 `libtvm_ffi.so` 失败；给独立 gtest 显式增加当前 Python 包的
`tvm_ffi/lib`、Torch、Torch-MUSA、MUSA 路径后通过。这是测试二进制的 backend/动态库初始化
问题，不是算子报错。kv_len=1024、TopK=512 的 device benchmark 为：

```text
legacy_ms=0.644668
warp_air_ms=0.155551
warp_radix_ms=0.081108
fused_radix_ms=0.061791
fused_radix_speedup=10.433x
```

完整命令为：

```bash
env MUSA_VISIBLE_DEVICES=0 XLLM_DSV4_RUN_INDEXER_BENCHMARK=1 \
  LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH:-} \
  LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:$PWD/local/libmusa_backend_init.so \
  build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
  --gtest_filter='DeepseekV4CacheOpsTest.IndexerPagedScoreTopkPerformanceAB'
```

模型 profile 中 `query + weights + TopK` 为 0.2052 ms，而 fused score+TopK 本身仅 0.0618 ms；
约 0.14 ms 位于 `indexer_wq_b`、`weights_proj`、RoPE、Hadamard、INT8 roundtrip 和临时 tensor。
因此不能通过继续替换 TopK 内核获得目标所需的 16 ms/token，而应减少它前面的投影/变换和
43 层调度成本。

## 16.60 SGLang 式 indexer query/weights 双流实验失败并撤销（2026-07-28 01:25--01:50）

### 16.60.1 接入方法与 fallback

参考只读 SGLang
`python/sglang/srt/layers/attention/dsv4/indexer.py` 的 `C4Indexer.compute_q` 和
`_forward_prepare_multi_stream`，曾在 xLLM eager decode 的 `build_indexer_topk` 中：

1. 在当前 stream 记录输入就绪 event；
2. 一个 MUSA pool stream 执行 `indexer_wq_b + RoPE + Hadamard + INT8`；
3. 第二个 MUSA pool stream 执行 `indexer_weights_proj + FP32 scale`；
4. 当前 stream 等待两个完成 event 后调用已有 fused paged TopK；
5. 仅 `q_tokens==1`、fused TopK、非 CPU、非 Graph 时启用；prefill、Graph 或能力不满足时保留
   原串行路径。

没有增加新环境变量；构建通过，8 个 rank 均打印实际进入双流路径。短序列两轮都正确：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5487.918 | 39.143 | 25.547 | `1..16` 通过 |
| 64+32 hot | 606.592 | 39.183 | 25.521 | `1..16` 通过 |

### 16.60.2 严格长门结果和失败原因

证据位于 `logs/indexer_projection_overlap_0728_0140/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 2.5K+128 shape warmup | 7336.841 | 70.551 | 14.174 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2681.872** | **67.430** | **14.830** | **`1..750` 全通过** |

相对 16.55 的同口径可信基线 2561.390/56.329/17.753，TPOT 反而增加 **11.101 ms
（19.7%）**，TGS 下降 16.5%。原因不是精度或 event 缺依赖，而是这两个投影在单 token 下
工作量太小，两个额外 stream 的 guard、event record/wait 和跨流调度成本超过可重叠的约
0.14 ms/layer；8 rank、43 层又将这类调度扰动放大。SGLang 的多流收益依赖 compressor、query、
weights 三条更完整的并行准备链及其 runtime 调度，不能只截取两个投影机械移植。

该实验代码已全部撤销并重新构建成功，未进入默认路径；profile 设施与此前已验证有效的
all-spawn、fused indexer state update 代码保留。后续若再做多流，只允许以“compressor 与完整
indexer preparation 并行”的模型级方案重新提出，并先用 layer event 证明每层净收益，再进入
2.5K+1.5K 长门。

## 16.61 8 卡 custom all-reduce 独立性能与 Graph replay 对拍（2026-07-28 01:55--02:20）

为判断模型中每层约 0.5 ms 的 `wo_b_reduce` 是通信 kernel 本身慢，还是 rank 到达不齐，使用
仓库现有 custom all-reduce Python binding 在 8 卡上对 BF16 张量做 eager/MCCL A/B。第一次
运行在加载扩展时失败：动态链接器找不到 Torch-MUSA 的 `lib_ext_musa_kernels.so`。显式加入
下列正式运行库路径后测试通过；该失败属于独立测试进程的动态库初始化，不是 custom-AR ABI
或数值错误：

```bash
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
```

每个 size 均先对拍 MCCL reference，再用 device event 计时：

| BF16 numel | custom AR us | MCCL us | 加速比 |
|---:|---:|---:|---:|
| 4096 | 23.894 | 82.444 | 3.45x |
| 8192 | 22.499 | 75.447 | 3.35x |
| 65536 | 24.084 | 86.445 | 3.59x |

`wo_b` 每 rank 的实际输出为 4096 个 BF16，因此 standalone custom AR 仅约 **0.024 ms**；模型
profile 的约 0.5 ms 主要是各 rank 上游计算到达 collective 的时间差，不能靠继续改 ring kernel
本身回收。

随后验证 Graph replay。当前 vLLM-derived backend 在 4096 BF16 上：eager 22.051 us、MCCL
75.659 us；无论使用 Graph 注册 staging buffer，还是直接把输入地址注册为 IPC buffer，Graph
replay 都约 **317.4 us**，且动态输入多轮对拍正确。为排除 backend 实现差异，再只在 `/tmp`
构建 SGLang-derived backend（未修改只读参考树，也未替换仓库正式库）：

```bash
BUILD_DIR=/tmp/xllm_custom_ar_sglang \
OUT_SO=/tmp/libxllm_custom_ar_sglang.so \
CUSTOM_AR_BACKEND=sglang \
bash third_party/custom-all_reduce/build_custom_ar.sh
```

SGLang-derived 结果为 eager 21.804 us、Graph staging 319.108 us、Graph direct 310.816 us，
数值均正确。两种 backend 的 Graph 结果一致，说明约 14 倍的 replay 退化来自 8 个独立 rank 的
Graph replay/launch 对齐与同步，而不是 staging copy，也不是 custom-AR kernel 来源。普通 eager
继续使用现有 backend；Graph 不切换 backend，后续只能在模型级用单一协调 replay、通信移出
Graph 或更大粒度 piecewise graph 解决。

## 16.62 CPU 线程数与 custom-AR 原地输出实验（2026-07-28 02:20--03:05）

### 16.62.1 OMP/MKL/OpenBLAS 单线程

启动父进程默认显示 PyTorch intra-op/inter-op 都为 64，因而曾怀疑 8 rank 的 host 线程争用。
但 worker 初始化日志已明确打印 `restored ATen threads=1`，模型进程实际早已限制为单线程。
仍以最佳配置额外设置 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、
`OPENBLAS_NUM_THREADS=1` 做严格 A/B，证据位于 `logs/omp1_allspawn_indexer_0728_0220/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 hot | 582.202 | 40.096 | 24.940 | `1..16` 通过 |
| 2.5K+128 warmup | 7334.007 | 58.894 | 16.980 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2560.275** | **56.481** | **17.705** | **`1..750` 全通过** |

与基线 2561.390/56.329/17.753 等价，TPOT 反而有 0.152 ms 的噪声级上升。因此不增加这些
环境变量；真正需要减少的是每层 launch/依赖及 rank 到达差，而不是重复限制已为 1 的线程池。

### 16.62.2 custom-AR 原地输出

为排除 `torch::empty_like(input)` 的分配和额外输出 buffer 开销，实验性把 custom-AR 输出改为
复用输入 tensor。standalone 已验证该 backend 支持同地址 input/output，构建及 8 卡短序列也都
正确：64+32 两轮 TPOT 39.898/39.832 ms；64+128 三轮 TPOT 52.096/52.064/53.851 ms。最佳
基线短序列 TPOT 为 39.195 ms，因此原地输出没有收益，且会缩窄调用方 alias/lifetime 约束。
该代码已撤销并重新构建，默认仍返回独立输出 tensor。

## 16.63 43 层全量 eager decode profile 与新优先级（2026-07-28 03:05--03:40）

在 all-spawn + schedule-overlap + H8 + fused indexer state 的可信 eager 配置上，打开非默认
device-event profile，统计 2.5K 上下文、decode sample 40--95。日志位于
`logs/all_layers_long_profile_0728_0330/server.log`，共 56 samples × 43 layers × 8 ranks =
19,264 条完整记录。profile event 本身使该诊断请求变为 TTFT 7231.966 ms、TPOT 61.805 ms，
所以请求性能不作为新基线；下面只使用同一组 event 的相对构成。

43 层按 rank/sample 平均后的 device-event 累计为：

| 阶段 | ms/token | 占 layer total |
|---|---:|---:|
| attention prep | 4.192715 | 7.30% |
| **attention** | **32.557960** | **56.72%** |
| FFN prep | 4.671499 | 8.14% |
| gate | 2.426416 | 4.23% |
| **MoE** | **13.177816** | **22.96%** |
| FFN post | 0.370287 | 0.65% |
| **总计** | **57.396692** | **100%** |

按 C0/C4/C128 层型继续拆分：

| 层型 | 层数 | total ms | attention ms | MoE ms |
|---|---:|---:|---:|---:|
| C0 | 2 | 3.6016 | 2.5702 | 0.4628 |
| **C4** | **21** | **31.6377** | **20.4843** | 5.6327 |
| C128 | 20 | 22.1574 | 9.5034 | 7.0823 |

8 个 device 的 43 层累计 total 都在 57.19--57.46 ms，说明本轮不是某一张异常慢卡污染均值。
该结果改变后续优先级：要把 TPOT 从可信基线 56.329 ms 降到 TGS>25 所需的 **<40 ms**，
需要至少回收约 16.3 ms；MoE 全部也只有 13.18 ms，单做 MoE 不可能达标。第一优先级改为
C4 attention（20.48 ms），重点是 compressor/indexer preparation、输出投影前的 rank 到达差和
可合并的小算子；第二优先级才是 MoE/EP；C128 attention 排第三。所有候选仍先做 standalone
ABI/精度/性能验收，再进 64+32 短门，只有短门有净收益才运行严格 2.5K+1.5K。

## 16.64 SGLang C4 RoPE+Hadamard 迁移（2026-07-28 03:45--04:45）

### 16.64.1 donor 审计与独立验收

全层 profile 后继续审计只读 SGLang：其 `C4Indexer.compute_q` 在 MUSA 上可调用
`_try_tilelang_rope_hadamard_inplace_musa`，把 query 最后 64 维的 interleaved RoPE 与完整
128 维 normalized Hadamard 合并为一个 TileLang kernel。xLLM 此前先调用 partial-RoPE kernel，
再把 BF16 query 转 FP32，以预生成 128×128 Hadamard 矩阵执行 `torch::matmul`，最后再转回
BF16，存在额外 allocation、转换和 GEMM launch。

先直接在单卡运行 donor kernel，生产形状为 `[1,64,128]` BF16、position INT32。实验遇到并
保留了两个初始化失败记录：

1. 使用临时 TileLang 0.1.8 wheel 时，SGLang 新代码引用其没有的
   `PassConfigKey.TL_ENABLE_MUSA_BURST`，报 `AttributeError`；改用容器正式
   `tilelang_musa 0.1.9+musa.1.git28c0ed73`。
2. 正式 wheel 的 auto target 因容器同时存在 CUDA toolchain，优先选择 CUDA，编译时报
   `Cannot find global function target.build.tilelang_cuda`。在 standalone 编译作用域显式使用
   `tilelang.tvm.target.Target("musa")` 后解决；没有为模型启动增加环境变量。

最终独立对拍与 device benchmark：

```text
CORRECT max_abs=0.015625 mean_abs=0.000949358 allclose=true
BENCH fused_us=28.843760 composite_us=192.214071 speedup=6.664x
```

### 16.64.2 xLLM 接入、fallback 与构建

没有把 Python/TileLang JIT 带进服务进程，而是将 donor 的 16-lane shuffle 算法移植为 MUSA
原生 kernel：

- `xllm/core/kernels/musa/deepseek_v4_rope_hadamard.cu`：每个 query head 用 16 个线程，每线程
  处理连续 8 个元素；先对后 64 维做 FP32 RoPE，再做 thread-local H8 和四级 lane shuffle，
  归一化后一次写回 BF16；
- `musa_ops_api.h` 暴露 capability-returning 的 in-place API；
- MUSA/CUDA-mapped 两套 CMake source list 都只引用 `musa/` 下实现；
- `DSAttentionImpl::build_indexer_topk` 在 query 投影后尝试 fused API，命中时跳过原
  partial-RoPE + FP32 matmul；未命中时完整回退原路径。

严格 gate 是：MUSA、3D contiguous、BF16 query/cos/sin、query head dim=128、RoPE dim=64、
同设备、cos/sin 为 `[tokens, >=64]` 且 token 数一致。prefill、decode 都可在符合形状时使用；
其他 dtype/layout/backend 不改变行为。没有新增开关或环境变量。临时一次性 trace 确认 8 rank
均实际命中（decode `[1,64,128]`，prefill 每 rank 约 `[313,64,128]`）后已删除，正常路径不留
日志原子操作。`xllm` 与 `spawn_worker` 全量构建通过。

### 16.64.3 模型级 profile 与严格长门

layer 42、2.5K 上下文、sample 40--95、8 rank 共 448 条细分 event：

| 指标 | 原路径 ms | fused ms | 改善 |
|---|---:|---:|---:|
| query + weights + TopK | 0.205224 | 0.173260 | -0.031964 |
| attention detail total | 0.483074 | 0.467070 | -0.016004 |

standalone 约 0.163 ms 的算子差异在模型内只转化为约 0.032 ms/layer，因为计时区间还包含
`weights_proj`、INT8 roundtrip、paged score/TopK 和依赖等待；但 21 个 C4 层累计仍有可测收益。
证据位于 `logs/rope_hadamard_profile_0728_0420/`。

无 profile 的最终结果位于 `logs/rope_hadamard_strict_0728_0440/`：

| 样本 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5442.509 | 40.333 | 24.793 | `1..16` 通过 |
| 2.5K+128 warmup | 7298.489 | 59.274 | 16.871 | `1..64` 通过 |
| **2.5K+1.5K hot** | **2619.053** | **55.133** | **18.138** | **`1..750` 全通过** |

相对上一可信严格基线 2561.390/56.329/17.753，TPOT 降低 **1.196 ms（2.12%）**，TGS
提升 **2.17%**；TTFT 增加 57.7 ms，属于现有 prefill 抖动且没有显示回归到 7 s cold/warm
区间。该实现有明确 capability fallback、严格计数正确且长 decode 有净收益，因此保留为当前
最佳 eager 路径。新可信严格基线更新为 **TTFT 2619.053 ms、TPOT 55.133 ms、TGS 18.138**；
距离目标仍有 TTFT 1619 ms、TPOT 5.133 ms，而 TGS>25 实际还需 TPOT 再降低约 15.1 ms。

## 16.65 当前版本全层 prefill profile 冷启动 hang（2026-07-28 04:55--05:05）

为更新 TTFT 热点分布，以 8 个独立 rank、SP8、eager、H8、fused indexer 与上述 fused
RoPE+Hadamard 最佳配置启动服务，并打开：

```bash
XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL=1 \
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=2
```

日志位于 `logs/prefill_all_layers_0728_0455/server.log`。首条 2.5K prefill 请求在 layer 0 完成
local padded attention、gate，并为 8 rank 初始化 MegaMoE symmetric buffer/native FP8 weights；
最后一组日志均停在 `fused pre-dispatch active tokens=32`，超过 4 分钟没有输出任何 token，也
没有进入后续 layer。客户端一直阻塞在 chunked HTTP response，人工中止后服务因正在执行的
MUSA collective 以 abort 退出。该请求不产生性能或精度结论。

实验期间还误并发提交了两条请求；`MAX_CONCURRENT_REQUESTS=1` 使它们立即返回无 content，
没有第二个 worker batch，但这一变量使本次不能单独归因于 profile event。保守结论是“冷启动
首个 prefill + 全 43 层 event 注册 + MegaMoE 首次通信初始化”组合存在 hang 风险。后续不再
用该方式采样，改成：先以无 profile 服务做完整预热；若需 device-event，则新服务只选择少量
代表层（C0/C4/C128）并严格串行请求。服务已完整清理，70 GiB/card 的 8 卡占卡程序重新进入
READY 状态。

## 16.66 热态全层 prefill profile 与连续分片失衡根因（2026-07-28 05:15--05:45）

### 16.66.1 纠正 16.65 的 hang 归因

沿用完全相同的全层异步 event，但严格串行执行 `64+32 -> 2.5K+4 -> 2.5K+4` 后，请求均
正确完成。因此 16.65 不能归因于 profiler；直接触发条件是已知的“冷服务第一条请求就是
2.5K long prefill”，MegaMoE 的 AOT/IPC/symmetric-buffer 首次初始化在该顺序下会 hang。
64-token 请求先完成初始化后，2.5K 首 shape 与热态都可运行。证据目录为
`logs/prefill_all_layers_warm_0728_0515/`。

为了取得真正的热态样本，第二次以 `PROFILE_DECODE_STEPS=3` 启动，严格串行执行
`64+32 -> 2.5K+4 cold-shape -> 2.5K+4 hot-record -> 2.5K+4 emit`。四条请求全部通过计数；
后三条 TTFT 分别为 7258.974、2628.278、2510.015 ms。日志与 JSON 位于
`logs/prefill_hot_all_layers_0728_0530/`，热态 sample=2 恰好有 43 layers x 8 ranks = 344
条记录。

### 16.66.2 热态 device-event 结果

每个 rank 的 43 层 total 都在 **2172.5--2173.6 ms**，而客户端热态 TTFT 为
2.51--2.63 s，说明主要时间仍在设备执行与跨 rank 等待，不是 tokenizer/HTTP 的纯 host
空洞。按 rank 累加后，阶段归属差异非常大：例如 device 5 把 1316.8 ms 记在 Gate，device 7
把 909.6 ms 记在 FFN prepare；但每卡总时间几乎相同。这表明异步工作与 collective 等待会
在不同 rank 的下一个 event 边界落账，不能把 Gate 的 rank 均值误判为 Mate GEMM 本体。

更关键的是，对每一层分别取 8 rank 的阶段最小值再累加：attention 236.604 ms、FFN prepare
16.735 ms、Gate 36.805 ms、MoE 246.223 ms，四段合计仅 **536.367 ms**；加上固定 prepare/post
也约 554 ms。相对实际 2173 ms，约 1.6 s 是 rank 到达失衡后在 attention/MoE collective 周围
等待，而不是这些算子的必要计算量。

### 16.66.3 与 SGLang 的结构差异

xLLM 的 `deepseek_v4_sp_context.h` 当前按 rank 连续切分 token：2.5K 时 rank 0 处理位置
0..312，rank 7 处理 2191..2499。causal attention 的后段 query 可见 KV 更长，导致不同 rank
工作量天然失衡，先完成的 rank 随后在 Gate/MegaMoE collective 等待。

只读 SGLang 参考的 `prepare_context_parallel_metadata` 明确针对这一问题使用 zigzag CP：先把
序列切成 `2 * cp_size` 段，再让 rank r 同时处理第 r 段和倒数第 r 段；attention 对两段分别
使用自己的 absolute KV/query length，all-gather 后按 reverse index 恢复自然 token 顺序。
其源码注释也明确说明普通按 rank 顺序切片会导致 causal attention 负载不均衡。

因此 TTFT 下一优先级从继续微调 Gate/HC 单 kernel 改为迁移同等 zigzag prefill SP：MUSA-only
context 保存两段 offset/length；hidden/token/RoPE 按两段拼接；KV/compressor/output all-gather
后恢复自然顺序；C1/C4/C128 local prefill attention 和 C4 indexer 对两段分别传真实
`q_abs_start`。任何形状或单请求前提不满足时仍回到非 SP 原路径。短门与 2.5K 计数正确后，
再以相同 profile 验证 8 rank 到达差和 TTFT 是否收敛。

## 16.67 zigzag SP 实验无收益并撤回（2026-07-28 05:45--06:10）

按 16.66 的初步判断实现了 MUSA-only zigzag SP 原型：每 rank 取 `2*EP` 分段中的一段首部
和对称尾部；hidden/token/RoPE 使用相同局部顺序；KV、compressor projection 和最终 hidden
在 all-gather 后恢复自然顺序；C4 indexer 及 C1/C4/C128 local prefill attention 分两次调用并
传各段真实 `q_abs_start`。构建成功，日志确认 64-token 时 rank 0 为 `[0+4,60+4]`、rank 7
为 `[28+4,32+4]`，没有只改 metadata 而未命中的假阳性。

模型级结果位于 `logs/zigzag_sp_short_0728_0600/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5570.290 | 39.755 | 25.154 | `1..16` 通过 |
| 2.5K+64 first shape | 7321.525 | 60.128 | 16.631 | `1..32` 通过 |
| 2.5K+4 hot A | 2596.956 | 80.101 | 12.484 | `1 2` 通过 |
| 2.5K+4 hot B | 2700.966 | 70.754 | 14.134 | `1 2` 通过 |

热态 TTFT 不仅没有从连续 SP 的约 2.51--2.63 s 降低，反而处于 2.60--2.70 s；因此该实现
虽正确，仍是无收益复杂度，已从源码完整撤回并恢复连续 SP，等待重编。

进一步核对 SGLang 实测启动命令，真正使用的是
`--nsa-prefill-cp-mode round-robin-split`，而不是 zigzag。其 token 按
`token_idx % cp_size` 分配，并由 FlashMLA sparse-prefill 接收每个 query 的
`seq_lens_casual`；这使同一个 kernel 能正确处理非连续 absolute position。xLLM 当前 Mate
local-prefill ABI 只有一个标量 `q_abs_start`，拆成两个连续段仍需两次 AOT launch，而且 kernel
并未显示出按 causal 可见长度缩短扫描量的收益。这解释了 profile 中“逐段最小值”不能直接
外推为 zigzag 加速，也纠正了 16.66 的迁移方案。

下一条有效路径必须是整体迁移 SGLang round-robin metadata + FlashMLA sparse-prefill ABI，
或先在 standalone 中证明该 AOT 对 2.5K/EP8 真实形状相对当前 Mate local kernel 有明显收益；
不能再只改 token 排列。
## 16.68 round-robin pack8 sparse-prefill 独立验收（2026-07-27 23:58--2026-07-28 00:08）

### 16.68.1 动机与 ABI 审计

16.66 的热 prefill profile 中，各 rank 的 attention/gate/MoE event 归因差异很大；最初曾据此
怀疑连续 token shard 引起因果负载不均。16.67 已证明简单 zigzag shard 不降低 TTFT，并确认
SGLang 的真实配置是 `round-robin-split`，且其 FlashMLA sparse-prefill 接收逐 query 的可见 KV
长度与稀疏索引。当前 xLLM 的 `dsa_model1_local_prefill_h64_extra` bridge 只有标量
`q_abs_start`，不能直接表达 round-robin 的非连续绝对位置。

进一步审计 workspace_fp8/Mate 的
`sparse_mla_model1_fwd_pack.py` 后发现，`has_row_mask=true` AOT 可为一个 pack 的每个候选 KV
提供 8-bit query 可见性。因此理论上可将本 rank 的 H8 round-robin query 每 8 个打包为一个
H64 block：2.5K/EP8 时从当前 `313 x 64` padded head-query 降为 `40 x 64`，避免约 8 倍
padding FLOPs。该能力只对候选 union 不超过编译 TopK=512 的 C128 路径成立；C4 每个 query
有独立 TopK512，8 个 query 的 union 可能远超 512，不能无损复用此 AOT。

### 16.68.2 构建失败、修复与连续因果验收

首次构建未进入 kernel 编译：系统 `tvm_ffi` 是损坏的 editable 安装，绝对指向已删除的
`/workspace/tvm-ffi/python`，报 `FileNotFoundError`。这不是算子编译或数值错误。与 16.57
一致，使用 `/tmp/tvmffi_py_wheel_0723` 中同 ABI 0.1.9 wheel、`python -S` 跳过坏 `.pth`，并
显式加入 workspace_fp8/Mate 和系统 site-packages 后，约 12 秒成功生成：

```text
/root/.cache/mate/0.2.4/mp31/cached_ops/
  dsa_model1_prefill_h8_topk512_pack8_mask/
  dsa_model1_prefill_h8_topk512_pack8_mask.so
```

先用仓库既有 `smoke_mate_model1_prefill.py` 在单卡做 2504-token 连续因果 C128 对拍：

```text
MATE_MODEL1_PREFILL_COMPARE output_abs=0.007548 first_bad_token=-1
MATE_MODEL1_PREFILL_SMOKE_PASS heads=8 seq=2504 padded=2504
  output_abs=0.007548 max_logit_abs=0.000005 lse_abs=0.000001
MATE_MODEL1_PREFILL_BENCH fused_ms=0.186 fallback_ms=7.418 speedup=39.939
```

说明 row-mask AOT 本身在全长连续因果语义下正确且明显快于 Torch composite。

### 16.68.3 round-robin 对拍工具与加载器失败

新增 `tools/mate_dsa_ops/smoke_mate_model1_round_robin_c128.py`，固定
`query_position = rank + local_row * world_size`，构造每个 pack 的 compressed+SWA candidate
union 和逐候选 row mask，并与 Torch C128+SWA reference 对拍；同一随机种子还可单独运行当前
H64 local AOT。

第一版试图在同一 Python 进程同时加载 pack8 与 H64 两个 TileLang AOT，进程在 kernel 调用前
abort：

```text
Global Function `ffi.GetRegisteredTypeKeys` is already registered
```

原因是两个 AOT 都导出 TVM-FFI global registry，重复 `dlopen` 会重复注册 built-in；这不是
kernel hang 或精度错误。工具改为 `--mode pack8|h64`，每个进程只加载一个 AOT，并按已验证
的 `mate -> tilelang -> torch_musa -> tvm_ffi -> libtvm.so -> AOT` 顺序初始化，问题消失。

### 16.68.4 2.5K/EP8 独立 A/B 结果与决策

单卡、global seq=2500、world=8、rank=0、local query=313、200 次计时结果：

```text
MATE_MODEL1_ROUND_ROBIN_C128_PASS mode=pack8 local=313 padded=320 packs=40
  max_abs=0.000485
MATE_MODEL1_ROUND_ROBIN_C128_BENCH mode=pack8 elapsed_ms=0.064798

MATE_MODEL1_ROUND_ROBIN_C128_PASS mode=h64 local=313 padded=320 packs=40
  max_abs=0.000485
MATE_MODEL1_ROUND_ROBIN_C128_BENCH mode=h64 elapsed_ms=0.077866
```

pack8 只比当前 H64 AOT 快 `1.202x`，每个 C128 layer 绝对节省约 `0.0131 ms`；模型 20 个
C128 layer 的纯 kernel 上限仅约 `0.26 ms`。因此 8 倍 padding FLOPs 没有转化为同量级设备
时间，当前 H64 persistent AOT 已把该小 workload 隐藏得很好。相对于约 2.6 s TTFT，这条路径
不是关键瓶颈；而模型级 round-robin 还需改 RoPE position、cache scatter、C4 per-query TopK、
output token layout 和 metadata，风险远大于收益。

结论：保留 `_mask` AOT 和 standalone 工具作为后续能力证明，但本轮不把 round-robin/pack8
设为模型路径，也不改默认/fallback。下一步回到热 prefill 的同步临界路径 profile，避免再用
跨 stream event 的阶段最小值推断可消除的 rank imbalance。

## 16.69 prefill 同步归因纠错与 Mate mHC AOT 独立实测（2026-07-28 00:25--00:25）

### 16.69.1 全层同步阶段实验

为解释热态约 2.6 s TTFT，在现有 layer event 外临时打开
`XLLM_DSV4_MUSA_SYNC_LAYER_STAGES=after_attention,after_gate,after_moe`，按
`64+32 -> 2.5K+4 cold-shape -> 2.5K+4 record -> 2.5K+4 emit` 串行运行。日志位于
`logs/prefill_sync_stages_0728_0025/server.log`。热 sample=2 的 43 层、8 rank 汇总均值为：

| 阶段 | 43 层累计 ms/rank |
|---|---:|
| attention | 242.3 |
| FFN prepare | 1389.5 |
| gate | 69.6 |
| MoE | 516.9 |
| post | 15.1 |
| layer total | 2238.5 |

但 rank 0--3 的 FFN prepare 约 1188 ms、MoE 约 724 ms，rank 4--7 则分别约 1589 ms、
313 ms，总量互补，已显示等待会移动到下一个 event 边界，不能把阶段列直接当作 kernel 本体。

为进一步拆分，在 `DecodeProfileState` 中增加仅由现有 profile 开关激活的四个诊断 event，分别
记录 attention 结束、attention HC post、FFN HC pre、FFN norm。Mate 打开时，日志
`logs/prefill_ffn_detail_0728_0040/server.log` 的热样本把 FFN prepare 的 1392.318 ms 中
1372.006 ms 记到 FFN HC pre。随后做必要的 A/B：设置
`XLLM_DSV4_MUSA_MATE_HC_PRE=0`，日志 `logs/prefill_hc_off_detail_0728_0055/server.log`
把 FFN prepare 降到 108.361 ms，却把 gate 提高到 1443.983 ms；总 layer 时间从
2279.762 ms 增到 2472.787 ms，热 TTFT 也从约 2.72--2.76 s 增到约 2.90--2.93 s。

结论是 Mate mHC 打开整体约快 193 ms，1.3 s 只是异步工作/跨流依赖在 event 边界间转移；
关闭 Mate 不是优化。同步 profile 对“总 critical path”有参考价值，但其阶段归属不可直接用于
选择算子。

### 16.69.2 独立 AOT 基准工具和数值结果

新增 `tools/mate_hc_ops/benchmark_mate_hc_prefill_aot.py`，每个进程只加载一个 AOT，避免
多个 TileLang `.so` 重复注册 `ffi.GetRegisteredTypeKeys`。工具在单卡预先物化全部 tensor，
只计时 C++ 热路径所调用的两个阶段；prenorm 还把 32 个 split 求和后与 Torch FP32 reference
对拍。破损 editable `tvm_ffi` 仍按 16.57/16.68 使用 `/tmp/tvmffi_py_wheel_0723` 和
`python3 -S` 绕开。

| AOT | tokens | device ms/call | 验证 |
|---|---:|---:|---|
| TF32 split-K prenorm | 1 | 0.016240 | GEMM max abs 1.16e-4，sqr max abs 1.07e-4 |
| TF32 split-K prenorm | 313 | 0.019647 | GEMM max abs 2.25e-4，sqr max abs 1.37e-4 |
| TileLang big-fuse | 1 | 0.017936 | post/comb/output 全 finite |
| TileLang big-fuse | 313 | 0.021815 | post/comb/output 全 finite |

2.5K/EP8 的实际 local token 数约 313，两个 AOT 合计仅 **0.041462 ms/layer**，43 层纯 kernel
上限约 **1.78 ms**，不可能解释 1.3 s。该实验证实 Mate prenorm/big-fuse 实现和 tile 配置
不是当前 TTFT 卡点，也避免了继续迁移另一份 mHC kernel 的低收益工作。

下一步改用不插入每层同步的设备 timeline/通信专用测量。根据同机 SGLang 已有 trace，2.5K
EXTEND rank0 的全部 device event 累计约 198.7 ms，而 xLLM 热态 layer critical path 约
2.17 s；优先核查 MegaMoE EP 数据面、每层 collective/host launch 空洞和 grouped FP8 GEMM，
不再依据跨流阶段 event 单独优化 mHC。

## 16.70 MegaMoE 256-token prefill AOT 与全同步归因实验（2026-07-28 00:28--00:52）

### 16.70.1 32-token 分块的结构开销与改动

2.5K prefill 在 SP8 后每 rank 约有 313 个 token。原路径对所有 prefill 固定使用
`max_tokens=32` 的 MegaMoE AOT，因此每层需要 10 个 stage1/stage2 epoch；每个 epoch 都包含
pre-dispatch、跨 8 rank 的 symmetric-buffer/collective 调度以及两个 TileLang AOT。缓存中已经
存在 Mate 官方 `max_tokens=256` 的 native-L1 stage1/stage2 AOT，因此增加独立的 256-token
symmetric buffer，并按输入 token 数选择：

- decode 或 `M<=32`：继续使用 mt32；
- `33<=M<=256`：使用 mt256；
- 更大输入：保留原 mt512 能力与 fallback；
- 313-token 的真实 prefill 由原来 10 个 mt32 chunk 变为 `256+57` 两个 mt256 chunk。

修改只位于 `xllm/core/layers/musa/deepseek_v4_moe.{h,cpp}`，不改变权重格式、TopK、dispatch、
combine 或 fallback 语义。构建 `xllm`/`spawn_worker` 成功，8 rank 日志均确认 256-token buffer
大小为 `140019968` bytes，且真实命中 `chunk_tokens=256`。

### 16.70.2 独立 smoke 的失败边界

最初尝试用仓库 `tools/smoke_dsv4_musa_mega_moe.py` 对 mt256 做合成权重 reference。mt256
的 fused 输出几乎为常数 3200，而 Torch reference 范围为 0--71680、cosine 仅 0.309，看似
数值错误；但随后用当前已经通过模型严格计数的 mt32 AOT 做控制，仍得到 fused 常数 3200、
reference 1232--8640、cosine 0.858。说明该工具的合成 native-L1 权重布局/reference 与正式
MegaMoE ABI 不一致，不能作为 mt256 的正确性否决依据。本轮没有通过调低阈值或忽略误差来
绕过，而是把端到端模型严格计数作为最终 gate。

Mate 官方 8-rank benchmark 的真实 AOT 设备时间为：57-token chunk 的 stage1/stage2 分别
约 `432.79/228.63 us`，256-token chunk 分别约 `827.76/341.15 us`。两 chunk 的纯 AOT 合计
约 1.83 ms/layer；该结果同时说明继续只缩短单个 GEMM 不能解释全部 TTFT。

### 16.70.3 模型正确性与性能

证据位于 `logs/mega_moe_mt256_model_0728_0035/`。固定同一 FP8 权重、EP8/SP8、eager、H8
DSA、fused indexer 和 fused RoPE+Hadamard，结果为：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+32 cold | 5408.323 | 40.137 | 24.915 | `1..16` 通过 |
| 2.5K+64 first shape | 7231.614 | 60.636 | 16.492 | `1..32` 通过 |
| 2.5K+64 hot A | 2452.620 | 62.740 | 15.939 | `1..32` 通过 |
| 2.5K+64 hot B | 2527.847 | 63.776 | 15.680 | `1..32` 通过 |
| **2.5K+1.5K strict** | **1996.515** | **55.915** | **17.884** | **`1..750` 全通过** |

相对 16.64 的上一可信严格结果 `2619.053/55.133/18.138`，TTFT 降低 622.538 ms
（23.8%）；TPOT 基本不变，符合改动只覆盖 prefill 的预期。虽然 TGS 因正常 decode 抖动略低，
这仍是当前最低且经过完整严格 gate 的 TTFT，因此保留 mt256 路径。当前离目标还差 TTFT
996.515 ms；TPOT 要满足 TGS>25 实际必须低于 40 ms，而不只是低于 50 ms。

### 16.70.4 每阶段强制同步 profile 与纠正结论

为避免 16.69 的异步 event 归属漂移，另起服务打开
`XLLM_DSV4_MUSA_SYNC_LAYER_STAGES=all`，在每个细阶段插入 device synchronize，并按
`64+32 -> 2.5K+4 cold -> hot record -> hot emit` 严格串行。日志位于
`logs/prefill_full_sync_mt256_0728_0045/server.log`；四条请求都正确，没有 hang。热 sample=2
恰好收集 43 layers x 8 ranks = 344 行，各 rank 累计均值为：

| 阶段 | 43 层累计 ms/rank |
|---|---:|
| attention prepare | 10.816 |
| attention | 243.523 |
| FFN prepare | 39.992 |
| Gate | 1442.839 |
| MoE | 370.990 |
| post | 16.784 |
| total | 2124.943 |

这个 1442.839 ms **不是 Gate AOT kernel 时间**。逐操作同步会破坏原来的异步 pipeline，并把
FFI stream 交接、rank 等待和之前提交的工作强制结算到下一个边界；rank 0--3 与 4--7 的
Gate/MoE 时间仍明显互补。16.31 已证明 Gate AOT 在 M=313 单算子相对 Torch 快 24.25x，
16.69 也证明开关 Mate HC 会把约 1.3 s 在 FFN prepare 与 Gate 间移动而总时间不消失。
因此该实验只证明“Gate/FFI handoff 是同步临界点”，不能据此重写 Gate GEMM。

下一步先消除 Gate wrapper 每层重复的 TVM module/function 查找和不必要的跨流 event，并做
同一服务短门与 2.5K 热态 A/B；随后用 native/fused sqrtsoftplus+TopK 去掉临时 score tensor
和额外 launch。若这些微优化不能显著降低 TTFT，则继续针对 MegaMoE collective epoch、host
launch gap 和 mt320 单 epoch 做实验，而不是继续优化已证实只有微秒级的 mHC kernel。

## 16.71 Gate FFI 句柄缓存与 current-stream A/B（2026-07-28 00:49--00:59）

### 16.71.1 句柄缓存无可确认收益

`deepseek_v4_gate_bf16_fp32.cpp` 原来每层、每次调用都会执行 `get_module(uri)` 和
`GetFunction("bmm_fp16")`。前者持有进程全局 module-cache mutex；虽然 `.so` 不会重复
`dlopen`，43 层仍有重复锁和 symbol lookup。对默认 `gemm_ops` 增加进程生命周期的静态
`tvm::ffi::Function`，动态 URI 继续走原路径；缺少文件、symbol 或 FFI 异常仍返回 undefined
并由模型执行 correctness fallback。

构建成功，证据位于 `logs/gate_handle_cache_0728_0050/`：64+32 输出 `1..16` 正确；2.5K
first-shape TTFT 7231.691 ms；两次热态 2.5K+4 TTFT 分别 2452.178/2492.652 ms。与 mt256
修改前 2452.620/2527.847 ms 等价，没有超出抖动的端到端收益。结论是 module mutex 不是
TTFT 主因；缓存本身减少无意义 host 工作且不改变数值，继续保留。

### 16.71.2 Gate 当前流正确且约节省 50 ms TTFT

Gate projection 紧接 fused TopK，没有可以与它并行的独立工作。第二个单变量实验把
`bmm_fp16` 从 pooled FFI stream 改为已修复的当前 Torch MUSA stream，从而每个 MoE layer
删除 `current -> pooled -> current` 两个 device event。默认 stream 的合法 null handle 仍由
`bind_musa_tvmffi_current_stream` 无条件注册；异常路径同步当前 stream 后返回 fallback，不会
错误同步已不再使用的 pooled stream。没有增加环境变量、CPU copy 或 host synchronize。

证据位于 `logs/gate_current_stream_0728_0055/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+32 cold | 5091.105 | 40.036 | 24.977 | `1..16` 通过 |
| 2.5K+4 first shape | 7142.390 | 72.460 | 13.801 | `1 2` 通过 |
| 2.5K+4 hot A | 2428.801 | 82.723 | 12.089 | `1 2` 通过 |
| 2.5K+4 hot B | 2407.477 | 77.305 | 12.936 | `1 2` 通过 |
| **2.5K+1.5K strict** | **1947.178** | **56.262** | **17.774** | **`1..750` 全通过** |

热态 2.5K+4 均值从句柄缓存版约 2472.4 ms 降至 2418.1 ms，约节省 54.3 ms（2.2%）；严格
TTFT 相对 16.70 的 1996.515 ms 降低 49.337 ms（2.5%）。完整 1500 completion token 没有
重复、hang、stale allocation 或 Gate fallback。TPOT 的 +0.347 ms 属于 decode 抖动，因为
decode `M=1` 仍走 xLLM native Gate GEMV，不进入本 AOT。该实验通过完整精度 gate，因此保留
current-stream 实现；当前可信最好更新为 **1947.178/56.262/17.774**，仍未达到最终目标。

## 16.71 Gate TVM function cache 与 current-stream A/B（2026-07-28 00:55--00:59）

### 16.71.1 改动与预期

针对 16.70.4 暴露出的 Gate/FFI 交接同步点，做了两个局部实验：

- `gemm_ops` 的 `bmm_fp16` function 使用进程内 static cache，避免 43 个 routed-MoE layer
  每次都进入 module cache mutex 并重复查询导出符号；
- MUSA 下把 Gate GEMM 绑定到 Torch current stream。Gate 输出紧接 fused TopK 消费，没有可与
  当前流重叠的独立工作，因此省掉 current -> pooled FFI -> current 的一对 event；调用异常时先
  同步 current stream，再走原有 correctness-first fallback。

改动仅在 `xllm/core/kernels/musa/deepseek_v4_gate_bf16_fp32.cpp`，AOT 不存在、ABI 不匹配或
调用异常时仍返回 undefined，由模型层回退到原路径。服务证据在
`logs/gate_current_stream_0728_0055/`，8 rank 均确认 Mate Gate、mt256 MegaMoE、H8 DSA 与
schedule-overlap 生效。

### 16.71.2 同口径严格结果

同一权重、EP8/SP8、eager、2.5K prefill + 1.5K decode 的结果为：

```text
TTFT  = 1947.178 ms
TPOT  = 56.262 ms/token
TGS   = 17.774 token/s
accuracy = 1..750 passed
```

相对 16.70.3 的 mt256 严格基线 `1996.515/55.915/17.884`，TTFT 改善 `49.337 ms`
（2.47%）；TPOT 增加 `0.347 ms`、TGS 下降 `0.110`，属于长 decode 的正常抖动且符合该改动
只针对 Gate handoff 的预期。短请求和 2.5K+4 热请求也通过，热 TTFT 分别为 1999 ms 与
1956 ms；4-token TPOT 受首步/采样抖动主导，不作为性能结论。

### 16.71.3 结论与后续

该改动精度通过并带来小幅 TTFT 收益，可以保留；但它证明 16.70.4 的约 1.44 s Gate 列主要是
同步归因，而非可由一次 stream bind 消除的真实 Gate 成本。当前可信最好严格结果更新为
`1947.178/56.262/17.774`，仍差 TTFT 947.178 ms；要满足 TGS>25，decode 仍需从 56.262 ms
降到 40 ms 以下。下一步用无逐层强制同步的 host/device 时间线分别量化：

1. prefill 每层提交空洞、MegaMoE 两个 collective epoch 和 rank-arrival skew；
2. fused Gate 后处理（sqrtsoftplus/TopK）的真实设备时间，而不是阶段边界归因；
3. decode 的 C4 attention、C128/indexer、MegaMoE/EP 与采样各自占比。

## 16.72 MegaMoE prefill `mt320` 单 epoch 实验（2026-07-28 01:05--01:10）

### 16.72.1 动机与接入

SP8 下 2.5K prompt 在每个 rank 上是 312/313 个有效 token。原 `mt256` 路径必须拆成
`256+57` 两个 MegaMoE epoch，每个 epoch 都包含一次跨 rank dispatch/combine；因此从只读
Mate 源生成与当前 shape 对应的 `mt320` stage1/stage2 AOT，并把 MUSA prefill 上限从 256
提高到 320，使每层只发起一个 epoch。生成命令为：

```bash
env MATE_MUSA_ARCH_LIST=3.1 MATE_JIT_VERBOSE=1 \
  PYTHONPATH=/tmp/tvmffi_py_wheel_0723:/data/nfs_shared/jiaming.wang/test/workspace_fp8/mate:/usr/local/lib/python3.10/dist-packages:/usr/lib/python3/dist-packages \
  python3 -S -c '<build MegaMoEKernelConfig r8/e256/mt320/topk6/h4096/ih2048/mps60/fm1 stage1+stage2>'
```

AOT 位于 `/root/.cache/mate/0.2.4/mp31/cached_ops/` 下的
`mate_jit_mega_moe_fp8_fp8_stage{1,2}_..._mt320_...so`。编译只有与现有 Mate kernel
相同的 wait-group warning，没有 build error。代码在
`xllm/core/layers/musa/deepseek_v4_moe.cpp` 更新 mt320 URI 和 token 上限；AOT 缺失或加载失败
仍走原 per-expert fallback。该 `.so` 不在 Git 中，迁移机器必须重新生成或复制 cache，不能把
“源码已接入”误当作“任意环境默认可用”。

### 16.72.2 正确性与性能

证据目录为 `logs/mega_moe_mt320_0728_0105/`。同一进程内结果：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4958.706 | 53.573 | 18.666 | `1..32` 通过 |
| 2.5K+128 cold | 7158.640 | 59.269 | 16.872 | `1..64` 通过 |
| 2.5K+128 hot A | 2391.738 | 56.075 | 17.833 | `1..64` 通过 |
| 2.5K+128 hot B | 2395.792 | 57.188 | 17.486 | `1..64` 通过 |
| **2.5K+1.5K strict** | **1977.048** | **55.956** | **17.871** | **`1..750` 全通过** |

mt320 没有复现此前 mt512 的重复输出、hang 或 stale allocation，说明 313-row shape 的单 epoch
方案数值稳定。2.5K+128 热态相对 mt256 current-stream 的 2407/2429 ms 约好 25 ms；但严格
TTFT 比本轮最低值 1947.178 ms 慢 29.870 ms，落在服务抖动范围内。因此当前结论是“可保留的
小收益候选”，不是已经确认的严格 TTFT 新纪录。可信最好仍为
`1947.178/56.262/17.774`，当前源码配置的严格结果为
`1977.048/55.956/17.871`。

### 16.72.3 遗留问题

- mt320 只消除第二个 prefill epoch，不能解释剩余约 2 s TTFT；需要继续定位 projection、
  rank-arrival skew 和 collective 本身。
- decode 的本地 token 数仍为 1，不走 mt320，故不应期待 TPOT 收益。
- 后续如改变 EP/SP、prompt token 数或 `max_tokens`，必须重新检查形状是否超过 320，并确认
  fallback 日志；不能无条件扩大到曾经失败的 mt512。

## 16.73 SGLang `wkv+wgate` compressor projection 融合：负收益撤回（2026-07-28 01:20--01:24）

### 16.73.1 参考实现与实验改动

SGLang 在 `python/sglang/srt/models/deepseek_v4.py` 的 loader 中缓存 compressor 的
`wkv.weight`/`wgate.weight`，沿输出维拼成 `wkv_gate.weight`；运行时 Compressor 用一次
`linear_bf16_fp32` 后切分 KV/score。xLLM 原实现对主 compressor 和 C4 indexer 都分别调用两个
BF16 `ReplicatedLinear`。本实验在 MUSA attention 内做了等价模型布局：

- load 时拼接权重，只注册融合模块，不保留旧的两份 device weight，避免每卡额外常驻约
  650 MiB；
- prefill/decode 一次 projection 后切片，SP prefill 直接 gather packed output，删除中间
  `torch::cat`；
- 没有增加环境变量，也没有改 CUDA 或其他厂商路径；编译和链接成功。

### 16.73.2 验证结果

证据目录为 `logs/fused_compressor_wkv_gate_0728_0120/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4584.492 | 53.143 | 18.817 | `1..32` 通过 |
| 2.5K+128 cold | 7160.391 | 57.602 | 17.361 | `1..64` 通过 |
| 2.5K+128 hot A | 2415.445 | 58.577 | 17.072 | `1..64` 通过 |
| 2.5K+128 hot B | 2425.527 | 60.667 | 16.483 | `1..64` 通过 |

对照同一 mt320 基础配置的热态 `2391.738/56.075` 和 `2395.792/57.188`，融合后 TTFT
约慢 27 ms，TPOT 慢 2.5--3.5 ms。因为两个热重复方向一致且短精度已经通过，继续跑完整
1.5K 只会消耗时间，不能改变负收益判断，故没有把短测冒充严格结果。

### 16.73.3 失败原因与处置

本次证明“拼权重”本身不是 SGLang 性能来源。SGLang Compressor 还依赖
`linear_bf16_fp32` backend；但当前指定的 workspace_fp8 SGLang 源在 MUSA 分支明确保留
`TODO(dsv4-musa): add a real MUSA bf16xbf16->fp32 GEMM backend`，现有 MUSA 分支最终仍是
Torch float/composite fallback。xLLM 的融合实现同样仍走 Torch MUSA composite matmul；把两个
N=1024（C4 主）或 N=256（indexer）GEMM 合成 N=2048/N=512 后，当前 muDNN shape 的代价和
切片 contiguous 代价超过少一次 launch 的收益。

因此已用局部补丁完整撤回 source/header 改动，保留原双 projection；没有提交错误算子、没有
留下隐藏 gate。0726 的更早 fused-projection 日志同时在 fused 与 unfused control 出现 AOT
hang/stale allocation，不能作为融合算子结论，本轮在稳定栈上的 A/B 才是有效证据。只有先获得
可独立验收、对当前形状确有收益的 MUSA BF16xBF16->FP32 AOT，才值得重新尝试该模型级融合。

## 16.74 自适应 `wq_a+wkv` 投影融合（2026-07-28 01:30--01:45）

### 16.74.1 参考、单算子验收与一次无效启动

指定的 SGLang `deepseek_v4.py` 会在 loader 中沿输出维拼接 `wq_a` 和 `wkv`，运行时先做一次
QKV-A projection 再切片。xLLM 的这两个权重在当前默认配置下由 FP8 checkpoint 按 block scale
一次性反量化为 BF16，随后分别走 Torch MUSA matmul。先在单卡对实际形状
`K=4096, Nq=1024, Nkv=512` 做独立验收，结果如下：

| shape | 原两个 GEMM | 融合 GEMM | 融合且包含两个 contiguous slice | 最终判断 |
|---|---:|---:|---:|---|
| M=1 decode | 约 46.7 us | 约 23.4 us | 约 29.8 us | 含切片仍约快 1.57x |
| M=313 SP prefill | 约 56.6 us | 约 36.0 us | 约 62.2 us | 含切片反而约慢 11% |

融合输出与原输出的最大绝对误差：M=1 为 0，M=313 为 0.000244，属于 BF16 正常舍入。第一次
Python microbench 按服务的 `LD_PRELOAD` 顺序直接加载，初始化时报
`libmusa_kernels.so: undefined symbol: _ZTIN3c105ErrorE`；这是 Python 动态库加载顺序错误，尚未
执行被测算子。改为先 `import torch`、再 `import torch_musa` 后同一程序通过，故没有把该错误
误判为融合算子错误。

### 16.74.2 接入方式与 fallback

改动仅位于 MUSA DeepSeek attention：

- checkpoint loader 仍先按原逻辑加载/反量化 `wq_a`、`wkv`；仅当两个 weight 都是同 device、
  同 dtype、形状正确的 BF16/FP16 时，拼成注册参数 `qkv_a_weight`，随后注销原两个模块，正常
  常驻显存不保存重复权重；
- `M=1` decode 对 packed weight 发起一次 GEMM，再把 Q/KV 两段 materialize 为 contiguous，
  以免 RMSNorm 的 reshape 暗中再次 copy；
- `M>1` prefill 从同一 packed weight 取连续 row slice，仍按原次序发起 N=1024、N=512 两个
  GEMM，保持已验证的 SP prefill shape 和调度；
- 若未来开启 Mate raw-FP8 projection、dtype/shape/device 不兼容，则不拼接、不注销原模块，
  明确 fallback 到原 `q_a_proj_->forward`/`kv_proj_->forward`。没有新增环境变量，也没有触碰
  CUDA 或其他厂商模型实现。

`cmake --build build/cmake.linux-x86_64-cpython-310 -j8 --target xllm spawn_worker`
编译链接通过。8 个 rank 的主模型/辅助模型均记录 packed 路径启用，运行期间没有 projection
fallback、OOM、hang 或 stale allocation。

### 16.74.3 端到端结果

证据位于 `logs/qkv_a_fused_adaptive_0728_0220/`。固定同一 FP8 权重、EP8/SP8、eager、mt320、
H8 DSA、fused indexer/RoPE+Hadamard：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4573.074 | 52.509 | 19.044 | `1..32` 通过 |
| 2.5K+128 cold/AOT warmup | 7266.699 | 59.997 | 16.667 | `1..64` 通过 |
| 2.5K+128 hot A | 2354.163 | 56.139 | 17.813 | `1..64` 通过 |
| 2.5K+128 hot B | 2395.627 | 62.483 | 16.004 | `1..64` 通过，decode 抖动明显 |
| **2.5K+1.5K strict** | **1970.091** | **55.453** | **18.033** | **`1..750` 全通过** |

相对 16.72 当前源码严格基线 `1977.048/55.956/17.871`，TTFT 降 6.957 ms，TPOT 降
0.503 ms（0.90%），TGS 提升 0.162 tok/s（0.91%）。完整 1500-token 统计与单算子预测的
约 0.5--0.7 ms/token 收益一致，因此保留；短 128-token 样本的热态 B 表明短窗口很容易被
系统抖动淹没，不能单独用来否定或夸大收益。

该优化不是最终目标的关键解：当前仍差 TTFT 970.091 ms；TPOT 距 50 ms 还差 5.453 ms，
而 TGS>25 实际要求 TPOT<40 ms，仍差 15.453 ms。下一步必须继续减少 C4/C128 attention、
MegaMoE/EP 和每层 launch/host gap；只做更多几十微秒级 projection 合并无法达到目标。

## 16.75 SGLang `fused_q_rmsnorm_rope` MUSA 原生移植（2026-07-28 01:46--01:56）

### 16.75.1 为什么做与具体接入

当前每层 `wq_b` 后先调用通用 `rms_norm`：每个 512-wide query head 启一个 1024-thread block，
写出完整 BF16 中间 tensor；随后 `deepseek_v4_partial_rope` 再读写末 64 维。指定 SGLang 源的
`_tilelang_fused_q_rmsnorm_rope_inplace_kernel` 用一个 warp 处理一个 head、一个 128-thread CTA
处理四个 head，在同一 kernel 内完成 512 维 FP32 方差归约、BF16 归一化及末 64 维 RoPE。

本次把同一算法改写为 MUSA native kernel，实现在
`xllm/core/kernels/musa/deepseek_v4_q_rmsnorm_rope.cu`，而不是放到 CUDA 目录；模型侧只在
`head_dim=512/nope=448/rope=64`、query/cos/sin 均为同 device contiguous BF16 时调用。kernel
在 current stream 原地更新 query：非 RoPE 448 维归一化后写 BF16，末 64 维先按 SGLang 顺序
舍入 BF16、再转 FP32 做 interleaved rotate。contract 不满足时返回 false，自动执行原通用
RMSNorm + partial-RoPE 两段；没有 CPU copy、device synchronize 或新增环境变量。

### 16.75.2 构建中的失败与修复

第一次只把源注册到 `musa/CMakeLists.txt`，编译模型层后链接失败：

```text
undefined reference to xllm::kernel::musa::deepseek_v4_q_rmsnorm_rope_inplace(...)
```

原因不是 kernel 编译错误，而是本 checkout 的实际配置为 `XLLM_TORCH_MUSA` CUDA-compat：链接
`cuda_kernels`，不会链接独立 `musa_kernels` target。按照现有 MUSA RoPE/Hadamard 的正式方式，
在 `cuda/CMakeLists.txt` 的 `if(XLLM_TORCH_MUSA)` 分支仅注册位于 `../musa/` 的源文件；第二次
构建明确生成 `deepseek_v4_q_rmsnorm_rope.cu.o`，`xllm` 与 `spawn_worker` 均链接通过。实现仍
完全归属 MUSA，公共 CMake 只增加 MUSA 条件接线。

### 16.75.3 精度与性能

证据位于 `logs/fused_q_rmsnorm_rope_0728_0155/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4516.296 | 53.013 | 18.863 | `1..32` 通过 |
| 2.5K+128 cold/AOT warmup | 7188.791 | 55.909 | 17.886 | `1..64` 通过 |
| 2.5K+128 hot A | 2373.541 | 55.709 | 17.950 | `1..64` 通过 |
| 2.5K+128 hot B | 2396.476 | 56.314 | 17.758 | `1..64` 通过 |
| **2.5K+1.5K strict** | **1959.426** | **53.553** | **18.673** | **`1..750` 全通过** |

相对 16.74 的严格结果 `1970.091/55.453/18.033`，TTFT 降 10.665 ms，TPOT 降 **1.900 ms
（3.43%）**，TGS 提升 **0.640 tok/s（3.55%）**。完整 1500-token decode 没有重复、hang、
stale allocation 或 fallback，故保留。当前 TPOT 距 `<50 ms` 还差 3.553 ms；但最终
`TGS>25` 仍要求 `<40 ms`，还需 13.553 ms/token，后续不能停在 q 侧小融合。

下一步优先级：先评估同一 SGLang 文件的 weighted KV RMSNorm+RoPE（预计收益小于 q，因为 KV
只有一个 head），随后重新 profile C4/C128 attention 与 MegaMoE/EP。只有完整精度 gate 通过
且端到端有稳定收益的 kernel 才保留；unsupported contract 必须继续走现有 fallback。

## 16.76 SGLang weighted KV RMSNorm+RoPE：长 decode 漂移、兼容修复与保留（2026-07-28 02:00--02:14）

### 16.76.1 接入范围与 fallback

沿用 16.75 的 MUSA 原生源文件，为 DeepSeek-V4 单个 shared KV head 增加 weighted
`RMSNorm + interleaved RoPE` 原地融合。模型侧在 `kv_down` reshape 后暂缓原
`kv_layernorm_->forward()`；取得本步 cos/sin 后，只有下列 contract 全满足才调用融合 kernel：

- KV/weight/cos/sin 同一 MUSA device、contiguous BF16；
- KV 为 `[tokens, 512]`，weight 为 512，RoPE 为末 64 维；
- token 数可由 MUSA grid 表示，cos/sin 行数和 stride 合法。

任一条件不满足时，kernel API 返回 `false`，模型继续执行原 weighted RMSNorm 加通用
partial-RoPE；因此 raw dtype、未来 shape 或其他设备不会误入此路径。实现仍位于
`xllm/core/kernels/musa/deepseek_v4_q_rmsnorm_rope.cu`，只通过 `XLLM_TORCH_MUSA` 条件注册到
compat target；没有 CPU copy、显式 synchronize、新的产品环境变量或 CUDA 实现改动。

### 16.76.2 第一次 warp reduction：短测通过但严格精度失败

第一版直接仿照 SGLang Q kernel：一个 32-thread warp 归约一行 KV 的 512 个平方和，再在同一
kernel 完成 weight 和 RoPE。构建链接通过，证据位于
`logs/fused_qkv_rmsnorm_rope_0728_0205/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 | 4558.013 | 52.622 | 19.003 | `1..32` 通过 |
| 2.5K+128 cold | 7148.644 | 56.958 | 17.557 | `1..64` 通过 |
| 2.5K+128 hot A | 2364.655 | 53.219 | 18.790 | `1..64` 通过 |
| 2.5K+128 hot B | 2410.049 | 54.045 | 18.503 | `1..64` 通过 |
| **2.5K+1.5K strict** | **1941.541** | **53.374** | **18.736** | **失败：应为 679 时重复 678，最终只到 749** |

这是一个短序列无法发现的 recurrent-state 数值问题。Q 只影响当步 query，warp reduction 的
舍入差异没有在 16.75 的 1.5K decode 中造成 token 分叉；KV 会写入 cache 并被后续每一步重复
读取，改变 reduction tree 后的微小差异最终在约第 679 个数字越过 greedy-logit 决策边界。
因此该 warp KV 算法不能提交或作为默认路径，`1941.541/53.374/18.736` 也不能列为正确性能。

### 16.76.3 1024-thread CUB 兼容修复

修复版不再追求 warp reduction，而是逐项复刻 xLLM 通用 `rms_norm_kernel` 的数值顺序：

1. 每 token 一个 1024-thread block，`cub::BlockReduce<float, 1024>`；
2. 未覆盖的 512 个 thread 以 0 参加 reduction，并以 `blockDim.x=1024` 调用同一个 CUB add；
3. 使用相同的 `rsqrtf(sum / 512 + eps)`；
4. 先将 normalized value 转为 BF16，再乘 BF16 weight，结果继续保持 BF16；
5. RoPE 从该 BF16 weighted value 读取，只融合中间 tensor 往返和第二个 launch，不改变
   recurrent KV 的 reduction tree。

补丁初版曾把 `<cuda/std/functional>` include 放进匿名 namespace；在真正编译前审计发现并移到
文件顶层，避免标准库声明嵌套 namespace。随后
`cmake --build build/cmake.linux-x86_64-cpython-310 -j8 --target xllm spawn_worker` 成功生成 MUSA
object 并链接两个二进制。

证据位于 `logs/fused_kv_compat_0728_0235/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 5333.590 | 45.103 | 22.172 | `1..32` 通过 |
| 2.5K+128 cold/AOT warmup | 7238.594 | 53.903 | 18.552 | `1..64` 通过 |
| 2.5K+128 hot | 2396.034 | 55.428 | 18.041 | `1..64` 通过 |
| **2.5K+1.5K strict** | **2361.840** | **52.417** | **19.078** | **`1..750` 全通过** |

严格结果跨过旧版第 679 token 分叉点并完整到 750，无重复、hang、stale allocation 或 fallback。
相对 16.75 Q-only 严格结果 `1959.426/53.553/18.673`，TPOT 降 **1.136 ms（2.12%）**、TGS
提高 **0.405 tok/s（2.17%）**；TTFT 增加 402.414 ms，明显受本轮 prefill/AOT/服务抖动影响，
且该 KV kernel 每步只处理一行，不应被解释为 prefill 回退。保留数值兼容实现；warp 版本只保留
失败记录，不留代码 gate。

当前正确配置最好实测更新为 `2361.840/52.417/19.078`，TPOT 距 `<50 ms` 还差 2.417 ms，
但 TGS>25 要求 `<40 ms`，仍差 12.417 ms。下一步必须在此正确栈上重做低扰动 profile，优先
寻找 C4/C128 attention 和 MegaMoE/EP 的结构性收益，不能再改变 recurrent cache 的数值顺序。

## 16.77 内嵌逐层 MUSA event profiler 在长 KV 下再次 hang（2026-07-28 02:15--02:19）

为确认 Q/KV norm+RoPE 融合后的 attention/MoE 占比，曾在同一正确源码上用
`XLLM_DSV4_MUSA_PROFILE_DECODE=1`、`XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS=2`、
`XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=16` 启动现有内嵌 event profiler。证据位于
`logs/profile_post_qkv_norm_0728_0215/`：

- 第一个 2.5K+1 warm 请求完成，客户端 TTFT 为 11738.935 ms；
- 紧接的 2.5K+64 请求超过 90 秒仍没有首 token；
- server log 中没有产生任何一条 `[DSV4_MUSA_PROFILE]` 完整记录，8 个 worker 都持续占用 CPU
  与设备，说明阻塞发生在 event 采集/等待链路内，而不是 benchmark 客户端解析；
- 主动终止服务后设备可正常恢复，没有把超时结果计入性能或精度结论。

这与 16.30/16.65 已记录的“长 KV + 内嵌逐层 event profiler”hang 一致，因此停止重复使用该
profile 方式。当前仍采用最后一次可完成的逐层证据：总 decode 57.396692 ms，其中 attention
prep 4.192715 ms、attention 32.557960 ms、FFN prep 4.671499 ms、gate 2.426416 ms、MoE
13.177816 ms、post 0.370287 ms；attention 内 C4 约 20.4843 ms、C128 约 9.5034 ms。后续若
需要刷新，必须使用进程外 trace、缩短 event lifetime，或只 profile 单层/单步，不能让 event
跨越完整长 decode。该失败没有代码保留。

## 16.78 Compressor weighted RMSNorm+RoPE：两级隔离均为负优化并撤回（2026-07-28 02:20--02:33）

### 16.78.1 动机、接入及 fallback

指定 SGLang 的 `norm_rope_ops.py`/`norm_rope_kernels.py` 还会把 main compressor 的 h512 和
indexer compressor 的 h128 weighted RMSNorm 与末 64 维 RoPE 合成单个 kernel。第一版把
16.76 的数值兼容 kernel 泛化到 h512/h128，并分别接到 main/indexer 的 prefill 与 decode 四个
调用点。contract 要求 contiguous BF16、同一 MUSA device、合法 weight/cos/sin shape；不满足
时仍执行原 RMSNorm + `apply_interleaved_partial_rope`。没有 CPU copy、显式同步或新增产品环境
变量。

为避免把严格精度风险重新引入 cache，h512/h128 都沿用 1024-thread CUB reduction，而没有照搬
SGLang 的 warp reduction。构建、短序列和严格长 decode 都通过，说明 contract 与数值路径正确；
但 exact reduction 对 h128 尤其过重，必须由端到端 A/B 判断是否值得融合。

### 16.78.2 main+indexer 全接入结果

证据位于 `logs/fused_compressor_norm_rope_0728_0230/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 | 4614.548 | 51.074 | 19.579 | `1..32` 通过 |
| 2.5K+128 cold | 7148.742 | 55.191 | 18.119 | `1..64` 通过 |
| 2.5K+128 hot | 2384.671 | 57.743 | 17.318 | `1..64` 通过 |
| **2.5K+1.5K strict** | **2366.582** | **53.280** | **18.769** | **`1..750` 全通过** |

相对 KV-only 正确基线 `2361.840/52.417/19.078`，TPOT **增加 0.863 ms**、TGS **下降
0.309 tok/s**。先移除 h128 indexer 两处接入，恢复原 indexer RMSNorm+RoPE，仅留下 main h512
做第二级隔离。

### 16.78.3 仅 main h512 的隔离结果与最终决定

证据位于 `logs/fused_main_compressor_norm_rope_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4534.532 | 52.733 | 18.963 | `1..32` 通过 |
| 2.5K+128 cold/AOT warmup | 7181.633 | 59.972 | 16.674 | `1..64` 通过 |
| 2.5K+128 hot | 2357.283 | 57.004 | 17.543 | `1..64` 通过 |
| **2.5K+1.5K strict** | **2329.202** | **53.289** | **18.766** | **`1..750` 全通过** |

仅 main 仍比 KV-only 基线增加 0.872 ms TPOT、下降 0.312 tok/s；与 main+indexer 结果几乎相同，
说明主要负收益来自 main compressor，而不是只来自 h128 indexer。合理解释是 compressor 每步每层
只有一行，1024-thread exact CUB kernel 的占用/归约成本超过省下的一次小 RoPE launch；SGLang
trace 中 warp 版 h512/h128 分别只有约 0.073/0.037 ms 总量，但改变 reduction tree 已在 KV
严格测试中证实可能造成长 decode 分叉，不能为了这点收益默认启用。

最终把 main 与 indexer compressor 四处融合调用全部撤回，恢复原算子；weighted kernel API 只
保留 h512，并只由 16.76 已验证有正收益的 recurrent KV 路径调用。两轮失败实现均不留隐藏
environment gate，也不作为默认 fallback 分支。当前可信正确基线仍为
`2361.840/52.417/19.078`，不是本节两个正确但更慢的实验值。

## 16.79 C4 indexer head-weight projection 并入 QKV-A（2026-07-28 02:34--02:44）

### 16.79.1 单算子与接入

C4 indexer 每层还对同一个 hidden state 单独执行 `weights_proj: [1,4096] x [64,4096]^T`，而
16.74 已有 decode-only packed `wq_a(N=1024)+wkv(N=512)`。单卡 BF16 实际 shape、1000 次乘
9 轮测试中：

| 路径 | 中位耗时 | 与分离输出 |
|---|---:|---|
| `N1536` + `N64` 两次 GEMM | 45.446 us | 基准 |
| packed `N1600` 一次 GEMM | 23.315 us | 两段均逐 bit 相同 |
| packed GEMM + Q/KV contiguous slice | 30.074 us | 两段均逐 bit 相同 |

loader 仅在三份 weight 同 device、同 BF16/FP16 dtype 且 shape 正确时，把 C4 的 64 行附加到
`qkv_a_weight`。M=1 decode 从 packed output 直接把 64 维 view 传给 indexer top-k；M>1 prefill
或 spec-verify 仍调用保留的 `indexer_weights_proj`，Q/KV 也继续执行原 N1024/N512 shape。contract
不满足则只 pack Q/KV，indexer 明确 fallback 到原模块。没有新增环境变量、CPU copy 或同步；
日志在 layer 2 明确打印 `wq_a+wkv+indexer_weights`，确认 8 rank 都真正接入。

### 16.79.2 严格结果

证据位于 `logs/packed_indexer_weight_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4832.999 | 52.241 | 19.142 | `1..32` 通过 |
| 2.5K+128 cold | 7115.734 | 53.845 | 18.572 | `1..64` 通过 |
| 2.5K+128 hot | 2376.098 | 53.381 | 18.733 | `1..64` 通过 |
| 2.5K+1.5K strict A | 2345.017 | 52.279 | 19.128 | `1..750` 通过 |
| 2.5K+1.5K strict B | 1926.113 | 52.045 | 19.214 | `1..750` 通过 |

两次严格平均 TPOT 52.162 ms；相对 16.76 单次基线 52.417 ms 改善约 0.255 ms，方向和 21 层
约 0.32 ms/token 的 microbench 预测一致。两次都无重复、hang、stale allocation，故保留；性能
结论采用平均值，不把较好单次当作稳定值。

## 16.80 C4 main/indexer Q-B 合并（2026-07-28 02:45--02:55）

### 16.80.1 单算子、调度与 fallback

main `q_b` 与 indexer `wq_b` 都读取同一个归一化 `qr:[1,1024]`，输出也都是 N=8192。单卡
BF16 microbench：分离两次 GEMM 中位 46.070 us，packed N=16384 一次 GEMM 22.751 us；main 与
indexer 两段都逐 bit 相同。理论上 21 个 C4 层约省 0.49 ms/token。

loader 只在两份 materialized weight 的 K、输出宽度、dtype/device 全部匹配时注册
`q_indexer_b_weight` 并释放原两个大模块：

- M=1 对 packed weight 发起一次 GEMM，main query 与预计算 indexer query 都只取 view；
- M>1 分别对 packed weight 的两个连续 row slice 发起原 N8192 GEMM，保持 prefill shape；
- `build_indexer_topk` 优先使用预计算 query；没有预计算但 packed weight 可用时执行 indexer row
  slice；若 packed contract 不成立则两个原模块完整 fallback；
- `use_indexer_attention` 同时识别 module 与 packed weight，不会因释放 module 误关 indexer。

layer 2 日志在所有 rank/主辅模型明确出现 `[DSV4_MUSA_Q_INDEXER_B] packed`；同一日志也确认
16.79 的 `+indexer_weights`，因此不是只通过编译但运行时 fallback。

### 16.80.2 严格结果

证据位于 `logs/packed_q_indexer_b_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 4601.450 | 52.457 | 19.063 | `1..32` 通过 |
| 2.5K+128 cold | 7219.563 | 54.848 | 18.232 | `1..64` 通过 |
| 2.5K+128 hot | 2360.905 | 55.768 | 17.932 | `1..64` 通过，短窗口抖动 |
| 2.5K+1.5K strict A | 2424.983 | 51.206 | 19.529 | `1..750` 通过 |
| 2.5K+1.5K strict B | 1922.343 | 52.405 | 19.082 | `1..750` 通过 |

严格平均 TPOT 51.806 ms，比 16.79 两次平均 52.162 ms 改善约 0.356 ms；两轮全部正确且与
0.49 ms/token 单算子预测同量级，因此保留。当前稳定口径仍没有达到 TPOT<50 或 TGS>25；下一步
继续合并 main/indexer compressor 的同输入 `wkv/wgate` 投影，而不是宣称最好单次 51.206 已代表
最终性能。

## 16.81 Main/indexer compressor 成对投影合并（2026-07-28 02:56--03:07）

main compressor 的 `wkv/wgate` 都是 `K=4096,N=1024`，indexer compressor 两者都是
`K=4096,N=256`；每个 decode token、每个相关层都从相同 hidden state 分别发起。单卡 BF16
1000 次乘 9 轮 microbench：

| pair | 分离两 GEMM | packed 一 GEMM | 输出 |
|---|---:|---:|---|
| main N1024+N1024 | 46.983 us | 24.066 us | 两段逐 bit 相同 |
| indexer N256+N256 | 47.046 us | 23.889 us | 两段逐 bit 相同 |

loader 分别验证两个 pair 的 shape/dtype/device，注册 packed parameter 后释放原模块。通用
`project_packed_pair` 调度规则为：M=1 对全 weight 一次 GEMM 再取两个 view；M>1 对两个连续 row
slice 执行原 shape，避免改变 SP prefill 调度。任一 pair 不兼容时保留原模块并自动 fallback；
main/indexer helper 以及 `use_compressed_attention` 判定同时识别 packed/module 两种状态。没有新增
环境变量、CPU copy、显式同步或 CUDA 代码。最初构建因 helper 把 ModuleHolder 声明为 const，
调用非 const `forward` 报错；改为非 const 引用后重新构建、链接通过，未执行错误二进制。

8 rank 的 layer 2 日志均确认 main 与 indexer 两个 pair 实际 packed。证据位于
`logs/packed_compressor_proj_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 5142.137 | 45.532 | 21.963 | `1..32` 通过 |
| 2.5K+128 cold | 7204.353 | 52.355 | 19.100 | `1..64` 通过 |
| 2.5K+128 hot | 2413.220 | 50.527 | 19.791 | `1..64` 通过 |
| 2.5K+1.5K strict A | 2347.389 | 50.657 | 19.741 | `1..750` 通过 |
| 2.5K+1.5K strict B | 1920.092 | 50.730 | 19.712 | `1..750` 通过 |

两次严格平均 TPOT **50.694 ms**，比 16.80 平均 51.806 ms 改善 **1.112 ms**；全部跨越 compressor
边界并正确到 750，无 hang/stale allocation，因此保留。当前距 TPOT<50 仅约 0.694 ms，但
TGS>25 仍要求 TPOT<40 ms；下一步在 C4 把两个 packed pair 再跨 helper 合成一次投影，随后必须
重 profile 剩余 attention/MoE，而不能只围绕短测 45.532 ms 宣称目标已达。

## 16.82 C4 main/indexer compressor 跨 pair 单 GEMM：有收益但长 decode 不稳定，已撤回（2026-07-28 03:08--03:20）

### 16.82.1 实验实现

在 16.81 的基础上，C4 层把 main `wkv/wgate`（各 N1024）和 indexer `wkv/wgate`（各 N256）
进一步拼为单个 `K4096,N2560` BF16 weight。loader 只在四份 materialized weight 的 shape、dtype、
device 全部兼容时注册 packed parameter 并释放四个原 module；M=1 且 indexer 开启时只做一次 GEMM，
然后取四个 output view；M>1 prefill 按原四段 row slice 分别执行，避免改变 SP prefill 的 GEMM
shape。所有 8 rank 的 layer 2 日志都出现
`packed C4 main+indexer wkv/wgate; M=1 decode uses one GEMM`，所以不是编译通过后实际 fallback。
没有引入 CPU copy、显式 synchronize、产品环境变量或 CUDA 路径改动。

### 16.82.2 结果及精度失败

证据位于 `logs/packed_c4_all_compressor_proj_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 5411.542 | 44.745 | 22.349 | 连续 `1..32`；该次脚本仍按默认 750 检查，故退出 2，不是错序 |
| 2.5K+128 cold/AOT warmup | 7186.135 | 52.854 | 18.920 | `1..64` 通过 |
| 2.5K+128 hot | 2391.252 | 51.973 | 19.241 | `1..64` 通过 |
| **2.5K+1.5K strict A** | **2381.737** | **49.347** | **20.265** | **失败：440 后重复 440，随后继续 441；最终仅到 749** |
| **2.5K+1.5K strict B** | **1888.862** | **49.563** | **20.176** | **`1..750` 通过** |

两轮 TPOT 平均 **49.455 ms**，相对 16.81 的正确平均 50.694 ms 改善约 **1.239 ms/token**，说明
减少一次每层 GEMM launch 的方向有效，也第一次在该版本看到完整 1500-token decode 的 TPOT 低于
50 ms。但 strict A 在 token 440 发生 greedy 输出分叉，而相同服务下 strict B 又通过，表明
`N2560` GEMM 的数值/调度扰动会把临界 logit 推到决策边界；这种非确定性不能通过“第二轮通过”
覆盖，也不能把 49.347/49.563 计为满足正确性口径的最终性能。

因此完整撤回跨 pair weight、loader 和 decode 预计算参数，恢复 16.81 已经双轮严格通过的 main
N2048 与 indexer N512 两个 packed GEMM。撤回后的首次构建因为同步移除了调用点参数、但函数声明
仍暂时要求两个 precomputed tensor，报 `expected 7, have 5`；随后一并恢复函数声明/定义和内部
projection 调度，重新构建 `xllm`、`spawn_worker` 成功。失败二进制没有启动。源码中不保留隐藏
gate 或不稳定 N2560 默认路径；下一轮正确性能基线仍采用 16.81 的 **50.694 ms / 19.727 tok/s**
平均值，而不是本节的错误快值。

## 16.83 C4 exact pooling prepare：保留 Torch 算术并消除 cat/copy（2026-07-28 03:21--03:38）

### 16.83.1 瓶颈与独立微基准

16.82 证明减少 launch 有收益，但把四个 projection 合成 N2560 会改变临界 logits。本轮只处理
数值不应变化的 C4 boundary state 整理。原 main/indexer 每 4 token 都执行：

```text
cat(history-left, current-right) x 2
softmax(score, dim=0)
mul + sum
copy current-group -> history x 2
```

单卡真实 main shape `state=[8,1024] FP32`、candidate=`[8,512]`，1000 次、9 轮 device event
微基准：原 composite 中位 **145.848 us**；预先整理为连续 candidate、但仍执行完全相同
`torch::softmax + mul + sum` 时中位 **30.425 us**，理论差 **115.423 us/boundary/layer**。两条
路径的 pooled output `torch.equal=true`、max abs=0，说明收益来自 state layout/launch，而不是
近似 softmax。

### 16.83.2 MUSA-only 接入与 fallback

新增 `xllm/core/kernels/musa/deepseek_v4_compress_c4_prepare.cu`：一个 thread 独占一个 head
dimension，在原 state-update launch 内同时完成：

1. 写入当前 token 的左右两组 KV/score（score 保持原 `score_step + ape` 顺序）；
2. boundary 时把 `history-left` 与 `current-right` 写成连续 `[8,D]` candidate；
3. candidate 写完后把 current group 旋转到 history。

模型随后仍调用原来的 `torch::softmax(dim=0)`、逐元素乘和 `sum(dim=0)`；因此没有使用已有
fused exp/reduction 的不同归约树，也没有改变 recurrent pooling 算术。main D=512 与 indexer
D=128 共用同一严格 contract：C4、state `[8,2D]`、step `[1,2D]`、APE `[4,2D]`、全部同一
MUSA device 的 contiguous FP32；boundary output 必须为 `[8,D]`。任一条件不满足时 API 返回
false，调用方继续执行此前已验证的 generic fused state-update + exact Torch cat/copy fallback。
C128 不进入新路径。实现只在 `musa/`，公共 CUDA CMake 只在 `XLLM_TORCH_MUSA` source list 中
加入该文件；没有 CPU copy、显式 synchronize、新产品环境变量或 CUDA vendor 行为变化。

第一次构建开始后才补齐 compat CUDA target 的 source list，因此那次旧 build graph 在链接时
报新 symbol undefined；没有启动该二进制。重新触发 CMake configure 后日志明确编译
`deepseek_v4_compress_c4_prepare.cu.o`，随后 `xllm`、`spawn_worker` 都链接成功。

### 16.83.3 端到端结果

证据位于 `logs/exact_c4_prepare_0728/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+64 cold | 5039.630 | 45.034 | 22.205 | `1..32` 通过 |
| 2.5K+128 first shape | 7307.480 | 52.930 | 18.893 | `1..64` 通过 |
| 2.5K+128 hot | 2360.216 | 53.525 | 18.683 | `1..64` 通过；短窗口未显示收益 |
| **2.5K+1.5K strict A** | **2362.528** | **48.688** | **20.539** | **`1..750` 全通过** |
| **2.5K+1.5K strict B** | **1974.372** | **48.489** | **20.623** | **`1..750` 全通过** |

两次严格平均为 **TPOT 48.589 ms、TGS 20.581 tok/s**，比 16.81 的正确平均 50.694 ms 改善
**2.105 ms/token（4.15%）**。两轮都跨过 16.82 的 token 440 分叉点并完整到 750，无重复、
hang、stale allocation，证明 exact prepare 没有继承 N2560 的不稳定性，故保留。该版本首次
稳定满足 TPOT<50，但最终目标尚未完成：TTFT 最好仍约 1.97 s；TGS>25 要求 TPOT<40 ms，
当前还需回收约 **8.589 ms/token**。下一步回到当前版本的 C4/C128/MoE/EP 结构性 profile，
不能把 TPOT<50 单项通过误写成整体达标。

## 16.84 MegaMoE routed/shared 双流重叠复核：decode 首层稳定 hang，未保留（2026-07-28 03:38--03:47）

### 16.84.1 为什么重新验证

当前 eager profile 中 MoE 仍是最大的可优化计算段之一。MegaMoE 已把 routed expert 的 EP
dispatch、W13、SwiGLU、W2 和 combine 融合到两个 AOT stage；shared expert 则仍在 Torch current
stream 上执行。理论上把 routed branch 放到进程本地 FFI stream、同时在 current stream 执行
shared branch，可以隐藏 shared expert 计算。该实验只使用已有调试开关
`XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED=1`，默认仍为关闭，没有改变产品默认路径。

### 16.84.2 第一次复核：prefill 和 decode 都允许重叠

证据位于 `logs/mega_moe_shared_overlap_retest_0728/server.log`。64+64、检查 `1..32` 的短请求在
90 秒内没有返回首 token。日志证明不是权重/AOT 初始化失败：所有 8 rank 都打印了
`fused pre-dispatch active tokens=8`、`first kernel epoch complete` 和 `fused FP8 EP active tokens=8`；
随后所有 rank 打印 `routed/shared dual-stream overlap active`，请求即不再前进。

审计发现 `forward_mega_moe` 的注释要求 initialization、profile、chunked prefill、piecewise Graph
以及普通 prefill 保持串行，但普通调用使用默认 `allow_async_overlap=true`，没有检查
`batch_forward_type`。因此第一次复核不能区分 prefill hang 与 decode hang。

### 16.84.3 第二次复核：只允许 decode 重叠

实验性地把普通调用的 `allow_async_overlap` 严格设为
`input_params.meta.batch_forward_type.is_decode()`，重新编译 `xllm` 和 `spawn_worker`。证据位于
`logs/mega_moe_shared_overlap_decode_only_0728/`。该版本的日志时序为：

1. 03:44:24，prefill 的 8 rank 都完成首次 MegaMoE epoch，且 prefill 期间没有双流 active；
2. 03:44:27，8 rank 都进入第一个 decode gate；
3. 紧接着 8 rank 都打印 `routed/shared dual-stream overlap active`；
4. 64+64 请求仍在 90 秒后以客户端 `TimeoutError` 退出，没有任何首 token。

这排除了“只因 prefill 错误开启重叠”的假设，也把失败位置收窄到 **第一个 decode MoE 的异步
routed branch**。当前 MegaMoE stage 内包含跨 rank EP 通信/到达等待；把整个 routed stage 放到
另一条 stream 后，同时让 shared GEMM 占用 current stream，会破坏该 AOT collective 依赖的
stream/rank 前进条件。现有 event 只能描述单 rank 的 stream dependency，不能保证 8 rank collective
在资源竞争下共同前进，因此表现为稳定 hang，而不是普通性能退化或精度分叉。

### 16.84.4 结论与回退

- 两次短测均为 90 秒无首 token，未进入 2.5K+1.5K，不能记录任何 TTFT/TPOT/TGS；
- decode-only 调度改动已完整撤回，运行时开关继续默认关闭；
- 没有保留错误算子、CPU workaround、显式 synchronize 或新默认环境变量；
- 该方向只有在 MegaMoE/EP AOT 明确支持独立 stream collective，或把 shared branch 合入同一
  AOT 调度后才能重开；在此之前不再用跨 stream 包裹现有 stage1/stage2。

因此下一轮优先重 profile **串行但正确** 的 current-stream 路径，选择无需跨 collective stream 的
结构性优化（如 shared expert 融合、MegaMoE stage 内部优化、attention 剩余 composite），而不是
继续给现有 EP collective 外挂异步 stream。

## 16.85 当前正确版本的 2.5K prefill device-event profile（2026-07-28 07:53--09:33）

### 16.85.1 第一次 profile 配置无效：完整保留但不用于结论

第一次服务同时开启了：

```text
XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL=1
XLLM_DSV4_MUSA_PROFILE_DECODE=1
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=3
XLLM_DSV4_MUSA_PROFILE_PREFILL=1
XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL=1
```

证据位于 `logs/prefill_current_stream_profile_0728_0754/`。该组合有两个问题：

1. layer profiler 的 prefill/decode 共用每层同一个 `recorded` 计数；64-token 请求的 prefill 与前
   两步 decode 已耗尽 3 个 sample，后续 2.5K prefill 没有 layer sample；
2. `PROFILE_MOE_PREFILL` 为了统计路由分布会把 `topk_ids` 拷到 CPU，且对每层/每 rank 输出大量
   日志，显著扰动 TTFT/TPOT。

四条请求虽然都通过短计数正确性，但 profile 下 TPOT 达 68--125 ms，且没有所需热 2.5K layer
sample，所以不能拿来更新任何性能基线或判断热点。这是 **profile 配置失败**，不是模型性能回退；
日志和 JSON 均保留用于复盘。

### 16.85.2 修正后的低扰动采样

第二次只开启异步 layer event：

```text
XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL=1
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=3
```

明确关闭 decode、attention-detail、MoE route/CPU-copy profiler。按以下顺序运行：

1. 64+4：记录 sample 0，完成首次 AOT 初始化；
2. 2.5K+4 cold：记录 sample 1，完成 2.5K/C4 首 shape 初始化；
3. 2.5K+4 hot：记录 sample 2；
4. 再发 2.5K+4，只用于下一次 forward 查询并输出异步 sample 2。

四条请求均通过 `1..2`。证据位于 `logs/prefill_layer_only_0728_0800/`。每个 sample 都有完整的
`43 layers x 8 ranks = 344` 条 layer event：

| sample | 含义 | rank 最小/平均/最大 layer 总时 | C1 | C4（21 层） | C128（20 层） |
|---|---|---:|---:|---:|---:|
| 0 | 64-token cold | 1152.629 / 1153.406 / 1154.087 ms | 1017.094 ms | 68.569 ms | 67.743 ms |
| 1 | 2.5K cold | 6747.743 / 6748.083 / 6748.332 ms | 82.120 ms | 5747.349 ms | 918.614 ms |
| **2** | **2.5K hot** | **1961.965 / 1962.362 / 1962.554 ms** | **29.224 ms** | **1016.016 ms** | **917.122 ms** |

sample 0 的 C1 约 1.0 s 和 sample 1 的 C4 约 5.75 s 都是一次性 AOT/shape warmup，不能计入稳态；
sample 2 才是当前正确版本的可信热 prefill critical path。对应请求 TTFT 为 2401.689 ms，下一条
用于 emit 的请求 TTFT 为 2352.386 ms；约 1962 ms 在 43 个 decoder layer 内，其余约
390--440 ms 位于 embedding、最终 norm/lm-head、sampling、RPC/调度与 event 查询等外围。

### 16.85.3 瓶颈结论与解释边界

- C4 21 层合计 **1016.016 ms（51.8%）**，C128 20 层合计 **917.122 ms（46.7%）**；两类层都
  必须优化，单改外围或单个小 kernel 不可能把 TTFT 从约 2.35 s 降到 1 s；
- 8 个 rank 的总 layer 时间只相差 0.589 ms，证明 collective 把所有 rank 拉到同一 critical path；
- event 的 `attention/gate/moe` 子段在不同 rank 间大幅漂移。例如同一 sample 中 device 0 的 MoE
  累计 823.740 ms，而 device 7 只有 125.671 ms；相反 attention 从 device 0 的 530.751 ms 漂到
  device 6 的 1468.897 ms。这是异步 kernel/collective 的 **rank-arrival waiting 被归到不同边界**，
  不是 device 7 的 MoE 真比 device 0 快 6.5 倍。因此本轮把 per-rank total 和 C4/C128 总量视为
  可信证据，不把子段字段伪装成纯算子耗时。

下一步必须在代表性的 C4/C128 各选一层做隔离 A/B 或算子内 event，而不是继续依赖跨 collective
边界的阶段名称；同时保留当前 decode 正确平均 **48.589 ms / 20.581 tok/s** 作为性能基线。

## 16.86 8 卡占卡程序可靠性修复（2026-07-28 09:29--09:46）

Goal 要求实验外持续占用 8 卡。复核发现原工具存在两个会导致“日志说占卡、实际卡空闲”的问题：

1. `foreground` 在 exec/PTY PID namespace 中可能写入小 PID（本次为 2）；会话退出后 `kill -0 2`
   可能命中容器 init，旧 `is_running` 因而误报 `RUNNING`；
2. `torch.empty` 只建立 MUSA 虚拟分配，未触碰物理页。日志虽报告每卡 70 GiB，`mthreads-gmi`
   仍只有 0--185 MiB，无法阻止别人真正使用显存。

修复内容仅位于工具脚本：

- `is_running` 在 `kill -0` 之外读取 `/proc/<pid>/cmdline`，只接受确实包含
  `musa_gpu_reservation.py` 的进程；
- 每个 1 GiB allocation 立即执行 device-side `zero_()`，完成后按卡 synchronize，使物理页真正
  commit；
- 仍以前台 PTY 持有进程，实验前发送 SIGINT，实验结束后重新启动。

最终实测 PID 40702：8 卡各打印 `RESERVED ... gib=70.00` 和 `READY`；`mthreads-gmi` 同时显示每卡
约 **71835 MiB** 属于同一个 python3 进程（计入基础占用后总 71835--72020 MiB）。这才是可信的
占卡状态。独立 shell 中不带宿主机 GPU 权限的 `torch_musa`/`libmusart` 探测会报
`CreatePlatform failed`；这是 sandbox device 权限现象，不能误判为驱动损坏。占卡启动和实验服务
都必须使用宿主机 GPU 权限。

## 16.87 SP prefill 路由确认与关闭 SP 的负优化（2026-07-28 09:50--10:23）

### 16.87.1 当前 SP 实际命中的算子

在当前正确二进制上只打开现有的 `XLLM_DSV4_MUSA_MATE_PREFILL_TRACE=1`，向 8 卡 EP8 服务发送
2.5K prefill。8 个 rank 的日志均确认：每个 rank 只持有约 312/313 个 query token，但
`prefill_attention_` 使用单 rank TP group，所以 query 仍是完整 64 heads；KV 是全局 2500 行。
代表性路由为：

```text
q=[313,64,512] kv=[2500,512]
[DSV4_MATE_LOCAL_PREFILL_SPLIT_OK] ratio=1 main_topk=<dynamic> extra_topk=128
[DSV4_MATE_LOCAL_PREFILL_SPLIT_OK] ratio=4 main_topk=512 extra_topk=128
[DSV4_MATE_LOCAL_PREFILL_SPLIT_OK] ratio=128 main_topk=<dynamic> extra_topk=128
```

即 C1/C4/C128 都没有走 Torch dense fallback，而是命中
`dsa_model1_local_prefill_h64_extra.so`。该 bridge 在
`try_dsv4_mate_model1_local_sparse_prefill` 中为 main/extra KV 建立 workspace、生成带
`q_abs_start` 的 device metadata，然后调用 Mate has-extra H64 AOT。缺少 AOT、dtype/shape、
query range 或 metadata contract 不满足时仍回到原有 sparse/dense 路径。

为了得到 attention 内部证据，另用 `XLLM_DSV4_MUSA_PROFILE_PREFILL=1` 和
`XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER=2` 采样 C4 layer 2。第一次 2.5K shape 的
`attention_ms` 在不同 rank 为约 **6.10--7.01 s**；这是首次 shape/AOT 冷初始化，客户端请求
没有完成，不能写成稳态 TTFT。日志保留在
`logs/attention_profile_layer2_0728_1002/server.log`，用于说明冷启动位置，不用于更新基线。

### 16.87.2 显式关闭 SP 的 A/B

第一次只是不设置 `ENABLE_PREFILL_SP`，但启动脚本默认仍解析为 `true`，因此该尝试不是有效
A/B。随后显式设置 `ENABLE_PREFILL_SP=false`，启动日志确认 `enable_prefill_sp=0`。结果位于
`logs/no_sp_ab_0728_1020/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 正确性 |
|---|---:|---:|---:|---|
| 64+2 cold | 10296.575 | - | - | `1 2` 通过 |
| 64+2 hot | 853.850 | - | - | `1 2` 通过 |
| 2.5K+4 | **14512.311** | **793.484** | **1.260** | `1 2` 通过 |

关闭 SP 后 2.5K 每个 rank 重新承担完整 token 流和对应通信/算子路径，性能比当前 SP 热态约
1.97--2.36 s TTFT 严重回退。因此不能通过“保留 TP8 H8 heads、直接关闭 SP”获得 SGLang 的
token-pack 路径。SGLang 的 TP8/CP8 路由还包含 token 分发、local-head attention、输出重排和
DeepEP 数据面；只切一个 xLLM 开关并不等价。当前继续保留 SP。

## 16.88 当前正确栈的低扰动 decode profile（2026-07-28 10:28--10:38）

在严格长门最好平均 `48.589 ms / 20.581 tok/s` 的同一源码和默认算子栈上，开启现有异步
decoder-layer event：

```text
XLLM_DSV4_MUSA_PROFILE_DECODE=1
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=96
XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS=all
```

第一次前台运行产生约 3.9 MB 日志，终端返回被截断，虽然短请求正确，但不能作为可复核证据；
因此停止服务后用相同参数重跑并把完整输出落到
`logs/decode_current_profile_0728_1028_file/server.log`。64+128 请求结果为
`TTFT=5044.389 ms, TPOT=51.585 ms, TGS=19.386`，`1..64` 通过；TTFT 包含首次算子/AOT初始化，
TPOT 也包含 profile event 和大量日志开销，不替换无 profile 长门基线。

最后一个热 sample 95 恰有 `43 layers x 8 ranks = 344` 条完整记录。每个 rank 的累计结果为：

| 阶段 | 8-rank 最小/平均/最大 ms/token |
|---|---:|
| layer total | 53.892 / **54.122** / 54.291 |
| attention prepare | 4.119 / **4.322** / 4.585 |
| attention | 32.989 / **33.275** / 33.558 |
| FFN prepare | 4.551 / **4.567** / 4.582 |
| Gate | 2.081 / **2.105** / 2.146 |
| MoE | 9.432 / **9.492** / 9.550 |
| FFN post | 0.348 / **0.361** / 0.370 |

按层型取 8-rank 平均后，C1 两层为 2.998 ms，C4 21 层为 26.269 ms，C128 20 层为
24.855 ms。FFN prepare 的细分进一步显示：43 层累计 4.513 ms 中，attention HC post
0.377 ms、FFN Mate HC pre 4.102 ms、额外 norm 仅 0.034 ms。Mate HC 已在当前流执行；历史
on/off A/B 已证明关闭它会让 TPOT 大幅回退，所以 4.102 ms 不能通过回到 xLLM fallback 消除。

本轮结论：当前短 KV 的第一瓶颈仍是 attention（约占 layer device time 61.5%），其次是 MoE；
Gate、HC post 和 norm 都不是可单独回收目标所需 8.6 ms/token 的大项。严格 2.5K context 下还要
叠加 C4 indexer/compressor 长 KV 成本，下一步继续优先 attention 的结构性路径与 EP/collective
调度，而不是重复替换单个几十微秒 kernel。

## 16.89 Mate C4 prefill AOT 隔离比较（2026-07-28 10:39--10:45）

容器系统的 `apache_tvm_ffi` 是指向已不存在 `/workspace/tvm-ffi` 的 editable 安装。直接 import
Mate 源码先后失败为 `FileNotFoundError`；错误来自 Python 环境，不是 AOT。沿用已记录的
`/tmp/tvmffi_py_wheel_0723 + python3 -S` 诊断方式，没有安装包、修改系统或给产品增加依赖。

现有 H16 C4 AOT 在 `seq=313` 上完成 Torch reference 对拍和 20 次 benchmark：

```text
MATE_MODEL1_C4_PREFILL_SMOKE_PASS output_abs=0.000626
MATE_MODEL1_C4_PREFILL_BENCH fused_ms=0.082 fallback_ms=1.000 speedup=12.261x
```

随后直接调用当前模型真实使用的
`dsa_model1_local_prefill_h64_extra.so`，使用 `q=[313,64,512]`、全局 KV=2500、C4 main=512、
SWA extra=128，30 次热调用为：

```text
LOCAL_SPLIT_C4_H64 avg_ms=0.239440 min_ms=0.226769 max_ms=0.255348
```

第一次未 import TileLang runtime 时失败为
`Cannot find function __tvm_tensormap_create_tiled`；补齐 runtime 注册后同一 AOT正常运行，说明
这也是独立测试装载问题而非 kernel hang。

H16 combined AOT 的隔离时延约为 local H64 split 的 34%，但绝对差只有约 0.157 ms/C4 layer，
21 层理论上限约 3.3 ms TTFT，远小于当前约 1 s 的 TTFT差距；并且 H16 smoke 使用从 0 开始的
query/metadata，不能直接替代 SP 的动态 `q_abs_start`。若后续接入，必须先增加 device-side local
metadata、全局 compressed/SWA index、逐 token对拍和显式 fallback。当前不为一个低上限收益
冒险更改默认模型路由，AOT/模型证据均保留供后续组合优化使用。

## 16.90 MegaMoE `mps48` prefill/overlap 实验失败（2026-07-28 11:08--11:19）

为验证 prefill routed/shared overlap 是否因为 MegaMoE stage1/stage2 占满 60 个 MP 而挤压共享专家，先用 Mate JIT 独立构建并加载如下两个 AOT：

```text
MegaMoEKernelConfig(8, 256, 320, 6, 4096, 2048, 48, True, True)
stage1: mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt320_topk6_h4096_ih2048_mps48_fm1
stage2: mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt320_topk6_h4096_ih2048_mps48_fm1
```

两个模块均能在 `python3 -S` + 已知 TVM-FFI wheel 环境中编译并 `build_and_load`，所以独立 JIT/动态加载门禁通过。随后在同一二进制、同一权重、8 卡、SP=8 下把 xLLM prefill URI 临时指向 `mps48`，并分两种配置测试：

1. `XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED=1`，且代码只允许 `use_prefill_aot && M>1` 时双流 overlap。64+128 数学短测 `1..64` 通过，但 2.5K+8（4 个数学数）得到 `TTFT=7259.529 ms, TPOT=114.134 ms, TGS=8.762 tok/s`；服务日志明确出现 8 个 rank 的 `routed/shared dual-stream overlap active`。相比正确基线约 2.0--2.4 s TTFT、48.6 ms TPOT，这是严重负优化，不能保留。
2. 关闭 overlap 后只保留 `mps48` 串行 AOT。2.5K prefill 能走过前向并开始 decode，但首次 decode 的 MegaMoE epoch 没有返回，客户端在 socket read 阶段挂起；停止服务时没有可接受的 logits/长度证明。该现象说明 stage1/stage2 的跨 rank/CTA 协议不是“任意少开 MP 都安全”，`num_mps=48` 与后续 decode/collective 状态不兼容；单进程 AOT 能加载不能证明模型级可用。

实验结果保存在：

```text
logs/mps48_overlap_short_0728_1110/short64_correct.json
logs/mps48_overlap_short_0728_1110/prefill2500_decode4.json
```

串行 `mps48` 因首次 decode hang，客户端被中止前没有完成响应，因此
`logs/mps48_serial_0728_1114/prefill2500_decode4.json` **没有生成**；该路径只能以对应
服务 PTY 中“prefill 已完成、首次 decode MegaMoE epoch 不返回”的运行记录作为失败证据，
不能当作性能或正确性结果。

结论：`mps48` 和该双流 overlap 均拒绝进入默认路径；已恢复 `mps60` prefill URI。失败原因不是模型数值在前几层立刻错误，而是 overlap 的设备竞争导致 TTFT/TPOT 大幅退化，以及 `mps48` 串行路径在首次 decode 的跨 rank 同步 hang。后续若要做通信/共享专家并发，必须改用显式可控的通信 SM/DeepEP 数据面或 piecewise 调度，不能仅靠修改 Mate `num_mps`。

## 16.91 C4 weighted-sum MUSA kernel（2026-07-28 12:15--12:34）

### 目标与改动

C4 边界原来在保留 Torch `softmax` 的前提下执行
`(pooled_kv * weights).sum(dim=0)`：会产生一个临时 `[8, D]` 乘法 tensor，再启动通用
dim-0 reduction。新增 MUSA-only
`deepseek_v4_compress_c4_weighted_sum`，一个 thread 负责一个输出维度，顺序计算 8 行
FP32 加权和；softmax、状态更新、history rotation 和 fallback 均不改变。main C4 与 indexer
C4 都通过 `XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM=1` opt-in，kernel contract 不满足时回到
原 Torch 表达式；默认未设置该变量时仍走原路径。

涉及文件：

```text
xllm/core/kernels/musa/deepseek_v4_compress_c4_prepare.cu
xllm/core/kernels/musa/musa_ops_api.h
xllm/core/layers/musa/deepseek_v4_attention.cpp
tests/core/kernels/cuda/deepseek_v4_cache_ops_test.cpp
```

### 独立 gtest 与第一次失败

先用 `deepseek_v4_cache_ops_test` 编译新增测试。第一次运行未进入 gtest，动态装载失败：
`libtvm_ffi.so: cannot open shared object file`。这是 standalone MUSA 测试缺少运行时库搜索路径，
不是 kernel 错误；补齐如下路径后重跑：

```bash
LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH:-} \
MUSA_VISIBLE_DEVICES=0 ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test \
  --gtest_filter='DeepseekV4CacheOpsTest.CompressC4WeightedSumMatchesTorch'
```

### 数值与微基准结果

独立测试对 H128 和 H512、随机 KV/softmax 权重执行 Torch reference 对拍并热循环 2000 次：

```text
H128 max_abs=1.19209e-07  fused=3.62764 us  generic=17.1136 us  speedup=4.71755x
H512 max_abs=1.22935e-07  fused=3.66735 us  generic=16.8597 us  speedup=4.59723x
```

测试状态为 `PASSED`。误差在单次 kernel 对拍中低于 `1.3e-7`，但由于压缩状态是长 decode
递归输入，仍必须以端到端 1500-token 轨迹作为最终精度门禁，不能只凭微基准放开默认路径。

### 端到端结果

同一 DeepSeek-V4-Flash-FP8 权重、同一 8 卡、SP=8、MUSA/Mate AOT 和 eager 配置下，开启
`XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM=1`：

```text
短测 64 prefill + 128 decode：1..64 通过
热态短测：TTFT=579.158 ms, TPOT=50.597 ms, TGS=19.764 tok/s
严格 2.5K prefill + 1.5K decode：1..750 通过
严格长测：TTFT=7163.391 ms, TPOT=48.877 ms, TGS=20.459 tok/s
```

首次短请求另有 lazy/AOT 初始化开销（TTFT=4585.179 ms、TPOT=54.146 ms），不作为稳定态
比较结果。严格长测没有出现 hang、stale allocation 或 needle-style连续数字丢失；但 TTFT 远高于
新的 500 ms 目标，TPOT 虽低于 50 ms 仍远高于 TGS>25 所隐含的约 40 ms 门槛。

### 结论与后续

该 kernel **数值正确、独立微基准约 4.6x，但端到端没有可观测收益**（48.877 ms 与此前约
48.6 ms 稳态基线相当）。原因是 C4 weighted reduction 只在每 4 个 decode token 的 boundary
执行，且当前主耗时仍是 attention（profile 约 33.3 ms/layer-token）及跨 rank/critical-path
等待；仅移除乘法临时 tensor不足以达到 8--9 ms/token 的缺口。因此该能力保留为显式 opt-in，
不宣称达到性能目标；下一轮转向 attention 的结构性路径、prefill critical path 和 EP/collective
调度，不重复扩大该 kernel 的数学范围。

## 16.92 muDNN 3.4.0.PH1 安装与 8 卡 A/B（2026-07-28 13:00--13:25）

### 目的和安装前性能记录

本实验只改变容器中的 muDNN 运行时，不修改 DeepSeek 权重和 xLLM 源码。严格口径为同一
`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、8 卡 `EP=8/DP=1/CP=1`、SP=8、eager、
`2.5K prefill + 1.5K decode`，客户端使用
`tools/deepseek_v4_stream_benchmark.py`，要求输出 `1..750`。

在本轮安装前，仓内已经有同一二进制/权重/8 卡且 `1..750` 通过的稳定记录：

```text
logs/exact_c4_prepare_0728/strict_2500_1500_1.json
  TTFT=2362.528 ms, TPOT=48.688 ms, TGS=20.539 tok/s, accuracy=PASS
logs/exact_c4_prepare_0728/strict_2500_1500_2.json
  TTFT=1974.372 ms, TPOT=48.489 ms, TGS=20.623 tok/s, accuracy=PASS
```

因此本实验前的可复现性能区间记录为 TTFT 1.974--2.363 s、TPOT 48.49--48.69 ms、
TGS 20.54--20.62 tok/s；尚未达到当前目标 TTFT<500 ms、TPOT<50 ms、TGS>25。

本轮又启动当前工作树的 `run_xllm_musa.sh` 做新鲜基线。脚本默认配置
`ENABLE_SCHEDULE_OVERLAP=false`、`MATE_FUSED_DSA_H8=0`、`FUSED_INDEXER_COMPRESS_DECODE=0`
在 2.5K+1.5K 请求上 300 s 内没有返回，随后 worker 报：

```text
batch_input_builder.cpp:519: q_seq_len > 0 (0 vs. 0)
  n_tokens=2501, n_kv_cache_tokens=2501, allowed_max_tokens=1
```

该请求没有生成 JSON，不能作为性能数字。用历史通过配置显式打开
`ENABLE_SCHEDULE_OVERLAP=true`、`MATE_FUSED_DSA_H8=1`、
`FUSED_INDEXER_COMPRESS_DECODE=1` 再跑一次，客户端在约 3 分钟仍未收到结果，手动停止时
同样没有 JSON；所以本轮“新鲜基线”只能记录为 timeout/hang，性能表仍以已经通过精度门的上面
两次 JSON 为可信基线，不能把失败请求当成改善或退化的精确百分比。

### 安装内容和回滚点

压缩包信息：

```text
/data/nfs_shared/jiaming.wang/tools/mudnn.3.4.0.PH1.tar.gz
muDNN 3.4.0, branch=release_musa_5.2.0
commit=8f914f4593bd69402d3240e2ad2d26506e6d3be1
commit_date=2026-07-14 11:11:49 +0800
```

容器原始版本为 muDNN 3.3.0、branch `release_musa_5.1.0`、commit
`bd105d42d4413d10f51cf91785cf4e06acee30ac`。先将旧库保存到：

```text
/data/nfs_shared/jiaming.wang/tools/mudnn_backup_3.3.0_20260728/
  lib/                         # 原始 libmudnn* 文件
  libmudnn.sha256.before       # 原始校验和
  version.before.txt            # 原始版本信息
```

随后按压缩包自带 `mudnn/install_mudnn.sh --install --prefix=/usr/local/musa` 安装。
worker 的 `/proc/<pid>/maps` 确认实际加载的是：

```text
/usr/local/musa-5.1.0/lib/libmudnn.so.3.4.0.0
/usr/local/musa-5.1.0/lib/libmudnn_ops.so.3.4.0.0
/usr/local/musa-5.1.0/lib/libmudnn_tensor*.so.3.4.0.0
/usr/local/musa-5.1.0/lib/libmudnn_xmma.so.3.4.0.0
```

安装后先做 BF16 `1024x1024` MUSA matmul smoke，结果 finite 且通过。这只能证明基础
动态库可加载，不能证明 DeepSeek-V4 模型级路径兼容。

### muDNN 3.4.0 模型级尝试与失败证据

同一已通过配置启动服务，使用：

```bash
ENABLE_SCHEDULE_OVERLAP=true \
XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1 \
XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE=1 \
USE_MUSA=1 MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
MODEL_NAME=DeepSeek-V4-Flash-FP8 EP_SIZE=8 DP_SIZE=1 CP_SIZE=1 \
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PORT=8010 MASTER_NODE_ADDR=127.0.0.1:9758 \
LOG_DIR=logs/mudnn_after_340_0728_1320 bash run_xllm_musa.sh
```

服务加载权重成功，8 个 worker 均映射到 3.4.0 的库。随后执行：

```bash
python tools/deepseek_v4_stream_benchmark.py \
  --url http://127.0.0.1:8010/v1/chat/completions \
  --model DeepSeek-V4-Flash-FP8 \
  --model-path /data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
  --input-tokens 2500 --output-tokens 128 --count-to 64 \
  --timeout 180 --ignore-eos \
  --output logs/mudnn_after_340_0728_1320/prefill2500_decode128_first.json
```

结果：超过 3 分钟仍无首 token，8 卡 GPU 持续 100%，JSON 没有生成；客户端被停止时是
socket read timeout。完整 1.5K 没有继续运行，避免在已出现模型级 hang 的运行时上继续占卡。
因此 muDNN 3.4.0 本次没有 TTFT/TPOT/TGS 的有效数值，不能宣称有性能提升；相对于可信基线
`TTFT≈1.97--2.36 s / TPOT≈48.5 ms / TGS≈20.6`，模型级结果是 **不通过（hang）**。

失败原因目前只能确定到兼容性范围：3.4.0 来自 `release_musa_5.2.0`，容器的 MUSA 运行时、
torch_musa 和原始工作环境是 5.1.0；基础 matmul 可运行，但 DeepSeek 的 DSA/MegaMoE/FP8
长 prefill 路径触发了不返回的 kernel/collective 状态。没有足够证据把问题归因到某一个
算子，也不能把它解释成 xLLM 源码性能变化。

### 回滚和结论

已停止服务并从上述备份恢复 3.3.0 的 `libmudnn*` 文件及链接关系；恢复后 BF16 MUSA
matmul smoke 通过。由于官方 3.4.0 安装覆盖了版本查询工具和头文件，
`/usr/local/musa/bin/mudnn_version` 仍显示 3.4.0，但模型运行时链接已恢复到备份的 3.3.0
非版本化库；后续若需要继续在同一容器实验，应先把版本查询工具/头文件也从匹配的 5.1.0
安装包恢复，避免“查询版本”和“实际动态库”不一致。

本次结论：muDNN 3.4.0.PH1 **未带来可测性能提升，反而在当前 5.1.0 容器的 DeepSeek
模型路径上出现 hang，因此不作为默认运行时**。若要重新评估，必须使用与 muDNN 3.4.0
匹配的 MUSA 5.2.x 容器/torch_musa ABI，并重新通过短数学题、2.5K+1.5K `1..750`、
long-decode hang/stale allocation 全套精度门；不能在当前 5.1.0 环境中仅替换 muDNN 库。

## 16.93 2.5K+1.5K 当前最佳性能、参数和实验汇总（2026-07-28 16:00--16:08）

### 结论先行

在相同权重、8 卡、eager、输出 `1..750` 的严格口径下，目前仓内**最好且已经完整通过
精度的稳态记录**仍是：

```text
TTFT = 1974.372 ms
TPOT = 48.489 ms/token
TGS  = 20.623 tok/s
accuracy = PASS (750/750)
证据 = logs/exact_c4_prepare_0728/strict_2500_1500_2.json
```

同一已验证配置的另一轮为 TTFT=2362.528 ms、TPOT=48.688 ms、TGS=20.539 tok/s；两轮
平均 TTFT=2168.450 ms、TPOT=48.589 ms、TGS=20.581 tok/s。TPOT 已低于 50 ms，但
TTFT 仍约为目标 500 ms 的 3.95 倍，TGS 仍低于目标 25 tok/s，因此不能宣称整体目标达成。

### 严格测试参数

历史最佳 JSON 使用的有效运行配置与当前复现实验保持一致，关键参数如下。没有启用 CUDA
Graph；所有输出均经过客户端连续数字检查。

```bash
USE_MUSA=1
MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8
MODEL_NAME=DeepSeek-V4-Flash-FP8
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
EP_SIZE=8 DP_SIZE=1 CP_SIZE=1
ENABLE_PREFILL_SP=true
ENABLE_SCHEDULE_OVERLAP=true
ENABLE_GRAPH=0
XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1
XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE=1
XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM=1
XLLM_DSV4_MUSA_MATE_HC_PRE=1
MUSA_BACKEND_INIT_SO=$PWD/local/libmusa_backend_init.so
FLASHINFER_OPS_PATH=/root/.cache/mate/0.2.4/mp31/cached_ops
```

严格客户端命令：

```bash
python tools/deepseek_v4_stream_benchmark.py \
  --url http://127.0.0.1:8010/v1/chat/completions \
  --model DeepSeek-V4-Flash-FP8 \
  --model-path /data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
  --input-tokens 2500 --output-tokens 1500 --count-to 750 \
  --timeout 600 --ignore-eos \
  --output logs/current_best_0728/strict_2500_1500.json
```

`run_xllm_musa.sh` 还会将 8 个 rank 映射到 MCCL、EP=8、SP=8，并加载
`third_party/custom-all_reduce/build/libxllm_custom_ar.so`。当前实际 `/proc/<worker>/maps`
确认 muDNN 已回滚并加载 `/usr/local/musa-5.1.0/lib/libmudnn.so.3.3.0.0`，没有把 3.4
版本化文件当作运行时证据。

### 当前工作树的最新完整 A/B

本轮在当前工作树（size-gate 改动未提交）先运行 64+32、检查 `1..16` 的 warmup，再重复
两次完整 2.5K+1.5K。两次都输出 1500 token 且 `1..750` 通过：

| sample | TTFT (ms) | TPOT (ms/token) | TGS (tok/s) | 1..750 | 说明 |
|---|---:|---:|---:|---|---|
| `logs/current_best_0728/strict_2500_1500.json` | 7252.661 | 48.025 | 20.823 | PASS | 本服务首个 2.5K shape，包含大 prefill/AOT lazy warmup |
| `logs/current_best_0728/strict_2500_1500_hot.json` | 2523.845 | 49.099 | 20.367 | PASS | 同一服务第二个 2.5K shape，热态 |

因此当前 size-gate 工作树尚未优于仓内历史最佳 `strict_2500_1500_2`；首个 shape 的
TPOT/TGS 较好但 TTFT 不可用于热态比较。该差异也说明 2.5K 请求必须先做 shape warmup，
否则首次 Mate/FP8/MegaMoE 初始化会被计入 TTFT；这不是模型精度失败。

### 已接入并实际启用的主要优化点

1. **Prefill/并行**：8 卡 EP=8、SP=8，MCCL 通信，schedule overlap；prefill 走 Mate DSA
   H8、persistent compressor/indexer metadata，避免每层回到完整 Torch composite。
2. **DSA/attention**：Mate local prefill、C4/C128 compressed attention、fused indexer
   top-k/radix/score/query、int8 query 和 paged decode；主/indexer QKV、compress projection
   使用 M=1 packed GEMM，WO_A 使用 TP8 split-K。
3. **C4 state**：MUSA C4 exact prepare 保持原 Torch softmax/reduction 算术，只消除 cat/copy
   临时张量；weighted-sum MUSA kernel 作为显式 opt-in，独立 H128/H512 数值和 microbenchmark
   通过，但对完整 1.5K 关键路径没有可观测提升。
4. **HC/mHC**：T=1 decode 采用 Mate TF32 prenorm + xLLM fused HC finish；长 prefill 的
   Mate split-K/big-fuse 由于固定 32-way split 在 SP=8、大 local-M 上产生明显 dispatch 代价，
   当前工作树增加 `hc_tokens <= 128` 的 size gate，超过阈值回到 BF16/native correctness
   fallback。该 gate 当前尚未提交，需完成 A/B 后再决定是否保留。
5. **MoE/量化**：decode T=1 internal FP4 route/dequant、Gate GEMV、Mate FP8 MoE prefill
   fused prepare/SwiGLU quant、MegaMoE native FP8 weights；custom allreduce 通过正式的
   local `.so` 接入。DeepEP 等价数据面仍未接入。
6. **muDNN**：3.4.0.PH1 BF16 matmul smoke 通过，但 DeepSeek 长 prefill 模型级 hang；已回滚
   到 3.3.0，不能将 muDNN 3.4 计为优化收益。

### HC 阶段隔离与失败记录

为定位 warmup 后的 HC 行为，使用未提交的诊断开关分别关闭 Mate HC prefill/decode；所有
短测均通过 `1..16`，但短序列只有 7 个 decode 间隔，TPOT 仅作方向性参考：

| 配置 | 64+32 TTFT/TPOT/TGS | 2.5K+8 TTFT/TPOT/TGS | 结论 |
|---|---:|---:|---|
| HC=0 | 9936.281/179.519/5.570 | 2582.556/175.163/5.709 | correctness fallback，decode 慢 |
| 仅 decode HC | 10321.902/38.418/26.029 | 2623.590/114.278/8.751 | decode AOT 有收益，prefill 仍是主路径 |
| 仅 prefill HC | 4965.471/179.759/5.563 | 7157.562/174.382/5.735；热 2331.917/183.148/5.460 | prefill AOT 固定 split-K 代价大 |
| prefill+decode HC | 4539.304/52.911/18.900 | 7122.319/107.000/9.346 | 两段均正确，但首个大 shape 代价高 |

此前 muDNN 安装/回滚后出现的 HC 首 decode hang 在 GPU subsystem reset 后可恢复；直接把
2.5K 请求作为复位后首请求仍会卡住，先跑 64-token warmup 后可完成。该现象属于 lazy
初始化/设备状态约束，不能当作算子数值正确性的证明；完整严格测试必须记录 warmup 顺序。

### 未解决问题与下一步

- TTFT 最佳仍约 1.97 s，主要缺口在 2.5K prefill critical path、SP/EP 等待和 host metadata，
  不是 C4 weighted-sum 的边界算术。
- 热态 TPOT 48.489--49.099 ms 已接近 50 ms，但 TGS 20.37--20.62，距离 25 tok/s 还需把
  decode critical path 降至约 40 ms；attention/通信仍是首要瓶颈。
- Graph 仍未作为本轮严格结果使用；Graph metadata/replay 的 stale/hang/重复输出问题尚未
  完整修复，不能用 Graph 结果替代 eager 基线。
- 当前分支 HEAD 为 `8479002b docs: record mudnn 3.4.0 performance trial`，size gate 和
  本节新增的测试 JSON 尚未形成独立代码 commit；下一步应先完成该 gate 的冷/热 A/B 和
  2.5K+1.5K 双轮复验，再拆分提交。

## 16.94 serving 聚合吞吐脚本与 SGLang 单请求对比（2026-07-28）

### 测试口径与脚本改动

复制 `/data/nfs_shared/jiaming.wang/bench/benchmark_serving_parallel.py` 及其请求模块为：

```text
tools/benchmark_serving_parallel_xllm.py
tools/benchmark_serving_parallel_xllm_backend.py
```

原文件保持不变。复制版保留其核心聚合公式：

```text
request_throughput = completed_requests / benchmark_wall_time
input_throughput   = successful_input_tokens / benchmark_wall_time
output_throughput  = successful_output_tokens / benchmark_wall_time
```

为避免原脚本将 HTTP chunk 当作 SSE/token，复制版改为 `requests.iter_lines()` 逐条解析 SSE，
并优先使用服务端 `usage.completion_tokens`；增加 `counting` 数据集以复用严格测试的 2.5K
prompt 和 `1..750` 正确性检查。原脚本的 Poisson/QPS 路径已经被注释，实际
`Parallel(n_jobs=request_rate)` 把 `--request-rate` 当并发数，因此复制版显式限制其为正整数
concurrency并打印这一语义。

正式命令为：

```bash
python3 tools/benchmark_serving_parallel_xllm.py \
  --backend openai-chat --host 127.0.0.1 --port 8010 \
  --endpoint /v1/chat/completions --model DeepSeek-V4-Flash-FP8 \
  --tokenizer /data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
  --dataset-name counting --input-len 2500 --output-len 1500 \
  --count-to 750 --num-prompts 1 --request-rate 1 \
  --trust-remote-code --disable-tqdm --save-result \
  --result-dir logs/aggregate_serving_parallel_0728_clean
```

服务使用本节16.93的当前最佳8卡配置，先运行64+32及2.5K+128 warmup；正式请求不启用
profiler，Graph关闭，concurrency=1。

### xLLM 最终有效结果

证据：
`logs/aggregate_serving_parallel_0728_clean/openai-chat-1.0qps-1prompts-DeepSeek-V4-Flash-FP8-20260728-175524.json`

| 指标 | xLLM |
|---|---:|
| Successful requests | 1 |
| Input/output tokens | 2500 / 1500 |
| Benchmark wall time | 75.961 s |
| E2E latency | 75,458.882 ms |
| TTFT | 2,080.029 ms |
| TPOT | 48.952 ms/token |
| decode TGS (`1000/TPOT`) | 20.428 tok/s |
| 聚合 output throughput (`1500/wall time`) | 19.747 tok/s |
| `1..750` | PASS，750/750 |

注意：聚合output throughput包含TTFT和客户端压测窗口开销；decode TGS只描述首token后的
稳态decode，两者不是同一指标。

### 与 SGLang 文档结果对比

参考
`/data/nfs_shared/jiaming.wang/test/DeepSeek-V4-Flash-FP8_8卡SGLang快速测试与Kernel分析_20260724.md`
的同机8卡、2.5K+1.5K、concurrency=1、单请求、无profiler记录。该记录也是单样本，且
SGLang使用random-ids、TP8/EP8/CP8、DeepEP和decode Graph；xLLM使用counting prompt、
EP8/SP8、原有通信面和eager，因此只能作为快速同规格对照，不能等同严格同二进制A/B。

| 指标 | xLLM | SGLang文档 | xLLM相对结果 |
|---|---:|---:|---:|
| TTFT | 2080.03 ms | 388.12 ms | 慢1691.91 ms，约5.36x |
| TPOT | 48.95 ms | 53.65 ms | 快4.70 ms，约8.76% |
| E2E | 75.46 s | 80.81 s | 快5.35 s，约6.62% |
| 聚合output throughput | 19.747 tok/s | 18.56 tok/s | 高1.187 tok/s，约6.40% |
| decode TGS | 20.428 tok/s | `1000/53.65=18.639` tok/s | 高约9.60% |

SGLang服务日志另报约21.2--21.3 tok/s稳态速度，该口径不是客户端`1000/TPOT`，不能直接
替换表中的18.639。总体判断是：当前xLLM在该单样本的长decode与总E2E上已不慢于文档
SGLang结果，但TTFT仍落后约1.69秒，是最明显差距；不能由这个结果推断并发吞吐优于
SGLang，因为xLLM本轮只验证concurrency=1且没有DeepEP数据面。

### 失败实验与原因

1. 首轮复制脚本保留`temperature=0.9/top_k/top_p`，random prompt的3个请求只生成
   369/9/161 token，聚合15.411 tok/s；不是完整1.5K口径，废弃。
2. 改为counting后运行3个连续请求，服务返回1472/1500/1360 completion token，数字序列
   分别在365、343、290附近跳号/重复，聚合19.573 tok/s但正确性失败，不能作为性能结论。
3. 干净实例的首个复制脚本正式请求仍保留`top_k=20/top_p=0.95`，虽然生成1500 token且
   聚合19.724 tok/s，但数字在331后回退到32，正确性失败。严格客户端控制组随即以相同
   服务完成1500 token且`1..750`通过，说明服务未整体损坏。删除复制脚本的top-k/top-p，
   最终正式请求才通过精度门。
4. 长时间连续请求后一次严格控制组退化到TTFT=7.502s、TPOT=72.434ms但精度通过，重启
   干净服务后恢复到约49ms TPOT；这证明当前服务仍有长请求状态/设备稳态敏感性，后续若做
   10--30请求统计，必须先解决该复用问题，不能只报告均值。

## 16.95 Goal：TTFT 500 ms 持续优化首轮（2026-07-28 19:42--20:12）

### 16.95.1 固定口径与当前复现基线

本轮 Goal 固定为同一 FP8 权重、8 卡 EP8/SP8、eager、2.5K prefill + 1.5K decode，且输出
必须逐项通过 `1..750`；最终可接受配置的 TPOT 不得劣于约 48--49 ms/token。每次模型实验前
停止 `tools/musa_gpu_reservation.sh`，模型服务退出后再以前台 PTY 启动占卡程序并实际触碰每卡
70 GiB。本轮发现单独执行 `start` 后子进程可能随 exec 会话退出，因此后续统一使用：

```bash
tools/musa_gpu_reservation.sh foreground 0,1,2,3,4,5,6,7 70
```

当前 HEAD、未打开 profiler 的复现基线证据为：

```text
logs/goal_ttft_profile_0728/baseline_strict_2500_1500.json
client TTFT = 2517.805 ms
server TTFT = 2078.0 ms
TPOT = 47.998 ms/token
TGS = 20.834 token/s
accuracy = PASS (1..750)
```

同一服务先执行 `64+32` 和 `2.5K+128` shape warmup。该结果是本轮 A/B 的当前复现基线；
16.93 的 `1974.372/48.489/20.623` 仍是历史最低完整记录，不能把两者混成同一 sample。

### 16.95.2 代表性 C4 attention profile

只对 layer 2 打开现有 device-event attention profiler，证据位于
`logs/goal_ttft_prefill_profile_0728/`。2.5K/SP8 时每 rank 为 312/313 个 local query，8 rank
样本为：

| 阶段 | 8-rank 范围（ms/layer） |
|---|---:|
| total | 11.483--12.667 |
| qkv/cache | 1.04--1.27 |
| compressor/indexer | 6.108--6.939 |
| sparse attention | 3.531--4.242 |
| O-A | 0.478--0.571 |
| O-B local | 0.122--0.146 |
| O-B reduce event | 约 0.0007 |

代表层纯计算约 12 ms，43 层按此前逐层最小值外推约 0.5 s；它再次说明当前约 2.08 s 服务端
TTFT 的主要差值在跨 rank 到达、多个 collective epoch 和 host/FFI 提交链，而不是一个 C4
weighted-sum 或 mHC 小 kernel。

### 16.95.3 CP8 启动失败及为何不能只补 LM head

曾以其余参数不变、仅设置 `CP_SIZE=8` 启动，证据位于 `logs/goal_cp8_0728/server.log`。权重
加载完成，但第一条 `64+32` 请求在 8 个 rank 上同时触发：

```text
causal_lm.h:103 logits is not implemented
```

客户端只得到 `stream completed without a content token`，随后 worker 断开、master abort，
没有 TTFT、TPOT 或精度结论。进一步源码审计确认：非 NPU 的
`CollectiveCommunicator::create_process_groups` 使用 `tp_size=world_size/dp_size`，忽略
`cp_size`；`DeepseekV4ModelImpl` 也仍按 `world/dp` 建 TP，本次 MUSA CP8 并未形成真实 CP
拓扑。只有 NPU LM head 实现了 CP 的 hidden gather overload。因此只实现三参数 `logits()`
会让错误 TP/CP 拓扑表面跑通，不能作为优化。真实 MUSA CP8 还需 communicator group、token/
position 分发、DSA metadata/cache 和 LM-head gather 的完整实现，当前未接入。

### 16.95.4 SP all-gather 去 `cat` 单变量：正确但无收益

`deepseek_v4_sp_context.h` 的 generic `parallel_state::gather(dim=0)` 会对已经连续的
`[rank, local_tokens, ...]` all-gather 输出再次 `unbind + cat + contiguous`。实验改为
`allgather_base_sync(...).flatten(0,1)`，避免额外全局 copy；构建成功。证据位于
`logs/goal_sp_flatten_0728/`：

| 请求 | TTFT ms | TPOT ms/token | 正确性 |
|---|---:|---:|---|
| 64+32 cold | 5012.122 | 38.991 | `1..16` PASS |
| 2.5K+128 shape cold | 7349.557 | 53.906 | `1..64` PASS |
| 2.5K+128 hot A | 2576.533 | 52.214 | `1..64` PASS |
| 2.5K+128 hot B | 2621.065 | 53.160 | `1..64` PASS |

服务端热 TTFT 为 2112/2187 ms，与基线同量级，没有达到可确认收益，因此没有仅凭这项实验
更新最佳值，也没有为它单独运行 1.5K 严格门。

### 16.95.5 KV/main/indexer 联合 all-gather：小幅方向性收益但有复用风险

当前 C4 SP prefill 原来依次进行 KV、main compressor、indexer compressor 三次 8-rank
all-gather；C128 为 KV/main 两次。实验先在 local 312/313 rows 上完成原有 projection，把同
dtype 的 KV、main KV/score、可选 indexer KV/score 按列打包，一次 all-gather 后按原宽度
切回 contiguous tensor。任何 dtype、shape、单请求或 prefill 条件不满足时仍走原独立 gather；
decode 不进入该路径。8 rank 日志均确认 C4 layer 2 命中：

```text
[DSV4_MUSA_SP_JOINT_GATHER] ratio=4 packed_width=3072 includes_indexer=1
```

证据位于 `logs/goal_sp_joint_gather_0728/`：

| 请求 | TTFT ms | TPOT ms/token | 正确性 |
|---|---:|---:|---|
| 64+32 cold | 5117.257 | 38.853 | `1..16` PASS |
| 2.5K+128 shape cold | 7426.045 | 52.718 | `1..64` PASS |
| 2.5K+128 hot A | 2516.473 | 50.975 | FAIL，数字 37 处重复 36 |
| 2.5K+128 hot B | 2466.573 | 49.918 | `1..64` PASS |
| 2.5K+1.5K strict | 2123.714 | 48.920 | `1..750` PASS |

严格请求服务端 TTFT 为 2117 ms，相对本轮基线 2078 ms 并无确定收益；热 128-token 请求相对
上一单变量显示约 80--120 ms 方向性改善，但一次连续请求出现重复数字。16.94 已记录原路径也
存在长时间复用后状态退化，故当前不能断言重复一定由联合 gather 引入，也不能把单次严格 PASS
当作完整稳定性证明。该代码仍为未提交实验，必须做干净服务 A/B、projection tensor bitwise/
max-abs 对拍和至少两次严格长门后才能保留；否则撤回。

### 16.95.6 SGLang 风格 shared-expert 辅助流：无收益，已撤回

只读 SGLang `DeepseekV2MoE.forward_deepep` 后发现，它把 independent shared expert 放到
`alt_stream`，而 DeepEP dispatch/routed expert 保持主流；xLLM 历史失败实现则把包含 EP
collective 的 MegaMoE 放到 pooled FFI stream。为隔离 stream 方向，本实验保持验证过的
MegaMoE/current-stream 完全不变，只在 M>1 eager prefill 时用 device event 把 shared expert
放到辅助流，并在 shared gate/add 前由当前流等待。证据位于
`logs/goal_shared_aux_stream_0728/`：

| 请求 | TTFT ms | TPOT ms/token | 正确性 |
|---|---:|---:|---|
| 64+32 cold | 5016.098 | 38.564 | `1..16` PASS |
| 2.5K+64 shape cold | 7506.667 | 53.680 | `1..32` PASS |
| 2.5K+64 hot A | 2542.080 | 55.905 | `1..32` PASS |
| 2.5K+64 hot B | 2493.643 | 57.316 | `1..32` PASS |

热 TTFT 与联合 gather 串行版本等价或略慢，短 decode 也没有收益。说明 SGLang 的收益依赖
DeepEP dispatch/combine hook、通信事件和 shared expert 调度整体协同，不能只复制一个辅助流。
该辅助流代码已经从工作树撤回；失败日志保留，后续不得重复同一局部实验。

### 16.95.7 当前判断与下一步

1. TTFT<500 ms 尚未达到；当前严格通过 sample 为 `2123.714/48.920/20.442`，但并未刷新
   服务端基线，联合 gather 仍需稳定性对拍。
2. 现有 SP 已是 local-Q/global-KV，不再重复实现；CP8 不是可直接打开的现成功能。
3. 下一条有量级的路径是把 SGLang 的 DeepEP bulk prefill dispatch/combine、hook/event 与
   expert placement 作为整体移植，或把 Mate MegaMoE 的 rank-arrival/collective epoch 改成
   等价 device-side data plane；只做 stream 或 copy 微优化不足以回收约 1.6 s。
4. 在大改前先对联合 gather 做 bitwise/max-abs 对拍并决定保留/撤回；随后用代表 C4/C128 和
   MegaMoE 低扰动 event 对照，避免再次按异步边界误归因。

### 16.95.8 SGLang/Mate MODEL1 H64 prefill 复用实验：命中且短精度通过，但无收益，已撤回

#### 路径审计与接入假设

只读审计
`/data/nfs_shared/jiaming.wang/test/workspace_fp8/sglang` 后确认，当前同机 SGLang 配置将
`SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=0`，其 DeepSeek-V4 正常 prefill 仍通过
`flash_mla.flash_mla_with_kvcache` 消费 packed FP8 compressed/SWA cache；并不是调用此前单独
对拍的 BF16 sparse-prefill 接口。xLLM 的 `ENABLE_PREFILL_SP=true` 则只切 token：
`DeepseekV4DecoderLayerImpl` 为 prefill 建立 `single_rank_group_` attention，因此每个 rank 的
local query shape 是约 `[313, 64, 512]`，不是 TP attention 的 H8。不能直接把这部分替换成
主 `attention_` 的 H8，因为后续 TP output projection 要求各 rank row 对齐；真正 H8 CP/TP
实现还需要 token/head exchange。

基于上述差异，实验在仅限单序列、非 chunked SP prefill、packed cache/block table 已存在、
Mate DSA 已允许的条件下，把每个 local token 作为一个 MODEL1 H64 batch row，复用
`mate_sparse_attention()`。C4 使用 indexer 已产生的逐 query top-k；C128 使用 `[0,512)`
logical index。传入 `q_abs_start + local_q_len`，由 device metadata kernel 为每行反推不同的
causal `kv_len`/SWA tail。任何 shape、cache、AOT 或返回值不满足时仍回到已有 BF16 local
prefill，不改变 decode 路径。

#### H8 gate 首轮：实际没有命中

最初错误地用 `q_seq.size(1)==8` 作为 gate。以下结果虽然正确，但服务日志没有任何新路径
标记，因此只是原路径对照，不能用于评价 MODEL1 复用：

| 证据 | TTFT ms | TPOT ms/token | TGS token/s | 正确性 |
|---|---:|---:|---:|---|
| `logs/goal_sp_h8_prefill_0728/warm_short64_32.json` | 5291.403 | 38.836 | 25.749 | `1..16` PASS |
| `logs/goal_sp_h8_prefill_0728/shape2500_128.json` | 7295.666 | 51.383 | 19.462 | `1..64` PASS |

原因不是 AOT fallback，而是 replicated prefill attention 的 head 数本来就是 64；随后把 gate
修正为 H64。

#### 设备初始化插曲

H64 首次启动前，前一模型进程异常退出后出现过 `mthreads-gmi: failed to load driver`，两次
worker 在 `SetDevice` 报 `MUSA error: initialization error`，证据在
`logs/goal_sp_h64_decode_prefill_0728/server_init_failure.log` 和同目录 `server.log`。先执行
whole-device reset 后，管理面恢复为 8 卡 0 MiB；当前会话的 managed sandbox 内仍看不到 GPU
device node，因而沙箱内 Torch smoke 会报 `CreatePlatform failed`。同一 smoke 以宿主 GPU
权限执行后成功输出 MTT S5000，随后 8 卡服务也正常启动。因此这组启动错误属于进程退出后的
设备恢复与执行权限环境，发生在模型 forward 之前，不能归因到 H64 算子，也没有算子精度或
性能结论。

#### H64 实际命中结果

最终服务配置与 16.93 的严格口径一致：FP8 权重、EP8/SP8、schedule overlap、eager、Mate DSA
H8 decode、fused indexer compress decode、weighted sum 和 Mate HC pre。日志
`logs/goal_sp_h64_model1_prefill_0728/server.log` 在 8 个 rank 均出现 layer 2 C4、layer 3 C128
的实验标记；例如 local query 为 309/313 rows，`q_abs_start` 覆盖 0..2191，最后 rank 的
`visible_kv_len=2500`。这证明 H64 MODEL1 AOT 确实被调用，不是 silent fallback。

| 证据 | client TTFT ms | server TTFT ms | client TPOT ms/token | TGS token/s | 正确性 |
|---|---:|---:|---:|---:|---|
| `shape2500_decode128_first.json` | 11772.974 | 11306 | 50.833 | 19.672 | `1..64` PASS |
| `shape2500_decode128_hot.json` | 2563.097 | 2116 | 55.298 | 18.084 | `1..64` PASS |

首个 shape 包含 MODEL1/MegaMoE lazy initialization，不能作为稳态 TTFT。热态服务端 TTFT
2116 ms 与本轮基线 2078 ms 同量级，没有显示出可确认收益；TPOT 反而从严格基线约
48--49 ms/token 退化到客户端 55.298 ms/token、服务端 57.1 ms/token。虽然两个短请求的
连续数字都正确，但该结果违反“TTFT 和 TPOT 不回退”的门槛，因此没有继续浪费约 75 秒运行
完整 1.5K decode。

#### 结论与失败原因

这次失败不是“算子没有接入”或“输出错误”：H64 AOT 实际命中且短精度通过。失败点是把
decode-oriented MODEL1 schedule 直接复用到每层 309/313-row prefill，并没有降低模型级
TTFT；新路径还要为每个 query 构造/提交 dynamic index metadata，且没有消除 compressor、
indexer projection/all-gather、MegaMoE/EP rank-arrival 等约 1.6 s 的主差值。独立 microbench
只覆盖 attention kernel，不能代表整个 layer/模型调度。TPOT 回退还说明连续请求后的设备/
服务稳态需要继续控制，不能用短算子 benchmark 外推。

该 H64 实验块已从 `deepseek_v4_attention.cpp` 撤回，未设为默认、未提交；上述日志和失败
过程保留。后续若重做，必须使用 SGLang 等价的完整 packed-cache prefill scheduler/DeepEP
数据面，而不是再单独复用同一个 MODEL1 decode schedule。

### 16.95.9 2.5K 全层 prefill profile 复核：主差值是跨 rank 等待，不是单个 attention kernel

撤回 H64 实验后，在当前可信源码和同一 FP8/EP8/SP8/eager 配置上打开
`XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL=1`，并把
`XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS=all`、
`XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=2` 仅用于采样。证据位于
`logs/goal_prefill_all_layer_profile_0728/`：

| 请求 | client TTFT ms | client TPOT ms/token | 正确性 | 说明 |
|---|---:|---:|---|---|
| `warm64_32.json` | 5177.161 | 53.575 | `1..16` PASS | 服务冷启动与首次算子初始化 |
| `profile2500_16.json` | 7364.702 | 75.810 | `1..8` PASS | 首次 2.5K shape，含大 shape/AOT lazy init |
| `emit64_8.json` | 554.322 | 10.897 | 短输出通过 | 只用于触发异步 profile 输出，不作性能口径 |

`profile2500_16` 的 sample 1 共记录 43 层乘 8 rank。各 rank 的层总时间之和约
6901.7--6902.6 ms，但其中 layer 0 单层约 4858.89 ms；这是首次 2.5K shape 在 device event
区间内承担 host/AOT lazy initialization，不能当作稳态模型计算。排除 layer 0 后，对 layer
1--42 逐层取 8 rank 最大值再求和为 **2044.121 ms**，与本轮严格基线服务端 TTFT 约
2078 ms 同量级，说明 event 采样覆盖了实际热态 critical path。

本次逐阶段的“逐层 rank 最大值”累计为：attention prep 49.667 ms、attention 206.681 ms、
FFN prep 877.907 ms、gate 1132.993 ms、MoE 516.965 ms、FFN post 13.459 ms。由于异步
collective/跨流等待会被归到随后同步该结果的阶段，这些数值彼此重叠，不能相加，也不能据此
断言 gate GEMM 本身耗时 1.13 s。例如 layer 41 的约 40 ms 经常记在 FFN HC pre，而相邻层
同一等待又可能记在 gate；这是 rank 到达/collective epoch 的表现，不是两个独立的 40 ms
算子。

结合 16.66 已有的热态低扰动 profile
`logs/prefill_hot_all_layers_0728_0530/`，其 8 rank 总时间为 2172.5--2173.6 ms；逐层取
rank 最小值估计的必要设备计算为 attention 236.604 ms、FFN prep 16.735 ms、gate
36.805 ms、MoE 246.223 ms，合计约 **536 ms**。因此当前 2.5K prefill 大约有
**1.5--1.6 s** 不是某个小 kernel 的必要计算，而是 rank-arrival、EP collective、HC/TP
collective 和 host/stream 调度形成的 critical-path 等待。

本轮结论及后续约束：

1. 当前 TTFT `<500 ms` 目标已经接近甚至低于现有算子必要计算下界，必须减少/重叠整层 EP、
   TP/HC 通信和调度，单独替换 compressor、attention 或 gate 小算子不足以达到目标；
2. 16.43 的 low-latency DeepEP 只支持每 rank 1 token decode，且串行接入已使 TPOT 回退，
   不能直接打开；prefill 需要 SGLang 等价的 bulk dispatch/combine、hook/event、shared expert
   overlap 和 expert placement 整体数据面；
3. profile 服务已正常停止，源码保持与当前 HEAD 一致；实验结束后 8 卡占用程序已恢复，8 卡
   均由同一 reservation 进程占用约 71.8 GiB。

### 16.95.10 DeepEP low-latency 扩展到 prefill：首次请求失败且显存过高，已撤回

为了先验证“替换 MegaMoE rank-arrival 数据面”能否回收 16.95.9 中约 1.5--1.6 s 的等待，
本轮没有直接扩写尚不存在的 native bulk DeepEP ABI，而是做了改动更小的隔离实验：把已经
验证过的 low-latency packed buffer 的 `max_dispatch_tokens_per_rank` 从 1 临时扩大到 320，
允许 SP prefill 的 2--320 rows/rank 进入 DeepEP；decode 明确保留原 MegaMoE，避免把 16.43.11
已知约 20.7 ms 的 TPOT 回退带入本轮。2.5K/EP8 的最大 local shard 是 313 rows，因此 320
覆盖目标形状而不改变 SP 切分。

实验使用 `XLLM_ENABLE_MUSA_DEEP_EP=ON` 和已有正式 install root
`/data/nfs_shared/jiaming.wang/test/deep_ep_native_install_5.1` 完成整库编译、plugin staging、
`xllm`/`spawn_worker` 链接。服务正常加载权重并在 8010 完成启动，说明失败不是 CMake、动态
库或模型加载问题。随后第一条 `64+32` 计数请求即失败：客户端约 5.6 s 后得到

```text
stream completed without a content token
```

没有 TTFT、TPOT 或精度结果。请求后 API health 已不可连接，而 8 个 worker 仍各占约
63.7 GiB；扩大后的 packed activation、scale、expert output 和 low-latency symmetric/RDMA
buffer 在每卡造成很大的常驻开销。人工终止服务后 8 个 worker均报告 status 0，但进程 teardown
最终打印 `Segfault encountered`。这与“已经进入 collective epoch 后不能单 rank fallback”的
风险一致；不能把本次失败包装成正常 fallback，也不能继续用长序列验证。

失败原因与边界：low-latency layout 的第二维按
`num_ranks * max_dispatch_tokens_per_rank` 为每个 local expert 预留，扩大到 320 会把 decode
小 M 设计放大为大块稀疏 packed workspace；它不是 SGLang prefill 使用的 intranode bulk
layout。即使能消除当前 collective hang，这种显存复杂度和 masked GEMM padding 也不适合作为
2.5K prefill 正式路径。实验代码已完整撤回，CMake cache 恢复
`XLLM_ENABLE_MUSA_DEEP_EP=OFF`；后续不得再通过增大 low-latency buffer 重复尝试。正确方向是
新增纯 C++ intranode **normal/bulk** IPC 初始化、layout/dispatch/combine ABI，再接连续 grouped
FP8 expert GEMM 与 shared-expert overlap；decode 继续保持当前 MegaMoE，直到新的路径单独证明
TPOT不回退。

### 16.95.11 DeepEP normal/bulk prefill：动态容量、固定 worst-token 与 128 对齐容量对比

本轮把 16.95.10 中“不能通过扩大 low-latency buffer 伪装 prefill”的结论落实为正式
DeepEP normal/bulk 数据面实验。只读参考的是
`/data/nfs_shared/jiaming.wang/test/DeepEP` 和
`/data/nfs_shared/jiaming.wang/test/workspace_fp8/sglang`；其中 SGLang 的 normal dispatcher
显式传入 `expert_alignment=DEEPGEMM_BLOCK_M`，当前机器上的值为 128。xLLM 侧通过运行时
加载 `libdeep_ep_native.so` 的 normal ABI，使用 MUSA IPC handle、8-rank allgather 建立
intranode buffer，然后在 prefill（`input.size(0)>1`）走 dispatch → grouped FP8 AOT → combine；
decode 仍保留 MegaMoE，避免污染已验证的 TPOT 基线。

实现要点如下：

* `deepseek_v4_deep_ep.cpp` 从 low-latency ABI 切换到
  `deep_ep_native_normal_{create,get_ipc_handle,sync,dispatch,combine}`。所有 rank 交换完整
  MUSA IPC handle；normal dispatch 返回 `recv_x`、已经转换到目标 rank local namespace 的
  `recv_topk_idx`、weights 和 `num_recv_tokens_per_expert`。
* `deepseek_v4_moe.cpp` 不再对 `recv_topk_idx` 做第二次 global→local 映射；此前的重复映射
  会让非 0 rank 的路由错误。dispatch 后若 grouped FP8 失败直接报错，不能在 collective
  epoch 中静默 fallback，否则会导致 rank desync/hang。
* donor `csrc/deep_ep_native.cpp` 的 normal dispatch 固定
  `expert_alignment=128`、`num_worst_tokens=0`。后者保留真实计数并由 normal buffer 轮询
  device counter；xLLM 把各 expert 返回计数求和作为 grouped FP8 的
  `padded_assignment_rows`，避免再次使用过大的 capacity-factor=8 上限。
* grouped FP8 计算实际命中 Mate `ragged_moe_gemm_8bit` 及 fused SwiGLU/FP8 quant。日志中
  可见 `M=2816/2944/3200... alignment_m=128`，因此本轮不是之前的 Torch composite
  `index_copy_` fallback。编译完成后 plugin 已 staged 到 xLLM executable 目录。

实验前停止 8 卡 reservation，实验结束停止服务并恢复
`tools/musa_gpu_reservation.sh start 0,1,2,3,4,5,6,7 70`。全部请求使用同一
`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`、EP8/SP8、eager、schedule overlap、Mate
DSA/indexer/weighted-sum/HC pre 配置。证据目录为 `logs/goal_deepep_*_0728/`。

| 实验 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 | 结论 |
|---|---:|---:|---:|---|---|
| normal 动态容量，64+32 cold | 5693.608 | 40.354 | 24.78 | `1..16` PASS | 正确，冷启动不作稳态 |
| normal 动态容量，64+32 hot | 793.865 | 37.890 | 26.39 | `1..16` PASS | 短请求快，但非 2.5K 口径 |
| normal 动态容量，2.5K+128 hot | 2958.861 | 54.814 | 18.24 | `1..64` PASS | TTFT/TPOT 均退化，拒绝默认 |
| `num_worst_tokens=x.size(0)*8`，2.5K+128 hot | 3071.673 | 54.902 | 18.21 | `1..64` PASS | 去掉 CPU poll 但 padding 变大，失败并撤回 |
| normal + expert alignment=128，64+32 hot | 736.010 | 38.918 | 25.69 | `1..16` PASS | AOT/路由正确 |
| normal + expert alignment=128，2.5K+128 hot | **2825.237** | **52.462** | **19.06** | `1..64` PASS | 比动态容量少约 134 ms，但仍不达标，拒绝默认 |

首个 2.5K 请求仍包含大 shape 的 lazy 初始化；上述 hot 是相同服务内第二个同形状请求。
128 对齐只减少 grouped GEMM 的 padding，不能消除 rank-arrival、EP IPC/collective、HC/TP
同步和 host 调度。`num_worst_tokens` 实验虽然理论上能避免动态计数轮询，但 normal buffer
按 worst capacity 为每个 expert 预留 packed workspace，导致内存/搬运和 masked GEMM 成本
增加，TTFT 反而上升；不是 correctness 问题。

本轮没有把 2.5K+1.5K 继续跑满：候选在热态 2.5K+128 已经违反 TPOT 不劣于 48--49 ms 和
TTFT<500 ms 的接受闸门，继续跑长 decode 不可能成为合格版本；短请求的 `1..64 PASS` 仅
说明 normal dispatch/combine 与 Mate AOT 没有立即破坏精度。最终严格 1..750 仍需在恢复的
correctness-first 基线上单独复核。

### 16.95.12 当前结论与下一步：需要异步 bulk data plane，而不是继续调 capacity

16.95.9 的全层 profile 已给出 layer 1--42 critical path 约 2044 ms，逐 rank 最小的必要
计算约 536 ms；本轮 aligned normal DeepEP 只回收约 134 ms，说明目标 TTFT<500 ms 已经逼近
必要计算下界。SGLang 的优势不是单独一个 `ragged_moe_gemm_8bit`：其 normal dispatcher
通过 device event/hook 把 dispatch、DeepGEMM pre-permute、grouped GEMM、post-permute 和
combine 串成异步流水；shared expert 也在辅助流重叠。xLLM 当前 native API 是同步调用
（`sync=false` 但 xLLM 立即消费返回 tensor，且没有跨阶段 event/hook），因此 rank-arrival
与 host 调度仍落在 TTFT critical path。

后续只保留两个有明确收益可能的方向：

1. 为 normal/bulk ABI 增加 device event/ready-token，先 dispatch 后在通信流上预取/分桶，
   grouped FP8 在计算流等待 event；combine 同样以 event 连接，不能在 host 轮询每个 expert。
2. 对齐 SGLang 的 DeepGEMM pre/post-permute 和 shared-expert overlap，要求同一二进制、同一
   权重、同一 prompt 下分别测纯计算 Graph、Graph 内通信、Graph 外通信和 piecewise replay。

在这两项接入并通过 `1..750` 前，`XLLM_ENABLE_MUSA_DEEP_EP` 保持显式实验开关，不把当前
normal/bulk 候选设为默认；失败必须回到原 MegaMoE/FP8 grouped 路径。实验结束时 8 卡
reservation 已恢复，未遗留运行中的 xLLM 服务。

### 16.95.13 FP8 activation communication：真实接入成功，但只回收约 69 ms，未通过性能闸门

SGLang normal DeepEP 默认不以 BF16 发送 hidden states；在
`python/sglang/srt/layers/moe/token_dispatcher/deepep.py` 中，若没有显式打开
`SGLANG_DEEPEP_BF16_DISPATCH`，会先做 128-column block FP8 quant，再把 FP8 和 E8M0
兼容的 scale 一起送入 DeepEP。为验证这一差异，本轮在 MUSA 路径新增了仅供 DeepEP prefill
实验使用的 FP8 activation data plane：

1. `forward_deep_ep()` 用已有 MUSA `fp8_blockwise_quantize()` 把 BF16 local input 量化为
   `[M,4096]` FP8 和 `[M,32]` float scale；decode/MegaMoE 不进入该路径。
2. donor `deep_ep_native` normal ABI 增加 `x_scales`/`recv_x_scales`，normal intranode
   dispatch 传输 FP8 payload 和 scale；IPC、top-k、alignment=128 和 combine 逻辑不变。
3. `deepseek_v4_fp8_moe_metadata.cu` 新增 MUSA-only
   `prequantized_fp8_scatter_kernel`。它沿用原来的 device metadata，直接把收到的 FP8
   token/scale 复制到 expert-major padded rows，避免 dispatch 后再把 BF16 反复量化；Mate
   `ragged_moe_gemm_8bit` 继续消费同样的 FP8/scale contract。
4. 所有检查失败仍在 dispatch 之前返回原路径；dispatch 成功后 grouped AOT 失败直接报错，
   不允许 rank-local fallback 破坏 collective。新路径没有增加环境变量。

编译链为 donor `build-native` → 更新
`/data/nfs_shared/jiaming.wang/test/deep_ep_native_install_5.1/{include,lib}` → xLLM
`deepseek_v4_musa_layers/xllm/spawn_worker`。服务日志确认 8 个 rank 都出现
`prequantized DeepEP scatter active`、Mate `ragged_moe_gemm_8bit active` 和
`normal/bulk prefill routed MoE active`，所以本轮不是 silent fallback。证据目录：
`logs/goal_deepep_fp8_comm_0728/`。

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 | 参考 |
|---|---:|---:|---:|---|---|
| 64+32 cold | 5604.888 | 40.685 | 24.58 | `1..16` PASS | 初始化/FP8 AOT 首次开销 |
| 64+32 hot | **721.392** | **39.096** | **25.58** | `1..16` PASS | aligned BF16 736.010/38.918 |
| 2.5K+128 first | 7850.583 | 51.041 | 19.59 | `1..64` PASS | 大 shape lazy init |
| 2.5K+128 hot | **2756.067** | **52.475** | **19.06** | `1..64` PASS | aligned BF16 2825.237/52.462 |

与上一轮 aligned BF16 normal/bulk 相比，2.5K 热态 TTFT 下降约 69 ms（约 2.4%），TPOT
没有改善且仍约 52.5 ms/token。短序列数字和 2.5K `1..64` 都正确，但没有达到 TTFT<500 ms，
也违反 TPOT 不劣于 48--49 ms 的要求，因此该候选不晋升为默认。服务停止后 8 卡 reservation
按 `tools/musa_gpu_reservation.sh foreground 0,1,2,3,4,5,6,7 70` 恢复。

失败原因不是 FP8 精度或 grouped AOT：量化契约、路由、Mate kernel 均命中。剩余差值来自
每层动态 `get_dispatch_layout`/CPU counter poll、normal dispatch/combine 的 rank-arrival
等待、HC/TP collective 和层间 host 调度；仅减少通信字节无法把约 2.3 s critical path 压到
500 ms。后续应把 SGLang 的 async event/hook、DeepGEMM pre/post-permute、shared-expert
overlap 一起迁移，而不是继续微调 FP8 scale 或 capacity。

### 16.95.14 本轮工作树与安全边界

FP8 communication 代码和 normal/bulk ABI 改动保留在工作树，作为后续异步 data-plane 的
实验基础；由于当前候选未通过严格门槛，默认构建应使用
`-DXLLM_ENABLE_MUSA_DEEP_EP=OFF`，生产/基准基线回到原 MegaMoE/FP8 grouped 路径。恢复
默认前需要重新编译并至少通过短数学题、`1..750` 长 decode、2.5K+1.5K 无 hang/stale
allocation；未完成这些验证不得宣称最终性能提升。

### 16.95.15 默认构建回归：custom-allreduce 连接断开，MCCL-only 恢复请求通过

将 CMake cache 切到 `XLLM_ENABLE_MUSA_DEEP_EP=OFF` 后，先按生产配置（脚本默认启用
`XLLM_USE_CUSTOM_ALLREDUCE=1`）启动 8 卡服务，并执行
`deepseek_v4_flash_accuracy_cases.py run --suite smoke`。第一个 `short_qa_beijing` 请求
超时，报告 `logs/goal_baseline_after_fp8_0728/smoke.json` 为 `passed=false`；服务随后返回
HTTP 503，日志反复出现 `comm_channel.cpp:75 Health check failed ... 10.20.34.25:44869`，
最终为 `HealthReporter: cluster is unhealthy, reason: Worker 7 disconnected`。没有把这次
失败解释为模型精度失败：请求没有完成，`canonical` 为空；同时也没有把它归因到 FP8/DeepEP，
因为该二进制的 DeepEP 已关闭，且新请求未执行 normal dispatch。

为隔离通信层，停止该服务后在新端口 8015、同一权重/8 卡/其余参数不变，仅设
`XLLM_USE_CUSTOM_ALLREDUCE=0` 使用 MCCL-only 重启。短 `64+32` 数字请求连续两次均通过
`1..16`，服务未断连：

| 配置 | 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---|---:|---:|---:|---|
| MCCL-only cold | 64+32 | 4562.585 | 86.764 | 11.526 | `1..16` PASS |
| MCCL-only hot | 64+32 | 548.355 | 71.842 | 13.920 | `1..16` PASS |

MCCL-only 的 TPOT 明显低于启用 custom-allreduce 的历史 38--49 ms/token，因此它只证明
“当前 custom-allreduce/远端 comm channel 可能是回归 smoke 断连的隔离因素”，不是性能候选。
后续正式性能必须恢复 custom-allreduce 并先完成连接/worker 稳定性检查；在这项检查通过前，
任何 MCCL-only 数字都不能与 SGLang 或历史最佳性能直接比较。该次 smoke 挂起、服务停止后
常见的 teardown segfault 均保留在日志，不修改 custom-allreduce 源码。

### 16.95.16 设备状态阻断：MUSA initialization error 不是新的算法结果

在上述服务退出后，尝试以 `XLLM_USE_CUSTOM_ALLREDUCE=0`、新端口 8015 和新的 master
地址重启一个最小恢复服务，8 个 worker 均在 `c10::musa::SetDevice` 阶段报
`MUSA error: initialization error`，没有进入模型加载、请求处理或算子路径。因此这次不能
作为精度失败、TTFT/TPOT 性能结果或 DeepEP 回归来解释；它发生在设备上下文创建之前，属于
当前容器/驱动状态异常。对应日志为
`logs/goal_baseline_mcccl_recovery_0728_v2/`。

本次诊断还观察到容器内没有 `/dev/musa*`（`/dev` 只剩基础伪设备），且
`mthreads-gmi -q` 返回 `failed to load driver`；因此在设备节点和驱动恢复前继续启动服务
没有意义。8014 上一次失败留下的监听器也不能再复用，后续应使用新的端口。

恢复门槛：先由宿主机/容器运行时恢复 MUSA 设备映射，并用单卡
`torch_musa` 初始化 smoke 验证；再重新启动 8 卡短请求，确认 custom-allreduce/MCCL
连接稳定，最后才恢复 2.5K+1.5K 严格测试。当前 8 卡 reservation 未重新启动；在不做实验
期间应执行 `tools/musa_gpu_reservation.sh foreground 0,1,2,3,4,5,6,7 70`，并在实验前
显式 `stop` 释放。本轮尝试恢复 reservation 也因同一原因失败：
`musa_gpu_reservation.sh foreground ...` 记录 `MUSA driver initialization failed`、
`MUSA is not available` 和 `CreatePlatform failed`，未实际占用显存。设备恢复后必须重新
启动并用 `status` 确认 `RUNNING`，否则不能声称满足“非实验期间占卡”。该状态不改变
16.95.13 的性能结论，也不允许宣称 TTFT<500 ms。

### 16.95.17 Full-access 复核：16.95.16 是 sandbox 可见性，不是宿主驱动损坏

后续把会话权限切到 `danger-full-access` 后重新检查，宿主管理面正常：
`mthreads-gmi` 能看到 8 张 MTT S5000、driver 3.3.5-server、每卡 0 MiB；单卡
`torch_musa` smoke 成功输出 `[0,1,...,7]` 和设备名。随后
`musa_gpu_reservation.sh foreground 0,1,2,3,4,5,6,7 70` 实际使 8 卡各占约
71835 MiB，释放后又回到 0 MiB。因此 16.95.16 中 `/dev/musa*` 缺失、
`failed to load driver` 和 reservation 启动失败，准确分类应是当时 **managed sandbox
看不到宿主 GPU 设备节点**；不能据此认定宿主驱动损坏，也不需要 whole-device reset。

在 full-access 下用默认 DeepEP-OFF 二进制、custom-allreduce ON、EP8/SP8/eager、历史通过
开关重新启动 8016。服务健康且连续完成三档请求，证明 16.95.15 的 worker 断连不是稳定
复现的 custom-allreduce 必现错误：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5042.965 | 38.049 | 26.282 | `1..16` PASS |
| 2.5K+128 cold | 7433.647 | 53.078 | 18.840 | `1..64` PASS |
| 2.5K+128 hot | 2570.410 | 53.560 | 18.671 | `1..64` PASS |
| 2.5K+1.5K strict | **2657.197** | **49.399** | **20.243** | `1..750` PASS |

证据目录为 `logs/goal_clean_custom_ar_0729/`。严格请求完成 1500 token，无 hang、stale
allocation 或数字重复。它恢复了可信正确性基线，但没有刷新历史最好
`1974.372/48.489/20.623`；当前 TTFT 仍远高于 500 ms，TPOT 也略差于 48--49 ms 门槛，
所以不能把本轮记为性能收益。实验服务已停止；非实验阶段继续使用 8 卡 reservation。

### 16.95.18 Expert 路由分布、SGLang 冗余专家仿真与 NUMA 单变量复核

为判断 2.5K prefill 的跨 rank 等待是否主要来自连续 expert placement，本轮只在已有
`XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL=1` 诊断开关下扩展
`log_mega_moe_route_profile()`：除了原有 token/route/rank 统计，再打印 256 个 logical
expert 的 `expert_counts`。该统计会把 device counter 拷回 CPU 并同步，因此只能用于归因，
不属于正常推理路径，也不能把开启 profile 后的 TTFT/TPOT 当作性能结果。默认不开启时
没有新增 CPU copy 或同步。

证据目录为 `logs/goal_route_expert_0729/`。`service.session.log` 对 2.5K prompt 记录了
43 层 x 8 个 source rank 的 344 条 `tokens=313` 路由数据；短请求和长 prompt 的 4-token
输出分别通过 `1..2`，但 profile/cold TTFT 分别为 5310.821 ms 和 7547.232 ms，只用于证明
路由统计没有立即破坏输出，不进入性能榜单。离线把每层 8 个 source rank 的计数相加后，
按不同 placement 重新计算每层最忙 destination rank 的 routed assignments，结果如下：

| placement | 每层 max/mean 平均值 | 最坏层 max/mean | 43 层 max-route 总和 | 相对当前 |
|---|---:|---:|---:|---:|
| xLLM 当前 E256、连续 32 expert/rank | 1.7379 | 2.6017 | 140346 | 基线 |
| SGLang trivial E288、32 个 redundant expert | 1.7889 | 2.7705 | 144463 | **+2.933%（更差）** |
| 固定 striped `logical_expert % 8` | - | - | 131621 | -6.22% |
| 单个全局 greedy map | - | - | 136079 | -3.04% |
| 每层独立 greedy、32 expert/rank 理论 oracle | - | - | 81582 | -41.87% |

SGLang trivial 映射严格按
`python/sglang/srt/eplb/expert_location.py` 复现：physical expert 为
`arange(288) % 256`、每 rank 36 个 physical expert；rank 7 优先使用 logical 0..31 的
本地副本，其余 rank 使用原 expert。
它在这条真实 prompt 上并未均衡最慢 rank，反而增加约 2.9% 的理论关键负载。因此不能把
“SGLang 配了 32 个冗余专家”直接解释为 388 ms TTFT，也不能无验证地把这一映射迁入 xLLM。
每层 oracle 表明 EPLB 存在理论上限，但要求 layer-specific weight placement、路由 remap 和
正确性处理；即使完全实现，也只能优化 MoE 不均衡部分，不能单独消除当前约 1.5--1.6 s 的
arrival/collective/host-stream critical path。

同一份 profile 还暴露出与路由量不成比例的 rank 非对称：43 层 MegaMoE 内部 device-event
累计中，rank 0--3 的 total 分别约 604.068、609.609、606.240、623.558 ms，rank 4--7
分别约 231.186、227.913、198.593、191.046 ms。按每层最大值汇总，quantize 约
86.827 ms（其中 layer 0 首 shape 初始化 70.871 ms）、stage1+handoff 约 518.631 ms、
stage2 约 71.025 ms、total 约 646.972 ms。事件计时会把异步等待归到下一同步点，不能把
这些数简单相加为独立 kernel 时间；但它再次说明下一步应拆解 rank arrival、dispatch 和
handoff，而不是仅按 expert count 修改一个 GEMM。

另外用默认 DeepEP-OFF、custom-allreduce ON、EP8/SP8/eager 的相同二进制，仅设置既有
`XLLM_DISABLE_NUMA_AFFINITY=1` 做单变量 A/B。证据目录为 `logs/goal_numa_off_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5090.198 | 39.027 | 25.624 | `1..16` PASS |
| 64+32 hot | 559.648 | 38.689 | 25.847 | `1..16` PASS |
| 2.5K+128 cold | 7269.819 | 60.525 | 16.522 | `1..64` PASS |
| 2.5K+128 hot | 2514.314 | 59.934 | 16.685 | `1..64` PASS |

相对 16.95.17 的热态 2570.410/53.560，关闭 NUMA 仅回收约 56 ms TTFT，却使 TPOT 恶化
6.374 ms/token；同时仍显著慢于历史严格最佳 1974.372/48.489。该配置违反“TPOT 不劣于
48--49 ms”的硬门槛，已拒绝，未浪费时间继续跑 2.5K+1.5K。实验服务已完全停止，8 卡
reservation 已恢复并确认每卡约 71835 MiB。

本轮结论是：默认 SGLang 冗余专家和 NUMA 绑定都不是当前数量级差距的主因。优先级转为
同机核对 SGLang 数据面，或在 xLLM DeepEP normal/bulk 路径内分别测量 layout/CPU poll、
dispatch、pre-permute、W13、activation、W2、post-permute 与 combine 的 host/device 边界，
据此决定是否迁移异步 event/hook 和 DeepGEMM pre/post-permute。

### 16.95.19 DeepEP normal/bulk staged profile：dispatch 是 2.5K prefill 第一瓶颈

在已有 `XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL=1` 诊断开关下，为
`DeepseekV4MoEImpl::forward_deep_ep()` 增加同步 staged profile。该开关开启时分别在 FP8
quantize、native dispatch、device metadata、grouped FP8 compute 和 native combine 后执行
`musaDeviceSynchronize()` 并记录 host 单调时钟；grouped FP8 内部再分为 route、prequantized
scatter、W13、activation/quantize、W2 和 restore/combine。默认不开启时只有布尔分支，不增加
CPU copy、设备同步或新环境变量。由于每层每阶段均强制同步，本节的端到端 TTFT/TPOT **只用于
正确性和覆盖验证，不能作为性能结果**。

证据目录为 `logs/goal_deepep_stage_profile_0729/`。同一服务先后完成 `64+4` 和 `2500+4`
请求，均通过 `1..2`；2.5K 请求产生 43 层 x 8 rank 共 344 条 stage 记录和 344 条 grouped
记录，且 8 rank 均命中 native normal/bulk、prequantized DeepEP scatter 和 Mate grouped FP8，
没有 silent fallback。同步 profile 下 2.5K 请求为 7661.583 ms TTFT、117.390 ms/token，不能
与正常配置的 2570.410/53.560 或严格最佳 1974.372/48.489 比较。

对 layer 1--42 分别取 8 rank 的阶段最大值并求和，得到下列 critical-path 近似值：

| 阶段 | 42 层 rank-max 累计 | 所有 rank 调用平均 | 观察 |
|---|---:|---:|---|
| FP8 quantize | 53.399 ms | 0.416 ms | 不是主瓶颈，但有少量 2.5 ms 长尾 |
| native dispatch | **528.555 ms** | **7.101 ms** | 第一瓶颈，包含 layout、通信和同步等待 |
| device metadata | 9.034 ms | 0.083 ms | 已不是原先 float index fallback 问题 |
| grouped FP8 compute | 209.603 ms | 3.904 ms | 第二瓶颈，Mate AOT 实际命中 |
| native combine | 122.892 ms | 1.990 ms | 第三瓶颈 |
| 完整 DeepEP routed 段 | **807.776 ms** | 13.493 ms | 各阶段 max 不可简单相加，完整段以 total 为准 |

grouped FP8 的 42 层 rank-max 细分累计为：route 27.296 ms、scatter 22.592 ms、W13
48.756 ms、activation 15.440 ms、W2 44.737 ms、restore/combine **76.764 ms**。因此继续只
调整 W13/W2 GEMM 最多处理约 94 ms 的 profile 上界，不能消除 528.555 ms dispatch。

dispatch 还存在稳定的半机不对称：layer 1--42 中 rank 0--3 平均 11.674 ms/层，中位数
11.764 ms；rank 4--7 平均 2.528 ms/层，中位数 2.180 ms，前者约为后者 4.6 倍。进程 affinity
和设备拓扑已经核实：GPU 0--3/worker 0--3 绑定 NUMA0 的 `0-31,64-95`，GPU 4--7/worker
4--7 绑定 NUMA1 的 `32-63,96-127`，没有 rank 绑错 NUMA。此前完全关闭 NUMA 又使 TPOT
恶化，因此当前不能把该不对称简单归因于 xLLM NUMA 绑定；更可能是 synchronous normal
dispatch 的 rank-arrival/通信等待被计在不同 rank 上。

donor 当前固定使用 `Config(20, 6, 256, 6, 128)`，而同一 MUSA DeepEP 的
`tests/test_intranode.py` 使用 48 SM；SGLang 本机历史测试也明确记录过 `DeepEP only 20 SM`
的次优配置警告。下一项单变量实验先把 normal dispatch/combine 调到 48 SM，保留 FP8 payload、
alignment=128 和所有数学逻辑；若短题不通过、出现 hang，或 2.5K 热态没有明确收益则立即回退。
若 48 SM 仍不能缩小 dispatch critical path，下一优先级是迁移 SGLang 的 comm-stream
`previous_event + async_finish + current_stream_wait` 调度，而不是继续增加同步点。

48-SM 单变量实验已完成并回退，证据目录为 `logs/goal_deepep_48sms_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5587.592 | 40.403 | 24.751 | `1..16` PASS |
| 64+32 hot | 742.037 | 38.674 | 25.857 | `1..16` PASS |
| 2.5K+128 cold | 7738.594 | 51.887 | 19.273 | `1..64` PASS |
| 2.5K+128 hot | 2746.504 | 51.148 | 19.551 | `1..64` PASS |

与 20-SM FP8 communication 的热态 2756.067/52.475 相比，TTFT 只下降 9.563 ms
（0.35%，不足以越过运行噪声），TPOT 改善 1.327 ms；同时 TTFT 仍比 DeepEP-OFF clean
baseline 的 2570.410 ms 更慢，TPOT 也没有达到 48--49 ms 门槛。因此 48 SM 不作为候选，
donor 常量已恢复 20，未运行浪费时间的 1.5K strict decode。该结果也说明 528 ms profile
dispatch 并非简单的 SM 数不足，而主要是同步 normal 调度/arrival 等待。

### 16.95.20 固定容量跳过 host poll：正确但没有收益，已完整回退

为验证 staged profile 中的 dispatch 长尾是否主要来自 mapped-host counter poll，donor 曾临时
把 `intranode_dispatch` 的 `num_worst_tokens` 设为 `local_tokens * 8`。这个上界成立是因为一个
source token 即使命中同一 destination rank 的多个 expert，也只向该 rank 发送一次；DeepEP
内核会把未使用的 `recv_topk_idx` 尾部清成 -1，combine 又按真实 rank-prefix 发送，因此短题和
2.5K `1..64` 均正确，没有 hang 或尾部污染。

问题在于 xLLM grouped FP8 仍需一个静态 padded expert-row 容量。默认 capacity factor=8 时按
安全全量上界处理大量无效尾部，证据 `logs/goal_deepep_no_host_poll_0729/`：2.5K+128 cold
7799.175/50.788，hot **3121.728/52.020**，虽然正确但 TTFT 比 host-poll 版本明显更差。
随后仅把既有 capacity factor 调为 1.0，真实 profile 的最大 6144 rows 低于该 prompt 的 6656
rows 容量，证据 `logs/goal_deepep_no_poll_cap1_0729/`：cold 7589.152/53.584，hot
**2758.621/52.841**，仍与原 host-poll 的 2756.067/52.475 相同，没有净收益。

因此 staged profile 的 528.555 ms dispatch 不能解释为可直接删除的 CPU poll；强制逐阶段同步
把 rank-arrival 和前序异步工作归入了该阶段。经验 factor=1 也不能作为正式默认，因为另一条
prompt 可能超过容量，collective 成功后无法安全做 rank-local fallback。固定容量 donor、xLLM
的 zero-row sentinel 和 48-SM 实验代码均已回退；下一轮不再沿该方向微调，改为在 DeepEP-OFF
可信路径上用 device events 识别 attention、MoE、collective 和层间空洞的真实 critical path。

### 16.95.21 Mate paged-FP8 indexer prefill：核心 AOT 正确，但临时格式桥端到端退化，已回退

根据 SGLang `dsv4/indexer.py` 的 prefill 路径，本轮单独提取并验证 Mate
`fp8_paged_mqa_logits`。目标固定为 SP8 下单 rank 的 H64/D128、query rows 309/313、C4 KV
rows 625、Mate page size 64。Mate 的物理 cache ABI 不是逐 token 的 `[128-byte FP8,
4-byte scale]` 交错，而是每个 64-token page 先连续存 `64*128` 个 E4M3 值，再连续存
`64*4` 字节 FP32 row scale；最初按逻辑 tensor shape 交错打包会产生 NaN，改成 page 内分区
布局后，195625 个输出全部 finite。与 FP8 反量化 reference 相比 max abs error
`0.0017929`、mean abs error `0.00026799`，动态 causal context 的两个边界区间 worst error
分别为 `0.0009079` 和 `0.0021591`；核心 AOT 单次约 `22.26 us`。

独立测试还暴露了环境问题：系统 `tvm_ffi` editable Python 安装指向已经不存在的
`/workspace/tvm-ffi`。测试临时使用通用 0.1.9 Python 源码、已安装的 MUSA `core.so`，并修正
MUSA home/include/lib 查找；这只是测试环境 workaround，没有写入 xLLM 运行时或新增环境变量。

第一次模型级 bridge 做了以下工作：

1. 以 MUSA-only `.cu` 在当前 stream 上把 BF16 query 按 head 量化成 E4M3，并把 q scale 融入
   已带模型 scale 的 head weight；
2. 把 xLLM 当前 BF16/INT8 gather 后的连续 index KV 临时打包成 Mate block-64 FP8 cache；
3. 在 device 上生成 causal `context_lens`、identity page table 和 schedule metadata；
4. 调用 `mqa_logits_metadata_b320` 与
   `mate_jit_fp8_paged_mqa_logits_n1_h64_d128_kv64_ctx2d`，失败时保留原 Torch scorer；
5. 精确 guard 为 BF16 contiguous query/KV、FP32 weight、H64/D128、rows 257..320、aligned
   batch 320 且 AOT artifact 存在，未增加新环境变量。

编译时直接引入 `ATen/DLConvertor.h` 会让 Torch 的旧 DLPack header 先于 TVM-FFI 的 FP8
header 被选中，缺少 FP8 enum 而失败；改为 `torch::from_blob` 包装 FFI allocation，并在 deleter
持有 `ffi::Tensor` 后构建通过。8 rank 服务日志均确认 Mate scorer 命中，rows 为 309/313、
KV rows 为 625，不是 silent fallback。

短 `2.5K+4`、数字 `1 2` 的结果如下；所有请求均通过短正确性，但短 decode 的 TPOT 只用于
筛选，不作为 1.5K 稳态结论：

| 配置 | cold TTFT ms | 三次 hot TTFT ms | hot 中位数 ms | 结论 |
|---|---:|---|---:|---|
| 既有 fused-HC control | 7177.136 | 1927.701 / 1919.575 / 1984.686 | **1927.701** | 当前短请求参考 |
| 临时 Mate cache bridge | 11743.646 | 2387.735 / 2336.556 / 2393.298 | **2387.735** | 比 control 慢约 460 ms |
| 直接复用本层 BF16 `index_seq`，跳过 INT8 gather/dequant | 11832.221 | 2362.677 / 2327.293 / 2306.695 | **2327.293** | 比上一版回收约 60 ms，仍慢约 400 ms |

证据目录分别为 `logs/goal_hc_metadata_clean_0729_v2/`、
`logs/goal_fp8_indexer_prefill_0729/` 和
`logs/goal_fp8_indexer_prefill_reuse_0729/`。最后一版服务端热 TTFT 为 1848--1881 ms，客户端
仍为 2307--2363 ms；比较统一采用同一 benchmark 客户端口径，不能混用服务端计时。

失败原因不是 AOT 数值或 core GEMM，而是接入层仍在每个 C4 layer 重做临时 FP8 cache pack、
FFI 输出 allocation/view，同时保留了 generic causal mask 和 Torch topk；第一版还包含
INT8 cache gather/dequant。直接复用 `index_seq` 证明 gather 只占约 60 ms，无法抵消其余桥接
开销。SGLang 的快路径从 compressor 开始就把 index KV 持久存为 Mate-compatible FP8+scale，
并接 `topk_transform_512`，不会每层先写 xLLM INT8 cache、再反量化和重打包。因此不能仅移植
`fp8_paged_mqa_logits` 一个调用。

该候选未达到 TTFT<500 ms，也明显劣于当前可信 2.5K+1.5K 最好
`1708.028/48.401/20.661`，所以没有运行 1.5K decode、没有晋升默认、没有提交。临时 `.cu`、
CMake/header/callsite 和 BF16 lifecycle 改动均已完整回退；已验证有约 103--119 ms 收益的
device-side causal metadata 改动保留。后续若继续 indexer 方向，必须一次性完成持久 FP8 cache
写入、paged MQA、causal topk transform 的整条 pipeline，或修改 AOT 直接消费现有分离 cache；
不得再次用逐层临时格式桥宣称算子接入收益。

### 16.95.22 当前 prefill critical path：MegaMoE stage1 后逐层排队，SGLang 队列环境直接复制会 hang

在回退 Mate indexer bridge 后，重新分析当前保留版本的 8-rank trace：
`logs/goal_indexer_device_valid_profile_0729/trace/*.json`。以 rank0 第一条 prefill kernel 到第一条
decode kernel 为边界，共有 6275 个 device kernel，device span 为 1947.7 ms，kernel duration
求和 724.7 ms，其余约 1223.0 ms 是 kernel 之间的空洞。各 rank 的关键统计如下：

| rank | device span ms | kernel sum ms | device gap ms | MegaMoE stage1 ms | stage2 ms | allgather ms |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1947.7 | 724.7 | 1223.0 | 478.2 | 53.2 | 35.0 |
| 1 | 1947.4 | 676.8 | 1270.6 | 419.0 | 57.4 | - |
| 2 | 1947.4 | 713.3 | 1234.1 | 459.1 | 51.5 | - |
| 3 | 1947.7 | 747.8 | 1199.9 | 488.7 | 55.4 | - |
| 4 | 1947.4 | 310.8 | 1636.6 | 51.6 | 56.7 | - |
| 5 | 1947.5 | 350.8 | 1596.8 | 95.2 | 51.8 | - |
| 6 | 1947.3 | 371.9 | 1575.3 | 110.4 | 54.4 | - |
| 7 | 1947.4 | 365.0 | 1582.4 | 108.5 | 56.1 | - |

rank0 的最大 kernel 家族是 43 次 `MegaMoE stage1_320`，合计 478.179 ms；stage2 为
53.167 ms，allgather 约 35 ms，HC post 约 29.6 ms。更重要的是 layer 3--42 每层 stage1
之后都有一次约 27--34 ms 的 device idle，一共 41 个；这类空洞合计 rank0/rank1/rank2/rank3
约 1162/1219/1181/1148 ms，rank4--7 约 1525--1584 ms。CPU trace 同期可见
`musaLaunchKernel` 经常在 `aten::to -> _to_copy -> copy_` 下占 26--40 ms，而对应的小 copy
kernel 很晚才真正执行。因此这不是某个小 kernel 本身慢，而是 MegaMoE 跨 rank 到达不一致、
launch queue backpressure 或隐式同步把 host 提交卡住；仅融合 indexer/metadata 小 kernel 不可能
把约 1.7 s TTFT 降到 0.5 s。

同口径参考文档中的 SGLang EXTEND 每 rank 约 3594 个 kernel、device kernel sum
198.7--241.7 ms。其 DeepEP normal prefill 数据面由 layout/notify/dispatch/gather/scatter、
SwiGLU quant、combine/cached-notify 组成，通信相关 family 合计约 49 ms，grouped GEMM 主 family
约 38 ms；FP8 paged indexer logits/topk 是 sub-ms family。与之相比，xLLM 当前默认仍是
DeepEP-OFF 的 MegaMoE 路径，最大的差异已经从“缺一个 indexer AOT”收敛为“MoE 数据面、
grouped GEMM 和逐层调度队列没有形成 SGLang 的完整 pipeline”。

SGLang engine 启动时设置 `CUDA_DEVICE_MAX_CONNECTIONS=8`，当前 xLLM 未设置。为验证队列连接数
是否能缓解上述空洞，本轮只增加该变量，其余模型、并行、算子开关完全不变。证据
`logs/goal_max_connections8_0729/server.log` 显示 8 个 rank 均完成模型加载和 MegaMoE symmetric
buffer 初始化，但首个 2.5K 请求始终没有产生 first token，8 个 worker 均持续接近 99% CPU，
也没有进入 `first kernel epoch complete`；人工中止后清理服务，未得到可用性能或正确性结果。
这说明 SGLang 的连接数环境不能脱离其 DeepEP 调度/data plane 直接复制到当前 MegaMoE IPC 路径，
该实验按 **hang** 判失败并完整回退，不能设为默认。

实验后已恢复占卡程序，PID 22224，8 张物理卡各持有约 70 GiB。下一步优先精确对照 SGLang
normal DeepEP 的 event/stream/`async_finish` 顺序，并把 xLLM 现有 donor 的 control plane、数据传输、
shared expert 和 grouped GEMM 分段验证；任何 overlap 先过 2.5K 短 decode 正确性，再进入固定
2.5K+1.5K 闸门。若 donor 无法复制同样的数据面，继续调整 MegaMoE launch 参数的收益上限很低。

### 16.95.23 SGLang 式 normal-DeepEP event 顺序：短题通过，2.5K 首 token 即错误，已回退

进一步审计 SGLang `token_dispatcher/deepep.py` 后，normal dispatcher 的通用异步顺序为：

```text
FP8 quantize
  -> capture current-stream event
  -> dispatch hook 可在 current stream 排入独立 shared expert
  -> get_dispatch_layout(previous_event, async_finish=true,
                         allocate_on_comm_stream=true)
  -> dispatch(previous_event, async_finish=true,
              allocate_on_comm_stream=true)
  -> completion_event.current_stream_wait()
  -> grouped expert compute
```

xLLM 实验 donor 此前虽然有 `previous_event` 和 completion event，但 layout/dispatch 两处都传
`allocate_on_comm_stream=false`；xLLM 调用点又是在 native dispatch 返回后才启动 shared expert，
只能重叠数据传输尾部。为做严格单变量，本轮将 donor 两处 allocation 改到 comm stream，并把
xLLM 调整为 quantize → capture → shared expert → native dispatch → wait。donor native plugin、
install tree 和 `XLLM_ENABLE_MUSA_DEEP_EP=ON` 的 xLLM 均成功重建，8 rank 日志确认命中
normal/bulk、prequantized scatter 和 Mate `ragged_moe_gemm_8bit`，不是 silent fallback。

证据目录为 `logs/goal_deepep_sglang_order_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 | 结论 |
|---|---:|---:|---:|---|---|
| 64+32 cold | 5211.570 | 40.624 | 24.616 | `1..16` PASS | 初始化，不作稳态结论 |
| 64+32 hot | 699.800 | 39.082 | 25.587 | `1..16` PASS | 短 shape 未暴露竞态 |
| 2.5K+128 cold | 7247.815 | 52.032 | 19.219 | **FAIL，mismatch index=0** | 输出重复 prompt 指令，没有生成数字 1 |

2.5K 输出从第一个 token 即错误，内容反复生成 `Do not include any explanations...`，因此不是
尾部轻微数值误差，也不能把 7.25 s TTFT 当成可接受性能结果。与此前 shared-before-layout
实验一致，错误只在大 shape 暴露，说明当前 MUSA donor 的 event/allocator 生命周期、host
counter poll 或 current-stream 切换仍不具备 SGLang Python Buffer 的完整语义；仅把两个
allocation boolean 改为 true 不能修复。

还需要区分“源码支持的 hook”与“参考 benchmark 实际启用”：SGLang 对比文档的启动命令包含
`--disable-overlap-schedule`，没有 `--enable-single-batch-overlap`；shared expert fusion 也因
DSV4 clamp 规则被自动关闭。因此该次 388 ms 级 SGLang prefill 并不能归因于 shared/dispatch
hook overlap，本轮不能以“对齐 SGLang 实测配置”为由保留错误并发。其主要优势仍是完整
DeepEP normal data plane、W4A8 grouped pipeline、CP attention 和更少的 framework launch。

性能/精度闸门失败后，没有运行 1.5K decode。xLLM 调用顺序和 donor allocation 改动均已完整
回退；donor plugin 重新安装为 correctness-first 版本，xLLM 已重新配置并构建为
`XLLM_ENABLE_MUSA_DEEP_EP=OFF`。实验服务已停止，PID 30818 的占卡程序恢复，8 卡各约
71835 MiB。后续若再次尝试 async normal DeepEP，必须先在独立 8-rank microbenchmark 中对拍
313-row 的 routed output 和 shared output，并证明 event 后 tensor storage 生命周期正确；在此
之前不再把 shared overlap 放进整模试错。

### 16.95.24 DeepEP async combine：短题正确但仍慢于 DeepEP-OFF，两个变体均已回退

在上一节的 dispatch/shared 并发因 2.5K 首 token 错误而回退后，本轮只迁移 SGLang normal
DeepEP 的 combine 收尾语义，保持 dispatch、grouped FP8 compute、shared expert 顺序不变。donor
新增的实验接口以 `async_finish=true` 发起 combine，并把返回 event 交给 xLLM 在 current stream
等待；这样只改变 combine 的 host 返回和 stream wait，不引入 shared/dispatch 重叠。两个变体均
成功构建 donor native plugin 和 `XLLM_ENABLE_MUSA_DEEP_EP=ON` 的 xLLM，8 rank 日志确认命中
native DeepEP dispatch/combine 与 Mate ragged FP8 GEMM，不是 silent fallback。

变体 A 保持 `allocate_on_comm_stream=false`，证据目录为
`logs/goal_deepep_async_combine_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5573.328 | 40.866 | 24.470 | `1..16` PASS |
| 64+32 hot | 738.585 | 38.723 | 25.824 | `1..16` PASS |
| 2.5K+128 cold | 7435.439 | 51.732 | 19.330 | `1..64` PASS |
| 2.5K+128 hot | **2563.422** | **51.988** | **19.235** | `1..64` PASS |

与此前同步 DeepEP FP8 communication 热态约 2756.067/52.475 相比，该变体 TTFT 方向性改善约
193 ms，但 TPOT 基本不变；与固定正确性口径下的 DeepEP-OFF 最好结果
`1708.028/48.401/20.661` 相比仍明显退化，不能晋升。

变体 B 进一步仿照 SGLang combine 调用，把唯一的 combine 输出 allocation 改为
`allocate_on_comm_stream=true`；dispatch 仍同步，也没有 shared overlap。证据目录为
`logs/goal_deepep_async_combine_comm_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5251.262 | 40.683 | 24.581 | `1..16` PASS |
| 64+32 hot | 742.876 | 38.718 | 25.828 | `1..16` PASS |
| 2.5K+128 cold | 7288.048 | 50.946 | 19.629 | `1..64` PASS |
| 2.5K+128 hot | **2605.802** | **50.159** | **19.936** | `1..64` PASS |

相对变体 A，comm-stream allocation 的热态 TTFT 反而恶化约 42 ms，TPOT 改善约 1.83 ms，仍
没有达到 48--49 ms 门槛，也仍比 DeepEP-OFF 慢约 898 ms。该结果说明 combine 的 async host
返回只能回收部分调度时间，无法抵消当前 DeepEP dispatch、专家行重排、grouped compute 和
combine 整体数据面的额外成本；`allocate_on_comm_stream` 也不是可独立解决 TTFT 的开关。

两个变体都通过了短正确性和 2.5K+128 `1..64`，没有观察到 hang；但因为性能闸门明确失败，按
既定流程没有浪费资源运行 2.5K+1.5K strict，也不能据此声称 1..750 长正确性已验证。实验后已
删除 donor/xLLM 的 async-combine 接口与调用点，重新构建并安装同步 donor plugin，并把 xLLM
重新配置、构建为 `XLLM_ENABLE_MUSA_DEEP_EP=OFF`。当前可信最好结果仍是
`logs/goal_cpu_partition_0729/strict2500_1500_after_warm.json` 的
**1708.028 ms TTFT / 48.401 ms TPOT / 20.661 tok/s / 1..750 PASS**。

后续不再围绕单个 DeepEP boolean 做整模试错；优先对照产生 388 ms 级 TTFT 的 SGLang 基准
提交，核实其 FP8 expert pre-permute、grouped GEMM、post-permute/combine 与调度是否组成不同
pipeline，再选择可以单独 microbenchmark 和安全 fallback 的迁移单元。

### 16.95.25 DeepEP async-dispatch-only：正确但仍慢，SGLang 实测 pipeline 已核实

为把上一节的 combine 与 dispatch 分开，本轮又做了一个不含 shared-expert overlap 的单变量：
FP8 quantize 后 capture current-stream event，normal DeepEP 以 `async_finish=true` 发起 dispatch，
xLLM 立即在 current stream 等待 completion event，随后仍按原顺序运行 grouped FP8、shared
expert 和同步 combine。也就是说，该变体只减少 dispatch 的 host 阻塞，不让 shared GEMM 与
layout/notify/data transfer 并发，因而不会复现 16.95.23 的 shared-before-layout 竞态。

证据目录 `logs/goal_deepep_async_dispatch_only_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5393.663 | 40.039 | 24.976 | `1..16` PASS |
| 64+32 hot | 701.114 | 39.021 | 25.627 | `1..16` PASS |
| 2.5K+128 cold | 7339.075 | 52.515 | 19.042 | `1..64` PASS |
| 2.5K+128 hot | **2595.986** | **50.745** | **19.706** | `1..64` PASS |

该路径没有 hang 或短精度问题，说明 async dispatch 本身与 immediate wait 的 event 顺序可以正确
工作；但热态仍比 DeepEP-OFF 可信结果慢约 888 ms，TPOT 也慢约 2.34 ms。异步发起后立即等待只
改变 host 返回方式，没有形成可覆盖 critical path 的工作，因此没有进入 1.5K strict，实验改动
已回退，构建恢复 `XLLM_ENABLE_MUSA_DEEP_EP=OFF`。

同时精确核实了对比文档使用的 SGLang 对象
`bb40b49140eff4d9843cc9017ccf285a88180613`（2026-06-10），避免继续用当前 head 的 W4A8 专用
代码误判历史基准。该提交对 FP8 checkpoint 的实际 MoE 路径不是一个独立 DeepEP wrapper，而是
统一 `MoeRunner` pipeline：

```text
DeepEP normal dispatch
  -> ep_scatter / expert-contiguous pre-permute
  -> DeepGEMM FP8 W13
  -> fused SwiGLU + FP8 quant
  -> DeepGEMM FP8 W2
  -> ep_gather / restore
  -> DeepEP async combine
```

关键调用关系位于该提交的 `python/sglang/srt/layers/moe/ep_moe/layer.py`、
`moe_runner/deep_gemm.py`、`moe_runner/runner.py`、`token_dispatcher/deepep.py` 和
`quantization/fp8.py`。`deep_gemm.py` 的 pre-permute 先分配 expert-contiguous buffers、把 host
expert counts 复制到 device 后调用 `ep_scatter`，post 阶段用 `ep_gather`；dispatcher 对 dispatch
和 combine 使用独立 comm stream、captured event 与异步 allocation。该结构与 xLLM 当前
DeepEP-OFF MegaMoE、以及试验 donor 的 padded-ragged-Mate bridge 都不同。因此后续优化单位应是
完整的 pre/core/post pipeline 或能独立对拍的 scatter/gather 单元，不再把某个 `async_finish`
boolean 当作 SGLang 性能来源。

### 16.95.26 local grouped-FP8 prefill：SP 下语义错误，关闭 SP 后正确但退化 9 倍，已回退

基于 16.95.22 中 MegaMoE stage1 和逐层空洞占主要 TTFT 的证据，本轮测试了一个明确的隔离
候选：decode 保留已验证的 MegaMoE；prefill 绕过 MegaMoE，强制调用现有 Mate
`ragged_moe_gemm_8bit` grouped-FP8，再走 xLLM 原有 EP allreduce。为了避免 313 个 SP-local
token 被 `M>=513` 门控拒绝，还仅在该实验的 prefill 调用点开启 `allow_small_tokens`。

首先保持可信配置 `ENABLE_PREFILL_SP=true`。日志确认 8 rank 真实命中 fused quant-scatter、
Mate W13/W2 ragged FP8 GEMM 和 fused SwiGLU+quant；短 shape 的 capacity 为 4224 rows，并非
silent per-expert fallback。证据 `logs/goal_local_grouped_prefill_0729/`：64+32 cold 得到
4968.612 ms TTFT、40.333 ms TPOT、24.794 tok/s，但 **精度失败**，期望 `1..16`，实际数字仅
`10, 2`，正文为无关医学题片段。

失败原因是数据面语义而不是 FP8 core kernel：prefill-SP 后各 rank 的 8 个本地 row 对应不同
token 分片，本地 expert 输出仍保持相同 tensor shape；随后 allreduce 会把不同 token 位置相加。
MegaMoE/DeepEP 的 route dispatch 能保留 token origin，而 local expert + same-shape allreduce 只
适用于每个 rank 输入同一批 token，不能在 SP token shard 上作为 fallback。该变体因此在第一道
闸门即停止，没有做热态或长测。

为验证上述结论，再只把 `ENABLE_PREFILL_SP=false`，让所有 rank 复制同一 token batch；其余代码
和开关不变。证据 `logs/goal_local_grouped_prefill_nosp_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 10023.134 | 39.387 | 25.389 | `1..16` PASS |
| 64+32 hot | 1038.442 | 37.896 | 26.388 | `1..16` PASS |
| 2.5K+128 cold | 14962.969 | 71.366 | 14.012 | `1..64` PASS |
| 2.5K+128 hot | **15283.131** | **71.766** | **13.934** | `1..64` PASS |

关闭 SP 后正确性恢复，直接证明前一错误来自 token-shard/allreduce 合同；但 2.5K 热态 TTFT 从
可信最好 1708.028 ms 退化到 15283.131 ms，约 8.95 倍，TPOT 也从 48.401 ms 退化到
71.766 ms。原因是每 rank 重复完整 prefill attention/HC，并对 2500 token 做本地 expert
筛选、静态 padded grouped GEMM 和逐层 allreduce，完全抵消了绕开 MegaMoE 的收益。

两个变体都不满足晋升条件，没有运行 2.5K+1.5K strict。prefill-only MegaMoE gate 和
`allow_small_tokens` 调用改动已完整回退；结论是现有 local grouped-FP8 只能作为复制输入的
correctness fallback，不能替代 SP8 的 EP dispatch。下一条可行路线必须携带 token origin 做
expert-contiguous scatter/gather，优先复用已经核实的 SGLang pre/core/post 合同。

### 16.95.27 DSA metadata non-blocking copy profile：同步点消失但端到端无收益，已回退

本轮只测试 `xllm/models/llm/deepseek_v4.h` 中 DSA packed metadata 的一处改动：把 pinned
host buffer 到 MUSA runtime buffer 的 `safe_to(..., false)` 改为 `safe_to(..., true)`。目的是让
同一 Torch stream 上的 metadata consumer 通过异步 H2D copy 排队，避免 capture/replay 前曾观察到
的 772/836-byte metadata copy 后隐式 stream synchronize。代码可编译，独立 MUSA gtest 和模型
启动均通过；未改变 Graph、DeepEP、FP8 或算子 gate。

Profile 服务 `logs/goal_async_metadata_0729/` 只用于归因，不能作为性能数字：

* trace `xllm_rank0_894_1785293865607.pt.trace.json` 共 234 个 H2D memcpy；本请求的 3 个
  772-byte 和 1 个 836-byte metadata copy 均为 `musaMemcpyAsync`，每个约 0.013--0.015 ms，
  没有原先 46--328 ms 的 metadata-side stream synchronize；
* 仍有 41 次 CPU-side sync、合计约 583 ms。最大的 323.029/84.001/84.777/83.330 ms 事件
  都是 8-byte D2H token copy 后的 `musaStreamSynchronize`，属于采样/返回 token critical
  path，不是 metadata copy；
* trace 还看到十组约 26--32 ms 的 `aten::to`，输入形状 `[313,24]`、BF16 到 FP32。这些
  事件紧邻 indexer `313x16384 @ 16384x24`，更像前序队列背压在小 cast 上显现，不能把它们
  误判为 313x24 转换本身需要几十毫秒。

关闭 profiler、启动全新服务后按同一权重、EP8/SP8、eager、custom-allreduce、Mate/DSA 开关
 做干净 A/B。短数字题和 2.5K `1..64` 均通过：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 warmup | 4705.000 | 52.643 | 18.996 | `1..16` PASS |
| 2.5K+128 首次 | 7126.084 | 53.695 | 18.624 | `1..64` PASS |
| 2.5K+128 热态重复 | **2290.393** | **50.171** | **19.932** | `1..64` PASS |

热态没有优于可信严格基线 `1708.028/48.401/20.661`，TPOT 还略高于 48--49 ms 门槛；同一
服务的 profiler 运行结果更慢，只能作为诊断证据。服务已停止并恢复 8 卡 reservation，源码
已回退到同步 `safe_to`，因此本改动不进入默认路径，也没有运行 2.5K+1.5K 来包装一个未通过
短性能闸门的候选。

结论是 metadata H2D 并非当前 TTFT 数量级瓶颈；后续优先级转向 trace 中已经确认的逐层
MegaMoE/EP 到达空洞、indexer/attention 调度和输出 D2H token sync，任何异步化必须先形成可
覆盖计算的 pipeline，并通过同一 `1..750` 长正确性闸门。

### 16.95.28 core/indexer compressor 双流：真实命中且正确，但无端到端收益，保持关闭

随后验证仓库已有、默认关闭的 `XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP=1`。该路径在单
序列 C4 prefill 中用 MUSA pooled stream 运行 indexer compressor，current stream 同时运行主 C4
compressor；通过两个 device event 建立 input-ready 与 indexer-ready 依赖，之后再写 paged cache。
它不会把 MegaMoE collective 移到另一条 stream，也不影响 decode，因而比此前会 hang 的 routed/
shared MoE 双流风险更低。

新服务日志确认 8 rank、各 C4 层都打印
`[DSV4_MUSA_PREFILL_OVERLAP] core/indexer compressors active`，不是 silent fallback。证据目录
`logs/goal_prefill_overlap_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 warmup | 4558.209 | 52.524 | 19.039 | `1..16` PASS |
| 2.5K+128 首次 | 7096.714 | 52.125 | 19.185 | `1..64` PASS |
| 2.5K+128 热态重复 | **2284.171** | **52.034** | **19.218** | `1..64` PASS |

热态 TTFT 与关闭双流的 2290.393 ms 只有 6.222 ms 差异，低于运行噪声；TPOT 从 50.171
退化到 52.034 ms/token。说明两个 compressor 的设备工作并不是当前约 1.7--2.3 s prefill
critical path 的主段，新增 stream/event 也没有覆盖 MegaMoE/EP 的逐层到达空洞。该候选没有
代码改动，环境开关仍保持默认关闭；未继续运行 1.5K decode。服务停止后已恢复 8 卡
reservation，PID 16779、每卡目标 70 GiB。

### 16.95.29 DeepEP / mtshmem 运行时核验：8 卡 normal 与 low-latency 自测通过

为确认后续 DeepEP 数据面实验的基础依赖，而不是把通信初始化失败误判为 MoE 性能问题，
本轮只读核验了 MUSA 5.1 依赖安装，并运行了 DeepEP 自带测试。当前实际可用的 mtshmem
安装根是：

```text
/data/nfs_shared/jiaming.wang/test/deep_ep_deps/5.1.0/mtshmem
```

其中包含 `libnvshmem_host.a`、`nvshmem_bootstrap_uid.so.3.0.0`、
`nvshmem_transport_ibgda.so.3.0.0` 和 `nvshmem_transport_ibrc.so.3.0.0`。版本文件报告
NVSHMEM `3.2.5`（package `1`），头文件中有 MUSA/PH1 分支。DeepEP native build 的依赖文件
也明确使用该目录的 include 与 `libnvshmem_host.a`，所以这就是 MUSA 版 DeepEP 所称的
`mtshmem`（ABI/插件仍沿用 `nvshmem` 名称）。

一个需要保留的部署问题是 standalone DeepEP wheel
`deep_ep-1.1.0+a89b18e` 的 RUNPATH 仍指向不存在的 `/usr/local/mtshmem/lib`；测试时必须将
上述实际安装根的 `lib/` 放在 `LD_LIBRARY_PATH` 前面。xLLM 的正式 CMake staging 会把
bootstrap/IBGDA/IBRC plugin 复制到 worker 二进制旁，二者不是同一件事。

测试前停掉了 xLLM 8 卡 reservation，测试结束已恢复（PID `8156`，每卡 70 GiB）。所有测试
使用物理卡 `0..7`，日志保留在 DeepEP 工作树
`logs/goal_deepep_selftest_0729/`：

| DeepEP 自测 | 参数 | 结果 | 说明 |
|---|---|---|---|
| `tests/test_intranode.py` | `--num-processes 8 --num-tokens 64 --hidden 4096 --num-topk 6 --num-experts 256` | PASS | BF16/FP8、带/不带 top-k、sync/async、previous-event 的 normal dispatch/combine 全部通过。|
| `tests/test_low_latency.py` | `--num-processes 8 --num-tokens 16 --hidden 7168 --num-topk 8 --num-experts 288 --num-tests 1 --suppress-show-avg` | PASS | 已真实进入 mtshmem low-latency 路径；BF16/FP8、round-scale、UE8M0、hook 和 zero-copy 的正确性检查全通过。rank 0 代表值：dispatch 40.20 us / 21.74 GB/s，combine 46.96 us / 36.02 GB/s。|

首次把 low-latency test 的 hidden 改为 `1024` 是失败的，但错误为
`internode_ll.cu: Unsupported hidden`，属于 AOT kernel shape 合同，不是 mtshmem 初始化、通信
hang 或精度错误；已按该 wheel 支持的 `hidden=7168` 重跑并通过。上述结果只证明 DeepEP 自身
数据面和 mtshmem 在本机可工作，**不**证明当前 xLLM 默认 MegaMoE 路径已启用或已受益于
DeepEP；当前 xLLM 构建仍将 `XLLM_ENABLE_MUSA_DEEP_EP` 关闭，DeepEP 仍是后续受控候选。

### 16.95.30 sqrt-softplus Gate fast-math：2.5K+1.5K 首次降至 446.553 ms，长精度通过

#### 参考来源与迁移边界

本轮只读审计了
`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa-p0-0725`，没有修改该目录。该参考树中
约 450 ms 的 TTFT 只在 `2500+96/256` 短输出上验证，TPOT 为约 59--66 ms/token；它没有完成
`2500+1500、1..750` 的长闸门，不能直接当作本仓长序列基线。可独立迁移的关键点是非 hash
MoE Gate：保持模型公式
`sqrt(softplus(logit)) + correction_bias -> TopK`，用 `__expf/__logf` 和现有 reduction TopK
融合掉原先的 Torch/两 kernel 路径。没有迁移参考树的 Graph、MegaMoE 或其他未通过长精度的
实验改动。

实现位于：

* `xllm/core/kernels/cuda/moe/moe_topk_sigmoid_kernels.cuh`：在 MUSA 编译下增加 fused
  sqrt-softplus TopK；支持 FP32/FP16/BF16、power-of-two experts 且 `num_experts<=256`；
* `xllm/core/kernels/cuda/moe/moe_fused_topk.cu`：仍通过原 `scoring_func=sqrtsoftplus` 调用，
  没有改变上层模型接口；
* `XLLM_DSV4_MUSA_SQRTSOFTPLUS_FAST_MATH=1` 才启用近似 intrinsic。变量未设置、设置为 0、
  非 MUSA、expert 数不满足合同时，回退到原 `moe_sqrtsoftplus + moe_topK` 精确路径；
* fast path 在 gate 前不再分配 `[tokens, experts]` FP32 workspace；TopK 权重仍使用未加 bias 的
  sqrt-softplus score 做归一化，bias 仅参与路由排序，保持原模型合同。

当前仍保持 opt-in，而不是默认打开。原因是 `__expf/__logf` 不与 `expf/log1pf` bitwise 等价；
本节的连续数字长测通过只能证明固定口径，不等于 needle 或所有输入的完整精度认证。

#### 独立单测初始化与构建陷阱

第一次运行 `moe_fused_topk_test` 时，算子尚未执行就失败：

```text
Please register PrivateUse1HooksInterface by RegisterPrivateUse1HooksInterface first.
```

这是独立 C++ gtest 未 import `torch_musa` 的 backend 初始化问题，不是 Gate 精度错误。参照仓库
已有 paged-attention/cache gtest，在 `tests/core/kernels/cuda/moe/moe_topk_test.cu` 中嵌入 Python
初始化、注册 `musa` PrivateUse1 并 materialize `getMUSAHooks()`；对应 CMake 仅在
`XLLM_TORCH_MUSA` 下链接 `musa_python/torch_python`，不影响其他厂商构建。修复后原精确路径和
fast-math 路径的 `SqrtSoftplusTopKMatchesReference` 均 PASS。

随后还发现 MUSA wrapper 生成的依赖没有追踪 `.cuh`：源码时间为 2026-07-29，但
`moe_fused_topk.cu.o` 仍停留在 2026-07-25。第一次短模型测试因此实际运行旧对象，日志也没有
`DSV4_MUSA_TOPK`，该轮不能算优化收益。显式触发 `moe_fused_topk.cu` 重编译后，object、
`spawn_worker`、`xllm` 和 gtest 均包含
`XLLM_DSV4_MUSA_SQRTSOFTPLUS_FAST_MATH`，8 rank 服务日志各出现一次：

```text
[DSV4_MUSA_TOPK] using opt-in fast-math sqrtsoftplus fused topk
```

这项构建陷阱后续必须保留：修改 header 后不能只看 link 成功，必须核对对应 `.cu.o` 时间或
二进制字符串，并确认整模命中日志。

#### 固定配置与结果

本轮保持可信 EP8/SP8 eager 配置：DeepSeek-V4-Flash-FP8、8 卡、custom all-reduce、
`ENABLE_SCHEDULE_OVERLAP=true`、Mate DSA h8、main/indexer fused decode compressor、fused C4
weighted-sum 和 Mate HC pre；仅增加 fast-math Gate。证据目录为
`logs/goal_gate_fastmath_active_0729/`。

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 | 说明 |
|---|---:|---:|---:|---|---|
| 64+32 cold | 4535.269 | 52.441 | 19.069 | `1..16` PASS | AOT/shape 初始化，不作稳态结论 |
| 64+32 hot | 543.630 | 38.161 | 26.204 | `1..16` PASS | 短题闸门通过 |
| 2.5K+128 cold | 5662.503 | 48.136 | 20.775 | `1..64` PASS | 首次 2.5K shape 初始化 |
| 2.5K+128 hot | 899.720 | 46.064 | 21.709 | `1..64` PASS | 短输出热态 |
| **2.5K+1.5K strict** | **446.553** | **46.236** | **21.628** | **`1..750` PASS** | 1500 completion tokens 完整返回 |

严格 JSON 为
`logs/goal_gate_fastmath_active_0729/strict2500_1500.json`。相对此前可信最好
`1708.028 ms / 48.401 ms / 20.661 tok/s`，本轮严格结果 TTFT 降低约 73.9%，TPOT 改善约
4.5%，TGS 提升约 4.7%。`2500+128` 和 `2500+1500` TTFT 差异说明 scheduler/请求形状和热态
状态仍有显著抖动；最终性能结论必须以完整 strict JSON 为准，不能用 128-token 请求替代。

当前结论：固定正确性口径首次稳定进入 500 ms 内，TPOT 没有退化且优于 48--49 ms 门槛；
但 `TTFT<400 ms` 仍差 46.553 ms，历史 `TGS>25` 目标也仍未达到。服务停止后恢复了 8 卡
reservation（PID 9896，每卡 70 GiB）。下一步在同一 fast Gate 配置上 profile 剩余约 47 ms，
优先检查首 token D2H/scheduler 边界、Layer0 dense prefill、HC pre/post 和 MegaMoE 尾部；任何
新候选仍须先过短题，再重跑本节完整 `1..750` 闸门。

### 16.95.31 Mate HC M=313 默认接入：TTFT 364.144 ms，`TTFT<400 ms` 达成（2026-07-29）

#### 低扰动 profile 与根因修正

在 16.95.30 的 fast Gate 配置上打开低扰动
`XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL=1`，按 `64+4 -> 2500+4 cold -> 2500+4 hot ->
2500+4 emit` 采样。原始证据为
`logs/goal_gate_fastmath_profile_0729/service.session.log`；热样本 `sample=2` 共 43 层乘 8 rank，
每卡累计为：

| 阶段 | 8-rank 范围（ms/43 layers） |
|---|---:|
| layer total | 441.140--442.356 |
| attention HC prep | 45.064--47.892 |
| attention | 195.101--199.246 |
| FFN prep | 58.422--66.785 |
| Gate | 2.269--4.051 |
| MoE | 110.755--127.151 |
| FFN post | 13.047--13.429 |

FFN-prep 细分中，`ffn_hc_pre` 为 43.897--52.442 ms。Gate 已经降到约 2--4 ms，剩余最直接的
可回收区间是每层两次 HC pre。这里需要修正此前“Mate mHC kernel 只有微秒，因此 HC event 一定
只是上游等待”的笼统判断：M=313 已在 `tools/mate_hc_ops/benchmark_mate_hc_prefill_aot.py`
中验证两个 Mate AOT 合计约 0.041 ms/layer，但模型调度在
`xllm/core/kernels/ops_api.cpp::hc_pre()` 仍用硬编码 `hc_tokens<=128` 选择 Mate。2.5K/SP8 的
local-M 为 312/313，因此长 prefill 实际回退到 BF16 Torch/native composite；日志中出现的
`DSV4_MUSA_MATE_HC_PREFILL` 只证明前置 64-token warmup 命中，不能证明 2.5K 请求命中。

#### 第一次阈值实验失败：BF16 projection 违反 Mate ABI

先不改代码，只设置既有 `XLLM_DSV4_MUSA_FUSED_HC_PRE_MAX_TOKENS=1024` 做隔离。64+32 cold/hot
分别为 4909.018/52.586 和 538.362/38.466，`1..16` 均 PASS；但首个 2.5K 请求没有返回 content
token，8 个 worker 同时终止：

```text
deepseek_v4_hc_pre.cu:577 Check failed: hc_fn.scalar_type() == torch::kFloat32
(BFloat16 vs. Float)
```

证据为 `logs/goal_gate_fastmath_hc313_0729/service.session.log`。这不是 AOT 数值错误或 collective
hang，而是 bridge 条件不一致：outer fused gate 被 max-token 扩展，`try_mate_prefill` 仍因
`hc_tokens>128` 为 false，于是调用 `deepseek_v4_hc_pre_decode()` 时传入 BF16 fallback
projection；Mate ABI 要求 FP32，并且模型已经持有专用 `hc_fn_fp32`。该失败在 2.5K 第一闸门即
停止，没有性能或精度收益可宣称。

#### 修复、默认门控与 fallback

修复位于 `xllm/core/kernels/ops_api.cpp::hc_pre()`，只影响 MUSA 分支：

1. Mate prefill 的 shape gate 与 projection 选择成为同一个条件，命中时一定传常驻 FP32
   `hc_fn_fp32`，不再让 outer gate 单独把 BF16 projection 送入 Mate ABI；
2. 默认验证上限设为 320，覆盖 2.5K/SP8 的 312/313 local rows，不再要求额外 max-token 环境
   变量；已有 max-token 变量仍可用于受控扩展，大于当前认证范围的 shape 不默认进入；
3. 还要求 `hc_fn_fp32` 已定义、`hc_sinkhorn_iters==20`、Mate prenorm/big-fuse 两个 AOT 均可用；
   任一条件不满足或 local-M 超过门限时，继续走原 BF16/native correctness fallback；
4. AOT 调用异常仍由既有 `deepseek_v4_hc_pre_decode()` catch/sync 路径记录原因并回退，没有把
   错误算子设成无保护默认。

公共文件没有加入其他厂商路径；上述逻辑位于既有 `USE_MUSA/XLLM_TORCH_MUSA` 编译分支。
构建命令为：

```bash
cmake --build build/cmake.linux-x86_64-cpython-310 \
  --target xllm spawn_worker -j8
```

#### A/B、严格精度和最终性能

第一轮修复仍显式设置 max-token，只用于验证 bridge。证据目录
`logs/goal_gate_fastmath_hc313_fix_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 5253.722 | 38.410 | 26.035 | `1..16` PASS |
| 2.5K+128 cold | 5621.553 | 47.831 | 20.907 | `1..64` PASS |
| 2.5K+128 hot | 778.766 | 45.216 | 22.116 | `1..64` PASS |
| 2.5K+1.5K first shape | 790.582 | 47.237 | 21.170 | `1..750` PASS |
| **2.5K+1.5K hot** | **363.258** | **47.076** | **21.242** | **`1..750` PASS** |

随后把 M=320 作为 Mate 已启用时的默认门限，重新构建并完全去掉
`XLLM_DSV4_MUSA_FUSED_HC_PRE_MAX_TOKENS`，排除实验变量依赖。证据目录
`logs/goal_gate_fastmath_hc313_default_0729/`：

| 请求 | TTFT ms | TPOT ms/token | TGS tok/s | 精度 |
|---|---:|---:|---:|---|
| 64+32 cold | 4802.630 | 52.702 | 18.975 | `1..16` PASS |
| 2.5K+128 cold | 5593.231 | 46.945 | 21.301 | `1..64` PASS |
| 2.5K+128 hot | 782.279 | 45.183 | 22.132 | `1..64` PASS |
| 2.5K+1.5K first shape | 791.770 | 46.615 | 21.452 | `1..750` PASS |
| **2.5K+1.5K hot** | **364.144** | **47.394** | **21.100** | **`1..750` PASS** |

两轮 strict 都完整返回 1500 completion token；第二轮 JSON 为
`logs/goal_gate_fastmath_hc313_default_0729/strict2500_1500_hot.json`。第一次
`max_tokens=1500` 的 TTFT 约 792 ms，第二次约 364 ms，说明 1.5K decode capacity/shape 也需要
独立 warmup；这两轮精度都通过，不能把首轮慢误报成算子失败。

默认接入后的复核 profile 位于
`logs/goal_gate_fastmath_hc313_profile_0729/service.session.log`，同样取热 `sample=2`：

| 阶段 | 接入前（ms/43 layers） | 接入后（ms/43 layers） |
|---|---:|---:|
| layer total | 441.140--442.356 | **349.865--350.806** |
| attention HC prep | 45.064--47.892 | **3.168--3.569** |
| FFN prep | 58.422--66.785 | **16.157--17.005** |
| 其中 FFN HC pre | 43.897--52.442 | **2.178--2.273** |
| attention | 195.101--199.246 | 197.888--205.515 |
| MoE | 110.755--127.151 | 109.157--117.526 |

两个 HC pre 区间合计回收约 84--94 ms，与 strict TTFT 从 446.553 降到 364.144 ms 的约
82.4 ms 改善一致，说明收益来源成立。profile 请求自身约 794--801 ms，只作 device 分段证据，
不作为端到端性能值。

当前固定目标状态：**TTFT<400 ms 已达成，TPOT 47.394 ms/token 不劣于 48--49 ms 门槛，
`1..750` 通过**。历史 `TGS>25` 目标仍未达到（当前 21.100 tok/s）；fast Gate 使用近似
`__expf/__logf`，本轮也尚未重跑 needle，因此最终精度结论仍限定于固定 ordered-count 口径。
下一轮若继续提升 TGS/TPOT，profile 指向 attention 约 198--206 ms、MoE 约 109--118 ms；不应
继续优化已经降到约 2 ms/43 layers 的 HC pre。
