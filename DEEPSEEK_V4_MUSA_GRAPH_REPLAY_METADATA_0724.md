# DeepSeek-V4 MUSA Graph replay metadata 实验记录（2026-07-24）

## 1. 目标与范围

本轮工作的目标是修复 DeepSeek-V4-Flash 在 xLLM MUSA Graph decode 中的动态 metadata 注册和 replay 更新链路，并确认它是否能消除如下重复输出：

```text
输入：计算 137/7，保留小数点后六位。只输出数字。
错误输出：137.2.2.2.2.2.2.2.2.2.2.2.
```

本轮优先验证短序列 C1/SWA 路径。长序列进入 C4/C128、indexer 和压缩 KV 后还需要单独完成 Graph-safe metadata 与算子验证，不能由本轮短序列结果外推。

## 2. 结论摘要

### 2.1 已完成

- Graph executor 已能在 capture 和每次 replay 前调用模型级 metadata hook。
- DeepSeek 模型拥有每个 Graph bucket 独立、地址稳定的 packed metadata state。
- DSA 的 `input_positions`、`actual_seq_lengths_kv`、query/KV 长度、block table 和 slot mapping 已复制到持久化 buffer，Graph 内只保存固定设备地址。
- DeepSeek 没有传统 K/V cache 时，Graph capture 不再强制要求通用 full-attention cache。
- DeepSeek 的传统 `new_cache_slots` 和 `block_tables` 为空时，Graph executor 使用占位 tensor；真正的 DSA cache metadata 由模型 hook 注册。
- MUSA 不支持 Graph VMM pool 的环境中，worker 会关闭 VMM pool，避免启动阶段误用 CUDA VMM 路径。
- custom all-reduce 的 graph buffer 注册会在 capture 结束时 finalize；独立 2 卡和 4 卡变长 replay 测试均为 `max_error=0`。

### 2.2 当前定位结论（短序列重复输出已解决）

后续逐项修复 Graph decode batch 语义和累计长度归一化后，完整 8 卡模型的 C1/SWA 短序列 Graph 已恢复正确。早期发现的 host scalar KV length 冻结仍是真实问题，但不是唯一根因；最终需要同时修复以下四项：

1. Graph capture 内部重复执行 route id 的 `int32 -> int64 -> int32` Torch 转换，会触发非法 capture；Graph MegaMoE 路径改为直接保留 int32 route id，只有 fallback 才创建 int64 tensor；
2. 最大长度 prefill warmup 留下大量 TorchMUSA cache，导致 MegaMoE 的显存准入失败；capture 前先预热需要的 AOT/IPC 资源，并仅释放未使用的缓存块；
3. 非 DP decode 的 `actual_num_sequences` 保持默认 0，模型 hook 把有效 rank 当成 empty-DP rank，进而把 KV 长度、slot 和 block table 清零；Graph executor 现在显式写入真实 decode batch；
4. `q_seq_lens/kv_seq_lens` 是累计边界数组 `[0, len]`，旧归一化按 `num_sequences` 截断成 `[0]`，导致 replay 永远看到空 KV。现在保留前导 0 和真实累计尾值，并用尾值填充 padding 边界。

修复后 metadata 实测会随 replay 增长：KV 长度、position、slot mapping 和 block table 不再冻结；`137/7` 短题在干净重编后的 8 卡 Graph 上连续 3/3 输出正确小数。

这说明 Graph correctness 需要同时满足：

- 持久化 metadata tensor 的地址在 capture/replay 期间稳定；
- 每次 replay 前把新值复制进这些 tensor；
- Graph 内所有依赖动态长度/位置的 kernel 必须从设备 tensor 读取，不能再把值固化为 host 标量或 host 分支。

### 2.3 本轮修复

为 C1/SWA 短序列 decode 增加设备侧动态 KV 长度：

- `DeepseekV4PagedAttentionDecodeParams` 新增可选 `kv_seq_lens`；
- Graph 路径传入持久化的 `actual_seq_lengths_kv`，eager 路径保持未定义，不改变 eager 行为；
- capture 时按完整 SWA window（当前为 128）固定 grid、共享内存和 tensor shape；
- fused paged attention kernel 在 replay 时读取 `kv_seq_lens[sequence_index]`，在设备侧计算有效 KV 长度、SWA 起点并 mask 未使用的固定容量行；
- 动态 Graph 路径不调用参数为 host 标量的 Mate FlashMLA；
- 动态固定容量超过当前 fused kernel 安全上限时显式报错，避免静默产生错误结果。

packed metadata 注册也改为固定语义 schema：capture 第一次按字段出现顺序登记每个 slot 的 shape/dtype/offset，replay 只验证 slot 数量和 ABI 后复用相同 offset。不能根据每次临时 CPU tensor 的 data pointer 推导 alias，否则 allocator 复用会改变 Graph ABI。

### 2.4 最终验证状态

本轮已通过 8 卡、batch=1、C1/SWA 短序列 Graph 精度闸门，并完成干净重编后的 3 次重复验证。尚未通过 3.5K prefill + 1.5K decode、3815-token needle、C4/C128/indexer Graph 和长 decode 稳定性闸门，因此不能把“短题正确”外推为完整长序列认证。

性能闸门仍失败：默认 Graph 热态 TPOT 约 461 ms，只约 2.4 tok/s，明显慢于可信 eager 路径。当前 Graph 保持显式启用，不应因短序列精度通过而默认取代 eager。

## 3. Graph metadata 生命周期

### 3.1 capture

```text
CudaGraph::capture
  -> CudaGraphPersistentParam::update(..., return_capture_params=true)
     将 token / position / 通用输入复制到固定地址
  -> model->create_graph_forward_metadata_state()
     为当前 Graph bucket 创建 DeepseekV4GraphMetadataState
  -> model->prepare_graph_forward_metadata(...)
     构建 DSA metadata
     分配或复用 packed host/device buffer
     将所有 metadata view 绑定到 packed device buffer
  -> model->forward(...)
     capture 只记录持久化 tensor 地址
```

### 3.2 replay

```text
CudaGraph::replay
  -> CudaGraphPersistentParam::update(..., return_capture_params=true)
  -> model->prepare_graph_forward_metadata(...)
     复用同一 DeepseekV4GraphMetadataState
     将本 token 的动态 metadata 复制到原地址
  -> graph_.replay()
     attention kernel 从原地址读取本次 kv_seq_lens / block table / position
```

`ModelGraphMetadataState` 由每个 `CudaGraph` 实例持有，避免不同 shape/bucket 间的地址、容量和生命周期串用。

## 4. 主要修改点

| 文件 | 主要职责 |
|---|---|
| `xllm/core/runtime/cuda_graph_executor_impl.h/.cpp` | 增加模型级 Graph metadata state；capture/replay 调用模型 hook；模型自管 metadata 时跳过通用 FlashInfer plan；允许 composite DSA cache |
| `xllm/models/llm/deepseek_v4.h` | 创建/更新 DeepSeek Graph metadata；维护 packed host/device buffer；把 metadata view 绑定到固定地址；MUSA 纳入 device graph 判断 |
| `xllm/models/llm/deepseek_v4_mtp.h` | 与主模型保持 Graph metadata helper 命名和接口一致 |
| `xllm/core/layers/musa/deepseek_v4_attention.h/.cpp` | Graph decode 将设备侧 `actual_seq_lengths_kv` 传入 paged dense attention |
| `xllm/core/kernels/param.h` | paged DeepSeek decode 参数增加可选设备 `kv_seq_lens` |
| `xllm/core/kernels/ops_api.cpp`、`cuda/cuda_ops_api.h` | 从 layer API 把动态长度转发到 MUSA/CUDA-compatible kernel API |
| `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu` | 固定 SWA capture 容量；replay 时设备读取 KV 长度并动态 mask |
| `xllm/core/distributed_runtime/worker_server.cpp` | MUSA child worker 关闭不支持的 Graph VMM pool |
| `xllm/core/framework/parallel_state/musa_custom_all_reduce.*` | custom AR capture buffer 注册、capture finalize 和生命周期清理 |

## 5. 尝试过程与失败记录

### 5.1 模型 hook 已实现但 executor 未调用

- 现象：DeepSeek 定义了 Graph metadata helper，但通用 executor 只维护通用 FlashInfer metadata。
- 后果：DeepSeek DSA block table、slot mapping 和长度没有进入 Graph 的持久化生命周期。
- 处理：在 `CausalLM`/模型 wrapper 与 `CudaGraph` 之间加入显式 create/prepare hook；state 归 Graph bucket 所有。

### 5.2 MUSA backend 注册只依赖静态初始化

- 现象：静态库链接时，只有静态初始化副作用的对象可能被 linker 丢弃，Graph/custom-AR backend 没有真正注册。
- 处理：增加显式 force-link/初始化入口，并从 MUSA backend 启动链路调用。
- 经验：源码中存在注册函数不代表运行时一定调用，需要同时检查链接产物和启动日志。

### 5.3 MUSA pinned allocator 没有 Graph register 支持

- 现象：照搬 CUDA host buffer register 路径会失败。
- 处理：metadata 使用地址稳定的 host/device packed buffer，并在 replay 前执行异步 copy；不依赖缺失的 pinned allocator Graph API。

### 5.4 MUSA Graph VMM pool 不可用

- 现象：启动或 capture 进入 CUDA VMM/pool 路径后失败。
- 处理：MUSA worker 强制关闭 Graph VMM pool，使用普通 Graph capture/replay。

### 5.5 DeepSeek 没有传统 full K/V cache

- 现象：通用 Graph executor 检查 `get_k_cache()/get_v_cache()`，DeepSeek composite DSA cache 不满足该假设。
- 处理：模型声明自管 Graph metadata 后允许没有传统 full-attention cache；实际 cache 表由 DSA metadata 提供。

### 5.6 空 `new_cache_slots` 导致 copy shape mismatch

- 现象：DeepSeek 实际 slot mapping 位于分组 DSA metadata，传统 tensor 为空；复制到 persistent tensor 时 shape 不一致。
- 处理：仅对 DeepSeek 自管 metadata 路径使用 `-1` 占位；普通模型仍保留严格 shape 检查。

### 5.7 空/一维 `block_tables` 导致维度检查失败

- 现象：传统 block table 为空或为一维空 tensor；真正的多组 cache block tables 位于 DSA metadata。
- 处理：自管路径使用固定二维占位 tensor；普通模型保持原有约束。

### 5.8 capture 成功但输出仍重复

- 现象：4 个 rank 均出现 `CUDA graph capture end`，服务可启动，但除法输出为 `137.2.2.2...`。
- 当次测量：TTFT 约 `1038.0 ms`，总时延约 `12187.4 ms`，平均 TPOT 约 `484.8 ms`，约 `2.2 tok/s`。
- 排查结果：packed `actual_seq_lengths_kv` 每次 replay 都更新，但 `build_kv_lens()` 把它读回 host 后以 scalar kernel 参数 capture，最终冻结为 warmup 的 16。
- 处理：增加设备侧动态 KV 长度，并通过独立 Graph 单测验证 replay 会读取新长度。
- 后续结果：完整模型不再稳定复现同样的 `2.2.2...` 形态，但变成全空格或错误文本；因此动态 KV 修复有效地改变了一个冻结参数，却没有解决完整模型的首 token/logits 错误。
- 结论：不能再把 host scalar KV length 作为唯一根因；还需查 cache scatter/slot mapping、persistent model state 和其他 Graph-unsafe 算子。

### 5.9 早期 device-side SWA 实验错误

- 现象：layer 0 的输入 embedding 与 eager 一致，但 attention 输出变成全 0，第一处分叉就在 attention。
- 处理：该实验旁路已撤回，未作为默认实现；本轮基于现有已验证的 fused paged attention kernel扩展动态长度，而不是复用全 0 的实验 kernel。

### 5.10 构建工具链问题

- CMake 被新版工具重生成后，未设置 `LIBTORCH_ROOT` 时会尝试下载 CPU libtorch；已中止该路径。
- 正确构建需要指向容器内 Torch：

```bash
env \
  LIBTORCH_ROOT=/usr/local/lib/python3.10/dist-packages/torch \
  LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib${LIBRARY_PATH:+:$LIBRARY_PATH} \
  cmake --build build/cmake.linux-x86_64-cpython-310 \
    --target xllm spawn_worker -j8
```

- 首次重链出现 `cannot find -ltorch_python`，原因是生成的链接项包含 `-ltorch_python` 但搜索路径缺少 Torch `lib`；通过 `LIBRARY_PATH` 修正。这与 Graph 源码正确性无关。

### 5.11 固定 packed schema 与动态 kernel 单测

- packed schema 不再按临时 CPU tensor 地址去重；每个语义字段均有固定 slot，避免 capture/replay 因 CPU allocator alias 变化而改变设备 view 地址。
- `deepseek_v4_paged_attention_decode_test` 最终运行 3 个测试全部通过：
  - `WarpFusedPathMatchesGatherDenseReference`；
  - `DeviceKvLengthMatchesScalarReference`；
  - `GraphReplayReadsUpdatedDeviceKvLength`。
- 这三个测试只证明 kernel 和设备长度 metadata 的局部正确性，不证明 43 层 DeepSeek 模型的 Graph forward 正确。
- 2026-07-25 在新容器中直接重跑测试二进制时，6 个 case 均在创建随机 tensor 阶段报 `aten::normal_` 的 `CUDA` backend 不可用；当前镜像没有可 preload 的 `libmusa_backend_init.so`，而新加入 xLLM 可执行文件的内部 backend bridge 不会自动链接到独立 gtest。这次是 test harness/backend 注册失败，kernel body 未执行，不能记为新的数值失败或新的通过；当前确认依据是此前正确 bridge 下的局部测试记录和本轮 8 卡端到端 3/3。

### 5.12 replay stream guard 实验失败（必须保留为失败记录）

尝试在 `CudaGraph::replay()` 中强制 `CUDAStreamGuard(capture_stream_)`，希望 host/device metadata copy 与 Graph launch 使用同一 stream。结果：四个 rank capture 均结束，但首次 warmup replay 后 GPU 持续 100%，HTTP 服务未监听，进程卡在 futex 等待，属于 hang。该改动已撤销，未保留为默认逻辑。

原因判断：MUSA Graph replay 与 EP/MCCL、调度线程的 stream/collective 约定不能简单替换成 capture stream；“强行切 capture stream”不是正确的同步修复。

### 5.13 fused HC decode/norm 隔离实验

在固定 packed schema、custom AR 关闭的基础上，设置：

```bash
XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE=0 \
XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM=0
```

Graph capture 成功且服务可用，但短题输出为 `No vers Latin os os ...`，仍然错误；TTFT `1172.0 ms`、TPOT `600.0 ms`、TGS `1.8 tok/s`。因此 fused HC 不是当前唯一根因，关闭它也不能恢复 Graph 正确性，且性能更差。

### 5.14 Graph decode batch 与累计长度修复

加入 metadata trace 后，位置 tensor 会变化，但 `actual_seq_lengths_kv` 始终为 0，slot mapping 和 block table 分别保持 `-1`。继续向上追踪发现：

- Graph executor 生成 capture/replay 参数时没有给非 DP decode 填写 `actual_num_sequences`，DeepSeek hook 误走 empty-DP 分支；
- 修复 batch 后，输入的长度 vector 实际是累计边界 `[0, len]`，旧逻辑又把它按单序列截断成 `[0]`；
- 修复为保留累计 ABI 后，trace 中 KV 长度从 19 增到 33，slot 和 position 同步增长，短题输出恢复正确。

该 trace 只用于定位，最终源码已移除 `DSV4_GRAPH_PROFILE`、`DSV4_GRAPH_INPUT_PROFILE`、`DSV4_GRAPH_DRIVER_PROFILE` 和 `GRAPH_METADATA_TRACE` 等临时环境变量/日志，不把诊断开关留在生产路径。

### 5.15 Graph 性能分段 profile

容器内 TorchMUSA profiler 无法启用，报错为：

```text
TorchProfiler is disabled for this MUSA build: the torch_musa profiler headers
and libtorch ABI are not compatible in the current runtime image.
```

因此临时用 MUSA event 和 host wall clock 分段，完成后已删除诊断代码。稳定结果为：

| 区间 | 单 token 耗时 | 结论 |
|---|---:|---|
| incoming wait | 约 0.002–0.009 ms | 不是瓶颈 |
| prepare device input | 约 0.5–1.1 ms | 不是瓶颈 |
| packed metadata host update | 约 1.2–2.0 ms | 不是瓶颈 |
| Graph launch host 调用 | 约 0.12–0.22 ms | 不是瓶颈 |
| Graph completion host wait | 默认约 440–458 ms | 主要瓶颈 |
| Graph MUSA event interval | 默认约 176–179 ms | 与 host 完成时间存在约 260 ms 缺口 |
| LM head/logits | 约 17–21 ms | 次要瓶颈 |
| sampler | 小于 1 ms | 不是瓶颈 |

最初曾在每 token 新建 event，测量本身引入数百毫秒额外开销；改成 thread-local 复用 event 后再用完全无诊断的 clean run 复核，约 461 ms TPOT 的回退仍存在，证明不是 profile instrumentation 造成的假象。

现有证据只能确认耗时集中在 MUSA Graph replay 完成等待内。43 层 MegaMoE 的跨 rank dispatch/MCCL、rank arrival skew 或 Graph runtime 对通信节点的处理是下一步高优先级假设，但尚未用算子级开关证明，不能写成已确认根因。

### 5.16 custom all-reduce 隔离

在相同 8 卡、batch=1、12-token 输出配置中打开 custom all-reduce，答案仍正确，TPOT 从默认约 461 ms 降至约 443 ms，Graph completion host wait 降至约 421–439 ms，收益约 4%。这说明 custom AR 能减少一小部分通信开销，但无法解释或消除主要 Graph 回退，不能作为完整解决方案。

### 5.17 clean rebuild 暴露的 metadata kernel 编译问题

清理诊断代码后重编时，`deepseek_v4_fp8_moe_metadata.cu` 中新增的两个 `CHECK_EQ(cudaMemsetAsync(...), cudaSuccess)` 因当前 MUSA device 编译单元没有 `CHECK_EQ` 定义而报错。构建包装器继续使用旧 object 完成了链接，因此仅看最终链接退出码会形成假阳性。

处理方式是改用已存在的 `CHECK(status == cudaSuccess) << cudaGetErrorString(status)`，随后确认该 `.cu.o` 的时间戳更新、device/host 两遍编译均只有既有 warning，并重新链接 `xllm`/`spawn_worker`。最终 3/3 短题测试使用的是这次真正重编后的二进制。

### 5.18 服务退出遗留问题

最终短测请求与 8 个 worker 均正常完成；发送 Ctrl-C 后各 spawn worker 退出码均为 0，但 master 清理末尾仍出现一次 `Segfault encountered`、进程退出码 139。它不影响本轮请求正确性数据，但说明服务退出/资源析构仍有独立缺陷，需要后续排查 custom runtime、Graph state 或 TorchMUSA 清理顺序。

## 6. fallback、闸门和适用范围

### 6.1 保持 eager 行为不变

- eager 不传 `kv_seq_lens`，继续使用原标量长度与现有 Mate/fused/fallback 选择。
- 只有 `attn_metadata.is_acl_graph` 时传入设备长度。

### 6.2 Graph 短序列路径

- 当前针对 batch/C1/SWA decode，固定容量不超过 fused kernel 安全上限。
- 设备动态路径主动绕开接受 host `kv_len` 的 Mate FlashMLA。
- tensor dtype、device、contiguous、shape 和 sequence index 均做显式检查。
- 当前完整 8 卡模型已通过 C1/SWA 短数学题 3/3 验证，但只认证 batch=1、短 decode；生产默认仍建议使用 eager，直到长序列闸门和 Graph 性能回退都解决。

### 6.3 尚未完成的长序列路径

- KV 长度超过 full-KV threshold 后会涉及 C4/C128、压缩 cache、indexer 和更多 host 分支。
- 本轮短序列通过只能证明 C1/SWA Graph replay；不能证明 3.5K+1.5K、3815-token needle 或 C4/C128 Graph correctness。
- 在这些路径完成 device metadata 化与精度门禁前，不应将它们默认视为已支持的 Graph 路径；应显式 fallback eager 或限制 Graph 适用长度。

## 7. 验证结果

### 7.1 编译与静态检查

| 项目 | 结果 |
|---|---|
| MUSA kernel 编译 | 通过（动态 paged attention 与 FP8 metadata object 已真正更新） |
| `xllm` / `spawn_worker` 链接 | `xllm` 已用 Torch 2.9 ABI shim 和 `LIBRARY_PATH` 成功重链；`spawn_worker` 已存在 |
| 独立 paged-attention gtest 本次直启 | harness 失败：缺少独立测试需要的 CUDA-to-PrivateUse1 backend bridge，未进入 kernel；不计数值结果 |
| `git diff --check` | 最终文档修改后执行 |

### 7.2 custom all-reduce 独立 Graph replay

| 配置 | eager custom AR | MCCL | Graph replay correctness |
|---|---:|---:|---|
| 2 卡 | 43.0619 us | 56.3499 us | 8 次变长 replay，`max_error=0` |
| 4 卡 | 30.3963 us | 51.7175 us | 16 次变长 replay，`max_error=0`；replay 约 292–303 us |

其中 registered staging buffer 为 0，直接输入 buffer 为 1，说明 capture 后实际通信输入地址被正确注册。

### 7.3 短数学题 correctness

| 模式 | 输入 | 输出 | 是否重复 | 结论 |
|---|---|---|---|---|
| Graph（修复前） | `137/7`，六位小数 | `137.2.2.2...` | 是 | 失败 |
| Graph（动态 KV + 固定 schema，默认算子） | 同上 | 16 个空格（max_tokens=16；max_tokens=64 也为空格） | 否，但错误 | 失败 |
| Graph（再关闭 fused HC decode/norm） | 同上 | `No vers Latin os os ...` | 否，但错误 | 失败 |
| Graph（batch + 累计长度修复，干净重编） | `137/7等于多少？只输出小数结果。` | `19.571428571428571428571428571428`，连续 3/3 | 否 | 当前短序列通过 |
| eager 对照 | 同上 | `19.571428`（模型实际输出；数学精确值为 `19.571429`） | 否 | 通过短题语义检查 |

正确期望值为 `19.571429`。

### 7.4 短序列性能

最终 clean rebuild 使用 FP8 权重、8 卡 EP8、batch=1、15 prompt tokens / 12 output tokens、custom all-reduce 关闭，连续 3 次结果如下：

| 请求 | TTFT | TPOT | TGS | 输出正确性 |
|---|---:|---:|---:|---|
| 1 | `440 ms` | `461.5 ms` | `2.4 tok/s` | 正确 |
| 2 | `425 ms` | `461.3 ms` | `2.4 tok/s` | 正确 |
| 3 | `444 ms` | `461.7 ms` | `2.4 tok/s` | 正确 |
| custom AR 隔离 | `406 ms` | `443.0 ms` | `2.5 tok/s` | 正确 |

TTFT 已低于 1 s；TPOT `<50 ms` 和 TGS `>90 tok/s` 均未达到。对比当前树历史可信 eager 热态结果时必须区分二进制与配置：同一优化链路曾测到约 119.5–121.5 ms TPOT，另一份 `/tmp/xllm_t29_script_verify_out/xllm` 二进制测到 50.6–50.7 ms；它们都不是本次 clean Graph 二进制的严格同构对照，因此这里只能确定 Graph 约 461 ms 明显回退，不能给出伪精确的单一倍数。

本轮最终 Graph 启动参数：

```bash
USE_MUSA=1 \
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops \
ENABLE_GRAPH=1 ENABLE_GRAPH_VMM_POOL=0 MAX_TOKENS_FOR_GRAPH_MODE=1 \
MASTER_NODE_ADDR=127.0.0.1:18130 \
bash run_xllm_musa.sh \
  --model-path /data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
  --model-name DeepSeek-V4-Flash-FP8 \
  --port 18160 --ep-size 8 --max-memory-utilization 0.7 \
  --max-seqs-per-batch 1 --max-concurrent-requests 1 \
  --max-tokens-per-batch 128
```

短题请求：

```bash
curl http://127.0.0.1:18160/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4-Flash-FP8","messages":[{"role":"user","content":"137/7等于多少？只输出小数结果。"}],"max_tokens":12,"temperature":0}'
```

## 8. 后续工作

1. 优先隔离 Graph 内 MegaMoE/EP 通信：对比不 capture 跨 rank dispatch/combine 的分段 Graph，确认 440 ms completion wait 是否来自 43 层通信节点和 rank arrival skew。
2. 若假设成立，引入 Graph-compatible 的 EP 数据面或 piecewise decode Graph；不能靠每 token host barrier 掩盖问题。
3. 在进入 C4/C128/indexer 前增加显式 Graph 长度 gate；未验证路径 fallback eager。
4. 将 C4/C128 压缩长度、indexer query range/top-k 和 compressed block table 全部改为设备 replay metadata，不能使用 capture-time host 分支。
5. 完成 3.5K prefill + 1.5K decode、3815-token needle、长 decode 无 hang/无 stale allocation门禁，并修复退出码 139 后，才能声明长序列 Graph 可用。

## 9. 当前状态与下一步优先级

当前最重要的结论是：Graph metadata 注册链路和 C1/SWA 短序列精度已经修复，当前阻塞从 correctness 转为 performance。host metadata、输入准备、锁、LM head 和 sampler 均不是 461 ms TPOT 的主要来源；耗时集中在 Graph replay 完成等待。

下一步按以下顺序推进：

1. 增加不进入正式默认逻辑的 MegaMoE/跨 rank 通信隔离 gate，测出纯计算 Graph 与含 EP Graph 的差值；
2. 若确认是 Graph 内通信，优先实现 device-side、Graph-compatible 的 dispatch/combine/launch epoch，或把通信留在 Graph 外做分段 replay；
3. 修复服务退出阶段 segfault，保证 Graph state、custom runtime 和 TorchMUSA 资源按正确顺序析构；
4. 只有 TPOT 回到 eager 同量级后，再做 C4/C128/indexer 动态 metadata 和长序列精度闸门；
5. 在同一二进制、相同权重、EP8、同 prompt/output 长度下重跑 eager/Graph A/B，避免继续混用历史二进制数据。
