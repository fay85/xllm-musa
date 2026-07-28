# DeepSeek-V4-Flash FP8 权重与 MUSA 接入记录

日期：2026-07-24；最新复核：2026-07-25

## 1. 权重格式确认

目标权重：`/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`

`config.json` 声明：

- `expert_dtype=fp8`
- `quant_method=fp8`
- 权重格式 `e4m3`
- scale 格式 `ue8m0`/E8M0
- block size `[128, 128]`
- 43 层、256 个 routed experts、每 token 激活 6 个 expert

实际 safetensors 检查结果：

```text
layers.0.ffn.experts.0.w1.weight  torch.float8_e4m3fn  [2048, 4096]
layers.0.ffn.experts.0.w1.scale   torch.float8_e8m0fnu  [16, 32]
layers.0.ffn.experts.0.w2.weight  torch.float8_e4m3fn  [4096, 2048]
layers.0.ffn.experts.0.w2.scale   torch.float8_e8m0fnu  [32, 16]
layers.0.ffn.experts.0.w3.weight  torch.float8_e4m3fn  [2048, 4096]
layers.0.ffn.experts.0.w3.scale   torch.float8_e8m0fnu  [16, 32]
```

因此它不是“整个模型每个 tensor 都是 FP8”：主要是 MoE expert 权重和部分 projection 权重采用 FP8，E8M0 tensor 只保存 block scale；scale 不是普通的 FP32 权重。

## 2. xLLM 改动

### 2.1 FP8 专家权重加载

文件：`xllm/core/layers/musa/deepseek_v4_moe.h`、`deepseek_v4_moe.cpp`

- 增加 FP8 expert storage，保存 packed FP8 weight 和 FP32 形式的 E8M0 scale。
- `load_experts()` 优先识别 FP4，再识别 FP8，最后才创建 dense BF16 expert storage。
- 对 `gate_proj/up_proj/down_proj` 和 `w1/w3/w2` 两套 checkpoint 命名都支持。
- 按 TP/EP rank 对 weight 和 scale 做对应维度切分，避免把 256 个 expert 全部复制到每个 rank。
- 只有在没有 FP8 Mate 路径时，才对被选中的 expert 做 blockwise dequant；没有把整层全部转换成 BF16。

### 2.2 Mate FP8 MoE 路径

在 `deepseek_v4_moe.cpp::apply_expert()` 增加可控路径：

```text
FP8 checkpoint weight
    -> Mate gemm_fp8_nt_groupwise 的动态 activation quant
    -> W13 FP8 groupwise GEMM
    -> xLLM SwiGLU
    -> Mate W2 FP8 groupwise GEMM
```

开关：

```bash
export XLLM_DSV4_MUSA_MATE_FP8_MOE=1
```

开关关闭或 Mate FFI 不可用时，回退为：

```text
selected expert FP8/E8M0 dequant -> BF16 matmul -> SwiGLU -> BF16 matmul
```

这是当前第一阶段的“直接使用 FP8 权重”路径，已经避免每个请求把全量 expert 权重展开为 BF16；但它还是逐 selected expert 调用 Mate Linear，不是最终的 ragged grouped MoE GEMM。

## 3. workspace_fp8 参考环境

参考目录：`/data/nfs_shared/jiaming.wang/test/workspace_fp8`

使用的 Mate 缓存目录：

```text
/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops
```

xLLM 通过以下路径寻找 `gemm_ops/gemm_ops.so`：

```bash
export FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops
```

`workspace_fp8` 中的关键参考：

- `mate/csrc/moe_gemm_asm.mu`：MP31 ragged FP8 MoE GEMM
- `mate/mate/gemm.py`：`ragged_m_moe_gemm_8bit` Python ABI
- `mate/tests/test_gemm.py`：ragged FP8 MoE 输入、scale、expert metadata 约定
- `sglang/python/sglang/srt/hardware_backend/layers/deepseek_v4_musa`：DeepSeek-V4 MUSA FP8/DSA 路径

## 4. 单算子验证

在 `workspace_fp8` Mate 环境中完成了 MP31 FP8 groupwise GEMM 验证：

- 随机 W13：`M=128,N=2048,K=4096`，cosine similarity `1.0000026`
- 真实 FP8 checkpoint W13：相对 blockwise dequant BF16 reference，cosine `0.999999642`
- 真实 FP8 checkpoint W2：cosine `1.0`
- 真实权重 M=128 kernel 中位延迟：W13 约 `0.0419 ms`，W2 约 `0.0289 ms`

这些结果只证明 Mate kernel 和 checkpoint E4M3/E8M0 解码 ABI 对齐，不能直接等同于端到端服务性能。

## 5. 历史验收状态（Torch 2.9 / 机器驱动未恢复时）

本节保留早期 Torch 2.9 验证记录。它发生在 2026-07-24 本轮宿主机清理和
8 卡 FP8 安全基线之前，不能覆盖第 8 节的最新结果。

已完成：

- FP8 checkpoint 格式检查
- FP8/E8M0 expert storage 和加载路径编译
- Mate FP8 单算子随机/真实权重精度对拍
- xLLM 新二进制最小 `--help` 启动检查
- `git diff --check`

当时尚未完成：

- 当前机器卡上已有约 70GB 以上显存占用，无法在不影响其他任务的前提下启动 4 卡 FP8 端到端模型；因此本次尚未给出服务级精度、TTFT、TPOT、TGS 结论。
- `XLLM_DSV4_MUSA_MATE_FP8_MOE=1` 的完整 43 层端到端 logits 对拍尚未完成。
- 当前 Mate 路径是逐 expert Linear，后续应把 route/activation quant/W13/SwiGLU/W2/combine 合并到真正的 ragged grouped MoE kernel。

### 5.1 Torch 2.9 实际验证记录

本次使用的运行时为 PyTorch 2.9.0 + TorchMUSA 2.9.0，二进制输出为
`/tmp/xllm_fp8_t29_out/xllm`。为解决 Torch 2.9 的 ABI 差异，新增了：

- PrivateUse1 通用 `DeviceGuard/StreamGuard` 兼容层，避免 MUSA 编译后的
  `CUDAGuardImpl` 仍按 CUDA device type 检查；
- `musaThreadExchangeStreamCaptureMode` 的 runtime shim；
- 临时链接 shim，把 mcc wrapper 中的旧 Torch/TorchMUSA/MCCL 路径切换到
  workspace 2.9 环境；
- E8M0 scale 仍在 CPU 侧转成 FP32，再复制到 MUSA；E4M3 weight 可以直接
  复制到 MUSA。

构建结果：

- xLLM 可执行文件链接成功；
- `ldd -r` 无 unresolved symbol；
- `--help` 在 TorchMUSA 2.9 preload 下成功；
- RMSNorm 对象确认使用 `c10::musa::impl::MUSAGuardImpl`，不再使用原先会
  抛出 `CUDAGuardImpl initialized with non-CUDA DeviceType: musa` 的 CUDA guard。

端到端结果：

- 8 卡启动进入了 46 个 shard 的加载阶段，但原物理卡 0 当时只有约 28 MiB
  空闲，因残留约 57 GiB 显存而 OOM；没有得到服务级精度结果。
- 清理该卡后，MUSA 驱动暂时只枚举出 7 张计算卡。4 卡重试时，MCCL 初始化
  触发驱动 `mtgpu_query_p2p_capability_ioctl -> mtlink_get_layout` 错误，
  同时出现 `gpu_fw_communication_fail`，xLLM 在 engine 初始化阶段退出。
- 因此本次不能把服务启动失败归因于 FP8 权重、Mate FP8 MoE 或 Torch 2.9
  guard；短数学题、43 层 logits 对拍、TTFT/TPOT/TGS 仍待机器重启并恢复
  8 卡后重新执行。

本次明确的环境恢复条件：

1. 重启机器或重新加载 MUSA 驱动，使 `mthreads-gmi` 恢复显示 8 张卡；
2. 确认 8 张卡均无残留显存和 P2P/firmware 错误；
3. 重新运行 8 卡 FP8 短数学题，再比较 `XLLM_DSV4_MUSA_MATE_FP8_MOE=0/1`。

## 6. 历史启动命令

机器释放出四张卡后，建议先用 TP/EP=4 做短数学题验收：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops \
MUSA_VISIBLE_DEVICES=2,3,4,5 \
DEVICES=musa:0,musa:1,musa:2,musa:3 \
EP_SIZE=4 \
XLLM_DSV4_MUSA_MATE_FP8_MOE=1 \
bash run_xllm_musa.sh --background \
  --model-path /data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
  --model-name DeepSeek-V4-Flash-FP8 \
  --port 18010
```

日志中需要确认：

```text
fp8=1
[DSV4_MUSA_FP8_LINEAR]
```

如果 Mate FFI 缺失或调用失败，日志会出现 fallback，必须记录 fallback 原因后再进行性能比较。

## 7. 下一步优先级

1. 恢复 8 卡驱动后完成 FP8 端到端短数学题精度对拍，比较 `MATE_FP8_MOE=0/1`。
2. 对比 FP4 checkpoint 与 FP8 checkpoint 的显存、TTFT、TPOT、TGS；不能只比较单个 GEMM kernel。
3. 将当前逐 expert Mate Linear 改成 `ragged_moe_gemm_8bit`：按 `moe_gen_idx` 排序 activation，构造 aligned M=128/256 的 `ragged_tokens_info`，一次完成 W13/W2 grouped GEMM。
4. 在 grouped 路径稳定后，再融合 activation quant、SwiGLU 和 combine，减少当前剩余的 `aten::to`、临时 tensor 和 kernel launch。

## 8. 2026-07-24：workspace_fp8 grouped FP8 接入复核

> 本节保存 2026-07-24 的阶段结论。其中“device metadata 仍失败、AOT 尚未
> 真正执行”已经被第 9 节的 2026-07-25 结果取代，不能再作为当前状态。

### 8.1 参考实现和 xLLM 接入链路

本轮固定模型为 `/data/nfs_shared/models/DeepSeek-V4-Flash-FP8`，Graph 修改保持冻结。算子参考来自 `/data/nfs_shared/jiaming.wang/test/workspace_fp8`：

- Mate `mate/csrc/moe_gemm_asm.mu` 导出 `ragged_moe_gemm_8bit`；
- Mate `mate/tests/test_gemm.py` 要求每个 expert 的 M 段分别按 128/256 对齐，不能只对整个 token 数做一次 padding，padding 行为为 `-1`；
- SGLang `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py` 和 `.../ep_moe/kernels.py` 负责路由 preprocess、W13、SwiGLU、W2 和 restore；
- 本地 AOT 为 `/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops/gemm_ops/gemm_ops.so`。

xLLM 的接入链路是 `DeepseekV4MoEImpl::forward_with_selected_experts` → `forward_grouped_fp8` → `moe_gen_idx`/FP8 blockwise quantize → W13 grouped GEMM → SwiGLU → W2 grouped GEMM → `moe_combine_result`。FFI bridge 在 `xllm/core/kernels/cuda/moe_fp8_blockwise_grouped_gemm.cpp`，公共量化 wrapper 在 `ops_api.h/.cpp`、`cuda_ops_api.h` 和 `fp8_blockwise_linear.cu`。

### 8.2 失败尝试和定位

| 尝试 | 结果 | 结论 |
|---|---|---|
| 只按总 M 对齐 | 4 卡 Mate timeout，随后 MCCL 报错 | 必须每个 expert 段独立 128/256 对齐；跨 rank 一部分 fallback 会失步 |
| `torch::div(..., "floor")` 构造对齐 metadata | 2345-token prefill 每层 `index_copy_(): Expected a long tensor for index, but got Float` | MUSA integer composite 路径发生 Float promotion |
| `floor_divide`、scatter 前 `.to(kLong)`、再改 128 位运算 | 当前运行时仍在 metadata 阶段 fallback | 需要 SGLang/Mate 的正式 device preprocess，不能继续依赖 Torch composite |
| 指向 workspace_fp8 AOT | AOT 文件存在，但 metadata 在 W13 前失败，未观察到有效 `ragged_moe_gemm_8bit` | 不只是缺 `.so`，主卡点是 metadata builder |
| `max_memory_utilization=0.99` | 首个请求 OOM，仅约 3.83 MiB 可用，attention bmm 申请 20 MiB 失败 | 运行时 workspace 不足；验证改用 0.90 |
| 宿主机残留 VLLM | 容器内不可见，宿主机 0–3 卡约 70 GiB | 已按授权 SSH 清理，8 卡恢复空闲 |

`deepseek_v4_moe.cpp` 已加入 assignment padding、expert padding、W13/W2 AOT、output restore 的分阶段 fallback 记录；当前错误发生在显式 scatter 之前，因此不能声称 grouped AOT 已执行。

### 8.3 默认设置和短序列验证

`run_xllm_musa.sh` 中 `XLLM_DSV4_MUSA_MATE_FP8_MOE` 默认已改为 `0`，保证正确性优先；A/B 时显式设为 `1`。Graph 本轮关闭。8 卡 EP=8、FP8 checkpoint、`max_memory_utilization=0.90` 的安全基线：

- 两次 `137/7` 均返回 `137 ÷ 7 = 19.571428571428571... (循环小数)`；
- 冷请求总耗时约 `16.14 s`，预热后约 `7.15 s`，prompt 16 token、completion 19 token；
- 2345-token prefill + 1-token decode 在 8 卡约 `23.5–30.4 s` 完成且无 hang；grouped 开启时因 metadata fallback，不能把该结果当作 grouped 性能或精度验收；
- 0.99 OOM 结果不能和 0.90 延迟直接比较。

### 8.4 当前状态和后续优先级

| 优先级 | 路径 | 当前状态 | 遗留问题 |
|---|---|---|---|
| P0 | grouped FP8 W13/W2 | bridge 和 gate 已完成，默认关闭 | device metadata Float index，AOT 尚未真正执行 |
| P0 | EP dispatch/combine | 使用 xLLM 既有通信/combine | 尚未接入 DeepEP-equivalent data plane |
| P1 | per-expert FP8 MoE | 安全 fallback 可完成短题 | kernel launch 和临时 tensor 较多 |
| P1 | dense FP8 Linear | bridge 存在，默认关闭 | 需要 shape 白名单和逐层精度对拍 |
| P1 | gate/top-k | decode gate GEMV 已启用 | prefill 仍有 composite/通信开销 |
| P2 | Graph replay | 本轮冻结 | 后续单独修 device metadata，不与 FP8 混改 |

下一步应直接移植 SGLang 的 device-side preprocess，或把 Mate preprocess 导出为正式 xLLM AOT/CMake 依赖；先通过 128/256 对齐 metadata 单测，再重开 grouped gate，做 W13/W2 对拍、短数学题、2345 prefill 和完整性能测试。当前不能宣称 TTFT<1 s、TPOT<50 ms 或 TGS>90 已达成。

### 8.5 本轮机器状态

- 按授权清理了宿主机上残留的 VLLM 服务和 bench 进程；清理前它们占用物理卡
  0--3，容器内进程列表无法显示这些宿主机进程。
- 清理后使用 `MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`、EP=8、
  `max_memory_utilization=0.90` 完成安全基线；8 张卡均可加载并完成短题和
  2345-token prefill + 1-token decode，未出现 hang。
- 试验完成后已重新启动 `tools/musa_gpu_reservation.sh`，8 张卡各保留约
  70 GiB，避免被其他任务再次抢占。下一次实验开始前需先停止该 reservation，
  实验结束后再恢复。

## 9. 2026-07-25：grouped FP8 device metadata、流和进程拓扑修复

### 9.1 当前结论

本轮已经解决原始报错：

```text
index_copy_(): Expected a long tensor for index, but got Float
```

该报错来自 Torch MUSA composite metadata 链路中的整数类型提升。当前
metadata、padding gather 和 output restore 都由 MUSA device kernel 完成，不再
经过 `cumsum/where/index_copy/nonzero/div` 组合，也没有 metadata D2H copy。

在正确的进程拓扑和正确的 Mate 0.2.4 AOT 根目录下，8 个 EP rank 均打印：

```text
[DSV4_MUSA_FP8_MOE] Mate ragged_moe_gemm_8bit active
```

2357-token prompt + 32-token decode 的 `137/7` 请求连续三次返回：

```text
137 ÷ 7 = 19.571428571428571428571428571428...
```

因此当前状态是“grouped FP8 W13/W2 已实际执行、短数学精度通过、无 hang”，
而不是之前的 metadata fallback。但该路径仍保持默认关闭，因为 AOT 依赖、进程
拓扑和完整精度套件尚未形成可默认开启的正式交付。

### 9.2 实现链路和修改位置

| 阶段 | 文件/函数 | 当前实现 |
|---|---|---|
| gate 与路由 | `deepseek_v4_moe.cpp::forward_grouped_fp8` | 仅 FP8 expert、显式启用且 token 数不小于 1024 时进入 grouped；小 batch 回退 per-expert |
| route sort/count | `moe_gen_idx` | 生成 assignment 排序、每个 local expert count 和 combine gather id |
| device metadata | `xllm/core/kernels/musa/deepseek_v4_fp8_moe_metadata.cu::deepseek_v4_fp8_moe_prepare` | int32 route/expert metadata；每个 expert 独立按 128 padding；device gather，padding 行填 0/-1 |
| activation quant | `fp8_blockwise_quantize` | BF16 activation 动态量化为 FP8 + FP32 block scale |
| W13/W2 | `moe_fp8_blockwise_grouped_gemm.cpp` | TVM-FFI 调用 Mate `gemm_ops::ragged_moe_gemm_8bit` |
| stream ordering | 同一 FFI bridge | Torch current stream → Mate FFI stream event；AOT 完成后 FFI stream → Torch current stream event |
| restore/combine | `deepseek_v4_fp8_moe_restore` + `moe_combine_result` | device restore 到原 assignment 顺序，再按 top-k 权重 combine |
| API/CMake | `param.h`、`ops_api.h/.cpp`、`musa_ops_api.h`、`kernels/musa/CMakeLists.txt` | 公共 API 只做分发，MUSA 实现在 `musa` 目录；CUDA CMake 不编译 MUSA metadata |
| 启动约束 | `run_xllm_musa.sh::preflight` | grouped FP8 启用时自动设置 `XLLM_FORCE_SPAWN_LOCAL_WORKERS=1`；显式关闭该拓扑会启动失败并说明原因 |

当前使用的 AOT：

```text
/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops/gemm_ops/gemm_ops.so
```

这仍是外部实验产物，不是正式 CMake 安装依赖。未提供 AOT 或 URI 加载失败时，
W13/W2 wrapper 返回 undefined，模型回退到 per-expert FP8/dequant 路径；因此
`XLLM_DSV4_MUSA_MATE_FP8_MOE` 仍默认 `0`。

### 9.3 根因和失败尝试

| 尝试/现象 | 实际结果 | 根因或结论 | 最终处理 |
|---|---|---|---|
| Torch composite 构造 metadata | `index_copy_` 要求 Long 但得到 Float，W13 前 fallback | PrivateUse1/MUSA 整数 composite 被提升为 Float | 改为 MUSA int32 device kernel，问题消失 |
| 修改 `floor_divide`、强制 `.to(kLong)`、调整运算位宽 | 仍在 metadata 阶段 fallback | 只修单个 tensor dtype 不能消除整条 composite 的类型问题 | 不再使用 Torch composite |
| 新 metadata 首轮仍出现同一 Float 报错 | rank 0--3 与 rank 4--7 行为不一致 | `xllm` 已重链，但多 NUMA 的 `spawn_worker` 仍是旧二进制 | 同时重新链接并验证两个可执行文件 |
| 默认 xLLM 多 NUMA 拓扑调用 Mate AOT | 8 rank 中固定只有 5 个 W13 返回，其余 hang；加进程内 mutex 也无效 | rank 0--3 共用主进程的多个 MUSA device，rank 4--7 是独立 worker；Mate 模块不能在同一进程安全服务多个 MUSA device | grouped 启用时强制一卡一进程；mutex 已删除 |
| FFI bridge 只 bind stream | 可进入 AOT，但后续可能读到未完成输出 | 原 bridge 只有 Torch→FFI 顺序，没有 FFI→Torch 输出顺序 | 增加双向 MUSA event wait；异常时同步 FFI stream 后 fallback |
| EP4 + 一卡一进程 | 服务启动成功，请求返回空响应 | 每卡模型约 77.2 GiB，普通 `mul` 再申请 148 MiB 时 OOM | EP4 不用于该 FP8 checkpoint；改回 EP8 |
| EP8 一卡一进程但使用默认 Mate 0.2.2 根目录 | 数学正确但所有 rank fallback | `/root/.cache/mate/0.2.2/.../gemm_ops.so` 不存在 | 实验显式使用 workspace_fp8 的 0.2.4 AOT；不把 fallback 误报为 grouped |
| 固定安全容量 `M=18304` | 正确、无 hang；实际 rank padded M 仅 2816--4864 | 严格最坏上界产生 3.8--6.5 倍 padding | 保留为无 host sync 的安全实现，默认仍关闭 |
| 每 rank 精确 M + 32 个 count D2H | 一卡一进程下正确、无 hang；TTFT/TPOT基本不变 | 减少 GEMM 行数的收益被每层同步和其他主瓶颈掩盖 | 实验已撤回，当前代码没有该 CPU copy/sync |

精确 M 实验的 8 个 rank 首层 padded M 为：

```text
4864, 3968, 3328, 2816, 3712, 4480, 3328, 2816
```

它证明不同 rank 的 AOT shape 可以在“一卡一进程”下运行，但不能证明每层 D2H
方案值得保留。warm 数据与安全容量完全相同，因此最终恢复 device-only metadata。

### 9.4 metadata 和算子正确性证据

在诊断版本中完成以下检查，诊断同步随后已删除：

- `expected_rows == valid_rows`；
- `duplicate_rows == 0`；
- `expert_mismatch_rows == 0`；
- restore `max_abs == 0`；
- W13/W2 grouped AOT 相对 per-expert 参考的 max abs 不超过 `0.0078125`；
- cosine similarity 约 `0.998+`；
- per-expert Mate-only 隔离请求返回正确的 `19.571428...`，排除 FP8 checkpoint、E8M0 scale 或动态量化本身错误。

当前 grouped 路径没有为诊断保留 CPU copy、`item()` 或 device-wide
synchronize。唯一显式跨 stream 顺序是 AOT 边界所需的 MUSA event；AOT 异常
路径才同步 FFI stream，以保证安全 fallback。需要区分：grouped 未命中后的既有
per-expert 路径仍会把 32 个 `expert_sizes` 复制到 CPU，并逐 expert 读取 count；
最末级 legacy route 还会把全部 ids 复制到 CPU。decode 的 token 数小于 1024，
所以目前 TPOT 仍会经过前一项 D2H 同步，这也是 TPOT 没有从 grouped prefill
接入中获益的直接原因之一。

### 9.5 同拓扑性能 A/B

测试条件：S5000 8 卡、EP=8、每卡独立进程、Graph 关闭、
`max_memory_utilization=0.90`、2357 prompt tokens、32 completion tokens、
temperature=0、相同二进制和请求。数值采用服务端 `request.cpp` 指标。

| 路径 | 冷/热 | TTFT | TPOT | TGS | 精度 |
|---|---:|---:|---:|---:|---|
| per-expert/dequant fallback | 冷 | 29.070 s | 482.2 ms | 2.1 tok/s | `19.571428...` 正确 |
| per-expert/dequant fallback | warm | 19.955 s | 453.3 ms | 2.3 tok/s | 正确 |
| grouped FP8，安全 M=18304 | 冷 | 28.331 s | 509.8 ms | 2.0 tok/s | 正确 |
| grouped FP8，安全 M=18304 | warm 1 | 19.116 s | 451.9 ms | 2.3 tok/s | 正确 |
| grouped FP8，安全 M=18304 | warm 2 | 19.171 s | 457.4 ms | 2.3 tok/s | 正确 |
| grouped FP8，精确 M（已撤回） | warm 1 | 19.085 s | 457.0 ms | 2.3 tok/s | 正确 |
| grouped FP8，精确 M（已撤回） | warm 2 | 19.173 s | 457.9 ms | 2.3 tok/s | 正确 |

同拓扑 warm 对比中，grouped 安全路径 TTFT 均值约 `19.144 s`，相对 fallback
改善约 `0.812 s / 4.1%`；TPOT 均值约 `454.7 ms`，与 fallback 的
`453.3 ms` 无实质改善。因此 grouped FP8 接入已经修复功能卡点，但不是当前
20 秒级 TTFT 和 450 ms 级 TPOT 的主因。

当前仍未达到：

```text
TTFT < 1 s: 未达到
TPOT < 50 ms: 未达到
TGS > 90 tok/s: 未达到
```

### 9.6 当前 fallback 条件

grouped FP8 只有同时满足下列条件才会执行：

1. checkpoint 的本 rank W13/W2 FP8 weight 和 block scale 完整加载；
2. `XLLM_DSV4_MUSA_MATE_FP8_MOE=1`；
3. 当前 prefill token 数不小于 1024；
4. `gemm_ops.so` 可加载且导出 `ragged_moe_gemm_8bit`；
5. metadata、量化、W13、activation、W2、restore 和 combine 均成功；
6. 运行时使用一卡一进程。

以下任一情况会走 correctness-first fallback：开关关闭、小 batch、AOT 缺失、
shape/ABI 检查失败、TVM-FFI 抛异常或 W13/W2 返回 undefined。小 batch 的
per-expert Mate Linear 仍可能使用同一 `gemm_ops.so`；若它也不可用，则对被选中
expert 做 FP8/E8M0 dequant 后走 BF16 matmul。

### 9.7 仍未解决的主瓶颈和优先级

| 优先级 | 项目 | 当前证据 | 下一步 |
|---|---|---|---|
| P0 | DSA/C4 prefill AOT | 每个 rank 明确报告缺少 `dsa_model1_c4_prefill_h16_topk640.so` 和 `dsa_model1_prefill_h8_topk512_pack8.so` | 从 workspace_fp8 正式构建/安装并做单算子与端到端精度 gate；当前缓存只有 `gemm_ops.so` |
| P0 | EP dispatch/combine | 仍是 replicated input + local expert contribution + xLLM/MCCL allreduce；未安装 `deep_ep`/`deep_ep_cpp`，也没有 DeepEP `.so` | 接入 MUSA 等价 all-to-all dispatch/combine 数据面，不能把现有 allreduce 称为 DeepEP |
| P0 | attention/prefill fallback | 日志持续报告量化 attention/projection fallback；grouped FP8 只改善 4.1% TTFT | profile 各层 attention、projection、C4/C128 压缩和 indexer，优先补齐真实 AOT |
| P1 | grouped FP8 正式依赖 | 当前依赖外部 workspace_fp8 AOT 根目录 | 通过正式 CMake/安装包提供 `gemm_ops.so`，移除机器绝对路径后才能考虑默认开启 |
| P1 | grouped metadata 融合 | metadata 已 device-only，但 gather、quant、SwiGLU、restore/combine 仍是多个 kernel 和临时 tensor | 参考 SGLang runner 融合 preprocess/quant/SwiGLU/combine，先单算子验收再进模型 |
| P1 | decode MoE | grouped gate 只覆盖 token>=1024 的 prefill；per-expert route 每层仍有 32-count D2H，当前 TPOT没有收益 | 先做 device-side T=1 dispatch/count，再优化 FP8/FP4 expert GEMV、persistent cache 和通信 |
| P2 | Graph | 按要求继续冻结 | 等 eager 精度/算子数据面稳定后单独处理，不能与本轮 grouped FP8 混改 |

完整精度闸门仍需补跑 3.5K prefill + 1.5K decode、3815-token needle 和长 decode
无 hang/stale allocation。当前通过的是 2357+32 数学题，不能扩展表述为完整精度认证。

### 9.8 当前复现命令

grouped A/B 使用以下 8 卡命令。启动脚本会在 grouped 开启时自动选择一卡一
进程；不需要再手工设置 `XLLM_FORCE_SPAWN_LOCAL_WORKERS`：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops \
XLLM_DSV4_MUSA_MATE_FP8_MOE=1 \
XLLM_USE_CUSTOM_ALLREDUCE=0 \
MODEL_NAME=DeepSeek-V4-Flash-FP8 \
MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
bash run_xllm_musa.sh \
  --devices musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7 \
  --ep-size 8 \
  --dp-size 1 \
  --max-memory-utilization 0.90 \
  --max-concurrent-requests 1 \
  --port 8010
```

日志必须同时满足：`Spawn local workers: 1`、8 条首轮
`ragged_moe_gemm_8bit active`，并且不能出现 `grouped path fallback`。如果没有
显式提供当前 0.2.4 AOT 目录，脚本默认的 0.2.2 缓存可能不存在，此时请求虽可
正确完成，但性能属于 per-expert/dequant fallback，不能记为 grouped 结果。

## 10. 2026-07-25：Mate MegaMoE 小 token EP 融合接入

### 10.1 最新结论

本节是在第 9 节 grouped FP8 GEMM 之后新增的第二条路径，两者不能混为一谈：

| 路径 | token 范围 | 计算 | EP 通信 | 当前用途 |
|---|---:|---|---|---|
| `ragged_moe_gemm_8bit` | `tokens >= 1024` | grouped W13/W2 FP8 GEMM | 仍由 xLLM 对 local contribution 做 MCCL allreduce | 大 prefill 实验路径 |
| Mate MegaMoE | `1 <= tokens <= 32` | stage1 + stage2 FP8 expert kernel | AOT 内完成 intranode dispatch/combine，成功后跳过 xLLM allreduce | 短 prefill 和 decode 实验路径 |

MegaMoE 已经在 EP8 DeepSeek-V4-Flash-FP8 端到端跑通，`137 / 7` 的数值结果为
`19.57142857142857`。在 19-token prompt + 32-token completion 的同拓扑 warm A/B
中，TTFT 从 `872 ms` 降到 `470 ms`，TPOT 从 `325.0 ms` 降到 `233.5 ms`，
TGS 从 `3.2` 提升到 `4.4 tok/s`。因此短 prompt 的 `TTFT < 1 s` 已达到；
`TPOT < 50 ms` 与 `TGS > 90 tok/s` 仍未达到。

这仍是实验接入，不是可默认开启的生产实现。最大问题是每层额外保留约
`512 MiB` 的 interleaved W13，43 层合计约 `22 GiB/卡`。当前默认
`max_memory_utilization=0.90` 只能安全回退，只有降低 KV cache 到约 0.60 后才有
足够显存运行全部层。短数学题通过也不能替代 3.5K+1.5K、3815-token needle
和长 decode 精度闸门。

### 10.2 为什么没有直接移植 SGLang DeepEP

对 `/data/nfs_shared/jiaming.wang/test/workspace_fp8` 的审计结果如下：

1. SGLang 的 `token_dispatcher/deepep.py` 是调度和 metadata glue，真实数据面来自
   外部 Python 包 `deep_ep.Buffer/Config`；当前容器不能 import `deep_ep` 或
   `deep_ep_cpp`，workspace 里也没有可直接加载的 MUSA DeepEP `.so`。
2. xLLM 的 `ProcessGroup::all_to_all_single` 已有 MCCL `alltoall_base` 实现，可做
   correctness-first 的可变 split all-to-all，但它不是 DeepEP 的低延迟 fused
   notify/dispatch/combine 数据面。
3. xLLM 已有 `core/layers/common/deep_ep.*`，但底层 `moe_all2all_*`、
   `gather_split` 只在 `USE_MLU` 下实现；MUSA 分支当前是 `NOT_IMPLEMENTED`。
4. 当前模型拓扑是 attention TP8 + MoE EP8、`moe_tp_size=1`。进入 MoE 的 token
   在 8 个 TP rank 上复制，每个 rank 计算本地 expert contribution，最后一次
   allreduce 得到每个 rank 都需要的完整 hidden。直接换成普通 all-to-all 需要
   dispatch、combine，还需 broadcast/allgather 恢复 TP replicated output，可能从
   一次 collective 变成三次，并不必然更快。SGLang DeepEP 的主要收益还依赖
   DP-attention/调度架构，不能只在 `DeepseekV4MoEImpl::forward` 中换一个 API。

因此本轮选择 workspace_fp8/Mate 的 MegaMoE：它通过 MUSA IPC symmetric buffer
把 intranode EP8 dispatch、两段 FP8 expert 计算和 combine 融合在两个 AOT stage
内，并直接返回每个 rank 所需的完整 output。它是 DeepEP 等价目标的一条小 token
数据面，但不是外部 DeepEP 包，也不覆盖大 prefill 或跨节点。

### 10.3 donor 提取、编译和独立验收

参考实现：

- `workspace_fp8/mate/mate/mega_moe.py`：symmetric buffer、IPC handle 交换和调用顺序；
- `workspace_fp8/mate/mate/jit/mega_moe.py`：目标 shape 的 AOT 模板选择；
- `workspace_fp8/mate/include/mate/mega_moe/mega_moe_stage1.hpp`：stage1 kernel；
- `workspace_fp8/mate/csrc/templates/mega_moe/fp8_fp8_stage1_kern.j2`：FFI launcher。

目标 shape 与模型完全一致：EP8、E256、topk6、H4096、I2048、FP8 E4M3、
SwiGLU、每 rank 最多 32 token。独测脚本为
`tools/smoke_dsv4_musa_mega_moe.py`。

独立构建遇到两个环境问题：

1. workspace_fp8/mate 当前 dirty MUTLASS 位于 `43bfe2eb`，与模板所需宏不一致，
   初次编译失败；`/data/nfs_shared/jiaming.wang/test/mate/3rdparty/mutlass`
   的 `07a5750a` 与 donor 匹配。实验通过
   `MATE_EXTRA_MUSAFLAGS=-I.../test/mate/3rdparty/mutlass/include` 显式选择正确
   header，未把不兼容的 vendor tree 复制进 xLLM。
2. editable `tvm_ffi` 指向已经删除的 `/workspace/tvm-ffi/python`，import 失败；
   独测临时用有效的 TVM-FFI Python 路径补入 `PYTHONPATH`。这仍需在正式依赖安装
   中解决，不能依靠机器绝对路径。

修复前后 AOT 的固定 shape warm 时间如下：

| stage | 时间 |
|---|---:|
| stage1：dispatch + W13 + SwiGLU + requant | `96.02 us` |
| stage2：W2 + combine | `95.08 us` |
| 合计 | `191.10 us/layer` |

43 层按独测数值线性估算约 `8.2 ms/token`。端到端 TPOT 仍为 233.5 ms，说明
MegaMoE kernel 本身已不是 decode 的主要耗时；attention、projection、shared
expert、TP 通信、小 kernel、stream wait 和 host 调度需要用 warm 模型 profile
继续分解。这里的 8.2 ms 是单算子估算，不等于端到端实测占比。

### 10.4 donor 的精度缺陷：`activation_clamp` 没有进入 kernel

初始 donor 的 Python API 和模板都接受 `activation_clamp`，但 launcher 没有把它
传入 stage1，kernel 内也直接使用未 clamp 的 gate/up。DeepSeek-V4 的参考逻辑是：

```text
gate = min(gate, swiglu_limit)
up = clamp(up, -swiglu_limit, swiglu_limit)
output = silu(gate) * up
```

高幅值独测发现原始 AOT 与“未 clamp 参考”一致、与模型参考差异巨大，说明这不是
xLLM 接线误差，而是 donor kernel 参数未生效。修复内容：

- stage1 kernel 新增 `float activation_clamp` 参数；
- Jinja launcher 把已有参数传给 kernel；
- gate 使用上界 clamp，up 使用双边 clamp，随后保持 BF16 narrowing 顺序。

修复后的强制饱和测试结果：

```text
mega_vs_clamped:   max_abs=0 mean_abs=0 cosine=1
mega_vs_unclamped: max_abs=127872
actual_range=[3200,3200] expected_range=[3200,3200]
```

修复后 stage1 AOT SHA256 为：

```text
8acc582f24db495c9ba0d0d994b40c6f8372bc36b342df95015ee0aa5f9afe2e
```

注意：这两处修复目前位于 workspace_fp8/mate 的 dirty tree，尚未形成 Mate 上游
commit；xLLM 运行时加载的是修复后缓存 `.so`。正式合入前必须把 donor 修复单独
提交/评审，并由构建系统生成 artifact。

### 10.5 xLLM 模型级接入位置和流程

主要修改集中在 MUSA 文件，未在 CUDA 目录复制 MegaMoE 实现：

1. `xllm/core/layers/musa/deepseek_v4_moe.cpp`
   - `DeepseekV4MegaMoeBuffer` 按 Mate ABI 计算 `23,595,520` byte layout；
   - 每个 `ProcessGroup*` 只创建一份 symmetric buffer；
   - 用 MUSA IPC handle 和一次 `allgather_base_sync` 建立 8 rank 地址表；
   - `prepare_mega_moe_weights()` 把 checkpoint gate/up 按 64 列 interleave；
   - `forward_mega_moe()` 做输入 block quant、device-to-device copy、stage1/stage2
     FFI 调用及 stream 顺序；
   - `forward()` 在 graph 关闭时先尝试 MegaMoE，成功后跳过原有 EP allreduce，
     shared expert 逻辑保持不变。
2. `xllm/core/layers/musa/deepseek_v4_moe.h`
   - 保存 per-layer transformed W13/scale、共享 buffer 指针和失败状态。
3. `run_xllm_musa.sh`
   - 当现有实验开关 `XLLM_DSV4_MUSA_MATE_FP8_MOE=1` 时强制一卡一进程；
     Mate module 在一个进程同时管理 4 个 MUSA device 时曾出现只在部分 rank
     加载 AOT 的问题。

没有新增第二个 MegaMoE 环境变量；沿用 grouped FP8 的实验开关。该开关默认仍为
关闭。最终依赖清理要求只保留 `USE_MUSA` 尚未完成；本轮没有把更多机器路径写死
进 C++，但 AOT 发现仍依赖 `FLASHINFER_OPS_PATH`，这是正式化前的遗留项。

### 10.6 接入过程中的失败实验

| 实验 | 现象 | 根因 | 处理/结论 |
|---|---|---|---|
| 原始 MegaMoE clamp 独测 | 数值匹配 unclamped 参考 | donor 接受参数但 launcher/kernel 未使用 | 修复 donor 后 clamped 参考 `max_abs=0` |
| xLLM 首次手工增量链接 | 模型构造阶段 `malloc(): invalid next size` | header 增加 class member，只重编了 `deepseek_v4_moe.cpp`；decoder/model registry 仍按旧 class size 分配，产生 C++ ABI heap corruption | 重编 `deepseek_v4_decoder_layer.cpp`、`model_registry.cpp` 等所有依赖并重新归档/链接，崩溃消失 |
| `max_memory_utilization=0.90`，无保护 | 前若干层运行，后续层申请 512 MiB OOM；不同 rank 在不同层 fallback，collective 顺序分叉并 hang | 43 层 duplicate W13 约 22 GiB，但 KV cache 已占约 32 GiB，只余约 7 GiB | 不允许部分层边跑边失败；加入首次请求前显存准入保护 |
| `max_memory_utilization=0.55` | KV 只剩 128 blocks，19-token 请求报 `No enough memory to schedule single sequence` | 给 W13 留出显存过多，DSV4 固定 cache state 挤压可调度 block | 该配置不可用；短序列验收改为 0.60 |
| `max_memory_utilization=0.60` | 43 层全部预打包，数学正确，无 hang | 每卡约 30.8 GiB free，可容纳约 22 GiB duplicate W13 | 作为当前实验配置，不代表长序列容量足够 |
| 启动参数使用裸 `--devices 0,1,...` | parser 报 `Invalid device string format: 0` | 当前脚本要求 xLLM 完整设备名 | 使用 `musa:0,musa:1,...` |
| 端口 8014 启动 | 权重加载后 `Fail to listen 0.0.0.0:8014` | 端口已被未知服务监听 | 不 kill 未知服务，改用 8024；与算子无关 |

服务 Ctrl-C 回收所有 worker 后，主进程仍打印 `Segfault encountered`。GPU allocation
已释放，请求运行期间没有 crash；这是 shutdown 路径的独立遗留问题，需要单独
最小化，不能把它算成 MegaMoE 请求精度失败。

### 10.7 显存准入保护

`mega_moe_memory_budget_available()` 在每个进程/设备第一次尝试 MegaMoE 时调用
一次 `musaMemGetInfo`，结果缓存，不进入每层或每 token 热路径。当前阈值固定为
`26 GiB`，覆盖约 22 GiB W13 副本、symmetric buffer、scale 和运行时余量：

- 0.90 配置：8 rank free 均约 `6.846 GiB`，全部 `admitted=0`，在任何层预打包
  前走 per-expert fallback；数学题完成，无 OOM/hang；
- 0.60 配置：8 rank free 均约 `30.826 GiB`，全部 `admitted=1`，43 层全部使用
  MegaMoE。

准入检查增加一次 host runtime query，但不是 decode 热路径 D2H。它目前仍是每 rank
本地决策，没有做 collective consensus；本机余量足够大，两个测试配置的 8 rank
决策一致。生产实现仍应在预打包前做 all-rank admission/failure consensus，防止
显存碎片或某个 rank 的异常再次导致 collective 分叉。

### 10.8 同拓扑短序列 A/B

测试条件：S5000 8 卡、attention TP8、MoE EP8、一卡一进程、Graph 关闭、
`max_memory_utilization=0.60`、19 prompt tokens、32 completion tokens、
temperature=0、相同模型和请求。fallback 组关闭 Mate FP8 MoE；Mega 组显式开启。

| 路径 | 冷/热 | TTFT | TPOT | TGS | total | 数学值 |
|---|---:|---:|---:|---:|---:|---|
| per-expert fallback | 冷 | 9744 ms | 325.7 ms | 3.2 tok/s | 19841.4 ms | 正确 |
| per-expert fallback | warm | 872 ms | 325.0 ms | 3.2 tok/s | 10946.1 ms | 正确 |
| MegaMoE（准入保护前） | warm 1 | 488 ms | 233.4 ms | 4.4 tok/s | 7724.6 ms | 正确 |
| MegaMoE（准入保护前） | warm 2 | 485 ms | 233.4 ms | 4.4 tok/s | 7719.5 ms | 正确 |
| MegaMoE（准入保护后） | 冷 | 9669 ms | 233.7 ms | 4.4 tok/s | 16914.3 ms | 正确 |
| MegaMoE（准入保护后） | warm | 470 ms | 233.5 ms | 4.4 tok/s | 7707.1 ms | 正确 |

采用保护后的最新 warm 单次与 fallback warm 对比：TTFT 改善约 `46.1%`，TPOT
改善约 `28.2%`，TGS 提升约 `37.5%`。冷 TTFT 包含 43 层一次性 W13 transform，
不能用作 steady-state 指标。服务文本有模型自身的 JSON-like 包装和 32-token 截断，
但其中 `137 ÷ 7 = 19.57142857142857` 的整数与小数部分均正确。

0.90 安全回退验证的指标为 TTFT `9627 ms`、TPOT `322.2 ms`、TGS
`3.2 tok/s`；它验证的是“不会 OOM/hang”，不是 MegaMoE 性能。

### 10.9 当前 fallback/gate 总表

MegaMoE 只有同时满足以下条件才会执行：

1. `XLLM_DSV4_MUSA_MATE_FP8_MOE=1`，且 `input_params.enable_graph=false`；
2. checkpoint W13/W2 均完整加载为 FP8 E4M3；
3. EP world size=8、E256、topk6、H4096、local I2048；
4. input 为 BF16，token 数在 1..32；
5. 首次显存检查 free >=26 GiB；
6. 修复后的 stage1/stage2 AOT 可加载；
7. weight transform、IPC buffer 初始化、input quant/copy、stage1/stage2 均成功。

不满足 shape/graph/memory/AOT 条件时返回 undefined，继续既有 per-expert 或 grouped
FP8 fallback。MegaMoE 成功时跳过 `ep_pg_->allreduce(output)`；失败时必须保留
allreduce，不能混用部分输出。运行时异常会把该 layer 的 `mega_moe_failed_` 置为
true，后续固定 fallback；但“某 rank 已进入 AOT、另一 rank 同层异常”的 all-rank
一致性仍需加 collective gate 后才能默认开启。

### 10.10 CPU copy、device copy、同步和临时内存

MegaMoE 热路径状态：

- 没有 per-expert `expert_sizes.to(CPU)` 或逐 expert `.item()`；
- input quant、input/topk 写入 symmetric buffer 均为 device tensor 操作；
- stage1/stage2 之间使用 MUSA/FFI stream event 保证依赖，没有每层
  `musaDeviceSynchronize`；
- symmetric buffer 首次初始化会把 IPC handles 放到 CPU，通过 process group 交换，
  并执行一次 device synchronize；不进入每 token 热路径；
- W13 首次 transform 在 host 构造 index vector、复制两个 index tensor 到 device，
  然后执行 device `index_select`；每层一次，但留下约 512 MiB 常驻副本；
- 显存准入有一次 host `musaMemGetInfo`/进程/设备。

回退路径仍有高耗时操作：`expert_sizes.to(torch::kCPU)` 和逐 expert `.item<int32_t>()`
会在每层产生 D2H/host sync；legacy route 还可能把完整 route ids 复制到 CPU。大
prefill grouped FP8 虽已用 device metadata 消除这些操作，1-token decode 只有
MegaMoE 命中时才绕过它们。

### 10.11 遗留问题和下一步优先级

| 优先级 | 项目 | 原因/目标 |
|---|---|---|
| P0 | 消除 22 GiB duplicate W13 | 让 MegaMoE 能与正常 KV cache 共存；优先修改 Mate stage1 直接读取 checkpoint gate/up layout，或 load 时预打包并在 all-rank 验收后释放原布局 |
| P0 | all-rank admission/error consensus | 防止显存碎片、AOT 加载或运行时异常造成 rank 间路径分叉和 hang |
| P0 | warm MegaMoE 端到端 profile | 单算子只约 8.2 ms/43 层，TPOT 仍 233.5 ms；需量化 attention/DSA、projection、shared expert、TP collective、HC、stream wait 和 host 调度 |
| P0 | 补齐 DSA/C4/C128 AOT | 当前目标缓存仍缺少 DSA prefill AOT；attention 是下一主嫌疑，必须先单算子精度验收 |
| P1 | 正式依赖和构建 | 把 clamp 修复提交到 Mate，通过 CMake/安装包提供 stage1/stage2；移除 `FLASHINFER_OPS_PATH` 和 PYTHONPATH 绝对路径 |
| P1 | 扩大 fused EP 覆盖 | MegaMoE 目前只到 32 token；大 prefill 的 ragged GEMM 仍是 replicated input + allreduce，需评估更大 MegaMoE variant 或真正 MUSA DeepEP/DP-attention 架构 |
| P1 | 完整精度闸门 | 运行 3.5K+1.5K、3815 needle、长 decode 无 hang/stale allocation；当前只认证短数学值 |
| P2 | Graph | 继续按要求冻结；eager/算子数据面和精度稳定后再单独恢复 |

当前不能宣称总体达到 `TTFT<1s、TPOT<50ms、TGS>90`：只在 19-token warm
短请求上达到 TTFT 子目标，长序列 TTFT 尚未用 MegaMoE 配置验证，TPOT/TGS 明确
未达标。

### 10.12 当前实验复现命令

MegaMoE 需要降低 KV cache 才能容纳 duplicate W13；使用空闲端口并写完整设备名：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FLASHINFER_OPS_PATH=/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops \
XLLM_DSV4_MUSA_MATE_FP8_MOE=1 \
XLLM_USE_CUSTOM_ALLREDUCE=0 \
ENABLE_GRAPH=0 \
MODEL_NAME=DeepSeek-V4-Flash-FP8 \
MODEL_PATH=/data/nfs_shared/models/DeepSeek-V4-Flash-FP8 \
MASTER_NODE_ADDR=127.0.0.1:9753 \
bash run_xllm_musa.sh \
  --devices musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7 \
  --ep-size 8 \
  --dp-size 1 \
  --max-memory-utilization 0.60 \
  --max-concurrent-requests 1 \
  --port 8024
```

```bash
curl --max-time 300 -sS http://127.0.0.1:8024/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4-Flash-FP8","prompt":"请计算 137 / 7，并给出小数结果。只回答计算过程和答案。","max_tokens":32,"temperature":0}'
```

判定真正命中需要同时看到 8 个 rank `admitted=1`、8 个 symmetric buffer ready、
`fused FP8 EP active`，且 43 层均完成 transform；只看到正确答案不能证明 AOT
命中。0.90 配置应看到 8 个 `admitted=0`，它是安全 fallback 验证。

## 11. 2026-07-25：native-L1 MegaMoE、Mate mHC 与最新性能归因

### 11.1 本节对第 10 节的修正

第 10 节记录的是最初需要复制约 22 GiB W13 的 interleave 版本。该版本已经被
native-L1 zero-copy stage1 取代，下列结论以本节为准：

- stage1 直接读取 checkpoint 的 5-D TME FP8 W13 布局，不再生成每层约 512 MiB
  的 interleaved W13；`mega_w13_fp8_` 与原 `w13_fp8_` 地址相同；
- 只保留很小的 scale 重排 tensor，显存准入阈值从 26 GiB 降到 1 GiB；
- `max_memory_utilization=0.90` 下 8 个 rank 均可命中，KV cache 保持约
  31.98 GiB，不再需要 0.60 的低 KV 配置；
- 当前 warm 短序列可信最好值更新为 TTFT 434--435 ms、TPOT
  145.6--146.4 ms、TGS 7.1 tok/s。TTFT 子目标达到，TPOT/TGS 仍明显未达标。

### 11.2 当前算子状态与优化优先级

| 优先级 | 算子/数据面 | 当前接入 | fallback/gate | 最新结果与遗留问题 |
|---|---|---|---|---|
| P0 | Mate MegaMoE decode EP8 | native-L1 stage1 + stage2 AOT，MUSA IPC symmetric buffer，成功后跳过 xLLM allreduce | 实验开关关闭、Graph、非 EP8/E256/topk6/H4096/I2048、token 不在 1..32、显存不足或 AOT 异常均回退 | 数学正确；AOT 两段约 0.202 ms/layer，但端到端 MoE 段远高于此；尚缺 all-rank error consensus |
| P0 | Mate mHC prenorm | decode T=1 使用 `mhc_prenorm_ops.so` 的 split-K prenorm；post 保留 xLLM | 开关关闭、非目标 shape、AOT 缺失/异常回退现有 fused/Torch 路径 | 8 rank enabled、0 fallback；端到端 TPOT 约 235 -> 146 ms，是当前最大有效优化 |
| P0 | attention/DSA decode | 仍以当前 xLLM DSA/attention 路径为可信默认 | Mate FlashMLA 仅实验开关；短 KV 默认不启用 | profile 约 48 ms/token；FlashMLA 虽单测正确，但模型短序列 attention 变慢至约 66.7 ms |
| P0 | shared expert | xLLM `DenseMLP` + sigmoid gate，gate/add 有 opt-in fused kernel | fused gate 条件不满足或关闭时走 Torch composite | 尚待本轮分段 profile 量化；workspace_fp8 SGLang 的 DeepSeek-V4 明确强制 `num_fused_shared_experts=0`，没有可直接照搬的 V4 shared-expert fusion |
| P1 | grouped FP8 大 prefill | MUSA device metadata + Mate `ragged_moe_gemm_8bit` | token <1024、shape/AOT/metadata 异常回 per-expert | 原 `index_copy_(): Expected a long tensor ... got Float` 已消除，AOT 已真实调用；warm TTFT 仅约 4.1% 改善，TPOT无收益 |
| P1 | dense FP8 linear | 已有 opt-in Mate `gemm_ops::gemm_fp8_nt_groupwise` bridge | 默认关闭；shape、AOT、scale 不匹配回 BF16 matmul | 需要以 shared expert/投影目标 shape 单独 A/B，不能在未验收前默认开启 |
| P2 | Graph | 按当前任务要求冻结 | eager | 不把 Graph 正确性与本轮 FP8/EP 性能改动混在一起 |

### 11.3 grouped FP8 metadata 问题的最终状态

最初 grouped 路径在 Torch composite metadata 阶段失败：MUSA 把整型 index 的中间
结果提升为 Float，随后 `index_copy_` 要求 Long 而报错。最终处理不是在 host 上
强制 `.to(torch::kLong)`，而是在 MUSA 目录新增 native device metadata kernel：

- route id 固定为 int32；
- device 端完成 count、prefix offset、gather 和 restore；
- grouped 热路径不再使用 Torch composite `cumsum/where/index_copy/nonzero/div`；
- 不把 expert count 或 route id 搬到 CPU，也不逐 expert `.item()`；
- `moe_fp8_blockwise_grouped_gemm.cpp` 补齐 current stream 与 Mate FFI stream 的
  event 顺序。

8 卡一卡一进程验证同时看到 AOT map、`ragged_moe_gemm_8bit active` 和无
`grouped path fallback`，因此“Mate AOT 没有实际调用”的旧结论已经失效。大 prefill
同拓扑 warm 对比为 fallback TTFT 19.955 s / TPOT 453.3 ms，grouped 平均 TTFT
19.144 s / TPOT 454.7 ms：解决了正确性和调用问题，但不是 decode 性能解法。

### 11.4 native-L1 zero-copy MegaMoE

donor 修改位于 workspace_fp8/Mate：

- `mate/jit/mega_moe.py` 与 `mate/mega_moe.py` 增加 native-L1 layout；
- `include/mate/mega_moe/mega_moe_stage1.hpp` 和 stage1 Jinja launcher 直接接受
  checkpoint 的 5-D TME W13；
- xLLM `prepare_mega_moe_weights()` 只重排 block scale，W13 本体直接 alias；
- 新 URI：
  `mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt32_topk6_h4096_ih2048_mps60_fm1`。

独立固定 shape 强制 scale 测试结果为 `max_abs=0, cosine=1`。当前 native-L1
artifact SHA256：

```text
50d01db8c4ddde35cf1665eded47af916a21c5105bca729856a011ffc17c9254
```

`.90` 端到端启动时 8 rank free 均约 6.845 GiB，43 层全部打印
`zero_copy=1`，短数学题仍得到 `19.57142857142857`。性能变化：

| 配置 | TTFT | TPOT | TGS |
|---|---:|---:|---:|
| zero-copy，cold | 9391 ms | 235.2 ms | 4.4 tok/s |
| zero-copy，warm | 476 ms | 235.0 ms | 4.4 tok/s |
| zero-copy + Mate mHC，warm | 434--435 ms | 145.6--146.4 ms | 7.1 tok/s |

### 11.5 Mate mHC 的独测、接入与模型 profile

AOT artifact：

```text
/data/nfs_shared/jiaming.wang/test/workspace_fp8/working/.cache/mate/0.2.4/mp31/cached_ops/mhc_prenorm_ops/mhc_prenorm_ops.so
```

构建时先遇到两个环境问题：失效的 TVM-FFI editable finder 指向已删除的
`/workspace/tvm-ffi/python`；Mate 的 `_find_musa_home` 又未识别当前安装布局。实验
临时过滤 stale finder 并把 MUSA home 指向 `/usr/local/musa` 后生成 AOT。固定
M=1、N=24、K=16384、split=32 独测：prenorm 约 0.030 ms，TileLang finish 约
0.037 ms，完整 Mate mHC 约 0.102 ms，而 Torch 参考约 1.758 ms；数值通过。

xLLM 在 DeepSeek-V4 mHC prenorm 调用点增加 opt-in Mate bridge，shape/AOT/运行时
异常均保留原实现 fallback。模型 8 卡日志为 8/8 enabled、0 fallback，数学题正确。
模型阶段 profile 对比如下：

| decode 段 | 原 zero-copy MegaMoE | 加 Mate mHC |
|---|---:|---:|
| 每设备总时间 | 232.882 ms | 139.400 ms |
| attention prep | 72.726 ms | 24.314 ms |
| attention | 46.121 ms | 47.888 ms |
| FFN prep | 72.224 ms | 17.254 ms |
| gate | 2.118 ms | 2.110 ms |
| MoE | 38.098 ms | 46.240 ms |
| FFN post | 1.597 ms | 1.595 ms |

两个 HC 相关段合计约 144.95 -> 41.57 ms，总时间下降约 40.1%。关闭
`FUSED_HC_PRE_NORM` 没有可复现收益，因此没有用该开关替换当前配置。

### 11.6 Mate FlashMLA 尝试为什么未作为短序列默认

`mla_ops.so` 已构建；kv_len=1..2048 的独立测试在 FP8/BF16 容差内正确。模型用
`min_kv=1` 强制短序列命中后，数学题正确且无 fallback，但 warm TTFT 约 450 ms、
TPOT 156.7 ms、TGS 6.6，attention profile 约 66.7 ms，反而慢于原路径的约
47.9 ms。结论是该 AOT 的正确性没有问题，但对当前短 KV shape 是性能回退；继续
保留较高 KV gate，不把失败实验设为默认。

### 11.7 MegaMoE 的最新细粒度单算子数据

为避免只看端到端 MoE 总段，扩展 donor `bench_mega_moe.py` 支持
`--native-l1-layout`。EP8/E256/topk6/H4096/I2048、T=1、max_tokens=32、10 次
warm、barrier communication 的 Kineto 结果：

| layout | stage1 | stage2 | 合计 |
|---|---:|---:|---:|
| 原 interleaved | 111.40 us | 93.65 us | 205.05 us/layer |
| native L1 | 106.73 us | 95.58 us | 202.31 us/layer |

43 层 kernel 本体线性合计约 8.70 ms。模型 profile 的 MoE 段约 46--48 ms，说明
主要剩余时间不在 stage1/stage2 算术本体，而在输入 block quant、4 次 symmetric
buffer device copy、FFI event/host dispatch，以及独立 shared expert。当前实现没有
decode 热路径 CPU route copy 或 xLLM EP allreduce；但仍存在多次 device copy 和
每层 FFI 调度。

### 11.8 本轮 profile 探针与构建故障记录

`XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL=1` 原先排除了单 token，本轮把它扩展到 decode；
默认关闭，不改变正常性能。它在每层记录 `routed / allreduce / shared` 三段 MUSA
event，实验模式会在每层末同步，因此只能用于归因，不能把开启探针的端到端
TPOT当作正常性能。

构建探针时出现的失败过程必须与算子问题区分：

1. 系统 CMake 从 4.2.3 更新到 4.3.2，Rust experimental UUID 变化，首次配置报
   `Experimental Rust support is not enabled`；当前 UUID 已确认并显式传入。
2. 仓库在 `project()` 前对 `CMAKE_CXX_COMPILER` 使用 `CACHE ... FORCE`；CMake
   4.3 即使 `/usr/local/musa` 与 `/usr/local/musa-5.1.0` 指向同一 wrapper，也清空
   cache，导致 MUSA/C++11 ABI 选项丢失。已改为只在 compiler 未指定时初始化。
3. 一次为了快速恢复而手工把旧 `/workspace` 对象与当前安装库链接，worker 构造
   阶段触发 glibc `sysmalloc` 断言。这是混合 ABI/头文件的无效二进制，不是模型
   精度或 MegaMoE 结果，已废弃并启动一致性全量重编。
4. 一致性重编首次又把完整临时 Torch include 与 Torch-MUSA generated API 同时
   放入 include path，出现 `OrderedDict` redefinition。临时兼容目录已收窄为仅
   `c10/musa`，其余头统一来自当前 Torch-MUSA 安装。
5. CMake cache 重建时没有传 `LIBTORCH_ROOT`，配置阶段开始下载 CPU libtorch 2.1；
   发现后立即停止，重新固定到当前 `/usr/local/lib/python3.10/dist-packages/torch`。
6. 只设置 `LIBTORCH_ROOT` 仍不足以恢复链接目录，最终链接报
   `cannot find -ltorch_python`。同时设置 `PYTORCH_INSTALL_PATH` 并显式加入
   `CMAKE_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib` 后链接成功。
7. 多次被中止的全量编译留下损坏的 `.ninja_log`，Ninja 提示
   `premature end of file; recovering` 并重复调度 938 个 target；最终一致性全量
   编译与 xLLM 链接成功，但该 build tree 的增量依赖日志仍需单独修复，不能把重复
   全量编译误判为源码依赖全部变化。

### 11.9 CPU、copy、同步与下一步

当前成功的 MegaMoE decode 路径：

- 没有 route/count 的 CPU copy、`.item()` 或 per-expert host loop；
- 没有 xLLM EP allreduce；dispatch/combine 在两个 Mate stage 内完成；
- 每层仍做 input block quant，并把 FP8 input、scale、topk ids、topk weights 四个
  tensor copy 到 symmetric buffer；
- Torch current stream 与独立 Mate FFI stream 之间每层各有一次 event hand-off；
- AOT module 已缓存；`get_function` 的每层 mutex lookup 已在 11.10 进一步消除，
  A/B 表明收益在当前噪声内；
- shared expert 仍单独执行 DenseMLP、sigmoid gate 与 add。

下一步按收益/风险排序：

1. 用 decode 分段探针确认 routed 与 shared 的真实占比；
2. 若 shared 占主要部分，先对目标 DenseMLP shape 独测 Mate FP8 linear，再做模型
   opt-in A/B；SGLang V4 没有现成 shared fusion，不能直接声称可移植；
3. 合并 quant + symmetric-buffer write，减少四次 D2D 和小 kernel；缓存 layer 内
   AOT function handle，减少 mutex/host dispatch；
4. attention 已约 48 ms，若要总体 TPOT<50 ms，必须同时优化 DSA/attention 与
   mHC/FFN，单独继续压 MoE 无法达到目标；
5. TPOT 稳定后再补 3.5K+1.5K、3815 needle 和长 decode 精度闸门；当前仅认证短
   数学题，不能宣称长序列精度通过。

### 11.10 2026-07-25 本轮 stage 分段 profile 与 FFI handle cache A/B

本轮使用 8 卡、`--ep-size 8`、`max_memory_utilization=0.90`、
`DeepSeek-V4-Flash-FP8`，关闭 Graph 和 custom allreduce，开启 native-L1
MegaMoE、Mate mHC，FlashMLA 关闭。profile 只打开
`XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL=1`，因此以下事件时间不是正常服务的
TTFT/TPOT：每层 profile 会同步当前流，专门用于归因。

对第一条 profile 请求（prompt 23 token，生成 14 token，13 个 decode step）过滤出
`4472 = 13 * 43 * 8` 条 `tokens=1` 记录。按 8 个 rank 汇总、再除以 13 个 decode
step，MegaMoE 每个 decode token 的 43 层耗时为：

| 分段 | 43 层合计/每 decode token | 说明 |
|---|---:|---|
| block FP8 quantize | 0.288 ms | device kernel；不是主要瓶颈 |
| 4 个 symmetric-buffer input/topk copy | 0.917 ms | device copy；没有 D2H |
| stage1 + handoff | 29.973 ms | 主要是 EP dispatch/跨 rank 到达等待与 FFI launch，不是单纯 GEMM 算术 |
| stage2 | 3.694 ms | W2 grouped FP8 阶段及其通信等待 |
| handoff back | 8.229 ms | FFI stream 回主流的 event/依赖交接 |
| profile 内 total | 43.101 ms | 仅 MegaMoE 段，不能等同模型 TPOT |

作为对照，donor 的 Kineto 只测 kernel body（不含输入 copy、分配、FFI、host 调度和
rank 到达等待）：native-L1 stage1 `106.73 us`、stage2 `95.58 us`，43 层约
`8.70 ms`。因此模型 profile 与单算子 benchmark 的差值主要是 EP/stream/调度开销，
不是 FP8 W13/W2 计算本身。

profile 探针还暴露了一个诊断代码问题：第二条请求在
`musaEventElapsedTime(...): device not ready` 处杀掉了一个 rank，随后其余 rank
看到 socket EOF。第一条请求已经完成并返回，但 profile 版本不再继续用于性能或
精度认证；正常模式没有这个失败。该失败来自跨 FFI stream 事件可观测性/同步处理，
不是 grouped FP8 的 `Float index` 错误，也不是 AOT kernel 的 fallback。后续若再次
启用探针，必须把 event 查询改成可恢复的 ready/synchronize 检查，不能使用 fatal
`CHECK`。

在正常模式中把两个固定 URI 的 `tvm::ffi::Function` 改为进程内静态缓存，去掉每层
的 URI map mutex lookup。新二进制构建成功，且仍打印 8 个 rank 的
`fused FP8 EP active`。短序列 `137 / 7 = ?` 两次均返回
`19.571428...`（生成到长度上限的解释文本），说明该 A/B 没有改变短题结果。
正常模式第二条 warm 请求：

| 配置 | TTFT | TPOT | TGS |
|---|---:|---:|---:|
| static FFI handle cache，warm | 443 ms | 145.3 ms | 7.1 tok/s |

第一次请求包含 AOT/IPC/运行时 warmup，TTFT 约 9.10 s，不计入 warm 性能。与 cache
前的 `449 ms / 145.0 ms / 7.1 tok/s` 在噪声范围内，说明每层 URI lookup 不是主
瓶颈；下一步必须直接处理 stage1 的 EP/rank 到达、FFI handoff，以及约 48 ms/token
的 DSA attention，而不是继续微调 function lookup。

本轮结论：grouped FP8 metadata 的整型错误已修复，Mate grouped AOT 和 native-L1
MegaMoE AOT 都在真实请求中调用；但完整 DeepEP 等价数据面尚未接入，当前 TPOT/TGS
仍远未达到 `TPOT<50 ms、TGS>90`。长序列 3.5K+1.5K、3815-token needle 和长
decode 无 stale allocation 仍未认证。

本轮原始日志（仓库相对路径）：

- stage 分段及 `device not ready`：
  `log_fp8_0725_mega_moe_stage_profile_1117/service.log`；
- cache 前正常模式：`log_fp8_0725_mega_moe_normal_1122/service.log`；
- static handle cache 后正常模式：
  `log_fp8_0725_mega_moe_cached_1128/service.log`。

### 11.11 2026-07-25 MTP 草稿模型接入、失败链路与短序列 A/B

本轮尝试用 checkpoint 自带的 `num_nextn_predict_layers=1` MTP 降低 decode
开销。该实验是显式 opt-in（`NUM_SPECULATIVE_TOKENS=1`、
`SPECULATIVE_ALGORITHM=MTP`），不改变默认 eager 路径，也没有打开 Graph。

#### 接入改动

1. `deepseek_v4_model_args` 原来没有读取
   `num_nextn_predict_layers`，所以 draft worker 看到的值为 0。补充该字段后，
   `WorkerImpl::init_model` 在 draft worker（`is_draft_engine`）中把
   `deepseek_v4` 映射为 `deepseek_v4_mtp`，并把层数改为 checkpoint 的 1 层。
2. `models.h` 在实际 MUSA 编译分支（`XLLM_TORCH_MUSA`）加入
   `deepseek_v4_mtp.h` 注册；同时修复该头文件首次实例化时暴露的显式
   `std::vector<std::string>` 前缀调用编译错误。
3. safetensors index 显示 46 个 shard 中只有
   `model-00046-of-00046.safetensors` 含 `mtp.0.*`。因此 MTP loader 对前 45
   个空子字典跳过，最后一个 shard 命中后再统一 `verify_loaded_weights`；否则
   每个空 shard 都会错误触发 `Failed to find DeepSeek-V4 MTP layer weights`。
4. MTP checkpoint 的 `mtp.0.ffn.gate` 只有 `weight`/`bias`，没有目标模型前 3
   个 hash layer 的 `tid2eid`。draft args 显式设置 `n_hash_layers=0`，否则会在
   `DeepseekV4GateImpl::load_state_dict` 报
   `hash layer missing tid2eid`。
5. MTP 的 DSA metadata 准备最初直接调用 NPU-only
   `sparse_attn_sharedkv_metadata`，首个请求报
   `sparse_attn_sharedkv_metadata is not implemented` 并杀掉 8 个 rank。已与
   target DeepSeek-V4 MUSA 路径一致，在 MUSA 下直接返回，让 attention 使用已有
   的 RoPE/KV-cache 表路径。

#### 失败尝试的完整记录

- `log_fp8_0725_mtp1_1142/service.log`：`MAX_MEMORY_UTILIZATION=0.90`，仍按
  target 43 层估计 draft cache，固定 cache 约 `2,571,022,336` bytes，而 raw
  worker free memory 约 `8,139,502,080` bytes，启动准入失败。
- `log_fp8_0725_mtp1_mem098_1147/service.log`：提高到 0.98 没有帮助，因为
  draft estimator 查询的是 worker 原始 free memory，不使用该比例；仍报同一
  cache admission failure。
- `log_fp8_0725_mtp1_seq1_1200/service.log`：`MAX_SEQS_PER_BATCH=1` 后仍失败，
  证明瓶颈不是 batch token 预算，而是 draft 被错误当成 43 层。
- `/tmp/mtp_registered2_1240.log`：修复层数和注册后，8 rank 都进入
  `deepseek_v4_mtp`/1 层，但最后 shard 空前缀校验失败；原因是 MTP tensors
  全部位于 shard 46。
- `/tmp/mtp_registered3_1240.log`：跳过空 shard 后，权重完成加载，但 gate 仍
  按 hash layer 构造，报 `tid2eid` 缺失；这是 draft args 没有覆盖
  `n_hash_layers`。
- `/tmp/mtp_registered4_1240.log`：gate 修复后服务能启动，但第一个请求调用
  NPU-only sparse metadata，报 `ops_api.cpp:2324 sparse_attn_sharedkv_metadata
  is not implemented`，curl 得到 empty reply。

#### 当前可运行结果

最终启动日志为 `/tmp/mtp_registered5_1240.log`。8 rank 均完成 MTP 权重加载，
缓存估计打印：

```
[MTP][DSV4] fixed cache target=3.54 GB draft=10.50 MB total=3.55 GB
target_layers=43 draft_layers=1
kv cache capacity: 30.56 GB ... n_layers: 43
kv cache capacity: 30.56 GB ... n_layers: 1
Application startup complete.
```

显式短题请求（`max_tokens=32, temperature=0`）返回：

```
137 ÷ 7 = 19.57142857142857
```

其中 `137 / 7 = ?` 这种极短、无指令上下文的 prompt 曾输出选择题样式文本，
不能作为精度通过依据；带明确中文指令的短题连续两次包含正确小数结果。当前只
能认为 MTP 已完成“可启动 + 短题方向正确”的实验验收，不能等同于完整长序列
精度认证。

两条明确中文短题的服务统计（第二、第三请求均 warm）为：

| 配置 | TTFT | TPOT | TGS | 备注 |
|---|---:|---:|---:|---|
| MTP，首次短题 | 9.564 s | 354.4 ms | 2.9 tok/s | 包含 MTP/IPC warmup |
| MTP，warm 短题 | 534--537 ms | 359.5--360.3 ms | 2.9 tok/s | 32 token 输出 |
| 默认 eager，warm（11.10） | 443 ms | 145.3 ms | 7.1 tok/s | 同一 8 卡/FP8/MegaMoE 配置 |

因此本轮 MTP 没有带来性能提升，反而由于每步 draft + validation 的额外调度，
TPOT 约为 eager 的 2.5 倍、TGS 下降约 59%。日志中没有可靠的 accepted-token
统计，当前不能声称 MTP 已经提高有效 speculative acceptance；应保持显式 opt-in，
默认服务继续使用 eager。MTP 还额外使每卡显存约升至 74.3 GiB（target/draft
各自分配 KV pool），后续应先复用 target KV/embedding、补 acceptance 计数，再
评估 `num_speculative_tokens>1`，不能直接用于 `TGS>90` 目标。

本轮最终结论：MTP 的“错误 43 层、未注册、空 shard、hash gate、NPU metadata”
链路均已定位并修复，服务可以启动并完成短请求；但性能和严格精度闸门尚未通过，
不应把它作为默认路径，也不应据此宣称 `TTFT<1s、TPOT<50ms、TGS>90` 已达成。
