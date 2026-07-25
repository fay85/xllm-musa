# DeepSeek-V4-Flash FP8 MoE / TorchMUSA 2.9 验收记录

日期：2026-07-25

## 1. 本次结论

- 默认 FP8 MoE 已切换为优化优先：低 token 数走 Mate MegaMoE，较大 token 数走 xLLM 的 grouped FP8 W13/W2 GEMM；默认不再主动进入旧的逐 expert 通用 Torch matmul 路径。
- 默认优化路径与 reference 路径的短数学题输出均为 `17`，首 token top-1 一致，记录的共享 top-k logprob 最大差值为 `1.616969`，低于对拍阈值 `2.0`。
- 默认全路径 accuracy smoke 已通过短问答、数学题、多事实、长上下文 `7429`、256-token decode 和长上下文 128-token decode。
- profile 显示长上下文 TTFT 的主要耗时仍是 Attention/DSA 和 MoE 前后的通信/同步，不是 FP8 MoE 单独占满：Attention/DSA 约占测得 TTFT 的 `35.3%`，MoE 约 `19.6%`；二者合计约 `54.9%`。
- TorchMUSA 2.9 的干净构建脚本已经补齐，并在独立 build 目录通过 `deepseek_v4_musa_layers` 全量目标编译。

## 2. FP8 MoE 默认调用流程

入口是 `xllm/core/layers/musa/deepseek_v4_moe.cpp` 的
`DeepseekV4MoEImpl::forward_with_selected_experts`：

1. 将输入、top-k expert id 和 route weight 展平为 token 维度。
2. FP8 权重从 checkpoint 以原生 `Float8_e4m3fn` 和 block scale 加载，不在模型加载阶段整体转成 BF16。
3. 当 `XLLM_DSV4_MUSA_MATE_FP8_MOE=1` 且关闭 graph 时，先尝试 `forward_mega_moe`。
4. MegaMoE 不满足硬件、模型形状或内存条件时，尝试 `forward_grouped_fp8`：
   - `moe_gen_idx` 生成本地 expert route；
   - `deepseek_v4_fp8_moe_prepare` 在设备侧完成排序、padding 和输入 gather；
   - `fp8_blockwise_quantize` 对 activation 做 blockwise FP8 quant；
   - `moe_fp8_blockwise_grouped_gemm` 分别执行 W13 和 W2；
   - `deepseek_v4_fp8_moe_restore` 恢复 assignment 顺序；
   - `moe_combine_result` 按 top-k 权重合并回 token 输出。
5. 优化 backend 失败时使用 official-order BF16 reference，保证结果和 checkpoint 参考顺序一致；只有显式关闭优化和 reference 时，才允许旧的通用 debug fallback。

## 3. 两条优化路径

### 3.1 T <= 32：Mate MegaMoE

`forward_mega_moe` 的适用条件包括：EP world size 为 8、总 expert 数 256、top-k 为 6、hidden 为 4096、intermediate 为 2048、输入 BF16、token 数不超过 32、FP8 权重为 E4M3，以及每卡剩余显存满足 admission 检查。

该路径的关键步骤：

- 原生 FP8 W13 采用 zero-copy view；只对 W13 scale 做一次持久化 interleave，避免每层复制完整权重。
- activation 由 MUSA blockwise quant kernel 转成 FP8。
- Mate TVM-FFI 的 stage1 执行 routed W13 + activation，stage2 执行 W2、EP dispatch/combine。
- `MegaMoeBuffer` 复用 input、scale、route、activation 和 pointer workspace，避免每个 expert 单独创建 Torch tensor。
- profile 的跨 Torch/Mate stream event 在读取前逐段同步，避免读取未完成 event 导致错误 admission 或 rank 停滞。

### 3.2 T >= 33：grouped FP8 W13/W2

该路径位于 `DeepseekV4MoEImpl::forward_grouped_fp8`，使用 xLLM 的 grouped FP8 ABI。当前它已经取代“对每个 selected expert 逐个调用 Torch matmul”的默认大 token 路径，但仍依赖当前 MUSA AOT grouped GEMM 实现，不应称为完整 Mutlass tensor-core 最终版。

主要实现文件：

- `xllm/core/layers/musa/deepseek_v4_moe.cpp`
- `xllm/core/kernels/cuda/moe_fp8_blockwise_grouped_gemm.cpp`
- `xllm/core/kernels/musa/deepseek_v4_fp8_moe_metadata.cu`
- `xllm/core/kernels/musa/musa_ops_api.h`
- `xllm/core/kernels/ops_api.cpp` 和 `xllm/core/kernels/ops_api.h`

## 4. fallback 条件

以下情况会跳过优化路径：

- `XLLM_DSV4_MUSA_MATE_FP8_MOE=0`；
- graph capture 场景，当前 MegaMoE 使用的进程级 Mate FFI 和动态 route workspace 不进入 graph；
- EP 不是 8、模型 shape 不是 DeepSeek-V4-Flash 当前 256 experts / top-k 6 / hidden 4096 / intermediate 2048；
- 输入不是 BF16、FP8 权重不是 E4M3，或 native FP8 权重不连续；
- 显存 admission 不满足，Mate FFI/AOT symbol 不存在，或 W13/W2 某个 grouped AOT 调用失败；
- `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`。该配置与 Mate IPC buffer 不兼容，launcher 现在会在启动前直接拒绝，而不是运行到中途产生 `musaIpcGetMemHandle: invalid argument`。

优化 backend 失败后，默认会落到 official-order BF16 reference，以保证正确性。该 reference 仍然按本地 expert 分组并调用 BF16 matmul，因此它是 correctness fallback，不是性能路径。只有同时关闭优化和 reference 时才会进入旧的通用 per-expert debug 路径。

## 5. 精度验证

### 5.1 FP8 MoE 与 reference 对拍

脚本：`tools/compare_dsv4_fp8_moe.py`

固定 prompt：`9 + 8 = 17`，temperature 为 0，并保存首 token top-logprobs。

记录结果：

| 路径 | 输出 | 首 token top-1 | 首 token logprob |
|---|---:|---:|---:|
| 默认 Mate/grouped FP8 MoE | `17` | token id `1002` | `-0.005123817` |
| official-order reference | `17` | token id `1002` | `-0.013154743` |

对拍结果：`PASS`；共享 top-k 最大 logprob 差值 `1.616969 <= 2.0`。

### 5.2 完整 accuracy smoke

使用默认 FP8 MoE 和默认 MUSA fused 配置，结果文件为
`/tmp/dsv4_fp8_default_accuracy_all_0725.json`，8 个 case 全部通过：

- 短问答：通过；
- 简单数学题：通过；
- one-token 数学题：通过；
- 短多事实检索：通过，返回 `3142`；
- 格式化多事实检索：通过，返回 `海松|Kim|3142`；
- 长上下文检索：`prompt_tokens=3815`，返回 `7429`，通过；
- 256-token decode：通过，输出序列 `1..128`；
- 长上下文 decode：`prompt_tokens=4229`，128-token case 通过。

这组结果说明当前默认路径在已测范围内精度正常，但不等价于已经覆盖 batch > 1、碎片化 page、全部 C4/C128 组合及所有多卡故障场景。

## 6. TTFT / TPOT / TGS 和 profile

正常服务请求的记录值：

| case | TTFT | avg TPOT | TGS |
|---|---:|---:|---:|
| 短输入，256 token 输出 | `475 ms` | `198.8 ms/token` | `5.0 token/s` |
| 3815 prompt，3 token 输出 | `32.387 s` | `1252.5 ms/token` | token 数太少，不作为稳定 TGS |
| 4229 prompt，128 token 输出 | `37.231 s` | `280.4 ms/token` | `3.6 token/s` |
| 约 3500 prompt，256 token 输出 | `29.136 s` | `260.395 ms/token` | `3.84 token/s` |

profile 日志：`/tmp/dsv4_fp8_profile_fixed_0725.log`。

长上下文 profile 的关键路径如下：

- Attention/DSA max critical path：约 `11.454 s`，约 TTFT 的 `35.3%`；其中 attention core 约 `9.97..10.35 s`。
- MoE max critical path：约 `6.349 s`，约 TTFT 的 `19.6%`；其中一张卡的 routed 约 `1.021 s`，allreduce 约 `5.299 s`。
- 两类路径合计约 `17.803 s`，约 `54.9%` 的测量 TTFT。
- decode 阶段 MegaMoE 在 43 层、3 个 decode transition 的 profile 总量约 `41.127 ms`，折算约 `13.7 ms/token`。因此当前长序列 TPOT 的主要瓶颈已经转向 Attention/DSA、通信同步和其他小 kernel launch，不能只继续优化 MoE。

注意：profile 会插入 event record/synchronize，不能直接当作无侵入服务性能；上表 TTFT/TPOT/TGS 是独立服务请求结果。

## 7. TorchMUSA 2.9 正常构建方式

新增：

- `scripts/build_torch_musa29.sh`
- `scripts/torch29_link_shim/g++`
- `docs/torch_musa29_build.md`

默认环境目录：

```text
PyTorch       /workspace/pytorch
TorchMUSA     /workspace/torch_musa
MUSA toolkit  /workspace/MUSA_Toolkits_5.1.0/musa_toolkits_5.1.0
MCCL          /workspace/MCCL_2.3.0/mccl
muDNN         /usr/local/musa/lib/libmudnncxx.so
Rust          /root/.rustup/toolchains/1.96.0-x86_64-unknown-linux-gnu
```

配置并编译：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

MAX_JOBS=16 CARGO_BUILD_JOBS=4 \
XLLM_TORCH29_BUILD_DIR=/tmp/xllm_torch29_build \
XLLM_TORCH29_OUTPUT_DIR=/tmp/xllm_torch29_out \
bash scripts/build_torch_musa29.sh --configure-only

MAX_JOBS=16 CARGO_BUILD_JOBS=4 \
XLLM_TORCH29_BUILD_DIR=/tmp/xllm_torch29_build \
XLLM_TORCH29_OUTPUT_DIR=/tmp/xllm_torch29_out \
bash scripts/build_torch_musa29.sh
```

本次干净目录验证使用 `--build-only deepseek_v4_musa_layers`，结果为 `495/495`，成功生成 `libdeepseek_v4_musa_layers.a`。脚本固定 Rust target，显式指定 CMake 的 Cargo/Rustc，并生成 `torch/cuda.h -> torch/musa.h` 兼容头，解决了两类此前失败：Rust target 缺失和 TorchMUSA/PyTorch 2.9 API 头重复声明。

## 8. 遗留问题和下一步

1. grouped FP8 当前已替换逐 expert Torch fallback 的默认大 token 路由，但内部 AOT 仍需继续替换为真正的 Mate/Mutlass persistent grouped tensor-core kernel，并做独立 microbench。
2. 低-M MegaMoE 当前是主要 decode 优化路径，但仍要求 EP8、固定模型 shape、graph 关闭和稳定的 Mate FFI 环境；需要补 batch > 1/多 sequence 的能力验证。
3. Attention/DSA 仍是长上下文第一瓶颈，需要继续做 indexer score + 反量化 + TopK 融合，减少 metadata、event/wait 和 host 同步。
4. MoE allreduce 在长 prefill profile 中占比较高，需要单独做 MCCL/custom-allreduce A/B，不能把通信耗时归因于 GEMM。
5. 默认 Mate FP8 Linear 仍为 opt-in，Q/K/V/O projection 的 dtype conversion 和小矩阵 launch 仍需单独 profile。
6. 服务关闭阶段偶尔出现已有 MUSA context 销毁相关的 `134/139`，当前请求和精度 smoke 不受影响，但应在 runtime shutdown 路径单独修复。
