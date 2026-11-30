# DeepSeek-V4-Flash MUSA 状态（2026-07-17）

## 1. 本次结论

当前仓库可以在 MUSA 上完成 DeepSeek-V4-Flash 的单卡、四卡和八卡推理。八卡使用显式物理设备列表和 MCCL：

```text
--devices musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7
--ep-size 8
MUSA_VISIBLE_DEVICES=<unset>
COMMUNICATION_BACKEND=mccl
```

八卡的服务级精度 smoke 已通过，但为了保证端到端精度，当前默认配置包含两个保护边界：

1. h8 的 Mate DSA decode AOT 单算子误差很小，但长上下文 decode 会改变生成 token，默认自动回退 BF16 路径。通过 `XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1` 才会强制打开。
2. h8 的 Mate C4 prefill 在长序列上存在非确定输出，默认只对 `seq_len <= 512` 使用 fused AOT，超过该长度回退 Torch。h16 的 C4 AOT 已通过 `seq_len=4229` 连续稳定性测试，不受此 h8 限制。

因此，“模型能跑通”和“所有 fused kernel 已经成为默认生产路径”是两个不同结论。当前前者成立，后者尚未成立。

## 2. 本次代码改动

### 2.1 Mate C4 AOT 构建兼容

文件：`tools/mate_dsa_ops/build_mate_model1_c4_prefill_ops.py`

当前镜像中的 Mate API 签名为：

```text
sparse_attention_fwd_kernel_model1(num_heads, dim, topk, *, extra_topk=0, ...)
```

旧脚本使用的 `has_extra`、`is_persistence` 和 `persistent_blocks` 参数已经不再存在，导致 h8 AOT 构建在进入编译前失败。本次增加 API 检测：

- 新 API 显式传入 `topk=640`、`extra_topk=0`，保持 xLLM 现有 C4 ABI，即 compressed 和 SWA index 已经合并在一个 640-entry index tensor 中。
- 旧 API 保留兼容分支，避免已有 h16 产物无法重新构建。
- 生成 manifest，记录 `mate_api` 和 `compiled_heads`。
- 当前新 API 仍按 Mate 的 64-head tile 编译。直接按 8 heads 编译会出现 LSE 未完整写回和更大的输出误差，因此没有作为默认方案使用。

生成的 h8 产物：

```text
/workspace/mate_cached_ops/dsa_model1_c4_prefill_h8_topk640/dsa_model1_c4_prefill_h8_topk640.so
```

### 2.2 h8 精度保护

文件：`xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`

增加了两个独立开关：

- `XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8`：h8 Mate MODEL1 sparse decode，默认关闭。
- `XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_MAX_SEQ_LEN`：h8 C4 fused prefill 的最大序列长度，默认 512。

控制逻辑位于：

- `try_dsv4_mate_model1_sparse_decode`
- `try_dsv4_mate_model1_c4_sparse_prefill`
- `dsv4_mate_fused_dsa_h8_enabled`
- `dsv4_mate_c4_prefill_h8_max_seq_len`

超出边界时函数返回空 Tensor，由上层继续走已有 BF16/Torch fallback，不改变 xLLM 的模型接口和 KV cache ABI。

### 2.3 启动脚本和长序列单算子 smoke

文件：

- `run_xllm_musa.sh`
- `tools/mate_dsa_ops/smoke_mate_model1_c4_prefill.py`

启动脚本现在会显示并设置：

- indexer query INT8 roundtrip
- persistent compressor/indexer state
- 多序列 sparse prefill 开关
- Mate DSA h8 开关
- h8 C4 max sequence length
- Mate DSA multi-sequence 开关

C4 smoke 新增 `--stability-only`，可跳过长序列 Torch reference，直接检查 AOT 连续调用是否产生非有限值或不一致输出。

## 3. 当前关键算子状态

| 模块 | 当前默认路径 | 已接入的 kernel / 优化 | 当前边界 |
|---|---|---|---|
| Gate / TopK | decode 走 MUSA fused Gate GEMV，TopK 走 MUSA path | `deepseek_v4_gate_gemv.cu`，Gate 是 BF16 GEMV，后续接 MUSA hash/radix topk | prefill Gate GEMM 仍不是完整 fused grouped GEMM |
| MoE FP4 | xLLM internal tiled FP4 W13/W2 | pair dequant、FP4 block scale、T=1 decode path；Mate8/FP8 路径保留 opt-in | 仍不是真正 Mate/Mutlass tensor-core grouped GEMM，T=1 TPOT 仍是 P0 |
| Attention C4 prefill | h16 可用 Mate MODEL1；h8 仅 seq<=512 使用 Mate | Mate TileLang MODEL1 C4 AOT，64-head tile，packed KV 和 sink | h8 长序列 AOT 非确定，已自动 fallback |
| Attention C128 prefill | Mate prefill + device metadata，失败时 Torch | Mate MODEL1 C128 path、常驻 metadata/workspace、已有 median/重复执行保护 | C128 完整性能结论还需要更多 batch 和真实 cache layout A/B |
| DSA decode | h16 可走 Mate MODEL1；h8 默认 BF16 fallback | Mate `dsa_model1_h{8,16}_topk512_extra128_bs128`；xLLM 已完成 packed KV、metadata、stream/event 对接 | h8 单算子可对拍，但端到端长 decode 有 token 漂移，需重新做 h8 deterministic kernel |
| Indexer | Torch score/matmul + MUSA INT8 cache roundtrip + TopK | fragmented page 映射、index cache、query INT8 roundtrip、warp/radix TopK 可选 | indexer score、dequant、TopK 还没有融合为一个真正 single kernel；多序列 sparse prefill 默认关闭 |
| KV cache | xLLM paged cache + 专用 DSV4 state slots | C4/C128/SWA 分离 state slot，logical-to-physical block table，INT8 index cache，Mate 584-byte layout | cache transfer/layout 仍有 host metadata 和通用 gather/scatter 开销 |
| FlashMLA | 目前主要用于单算子和 layout 验收 | Mate FlashMLA FFI、584-byte packed cache、fragmented page 和 sink 对拍 | compressed KV/DSA ABI 尚未完全映射到生产 decode，服务默认未开启 |
| FP8 Linear | 默认关闭 | `fp8_blockwise_linear.cu`，Q/K/V/O 等 projection 可选 A/B | 当前 T=1 和长上下文性能没有超过 BF16/Torch，暂不作为默认路径 |

## 4. 精度和稳定性验收

### 4.1 单算子验收

| 测试 | 结果 |
|---|---|
| C4 h8 `seq=128` | 通过，输出最大误差约 `0.014` |
| C4 h8 `seq=512` | 通过，输出最大误差约 `0.020` |
| C4 h8 `seq=4229` stability | 不通过，重复最大差异约 `0.0208`，因此加入 h8 长序列保护 |
| C4 h16 `seq=4229` stability | 通过，连续 3 次 `max_repeat_abs=0` |
| Mate DSA h8 batch=1 | 通过，最大误差约 `6.1e-5`，独立 benchmark 约 `5.26x` |
| Mate DSA h8 batch=2 | 通过，最大误差约 `6.1e-5`，独立 benchmark 约 `3.95x` |
| Cache/indexer MUSA unit tests | 16 passed，6 个 benchmark 默认 skipped |
| Paged attention decode | 4/4 passed，覆盖 sink、window、int64 block table、warp fused |
| FlashMLA cache layout | 6 passed，1 个 benchmark 默认 skipped，覆盖 fragmented page、非零 sequence、sink、EP head count |

### 4.2 八卡服务验收

日志目录：`log/eight_card_final_guarded_20260717`

启动配置：EP=8、MCCL、显式 8 张物理卡、NUMA affinity disabled、persistent compressor/indexer state、Gate GEMV enabled、h8 Mate DSA disabled、h8 C4 max sequence 512。

| 用例 | 结果 |
|---|---|
| 短问答、数学 | 3/3 passed |
| 4229 prompt、128 output，要求 `1..64` | 通过，完整生成 128 tokens，延迟约 79.4 s |
| 3815 prompt 两路并发，检索 7429/2718 | 2 轮共 4/4 passed，分别正确返回 7429 和 2718 |
| 29 prompt、256 output，要求 `1..128` | 通过，完整生成 256 tokens，延迟约 66.8 s |

此前八卡开启 h8 Mate DSA 的对照结果：4229 prompt 只能生成 `1` 或 `123456` 后提前停止；关闭 Mate DSA 后同一 case 连续两次完整通过。因此当前 h8 fallback 是精度保护，而不是功能缺失。

服务已在验收完成后停止，当前不占用 MUSA 卡。

## 5. 下一步优先级

### P0. h8 Mate DSA deterministic kernel

重新检查 h8 的 FP8 packed KV、metadata、softmax sink 和 output projection 累积顺序。优先方案是使用与 h16 相同的 64-head tile，但修复 h8 的无效 head、barrier 和 LSE/output 写回；通过 4229 prompt、128 decode、重复请求和 batch=2 后，才能打开 `XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8=1`。

### P0. Indexer score + dequant + TopK 单 kernel

当前仍是 query/cache gather、Torch FP32 score、MUSA TopK 的组合路径。下一步应在 kernel 内直接读取分页 INT8 cache，完成反量化、score、head weighting 和 TopK，减少完整 score tensor、host metadata 和 event/wait。

### P0. MoE T=1 tensor-core 化

当前 FP4 correctness path 已稳定，但内部仍有 tiled dot-loop。下一步应保留 xLLM FP4/E8M0 ABI，将 W13/W2 计算接到 Mate/Mutlass low-M GEMV 或 persistent grouped GEMM；FP8/BF16 fallback 可作为性能对照，不应替代 FP4 的精度验收。

### P1. 多序列 fused attention

继续解决 `XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL=1` 下的 sparse top512 精度问题，并扩展 Mate DSA 的 batch、multi-sequence、8-head ABI。当前默认是多序列 prefill 使用 full compressed attention，以保证正确性。

### P1. C128/C4 prefill layout

将 host metadata、padding 到固定 512 行和重复 AOT 调用继续收敛为常驻 device metadata/workspace；h16 C4 已稳定，后续可做真实 layout 下的 TTFT 和显存 A/B。

### P2. FP8 Linear 和 FlashMLA 服务化

先取得 T=1、长上下文、batch>1 的性能收益，再考虑打开 FP8 Linear。FlashMLA 需要先完成 compressed KV 到 Mate `ckv/kpe/page_table/kv_len` ABI 的完整映射，否则继续保留单算子验收和 fallback。

## 6. 复现命令

短 smoke：

```bash
python3 tools/deepseek_v4_flash_accuracy_cases.py run \
  --url http://127.0.0.1:8047/v1/chat/completions \
  --model DeepSeek-V4-Flash --suite smoke
```

并发长检索：

```bash
python3 tools/deepseek_v4_concurrent_accuracy.py \
  --url http://127.0.0.1:8047/v1/chat/completions \
  --model DeepSeek-V4-Flash --repeat 2
```

h8 C4 长序列稳定性：

```bash
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
python3 tools/mate_dsa_ops/smoke_mate_model1_c4_prefill.py \
  --heads 8 --seq-len 4229 --repeat-kernel 3 --stability-only
```

