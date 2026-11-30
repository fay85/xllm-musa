# DeepSeek-V4-Flash MUSA 算子状态（2026-07-20）

## 1. 当前可用基线

四卡配置使用 `EP=4`，每卡 16 个 attention heads。当前生产默认路径为：

- compressed attention、full indexer、paged INT8 index cache：开启。
- fused indexer dequant + score + radix TopK：开启。
- fused compressor pool、persistent compressor/indexer state：开启。
- Mate C128 sparse prefill：开启，支持单 sequence 和多 sequence。
- Mate h16 DSA decode：只对单 sequence 开启。
- batch > 1 DSA decode：回退到稳定的 xLLM compressed attention。
- C4 Mate prefill、h8 Mate DSA、Mate FlashMLA、Mate FP8 Linear：保持 opt-in 或关闭。
- MoE T=1：继续使用 xLLM internal tiled FP4 W13/W2 路径。

`run_xllm_musa.sh` 已将上述安全组合设为 DeepSeek-V4 默认值。关闭任一路径时仍可通过对应环境变量显式设置为 `0`。

## 2. 本轮实现与修复

### 2.1 FFI module 进程级缓存

TileLang AOT `.so` 原先按执行线程重复加载。同一动态库被多个 worker 线程重复 `dlopen` 时，后加载的 host wrapper 可能找不到 imported device kernel，服务日志表现为：

```text
Cannot find function dsa_prefill_kernel in the imported modules or global registry
```

当前改为每个进程、每个 URI 只加载一次 module/function，并使用互斥锁保护首次加载。缓存采用进程生命周期存储，避免 Torch/TVM runtime 退出后再析构 FFI module 导致 allocator teardown 异常。

修复后四卡 h16 C128 AOT 可稳定进入，日志出现 `DSV4_MATE_PREFILL_OK`，不再出现缺少 `dsa_prefill_kernel`。

### 2.2 多序列精度边界

四卡并发两个 3815-token 检索请求时，Mate prefill + multi-sequence Mate DSA 出现过 `7428/2719`，即检索数字偏移 1。分层 A/B 结果：

| 配置 | 3 轮并发结果 | 结论 |
|---|---:|---|
| Mate prefill=0，Mate DSA=0 | 6/6 PASS | fused indexer/compressor 基线正确 |
| Mate prefill=1，Mate DSA=0 | 6/6 PASS | Mate C128 prefill 支持 batch > 1 |
| Mate prefill=1，Mate DSA multi-sequence=1 | 3/6 PASS | multi-sequence Mate DSA 暂不满足精度要求 |
| Mate prefill=1，Mate DSA single-sequence only | 6/6 PASS | 当前生产默认 |

因此 `XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE` 默认保持 `0`。单 sequence h16 继续走 Mate DSA；batch > 1 自动回退，不影响 Mate C128 prefill。

## 3. 四卡精度验收

本轮使用物理设备 `musa:1,musa:2,musa:3,musa:4`、MCCL、EP4 完成：

| 验收项 | 结果 |
|---|---|
| cache/indexer/gate/FP4/FP8 单测 | 16 PASS，6 benchmark skip |
| paged attention decode | 4/4 PASS |
| FlashMLA layout/decode | 6 PASS，1 benchmark skip |
| 短问答、数学、单 token 数学 | 3/3 PASS |
| 3815-token 上下文检索 | 正确返回 `7429` |
| 256-token decode | 正确输出完整 `1..128` |
| 两个 3815-token 并发检索，安全混合配置 | 3 轮 6/6 PASS |

结果文件位于：

```text
log/four_card_mate_prefill_cachefix_0720/
```

## 4. 关键算子状态

| 模块 | 当前实现 | 默认状态 | 性能/精度结论 |
|---|---|---:|---|
| Indexer score + TopK | MUSA fused dequant/score/radix TopK | 开 | 单算子约 22.4% 快于旧两 kernel，精度通过 |
| Compressed KV cache | INT8 paged cache、scale、physical mapping、persistent state | 开 | fragmented page 和长上下文通过 |
| C128 prefill | Mate MP31 TileLang AOT | 开 | 单/多 sequence 精度通过 |
| DSA decode h16 | Mate MODEL1 sparse MLA | 单 sequence 开 | 单请求长上下文通过；batch > 1 暂回退 |
| DSA decode h8 | Mate MODEL1 sparse MLA | 关 | 需要八卡继续验收，四卡无法覆盖 h8 |
| C4 prefill | Torch/xLLM compressed fallback | Mate 路径关 | Mate C4 AOT 仍标记 unsafe |
| MoE T=1 FP4 | xLLM tiled FP4 pair-dequant dot path | 开 | 正确但仍是 TPOT 主要瓶颈 |
| Mate8 MoE | selected-expert FP8 persistent cache | 关 | 单算子 hot-cache 快，服务 TPOT 约慢 18.4% |
| FP8 Linear | Mate blockwise FP8 GEMM | 关 | 精度通过，测试形状仅为 BF16 的 0.46x-0.72x |
| FlashMLA dense decode | Mate MP31 FlashMLA | 关 | 长 KV 单算子快，服务 TPOT 约慢 19.6% |

## 5. 后续优先级

### P0

1. 修复 multi-sequence Mate DSA：重点检查 batch metadata、workspace/stream 隔离和 sparse indices ABI，恢复 batch > 1 fused decode。
2. MoE T=1 真正 tensor-core 化：使用 Mate `deep_gemm_w4a8` 的 MXFP4 E2M1/E8M0 路径。当前 MUSA 5.1 `mcc` 在该模板实例化阶段崩溃，需在 MUSA/mcc 5.2 镜像完成编译和端到端 A/B。
3. C4 fused prefill：完成 Mate C4 AOT 的长序列稳定性和 logits 对拍后再解除 unsafe gate。

### P1

1. 优化 FlashMLA 服务集成开销，包括 FFI event/wait、page table 转换、metadata/workspace 常驻；内核收益尚未转化为服务收益。
2. 扩大 h16 DSA 的 fragmented page、sink、SWA、超长上下文和不等长并发请求覆盖。
3. 在八卡空闲时完成 h8 DSA、heads=8 prefill 和 MCCL 验收。

### P2

1. FP8 Linear 仅在出现更优低 M kernel 后重新评估，不作为当前主路径。
2. Prefill 调度仍基本串行处理两个长请求，后续需减少 sequence 间调度和同步开销。
