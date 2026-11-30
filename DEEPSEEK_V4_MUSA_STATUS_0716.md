# DeepSeek-V4-Flash MUSA 状态快照（0716）

更新时间：2026-07-17  
代码目录：`/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa`  
分支：`deepseek-v4-flash-musa`  
基线提交：`a39c7d85`，当前工作区包含尚未提交的持续优化改动。

## 1. 当前结论

- DeepSeek-V4-Flash 已能在 MUSA S5000 上使用四卡 EP4 + MCCL 完成模型加载、短问答、
  数学、多事实检索、长上下文检索和长 decode。
- 当前已验证的关键组合包括 C128 Mate prefill、INT8 paged indexer、SGLang 风格 radix
  TopK、Mate MODEL1 sparse DSA、FlashMLA zero-copy 和 Mate8 大 token MoE。
- `2498 prompt_tokens + 1500 completion_tokens` 已完成严格精度 smoke：模型连续输出
  `1..750`，无跳号、重复或额外文本。
- 0717 重新初始化设备后，C128 device metadata kernel 已完成独立对拍，并在四卡同 NUMA0
  full-fused 服务中通过 smoke 3/3 和 extended 3/3；3815-token 长上下文检索正确返回 `7429`。
- HC pre decode 已新增 MUSA 单 block fused kernel，完成单算子对拍、短问答、256-token
  decode 和 4229-token 长上下文 `1..64` decode 验收；相对 Torch-MUSA HC fallback，
  256-token decode 的 TPOT 从 `354.1` 降至 `309.2 ms/token`（约 `12.7%`）。
- Gate decode logits 已从 FP32 cast + Torch matmul 切换为 MUSA BF16 GEMV（FP32 累加），
  与已有 fused TopK 串联；单算子 GEMV 加速 `3.42-3.65x`，四卡完整 Gate 阶段平均耗时
  下降约 `20.2%`，短数学、多事实检索和 256-token decode 均通过。
- 功能和当前 smoke 范围内精度正确，但单请求 decode 性能仍明显不足，优化重点是
  `T=1 MoE`、Attention/DSA bridge、prefill 和 host/FFI 同步，而不是继续增加功能
  fallback。

## 2. 当前推荐配置

```bash
MUSA_VISIBLE_DEVICES=0,1,2,3
XLLM_DISABLE_NUMA_AFFINITY=1
XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1
XLLM_DSV4_MUSA_INDEXER=1
XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1
XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1
XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1
XLLM_DSV4_MUSA_MATE_PREFILL=1
XLLM_DSV4_MUSA_C128_DEVICE_METADATA=1
XLLM_DSV4_MUSA_MATE_PREFILL_REDUNDANT_RUNS=3
XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK=1
XLLM_DSV4_MUSA_MATE_FUSED_DSA=1
XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT=1
XLLM_DSV4_MUSA_MATE_FLASHMLA=1
XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN=192
XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN=512
XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY=1
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=mate
XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS=128
XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT=1
XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE=1
XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM=0
XLLM_DSV4_MUSA_FUSED_GATE_GEMV=1
XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS=4
XLLM_DSV4_MUSA_GATE_GEMV_THREADS=256
```

`XLLM_DISABLE_NUMA_AFFINITY=1` 只用于当前跨 NUMA 卡组。默认 NUMA 策略会把远端 rank
强制切到 `spawn_worker`，但子进程继承了 NUMA0 CPU affinity，随后无法绑定 NUMA1，
首请求会卡住。该旁路默认关闭，同 NUMA 卡组不需要设置。

## 3. 0716 性能与精度基线

测试硬件为物理卡 `1,2,3,4`：卡 1-3 属于 NUMA0，卡 4 属于 NUMA1，因此本次数字
包含跨 NUMA/MCCL 影响，不能视为最终同 NUMA 最优值。

| 场景 | Prompt | Output | TTFT | TPOT | TGS | 服务端总耗时 | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 标准 decode | 29 | 256 | 1.258 s | 314.1 ms/token | 3.2 tok/s | 81.35 s | `1..128` 通过 |
| 长上下文 decode | 2498 | 1500 | 22.909 s | 442.4 ms/token | 2.3 tok/s | 686.05 s | `1..750` 通过 |

长序列严格校验结果：

```text
prompt_tokens=2498
completion_tokens=1500
finish_reason=length
number_count=750
first_number=1
last_number=750
strict_accuracy_ok=true
sha256=d022c676ea2ac75038b488581a805367d91b7c7183c611814555861dd1e438fb
```

总耗时中约 `22.9 s` 为 TTFT，约 `663.2 s` 为 decode，因此长请求总延迟的约 96.7%
来自 decode。优先优化 TPOT 的收益远高于只优化 TTFT。

## 4. 关键算子当前状态

| 模块 | 当前路径 | 状态 | 主要剩余问题 |
| --- | --- | --- | --- |
| Gate/TopK | decode MUSA BF16 Gate GEMV + fused hash/topk；prefill 保留 Torch/MUDNN GEMM | decode 已优化并默认开启 | GEMV 与 TopK 仍是两个 kernel；batch/prefill GEMM 待 A/B |
| MoE route/combine | MUSA route/combine + fused SwiGLU | 可用 | launch 和中间 tensor 仍可减少 |
| MoE prefill | packed FP4 转 blockwise FP8，Mate8 tensor-core grouped GEMM | 已优化 | FP4->FP8 转换成本 |
| MoE decode | xLLM packed-pair tiled FP4 W13/W2 | 第一阶段已优化 | `T=1` 仍非 tensor-core，整体 TPOT 继续是 P0 |
| 普通 FP8 Linear | MUSA activation block quant + Mate MP31 groupwise FP8 GEMM；不满足条件时回退 BF16 | 正确性已验收，性能待继续 A/B | T=1 下 quant/workspace/launch 成本仍较高 |
| DSA indexer | INT8 paged score + radix TopK | 已优化 | score/TopK 仍为两次 launch |
| DSA mapping | compressed+SWA logical-to-physical fused mapping | 已优化 | 仍可并入 TopK |
| DSA attention | Mate MODEL1 sparse MLA FFI | 已接入 | FFI event/wait、metadata bridge |
| Dense attention | xLLM paged decode | 稳定主路径 | 长 KV 仍有带宽/launch 成本 |
| FlashMLA | `192<=kv_len<=512` zero-copy | EP4 已验收 | `kv_len>512` 回退 paged kernel |
| C128 prefill | Mate AOT 三次运行 + median | 精度稳定 | 三次计算显著增加 TTFT |
| C4 prefill | Torch fallback | 精度稳定 | Mate C4 AOT 输出非确定性 |
| Compressor | MUSA fused pool + 专用同步边界 | 可用 | device sync 和 host barrier 开销 |
| KV cache | paged cache、INT8 index cache、584-byte MODEL1 cache | 可用 | batch>1/八卡/更长 cache 待扩展 |
| HC pre decode | MUSA 单 block fused norm/mix/sigmoid/softmax/Sinkhorn + BF16 combine | 单算子和端到端精度通过 | 只覆盖 `T=1` decode；prefill 仍为 Torch 路径 |

### 4.1 0716 算子验收增量

在设备异常前，使用已验证的物理卡 1 完成了 DSA indexer 和 mapping 的单算子 A/B：

```text
IndexerPagedScoreTopkPerformanceAB
kv_len=1024, topk=512
legacy_ms=0.651382
radix_ms=0.585796
warp_air_ms=0.154113
warp_radix_ms=0.0821883
warp_radix_speedup_vs_legacy=7.92549
single_lock_ms=189.339
```

warp score + radix TopK 的结果与 legacy/top-k 结果一致，且是当前最快路径；实验性的
全局锁 single-kernel TopK 约慢 325 倍，继续保持默认关闭。当前 `XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK=1`
实际使用的是 warp score + radix 两阶段路径，不应误写成已经完成 score+TopK 单 kernel 融合。

`PrepareMateDsaIndicesPerformanceAB` 也已通过一致性校验：

```text
fused_us=4.58296
separate_us=8.1403
speedup=1.77621
```

重启设备后于 0717 复测，结果保持一致且更快：indexer `warp_radix_ms=0.0806196`、
`warp_radix_speedup_vs_legacy=8.00463`；DSA mapping `fused_us=7.30733`、
`separate_us=14.2416`、`speedup=1.94894`。6 个 indexer/DSA 相关测试全部通过。

本轮将 C128 prefill 的固定 512 行 metadata 从 host `std::vector` + `from_blob().clone().to()`
改为 `dsv4_c128_prefill_metadata_kernel`，在 MUSA device 上直接生成 `indices` 和
`topk_length`，并封装为 `deepseek_v4_c128_prefill_metadata()` API 供 workspace 和单测复用。
该改动已完成 MUSA 编译；为避免未完成 runtime 验收的实验 kernel 影响默认路径，当前通过
`XLLM_DSV4_MUSA_C128_DEVICE_METADATA=1` 显式开启，默认仍保留原 host metadata 逻辑。
设备恢复后已于 0717 完成独立 runtime 对拍、四卡 smoke/extended 和 3815-token `7429`
长上下文检索，结果均通过；详细结果见后文“C128 device metadata 验收”。

## 5. 已确认的性能原因

### 5.1 Decode

1. `T=1` 不满足 Mate8 的默认 `tokens>=64` 条件，实际进入
   `moe_fp4_swiglu_stage_tiled_kernel` 和 `moe_fp4_output_stage_tiled_kernel`。已有单算子
   数据显示现有 Mate8 在 `T=1` 只有 internal fallback 的约 `0.093x`，不能直接强制使用。
2. Attention Q/KV/O 和部分 projection 尚未使用完整 fused FP8 GEMM；Gate 的 `T<=4`
   decode 已使用专用 BF16 GEMV，较大 batch/prefill 仍走 Torch/MUDNN GEMM。
3. DSA decode 仍分成 query projection、paged score、radix TopK、physical mapping、Mate
   MODEL1 FFI 和 stream event/wait。
4. FlashMLA 只覆盖 `192..512`；2.5K prompt 后相关长 KV shape 会回退 paged 路径。
5. 单序列 batch=1，graph 和 schedule overlap 均关闭，43 层的 launch/MCCL 固定成本无法摊薄。

### 5.2 Prefill

1. C128 为规避 AOT 非确定性执行三次并取逐元素 median。
2. C4 fused prefill 尚不稳定，继续使用 Torch fallback。
3. Compressor 和 output projection 为防止 EP rank 提交偏斜保留 host barrier、device sync
   和 2 ms 提交延迟。
4. 大 token MoE 已进入 Mate8，但仍有 active expert FP4->FP8 转换。

## 6. 后续优化顺序与验收门槛

### P0：低开销分层计时

- 对 Attention、Indexer、Mate DSA、MoE、MCCL、HC/Linear 分段记录 MUSA event 时间。
- 计时默认关闭；开启时避免全局 trace 和每阶段 `musaDeviceSynchronize()`。
- 输出每层和所有层累计时间，确认 TPOT 主导模块后再修改 kernel。

当前 decoder layer 粗粒度计时可通过以下变量按需打开：

```bash
XLLM_DSV4_MUSA_PROFILE_DECODE=1
XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS=1
XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS=all
```

计时仅采集 `is_prefill=false` 的 decode，并在后一 token 使用 event query 异步读取结果，不会执行
`musaDeviceSynchronize()`。输出字段包含 `attn_prep`、`attention`、`ffn_prep`、`gate`、
`moe`、`ffn_post` 和 layer 总时间；可将 layers 设置为逗号分隔列表，例如 `0,10,42`。

### P0：T=1 MoE

- 保留当前 xLLM MoE ABI、FP4/E8M0 权重格式和 TopK=6 语义。
- 优先实现 selected-expert persistent cache + 小 token GEMV/tiled kernel；不能直接复用
  当前 `T>=64` Mate8 路径。
- 验收：单算子 fused/fallback 对拍、真实路由、四卡短问答、256 decode、2.5K/1.5K。

0716 已完成一项内部 kernel 优化：W13/W2 tiled dot-product 从 shared-memory 全 block
树归约改成 warp shuffle + 每 warp partial，只保留一次 block barrier；线程数支持
`64/128/256`，MP31 DeepSeek-V4 decode 默认选择 `128`。这不是 Mutlass/tensor-core
GEMM，仍属于 correctness-first FP4 decode 的低风险优化。

当前同配置 A/B：旧 shared-tree 版本 `TPOT=314.9 ms/token`；warp-shuffle 版本
`128 threads: TPOT=274.0 ms/token`，`1..128` 精度通过，稳态 profile 的 MoE 约
`83.8 ms/rank`。`256 threads` 版本也通过精度，单次结果 `269.2 ms/token`，但稳态
MoE profile 抖动较大，因此推荐 128，最终收益仍需多轮重复请求确认。

0717 在该路径上继续完成 packed-pair 优化。原实现每个逻辑 FP4 值都单独读取 packed byte
和 FP32 scale；新实现一次解包同一 byte 的两个 FP4 nibble，并在 W13 中复用两个输入值，
W2 同样一次处理两个 activation。保留
`XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT=0` 回退到原 scalar tiled 路径，默认开启。

模型尺寸单算子使用 `T=1, H=4096, I=2048, topk=6, local_routes=2` 连续运行 5 轮：

```text
scalar tiled: 0.617-0.665 ms
packed pair:  0.414-0.424 ms
speedup:      1.49-1.58x
```

新增单测同时对拍 scalar、packed-pair、scale-group 和 warp-row 输出，BF16 精度通过。
四卡 full-fused 的 `1..128` 256-token decode 精度也通过：scalar `86.654 s`，packed-pair
`86.411 s`。单次服务总延迟差异只有约 0.28%，仍需重复请求才能形成稳定整体 TPOT 结论；
相同 `multi_fact_short_retrieval` 的异步 event profile 中，`moe` 段从旧记录
`1.748 ms/layer` 降至 `0.854 ms/layer`，但其他 stage 存在系统波动，该数据只用于说明
MoE kernel 本身有收益。

另外评估了两条进一步优化：scale-group 复用在单算子中比 packed-pair 再快约 2%，但四卡
长 decode 为 `86.8 s`，未形成服务收益；每 warp 一行的 kernel 比 packed-pair 慢约
1.2%-2.3%。两者均已保留为实验路径，默认关闭：

```bash
XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT=1
XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP=0
XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS=0
```

该优化仍是 correctness-first FP4 GEMV，不是 Mate/Mutlass tensor-core grouped GEMM。后续
若继续压低 T=1 MoE，需要做 selected-expert 小容量 cache，或实现适合 MP31 low-M 的
FP8/BF16 tiled GEMV，而不是强制调用当前只在大 token 有收益的 Mate8。

### P0：普通 FP8 Linear

- 接入 MUSA blockwise FP8 GEMM，融合 activation quant、scale 和 matmul。
- 先覆盖 Attention projection，再覆盖 output projection；Gate `T<=4` decode 已使用本轮
  BF16 GEMV，较大 batch/prefill Gate 是否改用 FP8 需要单独验证路由边界精度和性能。
- 验收：逐元素误差、固定 accuracy、TTFT/TPOT A/B、显存峰值。

0716 已完成第一版接入和验收。`linear.cpp` 将形状满足
`weight_scale=[ceil(N/128), ceil(K/128)]` 的普通 FP8 Linear 路由到
`xllm/core/kernels/cuda/fp8_blockwise_linear.cu`：该 kernel 按 K 方向 128 元素计算
activation E4M3 和 E8M0-compatible scale，再通过 TVM-FFI 调用 Mate 的
`gemm_fp8_nt_groupwise`（MP31 MUDNN tensor core）。DeepSeek-V4 的 `wo_a` 走直接
`einsum`，因此在 `deepseek_v4_attention.cpp` 中强制 materialize 为 BF16，避免 raw
FP8 与 Torch einsum 混算。

本次真实 checkpoint + 四卡组合验收结果：

| 配置 | 精度结果 | 服务端指标 |
| --- | --- | --- |
| 仅 Mate FP8 Linear | smoke 3/3、`1..128` 通过 | 256 decode `TPOT=285.4 ms/token` |
| FP8 + FP4 + fused indexer/DSA + FlashMLA | smoke 3/3、extended 3/3、`7429`、`1..128` 全部通过 | 256 decode `TTFT=1.008 s`、`TPOT=339.3 ms/token`、`TGS=3.0 tok/s` |

组合配置的性能暂时没有超过原有基线，因此 `XLLM_DSV4_MUSA_MATE_FP8_LINEAR` 仍保持
默认关闭；当前结论是“kernel 接入和精度通过，性能优化尚未完成”。运行时可用
`XLLM_DSV4_MUSA_MATE_FP8_LINEAR_SHAPE=1024x4096` 这类形状过滤变量逐类投影隔离，
用于后续 A/B，不建议在线上配置该调试变量。

Mate 缓存需要同时包含 DSA/FP4 和 `gemm_ops`。本机已将
`/root/.cache/mate/0.2.4/mp31/cached_ops/gemm_ops/gemm_ops.so` 链接到
`/workspace/mate_cached_ops/gemm_ops/gemm_ops.so`，因此统一使用
`FLASHINFER_OPS_PATH=/workspace/mate_cached_ops` 才能避免某一类算子意外 fallback。

### P1：DSA 融合

- 当前 warp score + radix TopK 已是正确且最快的两阶段实现；将 paged score、radix TopK、
  logical-to-physical mapping 进一步合并，减少 score workspace，仍是后续工作。
- 继续缓存 Mate metadata/workspace，并减少 FFI stream event/wait。
- 验收：C4/C128/SWA/sink/fragmented page、长上下文和连续请求。

当前组合测试已实际走通统一缓存树中的 DSA/FlashMLA 模块，并通过长上下文 `7429`；
但 3815-token 请求的 TTFT 仍约 `36.3 s`，说明 prefill/indexer metadata、压缩 cache
准备和多次同步仍是主要瓶颈。下一步应记录 score、TopK、logical-to-physical mapping、
Mate FFI 和 softmax 的独立 event 时间，再把 score+TopK 合并为单 kernel，不能只看总请求
延迟。

0717 新增的 C128 device metadata 验收：

```text
unit: C128PrefillMetadataMatchesHostReference -> PASS
cases: seq=127/128/513/3815, heads=8/16, padded rows and -1 tail -> PASS
four-card: MUSA_VISIBLE_DEVICES=0,1,2,3, EP4 + MCCL -> PASS
full-fused smoke: 3/3 -> PASS
full-fused extended: 3/3 -> PASS
long_context_retrieval_7429: prompt_tokens=3815, answer=7429 -> PASS
```

该次 3815-token 请求服务日志为 `TTFT=33.702 s`、`TPOT=2641.6 ms/token`、
`TGS=0.6 tok/s`。这是短输出的长上下文 prefill 指标，不能与 `2498+1500` 长 decode
指标混用；它确认 C128 metadata 和 DSA/Mate prefill 精度正确，但也进一步说明 prefill
压缩、indexer 和同步仍是性能瓶颈。

### 4.2 HC pre decode fused 验收

`xllm/core/kernels/cuda/deepseek_v4_hc_pre.cu` 实现了 decode `T=1` 的单 block 路径：
在一个 kernel 内完成 RMSNorm、24 个 HC mix、stable sigmoid、softmax、20 次 Sinkhorn
归一化，并输出 BF16 hidden combine 结果；post/comb 输出保持 FP32。该路径保留现有
`hc_pre` ABI 和 FP32 checkpoint 权重，不改变模型权重格式。prefill 和非 `T=1` shape
仍走原 Torch-MUSA 实现，且可用 `XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE=0` 回退。
同一 kernel 还支持把输出 RMSNorm 一并计算，但该实验路径会重复计算 HC output，
当前单轮 A/B 为 `312.8` vs HC-only `309.1 ms/token`，没有证明收益，因此默认由
`XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM=0` 关闭；只有在专门 A/B 时开启。

单测与真实模型验收：

```text
HcPreDecodeMatchesTorchReference -> PASS
accuracy_smoke_0717_hc_fused -> PASS (short QA + math)
accuracy_smoke_0717_hc_fused_long128 -> PASS, 1..128 exact
accuracy_smoke_0717_hc_fused_longctx -> PASS, prompt_tokens=4229, 1..64 exact
```

同一四卡 full-fused 配置下，256-token decode 的服务日志为：

```text
Torch HC fallback: TTFT=7.868 s, TPOT=354.1 ms/token, TGS=2.8
Fused HC decode:    TTFT=7.972 s, TPOT=309.2 ms/token, TGS=3.2
```

长上下文 `4229 + 128` 请求同样精度通过，服务日志为 `TTFT=49.635 s`、
`TPOT=512.1 ms/token`、`TGS=2.0`。该结果不能与短 prompt 的 TPOT 直接比较，但说明
新增路径没有引入长上下文 decode 精度回退。

HC-only full-fused 的异步 event profile（4 卡 x 43 层，sample=2）平均每层为：

```text
total=5.490 ms, attn_prep=1.556 ms, attention=1.128 ms
ffn_prep=1.674 ms, gate=0.063 ms, moe=1.036 ms, ffn_post=0.033 ms
```

这说明 HC pre 优化后，下一步仍应优先减少 HC/Norm 周边的重复计算和 attention/DSA
bridge；但已验证的 HC+RMSNorm 合并方案没有收益，当前不作为推荐配置。

### 4.3 Gate GEMV 验收

DeepSeek-V4-Flash checkpoint 的 `layers.*.ffn.gate.weight` 原始类型为 BF16、shape 为
`[256, 4096]`。旧路径在加载时将其保存为 FP32，decode 每层再将 hidden cast 为 FP32，
调用 `torch::matmul(input_fp32, weight_fp32.T)` 生成 256 个 expert logits。后续
sqrt-softplus、bias 和 MUSA fused TopK 已经是设备路径，但 Gate logits 本身仍有 cast、
通用 GEMM dispatch 和中间 tensor 开销。

本轮新增 `xllm/core/kernels/cuda/deepseek_v4_gate_gemv.cu`：

- 加载权重时保留原始 BF16 Gate 权重副本；只有 checkpoint tensor 原本就是 BF16 时才启用，
  不会把 FP32 checkpoint 权重强制降精度。
- `T<=4` 的 decode 由一个 block 计算一个 `(token, expert)` dot-product，256 threads 分片
  读取 4096 hidden，FP32 累加并使用 warp shuffle + warp partial 归约，直接输出 FP32 logits。
- `DeepseekV4GateImpl::forward()` 随后继续调用已有 score/bias 和 MUSA fused TopK，保持
  TopK=6、group/hash 路由语义不变。当前是 Gate GEMV + TopK 两次 kernel launch，不能写成
  Gate 与 TopK 已合并为单 kernel。
- prefill、较大 batch、非 BF16 checkpoint 或关闭开关时，继续走原 Torch/MUDNN 路径；
  `XLLM_DSV4_MUSA_FUSED_GATE_GEMV=0` 可立即回退。

单算子使用 `T=1, H=4096, E=256` 连续运行 5 轮，且 logits FP32 对拍及 score 后 TopK=6
expert id 完全一致：

```text
Torch FP32 cast+matmul: 34.94-36.37 us
MUSA GEMV, 64 threads:  21.38-22.82 us
MUSA GEMV, 128 threads: 12.61-13.48 us
MUSA GEMV, 256 threads:  9.61-10.22 us
best speedup:             3.42-3.65x
```

四卡 EP4 + MCCL 端到端验收：

```text
simple_math_result_extract:   17 -> PASS
multi_fact_short_retrieval:   3142 -> PASS
long_decode_count_1_to_128:   prompt=29, output=256, 1..128 exact -> PASS
256-token service metrics:    TTFT=7.813 s, TPOT=301.8 ms/token, TGS=3.3 tok/s
```

同一二进制、物理卡 `4,5,6,7`、相同三 token 检索请求的 decoder event profile 均采集
172 个 layer 样本；`gate_ms` 包含 GEMV 后的 score 和 TopK，因此收益小于纯 GEMV：

```text
Torch fallback: avg=0.062550 ms, min=0.032760 ms, max=0.078480 ms
MUSA Gate GEMV: avg=0.049937 ms, min=0.020680 ms, max=0.063960 ms
stage reduction: 20.2%
```

当前默认值为 `XLLM_DSV4_MUSA_FUSED_GATE_GEMV=1`、max tokens `4`、threads `256`。
后续若继续优化 Gate，应先评估将 score transform + TopK 融合到一个后处理 kernel；直接
把跨 256 experts 的 TopK 塞入每 expert 一个 block 的 GEMV kernel 会引入全局同步，不应
复用此前已证明极慢的 global-lock single-kernel 方案。

### P2：Prefill 与 Graph

- 修复 C128 单次 AOT 和 C4 AOT 非确定性，再移除三次 median/Torch fallback。
- 在 Mate FFI 与 MCCL capture 兼容后再启用 MUSA Graph。
- 当前不能以关闭同步、关闭 median 的方式换性能，否则会破坏已验收精度和稳定性。

### 已完成的 0717 优化项

- C128 metadata：device kernel、单测对拍、四卡 full-fused smoke/extended 和 `7429`
  长上下文检索均通过。
- HC pre decode：单 block fused kernel、单测对拍和四卡真实模型短/长 decode 均通过，
  已默认开启并保留环境变量回退。
- MoE decode：packed-pair FP4 W13/W2 已默认开启，单算子较 scalar tiled 加速
  `1.49-1.58x`；256-token decode 和短检索精度通过。scale-group/warp-row 评估后默认关闭。
- Gate decode：新增 BF16 MUSA GEMV 并默认开启，FP32 logits/TopK 单测通过；四卡数学、
  多事实检索和 256-token decode 通过，完整 Gate 阶段较 Torch fallback 降低约 `20.2%`。
- DSA indexer/mapping：warp score + radix TopK 以及 logical-to-physical mapping 已完成
  一致性和性能 A/B；真正的 score+TopK 单 kernel仍未完成。

## 7. 测试入口

- 固定精度：`tools/deepseek_v4_flash_accuracy_cases.py`
- 一键 smoke：`deepseek_v4_flash_accuracy_smoke.sh`
- Cache/DSA 单测：`deepseek_v4_cache_ops_test`
- C128 metadata 对拍：
  `XLLM_DSV4_MUSA_C128_DEVICE_METADATA=1 MUSA_VISIBLE_DEVICES=<空闲物理卡> LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test --gtest_filter='*C128PrefillMetadataMatchesHostReference'`
- FlashMLA 单测：`deepseek_v4_flashmla_cache_layout_test`
- FP4/Mate 路径 A/B：`tools/fp4_moe_ops/bench_fp4_moe_paths.py`
- T=1 FP4 decode 对拍/A/B：
  `XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK=1 ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test --gtest_filter='*Fp4DecodePairDequant*'`
- Gate GEMV 精度/TopK 对拍：
  `./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test --gtest_filter='*GateGemvMatchesFp32MatmulAndTopk'`
- Gate GEMV 线程数性能 A/B：
  `XLLM_DSV4_RUN_GATE_GEMV_BENCHMARK=1 ./build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test --gtest_filter='*GateGemvPerformanceAB'`
- 启动与完整配置：`run_xllm_musa.sh`

0716 新增/使用的验收日志：

- `log/fp8_mate_0716_smoke.json`、`log/fp8_mate_0716_long128.json`
- `log/full_fused_fp8_mate_0716_smoke.json`
- `log/full_fused_fp8_mate_0716_extended.json`
- `log/full_fused_fp8_mate_0716_long128.json`
- `log/accuracy_smoke_0717_c128_device_full/fused.json`
- `log/accuracy_smoke_0717_c128_device_extended/fused.json`
- `log/accuracy_smoke_0717_hc_default/fused.json`
- `log/accuracy_smoke_0717_hc_fused_long128/fused.json`
- `log/accuracy_smoke_0717_hc_fused_longctx/fused.json`
- `log/accuracy_smoke_0717_hc_profile/fused.json`
- `log/accuracy_smoke_0717_hc_norm_long128/fused.json`（实验 HC+RMSNorm，默认关闭）
- `log/accuracy_smoke_0717_hc_final_default/fused.json`
- `log/accuracy_smoke_0717_fp4_scalar_long128/fused.json`
- `log/accuracy_smoke_0717_fp4_pair_long128/fused.json`
- `log/accuracy_smoke_0717_fp4_scale_group_long128/fused.json`（实验 scale-group，默认关闭）
- `log/profile_0717_fp4_pair/fused.json`
- `log/accuracy_smoke_0717_gate_gemv_short/fused.json`
- `log/accuracy_smoke_0717_gate_gemv_256/fused.json`
- `log/profile_0717_gate_gemv/fused.json`
- `log/profile_0717_gate_torch_fallback/fused.json`
