# DeepSeek-V4-Flash MUSA 启动与算子状态

本文档记录当前 `xllm-musa` 中 DeepSeek-V4-Flash 的启动方式、请求验证方式，以及关键算子的当前实现状态和后续优化优先级。

当前代码目录：

```bash
/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa
```

当前建议使用的 xLLM 可执行文件：

```bash
/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm
```

当前建议使用的模型路径：

```bash
/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash
```

## 1. DeepSeek-V4-Flash 如何启动

### 1.1 启动前检查

进入工程目录：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa
```

检查 xLLM binary 是否存在：

```bash
test -x build/lib.linux-x86_64-cpython-310/xllm/xllm && echo OK
```

检查动态库依赖是否指向当前 Python/Torch/Torch-MUSA 环境：

```bash
ldd build/lib.linux-x86_64-cpython-310/xllm/xllm | egrep 'torch|c10|musa|python'
```

直接运行 C++ kernel test 时需要预加载 Torch-MUSA 和 MUSA bridge：

```bash
export LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so
```

正常通过 `run_xllm_musa.sh` 启动时，脚本会自动设置这类运行时环境。

### 1.2 四卡启动命令

如果当前只有 4 张卡可用，可以按下面方式启动。下面的物理卡 `4,5,6,7`
已完成本轮验收，进程内会映射成 `musa:0,musa:1,musa:2,musa:3`；实际使用时应先
通过 `mthreads-gmi` 选择空闲卡。

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

XLLM_BIN=$PWD/build/lib.linux-x86_64-cpython-310/xllm/xllm \
MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
MODEL_NAME=DeepSeek-V4-Flash \
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
MUSA_VISIBLE_DEVICES=4,5,6,7 \
XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
XLLM_DSV4_MUSA_INDEXER=1 \
XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1 \
XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1 \
XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1 \
XLLM_DSV4_MUSA_MATE_PREFILL=1 \
XLLM_DSV4_MUSA_MATE_PREFILL_REDUNDANT_RUNS=3 \
XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK=1 \
XLLM_DSV4_MUSA_MATE_FUSED_DSA=1 \
XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT=1 \
XLLM_DSV4_MUSA_MATE_FLASHMLA=1 \
XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN=192 \
XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN=512 \
XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY=1 \
bash run_xllm_musa.sh --background \
  --dp-size 1 \
  --ep-size 4 \
  --cp-size 1 \
  --port 8033 \
  --master-node-addr 127.0.0.1:9748
```

说明：

- `MUSA_VISIBLE_DEVICES=4,5,6,7`：选择 4 张物理卡。
- `--ep-size 4`：DeepSeek-V4-Flash MoE expert parallel 使用 4 卡切分。
- `--dp-size 1`：当前示例不做 data parallel。
- `--cp-size 1`：当前示例不做 context parallel。
- `--port 8033`：OpenAI compatible HTTP 服务端口。
- `--background`：后台启动，日志写入 `log/` 目录。
- `XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1`：启用 C4/C128 compressor pooling
  custom kernel。
- `XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1` 启用 DeepSeek-V4 compressed attention，
  长上下文精度配置必须显式设置；缺失时日志会出现 `compressed=undefined`，C4/C128
  prefill 不会被调用。`XLLM_DSV4_MUSA_INDEXER=1` 进一步启用完整 DSA indexer，
  是 fused indexer/Mate sparse DSA 路径的前置条件。
- `XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1`：在主 compressor 和 indexer compressor
  两个已验证的 layer 边界执行 MUSA device sync；不要在四卡长上下文场景关闭。
- `XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1`：所有 `tokens > 1` 的 prefill 在
  chunked `o_b` all-reduce 前先对齐本进程内四个 rank；超过 chunk 阈值时再同步本卡
  工作，避免连续请求触发 MCCL rank 偏斜。decode (`tokens=1`) 不走该 fence。单机默认
  打开；多机默认关闭。原生 MCCL barrier、额外 all-reduce 和 TCPStore barrier 均未通过
  长 prefill 验收，不能用它们直接替换当前 host barrier。
- `XLLM_DSV4_MUSA_MATE_PREFILL=1` 启用 C128 Mate sequence-pack prefill。
  当前只允许 local heads 为 8 或 16，默认最大序列长度为 `4096`；heads=32 或更长
  序列自动回退 Torch。Mate 单次输出在部分物理卡上仍有低概率漂移，因此默认执行
  3 次 AOT 并逐元素取中值。`XLLM_DSV4_MUSA_MATE_PREFILL_REDUNDANT_RUNS=1` 只用于
  单算子诊断，不作为服务配置。
- `XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK=1` 和
  `XLLM_DSV4_MUSA_MATE_FUSED_DSA=1` 启用 INT8 paged indexer、fused TopK 和 Mate
  MODEL1 sparse DSA decode。`XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT=1` 与
  `XLLM_DSV4_MUSA_MATE_FLASHMLA=1` 启用 dense decode 的 Mate FlashMLA。
  `MIN/MAX_KV_LEN=192/512` 只在实测收益明确的区间路由；zero-copy 将 xLLM 128-token
  page 直接解释为两个 Mate 64-token page，并用一个 prepare kernel 处理 page table、
  query 和末页尾部，范围外自动回退现有 paged kernel。
- C4 Mate prefill 当前存在非确定性 output。即使设置
  `XLLM_DSV4_MUSA_MATE_C4_PREFILL=1`，还必须额外设置
  `XLLM_DSV4_MUSA_MATE_C4_PREFILL_ALLOW_UNSAFE=1` 才会进入；正常运行不要开启。

如果只是想确认脚本最终会执行什么命令，可以加 `--dry-run`：

```bash
XLLM_BIN=$PWD/build/lib.linux-x86_64-cpython-310/xllm/xllm \
MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
MODEL_NAME=DeepSeek-V4-Flash \
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
MUSA_VISIBLE_DEVICES=4,5,6,7 \
bash run_xllm_musa.sh --dry-run \
  --dp-size 1 \
  --ep-size 4 \
  --cp-size 1 \
  --port 8033 \
  --master-node-addr 127.0.0.1:9748
```

### 1.3 八卡启动命令

如果 8 张卡都可用，建议用 `ep-size=8`：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

XLLM_BIN=$PWD/build/lib.linux-x86_64-cpython-310/xllm/xllm \
MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
MODEL_NAME=DeepSeek-V4-Flash \
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
XLLM_DSV4_MUSA_INDEXER=1 \
XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL=1 \
XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC=1 \
XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1 \
bash run_xllm_musa.sh --background \
  --dp-size 1 \
  --ep-size 8 \
  --cp-size 1 \
  --port 8029 \
  --master-node-addr 127.0.0.1:9791
```

### 1.4 判断服务是否启动成功

启动脚本会打印日志路径，例如：

```bash
tail -f log/xllm_DeepSeek-V4-Flash.log
```

看到类似下面的信息后，说明 HTTP 服务已启动完成：

```text
Application startup complete
```

如果启动失败，优先检查：

- `MODEL_PATH` 是否指向 DeepSeek-V4-Flash 权重目录。
- `XLLM_BIN` 是否指向当前工程重新编译后的 binary。
- `MUSA_VISIBLE_DEVICES` 指定的卡是否空闲。
- `mthreads-gmi` 是否存在无进程但显存占用很高的残留上下文；确认卡空闲后可只 reset
  对应物理卡，避免影响其他用户正在使用的设备。
- `LD_PRELOAD` 中是否包含 `libmusa_python.so` 和 `libmusa_backend_init.so`。
- `--ep-size` 是否和可见卡数量匹配。

## 2. 如何发送请求验证

### 2.1 Chat Completions 请求

```bash
curl http://127.0.0.1:8033/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Flash",
    "messages": [
      {"role": "user", "content": "北京是中国的什么？只回答两个字。"}
    ],
    "max_tokens": 16,
    "temperature": 0
  }'
```

期望输出中包含：

```text
首都
```

### 2.2 Completions 请求

```bash
curl http://127.0.0.1:8033/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Flash",
    "prompt": "计算 8+9，只输出数字。",
    "max_tokens": 8,
    "temperature": 0
  }'
```

期望输出中包含：

```text
17
```

### 2.3 固定 accuracy smoke

每次修改算子后，建议先跑固定 smoke：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

RESULT_DIR="log/current_baseline_accuracy_smoke_$(date +%Y%m%d_%H%M%S)" \
MUSA_VISIBLE_DEVICES=4,5,6,7 \
ACCURACY_SUITE=smoke \
bash deepseek_v4_flash_accuracy_smoke.sh --fused-only
```

通过时会看到：

```text
ACCURACY_SMOKE: PASS
```

固定 Python case 使用 `messages` 请求体，URL 必须传
`/v1/chat/completions`，不能传 `/v1/completions`。本轮完整 Mate 配置已通过短问答、
数学、多事实检索、3815-token 检索、256-token decode 和 4229-token 上下文加
128-token decode。后续每次替换关键算子后仍需重复这些 case，并补 fused vs
fallback 对拍。

### 2.4 C++ kernel 单测

运行单测前需要显式设置 `LD_PRELOAD`：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

export LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_paged_attention_decode_test
```

这两个测试分别覆盖：

- DeepSeek-V4 cache gather/scatter 相关 kernel。
- DeepSeek-V4 dense/paged decode attention 相关 kernel。

## 3. 当前关键算子状态

### 3.1 总体结论

当前 DeepSeek-V4-Flash 的 MUSA 路径已经可以完成模型加载、启动、请求和基础精度 smoke。现阶段策略是：

1. 先保证模型端到端可跑通，关键路径优先用 xLLM MUSA fallback 或自定义 MUSA-compatible kernel 接住。
2. 对已经影响明显的模块逐步加入 fused/custom kernel。
3. 后续高性能优化优先对齐 SGLang kernel；如果 SGLang 没有合适实现，再参考 Mate/Mutlass。

需要注意：

- 当前并不是所有关键算子都已经换成高性能 kernel。
- Mate/SGLang 相关路径有些已经接入或预留 ABI，但不是所有路径都默认启用。
- 每次打开实验 fused 路径后，必须和 fallback 路径做精度对拍。

### 3.2 模块状态表

| 模块 | 当前实现 | 已有优化/接入 | 当前问题 | 后续优先级 |
| --- | --- | --- | --- | --- |
| 模型注册 | `xllm/models/models.h`、`xllm/models/llm/deepseek_v4.h`、model registry | 已完成 DeepSeek-V4-Flash 注册和构建接入 | 非性能瓶颈 | P4 |
| 权重加载 | `xllm/core/layers/musa/deepseek_v4_*.cpp`、`xllm/core/layers/common/linear.cpp` | 支持 DeepSeek-V4-Flash 权重、FP4/FP8/E8M0 相关加载和 fallback materialize | FP8/E8M0 目前偏功能正确，缺少高性能 fused GEMM | P1 |
| Attention prefill | `xllm/core/layers/musa/deepseek_v4_attention.cpp` | 已接入 MUSA 侧 fallback，支持压缩 KV、SWA、RoPE、attention sink 等逻辑 | 还没有真正接入高性能 fused prefill attention | P3 |
| Attention decode | `xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu`、`deepseek_v4_attention.cpp` | xLLM paged decode 默认打开；Mate MP31 FlashMLA compact/zero-copy bridge 已接入，`192..512` EP4 验收通过 | FlashMLA 仍为 opt-in；batch>1、八卡和 `kv_len>512` 待验收 | P1 |
| DSA/compressed attention | `deepseek_v4_attention.cpp`、`deepseek_v4_cache_ops.cu`、Mate MODEL1 FFI | INT8 paged index cache、warp score、SGLang 风格 radix TopK、584-byte pack、physical mapping 和 Mate sparse MLA 已接入 | score 与 TopK 仍为两次 launch；C4 prefill 仍有 fallback | P1 |
| KV cache gather | `xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu` | 已加入自定义 gather kernel，默认启用 `XLLM_DSV4_MUSA_FUSED_CACHE_GATHER=1`，单测通过 | 后续需要和 attention layout 进一步融合，减少 gather 开销 | P2 |
| KV cache scatter | `deepseek_v4_cache_ops.cu` | 已加入自定义 scatter kernel，当前属于 opt-in 路径 | 默认未完全打开，需要更多长上下文和多 batch 验证 | P2 |
| HC pre/post | `xllm/core/kernels/ops_api.cpp`、`deepseek_v4_cache_ops.cu` | 已有 HC pre combine custom kernel | hc_pre/hc_post 仍有 fallback 和同步开销 | P3 |
| Gate/topk/route | `xllm/core/layers/musa/deepseek_v4_gate.cpp`、`deepseek_v4_moe.cpp` | MUSA native/fallback 路径可用，已有 fused topk/route 的开关和部分路径 | 还没有完全对齐 SGLang topk/align/reduce 高性能实现 | P1 |
| MoE FP4 grouped GEMM | `xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu`、`tools/fp4_moe_ops/fp4_moe_ops.mu` | 已有 internal grouped FP4 路径；Mate/Mutlass TVM-FFI `fp4_grouped_moe` 路径已接入/预留，Mate8 路径做过优化尝试 | 当前默认仍偏 correctness-first，真正 tensor-core/Mutlass grouped GEMM 还需要继续稳定和验证 | P0 |
| FP4 unpack/dequant | `deepseek_v4_moe.cpp`、`moe_fp4_grouped_gemm.cu`、`fp4_moe_ops.mu` | 已支持 packed FP4 权重 unpack/dequant，能接到 MoE 路径 | unpack/dequant 和 GEMM 还没有完全融合到最优路径 | P0/P1 |
| FP8/E8M0 dequant/linear | `xllm/core/layers/common/linear.cpp` | 支持 MUSA dynamic FP8/E8M0 materialize 和 fallback forward | 缺少 fused FP8 GEMM 和更优 blockwise quant/dequant kernel | P1/P2 |
| Output projection | `deepseek_v4_attention.cpp` | 已加入 split `o_b` projection、chunk 控制和单机长 prefill host barrier，降低峰值并消除连续请求 rank 偏斜 | 多机 barrier 尚未实现；不是最终高性能 fused projection | P3 |
| Sampler/BOS | `xllm/core/framework/sampling/sampler.cpp` | 已处理 DeepSeek-V4 BOS 抑制等正确性问题 | 非性能瓶颈 | P4 |

## 4. 关键算子详细说明

### 4.1 Attention

当前 DeepSeek-V4 attention 主路径在：

```text
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/layers/musa/deepseek_v4_attention.h
xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu
```

当前已经支持：

- Q/KV/O projection。
- compressed KV。
- SWA sliding window。
- RoPE。
- attention sink。
- decode 阶段 dense/paged attention custom kernel。
- paged decode 默认启用。
- Mate MP31 FlashMLA compact bridge 和 zero-copy bridge。
- `192<=kv_len<=512` 的四卡 256-token decode 与重复请求验收。

当前不足：

- Prefill 仍主要是 fallback/通用路径。
- FlashMLA 尚未完成 batch>1、八卡 heads=8 和 `kv_len>512` 验收。
- DSA score 与 radix TopK 尚未合为真正单 kernel。
- C4 prefill 和普通 FP8 attention linear 仍有 Torch/materialize 开销。

后续建议：

1. 保持 `192..512` FlashMLA zero-copy 路由，补 batch>1、八卡和压力测试。
2. `kv_len>512` 按区间做 paged vs FlashMLA 性能/稳定性 A/B 后再扩大范围。
3. compressed KV 继续优化 Mate MODEL1 sparse DSA bridge，不与 dense FlashMLA 强行共用 ABI。
4. 融合 DSA paged score、radix TopK 和 logical-to-physical mapping，减少 launch/metadata 开销。

### 4.2 MLP/MoE

当前 DeepSeek-V4 MoE 主路径在：

```text
xllm/core/layers/musa/deepseek_v4_moe.cpp
xllm/core/layers/musa/deepseek_v4_gate.cpp
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
tools/fp4_moe_ops/fp4_moe_ops.mu
```

当前已经支持：

- shared expert。
- routed expert。
- topk/gate 选择。
- packed FP4 expert 权重加载。
- FP4 unpack/dequant。
- internal grouped FP4 MoE kernel。
- Mate/Mutlass 风格的 `fp4_grouped_moe` TVM-FFI 接入口。

当前不足：

- 当前默认路径仍偏 correctness-first。
- 真正高性能的 FP4 grouped GEMM tensor-core/Mutlass 化还没有完全稳定为默认路径。
- Mate8/Mutlass 路径需要继续覆盖真实路由、大 token、多 expert、多卡场景。
- Gate/topk/route 还需要进一步对齐 SGLang 的 topk/align/reduce kernel。

后续建议：

1. P0：把 FP4 grouped GEMM 从 correctness-first 路径替换成稳定的 Mate/Mutlass/tensor-core grouped GEMM。
2. P0：修完真实路由和大 token 场景下的稳定性问题后，再考虑默认打开。
3. P1：如果 FP4 tensor-core 化短期成本过高，可以先稳定 FP8 grouped GEMM 路径，并对拍 FP4 fallback 精度。
4. P1：Gate/topk/route 优先参考 SGLang MUSA kernel。

### 4.3 KV Cache

当前 KV cache 相关路径在：

```text
xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/layers/common/dsa_metadata_builder.cpp
```

当前已经支持：

- compressed KV cache 写入。
- decode 阶段 gather。
- 自定义 `deepseek_v4_gather_cache` kernel。
- 自定义 `deepseek_v4_scatter_cache` kernel。
- FlashMLA 128-page/64-page zero-copy layout 与 fused prepare kernel。
- MODEL1 584-byte packed cache、compressed+SWA physical mapping。
- cache ops C++ 单测。

当前默认状态：

- gather 默认打开。
- scatter 当前仍建议作为 opt-in 路径继续验证。

当前不足：

- FlashMLA zero-copy 已消除目标区间的整段 history compact，但兼容 compact bridge 仍保留。
- DSA 的 FFI metadata/workspace 仍有 host/bridge 开销。
- batch>1、八卡和超出 512 的 dense cache 组合仍需对拍。

后续建议：

1. 固定当前 FlashMLA zero-copy ABI，补 batch>1 与八卡验证。
2. 将 DSA mapping/metadata 继续向 score+TopK kernel 合并。
3. 扩展 fragmented page、window、sink 和更长 cache 的服务级回归。

### 4.4 Custom op

当前已经加入或接入的 custom op 主要包括：

```text
xllm/core/kernels/cuda/deepseek_v4_cache_ops.cu
xllm/core/kernels/cuda/deepseek_v4_dense_attention_decode.cu
xllm/core/kernels/cuda/moe_fp4_grouped_gemm.cu
tools/fp4_moe_ops/fp4_moe_ops.mu
```

已覆盖：

- cache gather。
- cache scatter。
- HC pre combine。
- dense decode attention。
- paged decode attention。
- Mate FlashMLA zero-copy prepare/FFI bridge。
- INT8 paged indexer score、radix TopK、584-byte pack 和 DSA physical mapping。
- Mate MODEL1 sparse DSA decode。
- internal grouped FP4 MoE。
- Mate/Mutlass FP4 MoE TVM-FFI 接入口。

当前不足：

- 部分 custom op 仍是 correctness-first 实现，不是最终高性能实现。
- SGLang kernel 当前还没有大规模直接替换到 xLLM 主路径。
- Mate/Mutlass 路径需要继续解决真实场景稳定性和默认启用策略。

### 4.5 DSA

当前 DSA 相关功能主要分散在：

```text
xllm/core/layers/musa/deepseek_v4_attention.cpp
xllm/core/layers/common/dsa_metadata_builder.cpp
xllm/core/layers/common/dsa_metadata_builder.h
```

当前已经支持：

- DeepSeek-V4 所需的 sequence length、query length、slot、SWA group 等 metadata 构造。
- compressed KV cache 读写。
- fallback decode 路径下的功能正确性。

当前不足：

- decode 已接 Mate MODEL1 sparse MLA，但 indexer score、TopK、mapping 仍未全部合成单 launch。
- C4 prefill indexer/compressor 仍有 Torch fallback，Mate C4 prefill 因非确定性保持 unsafe。
- batch>1、八卡和更长时间稳定性还需扩大服务验收。

后续建议：

1. 融合 paged score + radix TopK，并评估同时合并 logical-to-physical mapping。
2. 缓存 Mate FFI metadata/workspace，降低每层 host bridge 成本。
3. 补 batch>1、八卡 heads=8、fragmented page 和连续请求压力验收。
4. C4 prefill 在解决 Mate output 非确定性前保持 fallback。

## 5. 后续优化优先级

### P0：FP4 grouped GEMM tensor-core/Mutlass 化

这是当前最重要的性能优化点。

目标：

- 保留当前 xLLM MoE ABI。
- 保留 DeepSeek-V4 FP4/E8M0 权重解码逻辑。
- 把内部 correctness-first dot-loop/internal grouped GEMM 替换成真正的 Mate/Mutlass/tensor-core grouped GEMM。
- 覆盖真实路由、大 token、多 expert、多卡场景。

验证要求：

- fallback vs fused 输出对拍。
- short smoke 通过。
- 长上下文检索通过。
- 多 batch 和真实路由不出现 illegal memory access。

### P1：Gate/topk/route 和 FP8/FP4 dequant 融合

目标：

- Gate/topk/route 优先对齐 SGLang MUSA kernel。
- FP4 unpack/dequant 尽量融合进 grouped GEMM。
- FP8/E8M0 走 fused blockwise dequant/GEMM，减少 materialize 和临时 tensor。

验证要求：

- topk expert 选择和 fallback 一致。
- expert token align/padding 逻辑和 fallback 一致。
- MoE 输出误差在可接受范围。

### P1：Attention decode、DSA、KV cache layout

目标：

- FlashMLA zero-copy 保持 `192..512`，补 batch>1、八卡和 `kv_len>512` 分段验收。
- DSA 优先融合 paged score + radix TopK + physical mapping。
- 继续减少 Mate MODEL1 metadata/workspace 和 FFI bridge 开销。

验证要求：

- block table 对拍。
- compressed KV 对拍。
- sink/window 场景对拍。
- 长上下文检索通过。
- 多卡 decode 不 hang。

### P3：Prefill fused attention 和 HC pre/post 融合

目标：

- Prefill attention 从 fallback 逐步替换为 fused kernel。
- HC pre/post 减少 fallback 和同步。
- output projection 进一步融合。

验证要求：

- 长 prompt prefill 不退化。
- 首 token 精度稳定。
- prefill/decode 切换后输出一致。

### P4：工程清理和默认开关收敛

目标：

- 去掉已经不需要的调试同步。
- 明确哪些 fused path 默认打开，哪些保留 opt-in。
- README 和启动脚本保持一致。
- accuracy smoke、long context、kernel unit test 固化到常规验证流程。

## 6. 当前建议的验证顺序

每次替换算子后，按下面顺序验证：

1. 编译通过。
2. `deepseek_v4_cache_ops_test` 通过。
3. `deepseek_v4_paged_attention_decode_test` 通过。
4. `deepseek_v4_flash_accuracy_smoke.sh --fused-only` 通过。
5. fused vs fallback 对拍通过。
6. 长上下文检索通过。
7. 多卡真实服务请求通过。
8. 再考虑把该 fused path 改成默认启用。

推荐固定命令：

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

export LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_cache_ops_test

MUSA_VISIBLE_DEVICES=2 \
build/lib.linux-x86_64-cpython-310/xllm/deepseek_v4_paged_attention_decode_test

RESULT_DIR="log/current_baseline_accuracy_smoke_$(date +%Y%m%d_%H%M%S)" \
MUSA_VISIBLE_DEVICES=2,5,6,7 \
ACCURACY_SUITE=smoke \
bash deepseek_v4_flash_accuracy_smoke.sh --fused-only
```
