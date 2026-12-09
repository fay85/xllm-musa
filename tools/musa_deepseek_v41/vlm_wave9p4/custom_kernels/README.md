# Wave 9P4 External Custom MP31 Kernels (Sources, Generators & Prebuilts)

本目录收录 Wave 9P4 运行所依赖的全部外部 MP31 算子：
- **xLLM 侧自定义算子的完整源码、生成脚本与一键重编脚本**（W4A8 Wave 8/9P、SQMMA Indexer Wave 8K、shape-generic `dense_prequant_fused` Triton 导出器、补丁版 `sparse_mla_model1_safe`、`libmusa_backend_init.cpp`、通用 MATE AOT 算子生成器 `build_mate_ops.py`）；
- **SGLang / MATE 预编译的紧凑 `v41_assets` 算子包（合计 ~4.8 MB）**，支持**脱离内部 NFS 和外部 `v41_assets.tar.gz`** 在新环境直接开箱运行。

## 目录结构

```text
custom_kernels/
├── build_custom_kernels.sh        # 一键重编 12 个 Wave 8/9P .so（宿主机自动拉容器或容器内直跑，纯 CPU 无需 GPU）
├── build_custom_kernels.py        # 统一并行 mcc/tvm_ffi 编译入口
├── generators/                    # 算子生成、导出与校验脚本
│   ├── gen_wave8_tiles.py         # Wave 8 O(1) tile_owners[256] 调度器补丁
│   ├── gen_wave8_s45.py           # 4/5 级流水线 + 16x128/16x256/32x256 变体生成
│   ├── gen_wave8_sB4.py           # 非对称流水 sB4A2 / 6 级流水 s6 变体生成
│   ├── build_w9p_w4a8.py          # Wave 9P 融合 GateUp+SwiGLU+FP8 及 live_m 守卫 Down 生成脚本
│   ├── bench_w9p_w4a8.py          # W4A8 算子 BIT0 精度校验与微基准脚本
│   ├── export_dense_prequant_fused.py  # Triton 3.2.0 shape-generic dense_prequant_fused (5 个 .mubin) 导出源码
│   ├── verify_fused_mubin.py      # dense_prequant_fused GPU 加载与数值精度校验脚本
│   └── build_mate_ops.py          # 通用 MATE 0.2.8.post2 + TileLang 运行时 AOT 算子库全量构建脚本（171 .so + mate-mubin）
├── src/                           # 全部 xLLM 自定义算子源码
│   ├── w4a8_wave9p/               # 5 个 fused GU+SwiGLU+FP8 + 3 个 live_m-guarded Down GEMM (.mu/.hpp)
│   ├── w4a8_wave8/                # 5 个 Wave 8 基础 lookup 源码（供直接编译或再次生成 w9p）
│   ├── idx_sqmma_wave8k/          # MP31 SQMMA BF16 Paged MQA Indexer (N1/N2 + mp31_bf16_paged_mqa_logits.hpp)
│   ├── sparse_mla_028/            # 越界清零安全补丁版 sparse_mla_model1_safe.py + H8/H64 device_source.mu
│   └── musa_backend_init/         # libmusa_backend_init.so C++ 源码（musa_backend_init.cpp）
└── prebuilt/                      # 已在 MUSA 5.3.0 / Torch 2.9.1.post2 / py310 / mp_31 验证的预编产物
    ├── SHA256SUMS.txt             # 覆盖 prebuilt/ 全部产物的 SHA-256 校验清单
    ├── w4a8_wave9p/               # 8 个 .so
    ├── w4a8_wave8/                # 2 个 .so
    ├── idx_sqmma_wave8k/          # 2 个 .so
    ├── dense_prequant_fused/      # 5 个 shape-generic Triton MUBIN + manifest.json / export_summary.json
    └── v41_assets/                # 紧凑 SGLang & MATE 预编算子包（~4.8 MB，无旧 0.2.7 缓存与已禁用的 12 MB static tp1）
        ├── sparse_h8_028/         # Draft/Decode H8 稀疏注意力 .so + manifest.json
        ├── sparse_h64_028/        # Target H64 稀疏注意力 .so + manifest.json
        ├── indexer_mate/          # Prefill MATE FP8 MQA Indexer .so (full_out / jit)
        ├── indexer_aot/           # SGLang Triton Indexer score & select_{128..32768}_{0,1}.mubin + manifest.json
        ├── mhc/                   # MATE mHC prenorm GEMM .so (m32 / m64)
        ├── engram_gather_aot/     # SGLang Triton engram_gather.mubin + manifest.json
        ├── engram_hash_aot/       # SGLang Triton commit32/commit512/hash.mubin + manifest.json
        ├── prefill_ragged_s4fp8/  # Prefill Ragged S4FP8 m128/m256 kernel.mubin + launcher.{mu,so}
        ├── libdeepseek_v41_w4a8_static.so
        └── libdeepseek_v41_w4a8_group128.so
```

> 注：未收录进 `prebuilt/v41_assets/` 的两项非必需大文件说明：
> - `dense_prequant_tp1/`（12 MB，1,153 个静态 shape 旧 `.mubin`）：Wave 9P4 默认设 `XLLM_DSV41_MATE_MUBIN_ENABLE=0` 不使用，已被 `W5W/W6C` BF16 路径及 `dense_prequant_fused` 替代；
> - `engram_hash_state.native`（1 MB，模型词表映射数据而非算子）：可用仓库内 `tools/musa_deepseek_v41/prepare_native_engram_state.py` 对着模型权重目录现场生成。

## 算子清单

| 目录 | 文件 | 来源与作用 |
|---|---|---|
| `prebuilt/w4a8_wave9p/` | `w9p_gu_swiglu_{16x128_s5,16x128_s6,16x256_s3,16x256_sB4A2,32x256_s3}.so` | **源码在 `src/w4a8_wave9p/`**；Block-of-8 权重交错 + 纯寄存器融合 SwiGLU+FP8 Epilogue |
| `prebuilt/w4a8_wave9p/` | `w9p_dn_vec_{16x128_s5,16x256_sB4A2,32x256_s3}.so` | **源码在 `src/w4a8_wave9p/`**；`live_m` 提前退出 + 非对称 `sB4A2` 流水 W4A8 Down GEMM |
| `prebuilt/w4a8_wave8/` | `w4a8_{16x128_s5,16x256_s3}_lookup.so` | **源码在 `src/w4a8_wave8/`**；O(1) `tile_owners[256]` 调度 Masked W4A8（非融合回退路径） |
| `prebuilt/idx_sqmma_wave8k/` | `bf16_paged_mqa_{n1,n2}_ws4_fast.so` | **源码在 `src/idx_sqmma_wave8k/`**；MP31 SQMMA BF16 Paged MQA Indexer（Decode `N1`，`q>=24` 切 `N2`） |
| `prebuilt/dense_prequant_fused/` | `{split4,reduce4,split16,reduce16,quant128}.mubin` + `manifest.json` | **源码在 `generators/export_dense_prequant_fused.py`**；Shape-generic FP8 Block-32 Dense Prequant Fused MUBIN（Triton 3.2.0 / `mp_31`） |
| `prebuilt/v41_assets/sparse_h{8,64}_028/` | `libdeepseek_v41_sparse_h{8,64}_bf16.so` | **补丁源码在 `src/sparse_mla_028/`**；MATE 0.2.8.post2 + TileLang 稀疏注意力（含越界清零修复） |
| `prebuilt/v41_assets/indexer_mate/` | `mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so` 等 | MATE FP8 MQA Indexer（Prefill `q>=16`） |
| `prebuilt/v41_assets/indexer_aot/` | `indexer_score*.mubin`、`select_{128..32768}_{0,1}.mubin` | SGLang `7c97bb0` Triton 导出 Indexer 打分与筛选（Wave 9P4 中 `select` 已由仓内 `deepseek_v41_indexer_topk.cu` 替代） |
| `prebuilt/v41_assets/mhc/` | `libdeepseek_v41_mhc_m{32,64}.so` | MATE TF32 mHC prenorm GEMM（Prefill 大 `M`；Decode 已由仓内 `v13_musa_kernels.cu` 替代） |
| `prebuilt/v41_assets/engram_{gather,hash}_aot/` | `engram_gather.mubin`、`{commit32,commit512,hash}.mubin` | SGLang `7c97bb0` Triton 导出 Engram AOT（Wave 9P4 默认走 CPU offload + 仓内 `v13_musa_kernels.cu`） |
| `prebuilt/v41_assets/prefill_ragged_s4fp8/` | `m{128,256}-hint{0,1}/{kernel.mubin,launcher.mu,launcher.so}` | MATE Prefill Ragged S4FP8 算子及 `launcher.mu` 源码 |
| `prebuilt/v41_assets/libdeepseek_v41_w4a8_*.so` | `libdeepseek_v41_w4a8_{static,group128}.so` | MATE 基础 W4A8 算子回退库 |

## 从源码一键重编（匹配目标运行容器 ABI）

### 1. 重编 12 个 Wave 8/9P 自定义 `.so`（纯 CPU，6 并发约 50 秒）

```bash
IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
JOBS=6 \
bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
```

若需从 `src/w4a8_wave8` 源码重新生成并编译 `w4a8_wave9p`：

```bash
docker run --rm --network host -v "$PWD:/work" -w /work \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/build_w9p_w4a8.py
```

### 2. 重编 `dense_prequant_fused` 5 个 Triton `.mubin`（需容器含 `triton==3.2.0` MUSA 版，无需 GPU）

```bash
docker run --rm --network host -v "$PWD:/work" -w /work \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/export_dense_prequant_fused.py \
    --output tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/prebuilt/dense_prequant_fused
```

### 3. 重编 `libmusa_backend_init.so`（在目标运行容器内执行）

```bash
PY_SITE=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
g++ -O2 -fPIC -shared -std=c++17 \
  tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/src/musa_backend_init/musa_backend_init.cpp \
  -I"${PY_SITE}/torch/include" \
  -I"${PY_SITE}/torch/include/torch/csrc/api/include" \
  -I"${PY_SITE}/torch_musa/share/generated_cuda_compatible/include" \
  -L"${PY_SITE}/torch/lib" -L"${PY_SITE}/torch_musa/lib" \
  -Wl,--no-as-needed -lc10 -ltorch_cpu -lmusa_python -Wl,--as-needed \
  -o /tmp/libmusa_backend_init.so
```

### 4. 在新容器内从官方 `MATE 0.2.8.post2` 全量重编通用运行算子库（171 `.so` + `mate-mubin`）

```bash
python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/build_mate_ops.py \
  --output-dir /opt/xllm/ops
```

### 5. 校验全部预编产物完整性

```bash
(cd tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels && sha256sum -c prebuilt/SHA256SUMS.txt)
```
