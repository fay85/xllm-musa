# Wave 9P4 External Custom MP31 Kernels (Sources, Generators & Prebuilts)

本目录收录 Wave 9P4 运行所依赖的全部外部 MP31 算子的**完整源码、纯 CPU 端到端生成器与预编产物**：
- **100% 源码自包含**：涵盖全部 20 个 Wave 8/9P/10 56-MP 自定义 `.mu`/`.hpp` 算子（含 3 个 BF16 SQMMA 融合核与 5 个 W9W/W10D 动态行 Ragged W4A8 MoE 核）及 FP4/MegaMHC/Idx 算子、补丁版 TileLang `sparse_mla_model1_safe`、`libmusa_backend_init.cpp`，以及 **全部 13 个 `v41_assets` 纯 CPU 独立源码构建脚本与统一编排入口 `build_v41_assets_from_source.py`**（覆盖全部 MATE/TileLang `.so` 与 Triton 3.2.0 `.mubin`）；
- **紧凑预编产物包（`prebuilt/`，含 `v41_assets` ~4.8 MB）**：支持**脱离外部 NFS / `v41_assets.tar.gz`** 在新环境开箱运行，也可按目标运行容器的 MUSA/PyTorch/Python ABI 一键纯 CPU 全量重编。

## 目录结构

```text
custom_kernels/
├── build_custom_kernels.sh        # 一键重编 12 个 Wave 8/9P .so（加 --with-v41-assets 可联动重编 v41_assets，纯 CPU 无需 GPU）
├── build_custom_kernels.py        # 统一并行 mcc/tvm_ffi 编译入口
├── generators/                    # 算子生成、导出、纯 CPU 构建与校验脚本
│   ├── gen_wave8_tiles.py                  # Wave 8 O(1) tile_owners[256] 调度器补丁
│   ├── gen_wave8_s45.py                    # 4/5 级流水线 + 16x128/16x256/32x256 变体生成
│   ├── gen_wave8_sB4.py                    # 非对称流水 sB4A2 / 6 级流水 s6 变体生成
│   ├── build_w9p_w4a8.py                   # Wave 9P 融合 GateUp+SwiGLU+FP8 及 live_m 守卫 Down 生成脚本
│   ├── gen_w10d_ragged_dynm.py             # W9W/W10D 动态行 (live_m/dynm) Ragged W4A8 MoE 5 个变体源码生成脚本
│   ├── bench_w9p_w4a8.py                   # W4A8 算子 BIT0 精度校验与微基准脚本
│   ├── export_dense_prequant_fused.py      # Triton 3.2.0 shape-generic dense_prequant_fused (5 个 .mubin) 导出源码
│   ├── verify_fused_mubin.py               # dense_prequant_fused GPU 加载与数值精度校验脚本
│   ├── build_mate_ops.py                   # 通用 MATE 0.2.8.post2 + TileLang 运行时 AOT 算子库全量构建脚本（171 .so + mate-mubin）
│   ├── build_v41_assets_from_source.py     # 统一纯 CPU 编排入口：一键重编全部 v41_assets（MATE/TileLang .so + Triton .mubin）
│   ├── build_sparse_mate.py                # TileLang + MATE 0.2.8.post2 稀疏注意力 H8/H64 .so 构建脚本（含越界清零补丁）
│   ├── build_indexer_mate_out.py           # MATE FP8 MQA Indexer (full_out + 可选 jit) .so 构建脚本
│   ├── build_mhc_mate.py                   # MATE TF32 mHC prenorm GEMM (m32 / m64) .so 构建脚本
│   ├── build_w4a8_mate.py                  # MATE W4A8 Masked MoE (static / group128) .so 构建脚本
│   ├── build_prefill_ragged_s4fp8.py       # MATE Prefill Ragged S4FP8 (m128/m256 x hint0/1) launcher.so + kernel.mubin 构建脚本
│   ├── build_indexer_aot.py                # Triton 3.2.0 Indexer score + indexer_score_batched_q6 .mubin 导出脚本
│   ├── build_indexer_topk_aot.py           # Triton 3.2.0 Indexer radix select_{128..32768}_{0,1}.mubin 导出脚本
│   ├── build_engram_hash_aot.py            # Triton 3.2.0 Engram hash / commit32 / commit512 .mubin 导出脚本
│   ├── build_engram_gather_aot.py          # Triton 3.2.0 Engram gather .mubin 导出脚本
│   ├── build_dense_block32_aot.py          # Triton 3.2.0 FP8 block32 Dense GEMM (split4/16 + reduce4/16) 导出脚本
│   ├── build_dense_prequant_aot.py         # Triton 3.2.0 静态 shape 预量化 Decode GEMM 导出脚本
│   └── build_dense_decode_specialized.py   # Triton 3.2.0 精确 M=1 Decode GEMM 导出脚本
├── src/                           # 全部 xLLM 自定义算子源码
│   ├── w4a8_wave9p/               # 9 个 masked Wave 9P fused GU+SwiGLU+FP8 / live_m-guarded Down GEMM (.mu/.hpp)
│   ├── bf16_sqmma/                # 3 个 BF16 SQMMA 融合算子源码 (w9q_gate_bf16_sk10 / w9w_qb_rope_bf16 / w9t_dense_bf16)
│   ├── w4a8_ragged_dynm/          # 5 个 W9W/W10D 动态行 Ragged W4A8 MoE 算子源码及配套补丁 .hpp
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
        ├── indexer_aot/           # Triton Indexer score / batched_q6 / select_{128..32768}_{0,1}.mubin + manifest.json
        ├── mhc/                   # MATE mHC prenorm GEMM .so (m32 / m64)
        ├── engram_gather_aot/     # Triton engram_gather.mubin + manifest.json
        ├── engram_hash_aot/       # Triton commit32/commit512/hash.mubin + manifest.json
        ├── prefill_ragged_s4fp8/  # Prefill Ragged S4FP8 m128/m256 kernel.mubin + launcher.{mu,so}
        ├── libdeepseek_v41_w4a8_static.so
        └── libdeepseek_v41_w4a8_group128.so
```

> 注：未收录进 `prebuilt/v41_assets/` 的两项非必需大文件说明：
> - `dense_prequant_tp1/`（12 MB，1,153 个静态 shape 旧 `.mubin`）：Wave 9P4 默认设 `XLLM_DSV41_MATE_MUBIN_ENABLE=0` 不使用，已被仓内 `W5W/W6C` BF16 路径及 `dense_prequant_fused` 替代（如需重编可用 `generators/build_dense_prequant_aot.py` / `build_dense_decode_specialized.py`）；
> - `engram_hash_state.native`（1 MB，模型词表映射数据而非算子）：可用仓库内 `tools/musa_deepseek_v41/prepare_native_engram_state.py` 对着模型权重目录现场生成。

## 完整算子清单与源码溯源矩阵（16 项全覆盖）

| # | 目录 / 产物 | 关键文件 | 源码与纯 CPU 构建器 | Wave 9P4 状态与作用 |
|---|---|---|---|---|
| 1 | `prebuilt/w4a8_wave9p/` (GU) | `w9p_gu_swiglu_{16x128_s5,16x128_s6,16x256_s3,16x256_sB4A2,32x256_s3}.so` | `src/w4a8_wave9p/` (`build_custom_kernels.sh` / `generators/build_w9p_w4a8.py`) | **热路径必需**；Block-of-8 权重交错 + 纯寄存器融合 SwiGLU+FP8 Epilogue |
| 2 | `prebuilt/w4a8_wave9p/` (Down) | `w9p_dn_vec_{16x128_s5,16x256_sB4A2,32x256_s3}.so` | `src/w4a8_wave9p/` (`build_custom_kernels.sh` / `generators/build_w9p_w4a8.py`) | **热路径必需**；`live_m` 提前退出 + 非对称 `sB4A2` 流水 W4A8 Down GEMM |
| 3 | `prebuilt/w4a8_wave8/` | `w4a8_{16x128_s5,16x256_s3}_lookup.so` | `src/w4a8_wave8/` (`build_custom_kernels.sh` / `generators/gen_wave8_*.py`) | **回退可用**；O(1) `tile_owners[256]` 调度 Masked W4A8（非融合回退路径） |
| 4 | `prebuilt/idx_sqmma_wave8k/` | `bf16_paged_mqa_{n1,n2}_ws4_fast.so` | `src/idx_sqmma_wave8k/` (`build_custom_kernels.sh`) | **热路径必需**；MP31 SQMMA BF16 Paged MQA Indexer（Decode `N1`，`q>=24` 切 `N2`） |
| 5 | `prebuilt/v41_assets/sparse_h8_028/` | `libdeepseek_v41_sparse_h8_bf16.so` | `src/sparse_mla_028/sparse_mla_model1_safe.py` + `generators/build_sparse_mate.py` | **热路径必需**；Draft/Decode H8 CSA2 稀疏注意力（含越界清零补丁，TileLang + MATE 0.2.8.post2） |
| 6 | `prebuilt/v41_assets/sparse_h64_028/` | `libdeepseek_v41_sparse_h64_bf16.so` | `src/sparse_mla_028/sparse_mla_model1_safe.py` + `generators/build_sparse_mate.py` | **热路径必需**；Target H64 CSA2 稀疏注意力（含越界清零补丁，TileLang + MATE 0.2.8.post2） |
| 7 | `prebuilt/v41_assets/indexer_mate/` | `mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so` (+ 可选 `jit`) | `generators/build_indexer_mate_out.py`（MATE `deep_gemm` JIT/AOT） | **热路径必需**；Prefill `q>=16` MATE FP8 MQA Indexer（已解耦，不依赖 `XLLM_DSV41_INDEXER_AOT_DIR`） |
| 8 | `prebuilt/v41_assets/prefill_ragged_s4fp8/` | `provider/m{128,256}-hint{0,1}/{kernel.mubin,launcher.mu,launcher.so}` | `generators/build_prefill_ragged_s4fp8.py`（MATE `mate_mubin`） | **热路径可选**；Prefill Ragged S4FP8 MoE（`XLLM_DSV41_PREFILL_RAGGED_M256=1`） |
| 9 | `prebuilt/v41_assets/mhc/` | `libdeepseek_v41_mhc_m{32,64}.so` | `generators/build_mhc_mate.py`（MATE `deep_gemm` TF32） | **可选/回退**；Prefill 大 `M` TF32 mHC prenorm GEMM（Wave 9P4 已支持仓内 `v13_musa_kernels.cu` WMMA + BF16 路径无依赖运行） |
| 10 | `prebuilt/v41_assets/libdeepseek_v41_w4a8_*.so` | `libdeepseek_v41_w4a8_{static,group128}.so` | `generators/build_w4a8_mate.py`（MATE `mp31_masked_moe_gemm_mixed_dtype`） | **回退可用**；MATE 基础 Masked W4A8 算子回退库 |
| 11 | `prebuilt/dense_prequant_fused/` | `{split4,reduce4,split16,reduce16,quant128}.mubin` + `manifest.json` | `generators/export_dense_prequant_fused.py`（Triton 3.2.0 / `mp_31`） | **可选/回退**；Shape-generic FP8 Block-32 Dense（Wave 9P4 默认 `W5W_PREFILL_BF16_DENSE=1` 直接走仓内 `.cu` BF16+muBLAS） |
| 12 | `prebuilt/v41_assets/indexer_aot/` (score) | `indexer_score.mubin`, `indexer_score_batched_q6.mubin` | `generators/build_indexer_aot.py`（Triton 3.2.0 / `mp_31`） | **可选/回退**；Wave 9P4 Decode 走 SQMMA/WMMA，Prefill 走 MATE FP8 Indexer |
| 13 | `prebuilt/v41_assets/indexer_aot/` (topk) | `select_{128..32768}_{0,1}.mubin` (18 个) | `generators/build_indexer_topk_aot.py`（Triton 3.2.0 / `mp_31`） | **已被仓内替代**；Wave 9P4 默认 `XLLM_DSV41_NATIVE_RADIX_TOPK=1` 走仓内 `deepseek_v41_indexer_topk.cu` |
| 14 | `prebuilt/v41_assets/engram_hash_aot/` | `{commit32,commit512,hash}.mubin` + `manifest.json` | `generators/build_engram_hash_aot.py`（Triton 3.2.0 / `mp_31`） | **已被仓内替代**；Wave 9P4 默认 `XLLM_DSV41_FAST_ENGRAM_HASH=1` 走仓内 `v13_musa_kernels.cu` |
| 15 | `prebuilt/v41_assets/engram_gather_aot/` | `engram_gather.mubin` + `manifest.json` | `generators/build_engram_gather_aot.py`（Triton 3.2.0 / `mp_31`） | **可选/已被替代**；Wave 9P4 CPU offload 默认走仓内 CPU LUT + 固定内存 BF16 H2D |
| 16 | 运行时基础库与可选静态 Dense | `libmusa_backend_init.so`、`/opt/xllm/ops`、可选 `dense_block32`/`prequant`/`decode_specialized` | `src/musa_backend_init/musa_backend_init.cpp`、`generators/build_mate_ops.py`、`generators/build_dense_{block32,prequant,decode_specialized}*.py` | 容器初始化库、MATE 通用算子库及可选静态 shape Triton 导出器 |

## 从源码一键重编（纯 CPU，匹配目标运行容器 ABI）

### 1. 重编 12 个 Wave 8/9P 自定义 `.so`（纯 CPU，6 并发约 50 秒）

```bash
IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
JOBS=6 \
bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
```

若希望同时重编 `v41_assets`（12 个自定义 `.so` + 全部 MATE/TileLang `.so` + 全部 Triton `.mubin`），追加 `--with-v41-assets`：

```bash
IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
OUT_DIR=/tmp/xllm_custom_rebuild \
bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh --with-v41-assets
```

若需从 `src/w4a8_wave8` 源码重新生成并编译 `w4a8_wave9p`：

```bash
docker run --rm --network host -v "$PWD:/work" -w /work \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/build_w9p_w4a8.py
```

### 2. 一键纯 CPU 全量重编 `v41_assets`（45 个产物：MATE/TileLang `.so` + Triton 3.2.0 `.mubin`，约 4 分钟）

`generators/build_v41_assets_from_source.py` 在无 GPU 的纯 CPU 容器内会自动挂接 `/usr/local/musa/lib/stubs/libmusa.so`（无需 `--runtime=mthreads`）：

```bash
docker run --rm -v "$PWD:/work" -v /tmp/v41_assets_rebuilt:/out -w /work \
  xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
  python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/build_v41_assets_from_source.py \
    --all --with-jit-indexer --out-dir /out
```

常用子模式：
- `--mate-only`：仅重编 MATE/TileLang `.so` 与 `prefill_ragged_s4fp8`（`sparse_h8/h64`、`indexer_mate`、`mhc`、`w4a8`、`prefill_ragged_s4fp8`）；
- `--triton-only`：仅重编 Triton 3.2.0 `.mubin`（`indexer_aot`、`engram_hash_aot`、`engram_gather_aot`、`dense_prequant_fused`）；
- `--skip-triton-if-unavailable`：若目标容器无 `triton`，自动跳过 Triton 导出步骤并继续完成全部 MATE/TileLang 编译。

单独重编 `dense_prequant_fused`（5 个 Triton `.mubin`）：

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

## C++ 外部算子门控解耦说明

为避免未配置可选/已弃用外部 `.mubin`/`.so` 目录时误触发 `CHECK` 崩溃或静默回退到慢速路径，以下 4 处 C++ 门控已与纯仓内 `.cu`/`.mu`/C++ 路径解耦（配置对应环境变量时行为 100% 保持不变）：
1. **Dense Block-32 (`feed_forward.h`)**：`XLLM_DSV41_W5W_PREFILL_BF16_DENSE!=0` 时允许 `XLLM_DSV41_DENSE_PREQUANT_DIR` 为空，并直接路由至仓内 BF16 dequant + muBLAS 路径，不再依赖 `dense_prequant_fused/manifest.json` 探测；
2. **mHC Prenorm (`hyper_connection.h`)**：当仓内 `W5V_WMMA_MHC_META` 或 `fn_bf16_` 可用时，`can_fused_decode_mhc()` 与 `prepare()`/`prepare_meta_decode()` 不再强依赖 `XLLM_DSV41_MATE_MHC_DIR`；
3. **Indexer (`indexer.h` / `attention.h` / `deepseek_v41_indexer_score.cpp` / `deepseek_v41_native.h`)**：Decode 侧 `W8K_SQMMA_IDX_DECODE`/`W6F_PAGED_WMMA_INDEXER_BATCHED`、Prefill 侧 `XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO` 及 `XLLM_DSV41_NATIVE_RADIX_TOPK=1` 的 `32768` 宽度选择均不再强依赖 `XLLM_DSV41_INDEXER_AOT_DIR`；
4. **Engram CPU Offload (`engram_embedding.h`)**：`is_cpu_offload_aot()` 不再强依赖 `XLLM_DSV41_ENGRAM_AOT_DIR`，未提供 AOT 目录时自动走仓内 CPU FP8/UE8M0 LUT 反量化 + 固定内存 BF16 H2D。
