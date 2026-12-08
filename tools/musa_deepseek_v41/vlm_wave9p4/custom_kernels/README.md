# Wave 9P4 External Custom MP31 Kernels (Sources, Generators & Prebuilts)

本目录收录 Wave 9P4 运行所依赖的全部外部自定义 MP31 算子（`.so` / `.mubin`）、完整 `.mu` / `.hpp` 源码、生成脚本以及一键重编脚本，支持**不依赖外部 NFS** 直接开箱运行，也支持在目标运行容器内从源码零依赖重编。

## 目录结构

```text
custom_kernels/
├── build_custom_kernels.sh        # 一键重编全部 12 个 .so（宿主机自动拉容器或容器内直跑，纯 CPU 无需 GPU）
├── build_custom_kernels.py        # 统一并行 mcc/tvm_ffi 编译入口
├── generators/                    # 从 MATE 0.2.8.post2 模板生成定制变体的脚本与单测
│   ├── gen_wave8_tiles.py         # Wave 8 O(1) tile_owners[256] 调度器补丁
│   ├── gen_wave8_s45.py           # 4/5 级流水线 + 16x128/16x256/32x256 变体生成
│   ├── gen_wave8_sB4.py           # 非对称流水 sB4A2 / 6 级流水 s6 变体生成
│   ├── build_w9p_w4a8.py          # Wave 9P 融合 GateUp+SwiGLU+FP8 及 live_m 守卫 Down 生成脚本
│   └── bench_w9p_w4a8.py          # W4A8 算子 BIT0 精度校验与微基准脚本
├── src/                           # 全部 12 个自定义 .so 的完整 C++/MUSA/MUTLASS 源码
│   ├── w4a8_wave9p/               # 5 个 fused GU+SwiGLU+FP8 + 3 个 live_m-guarded Down GEMM
│   ├── w4a8_wave8/                # 5 个 Wave 8 基础 lookup 源码（供直接编译或再次生成 w9p）
│   └── idx_sqmma_wave8k/          # MP31 SQMMA BF16 Paged MQA Indexer (N1/N2 + mp31_bf16_paged_mqa_logits.hpp)
└── prebuilt/                      # 已在 xllm-runtime (MUSA 5.3.0 / Torch 2.9.1.post2 / py310 / mp_31) 验证的预编产物
    ├── SHA256SUMS.txt
    ├── w4a8_wave9p/               # 8 个 .so
    ├── w4a8_wave8/                # 2 个 .so
    ├── idx_sqmma_wave8k/          # 2 个 .so
    └── dense_prequant_fused/      # 5 个 shape-generic Triton MUBIN + manifest.json / export_summary.json
```

## 算子清单

| 目录 | 文件 | 作用 |
|---|---|---|
| `prebuilt/w4a8_wave9p/` | `w9p_gu_swiglu_{16x128_s5,16x128_s6,16x256_s3,16x256_sB4A2,32x256_s3}.so` | Block-of-8 权重交错 + 纯寄存器融合 SwiGLU+FP8 Epilogue（`mp31_masked_moe_gemm_w4a8_swiglu_fp8`） |
| `prebuilt/w4a8_wave9p/` | `w9p_dn_vec_{16x128_s5,16x256_sB4A2,32x256_s3}.so` | `live_m` 提前退出 + 非对称 `sB4A2` 流水 W4A8 Down GEMM |
| `prebuilt/w4a8_wave8/` | `w4a8_{16x128_s5,16x256_s3}_lookup.so` | O(1) `tile_owners[256]` 调度 Masked W4A8（用于非融合回退路径） |
| `prebuilt/idx_sqmma_wave8k/` | `bf16_paged_mqa_{n1,n2}_ws4_fast.so` | MP31 SQMMA BF16 Paged MQA Indexer（Decode `N1`，`q>=24` 切 `N2`） |
| `prebuilt/dense_prequant_fused/` | `{split4,reduce4,split16,reduce16,quant128}.mubin` + `manifest.json` | Shape-generic FP8 Block-32 Dense Prequant Fused MUBIN（Triton 3.2.0 / `mp_31`） |

## 从源码一键重编（匹配目标运行容器 ABI）

若更换了 Python / PyTorch / `tvm_ffi` / `MATE` 版本，请在**运行容器镜像**内执行（纯 CPU 编译，无需 GPU，`JOBS=6` 实测耗时 ~50 秒）：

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

校验预编产物完整性：

```bash
(cd tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels && sha256sum -c prebuilt/SHA256SUMS.txt)
```
