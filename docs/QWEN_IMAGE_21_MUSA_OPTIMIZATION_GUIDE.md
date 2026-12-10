# Qwen-Image-2.1 MUSA (8× MTT X10000 / S5000) 全场景推理优化指南与复现手册

> **适用版本与分支**：`xllm-musa` **Wave 8 统一优化分支 `perf/qwen-image21-musa-wave8-bf16`**（基于 Wave 7 `59ad03c89`，完整集成 Wave 3A–Wave 8 全部 BF16 & FP8 无损系统优化：**Qwen3-VL Text Encoder 全 FP32 模式（`te_tp >= 4` 自动开启，含原生 FP32 Causal GQA Attention / RMSNorm / SwiGLU）与半 FP32 残差流模式（单卡/小 TP 默认）**、**40 步 Euler FP32 潜变量累积（Eager & DecodeGraph 全覆盖）**、**SwiGLU 精确 `expf`**、**2-Rank CFG P2P IPC 直传 + 39 步整图 `Full DecodeGraph`**、**`M=256` & `M=128 gate_up` BF16 MUTLASS SQMMA GEMM**、**BF16 `T128` AdaLN**、1-GPU VAE NHWC 修复、`CFG2×SP4` 288 MiB Direct Push V2 解锁、Small-M FP8 MUTLASS 算子与 Track C1 亚秒级 RefreshGraph）。
>
> **统一基准测试条件**：
> - **官方模型**：`Qwen-Image-2.1`（BF16）与 `Qwen-Image-2.1-FP8`（FP8 E4M3 Rowwise 量化 DiT + FP8->BF16 TextEncoder + BF16 VAE）
> - **官方 Prompt**：`A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement`
> - **CFG=3.0 Negative Prompt**：`blurry, distorted`
> - **采样参数**：`num_inference_steps=40`，`seed=42`，`--enable_online_profile=false`（性能测试关闭 Kineto，热请求取中位数，全矩阵 `100%` 确定性 `det=True`）
> - **硬件平台**：
>   - **GPU**：Moore Threads `8× X10000 (80 GiB HBM, mp_31, MTLink 7× peer)`，MUSA SDK 4.3.10 + Driver 5.1.0 (`sj5` / `sj6`)
>   - **CPU 对照组**：`2× AMD EPYC 9T34`（128 物理核，AVX-512 BF16 `oneDNN v3.7.1 brg_matmul:avx512_core_bf16` + PyTorch 2.9.1 FlashAttention CPU，`sj9` 纯 CPU 零 GPU）

---

## 1. 全场景最优配置速查矩阵（Wave 8 最新实测）

下表给出 `(1-GPU, 8-GPU) × (512, 1024, 2048) × (CFG=1.0, CFG=3.0) × (BF16 40步无损, FP8 40步优化, Track C1 亚秒级)` 每个网格的**Wave 8 实测最优生产配置**、端到端 Warm HTTP 耗时、峰值显存、相对单卡与 128 核 CPU 加速比，以及相对 CPU 参考图和单卡 BF16 参考图的真实 PSNR / SSIM。

### 1.1 8-GPU 最优生产配置（单机 8× X10000；BF16 推荐 Full-FP32 TE `te_tp=8/4` 降显存+提精度，FP8 推荐 `te_tp=1` 保亚秒级）

| 场景 / 模式 | 分辨率 | CFG | 最优拓扑 `(cfg, tp, sp, vae, te_tp)` | `enable_graph` | Wave 8 HTTP Med (ms) | 相对 W7 变化 | 峰值显存 / 卡 | 相对 1G 加速 | 相对 128核 CPU 加速 | vs CPU Ref (PSNR / SSIM) | vs 1G BF16 W8 (PSNR / SSIM) |
|---|---|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 40步无损 (Full-FP32 TE) ★** | `512×512` | `1.0` | `(1, 1, 8, 8, 8)` `TP1×SP8` | `false` *(te_tp=1: 609.8)* | **649.95** *(te_tp=1: 609.8)* | **`+7.8 dB` vs CPU + `-8.7G`!** 🔥 | **28.0 GiB** | 3.03× | **171.8×** | **`31.67 dB / 0.9851`** *(FP32-TE: **32.86 dB**)* | `26.54 dB` *(tp8 vs tp1: **32.28 dB**)* |
| **BF16 40步无损 (Full-FP32 TE) ★** | `1024×1024` | `1.0` | `(1, 1, 8, 8, 8)` `TP1×SP8` | `false` *(te_tp=1: 1357.8)* | **1,392.90** *(te_tp=1: 1357.8)* | **`+8.8 dB` vs CPU + `-8.7G`!** 🔥 | **28.5 GiB** | 5.55× | **541.1×** | **`41.57 dB / 0.9953` (`MAE 0.831`!)** | **`41.25 dB / 0.9972`** *(tp8 vs tp1: **39.58 dB**)* |
| **BF16 40步无损 (Full-FP32 TE)** | `2048×2048` | `1.0` | `(1, 1, 8, 8, 8)` `TP1×SP8` | `false` *(te_tp=1: 5958.6)* | **5,987.98** *(te_tp=1: 5958.6)* | **`-8.7 GiB` 显存!** | **30.4 GiB** | 6.94× | **~562.6×** | *(CPU ETA 56.2m)* | `22.80 dB / 0.9479` *(te_tp=1: 26.69 dB)* |
| **BF16 40步无损 (Full-FP32 TE) ★** | `512×512` | `3.0` | `(2, 1, 4, 8, 4)` `CFG2×SP4` | `true` *(Full Single-Graph)* | **890.28** *(te_tp=1: **835.01**)* | **`-24.1 ms` + `-5.0G`** *(te_tp=1: -79.4 ms)* | **33.3 GiB** | 4.21× | **224.7×** | `15.69 dB / 0.7447`† *(TE_FP32=0: 32.07 dB)* | **`30.42 dB / 0.9881`** *(tp4 vs tp1: **38.02 dB**)* |
| **BF16 40步无损 (Full-FP32 TE) ★** | `1024×1024` | `3.0` | `(2, 1, 4, 8, 4)` `CFG2×SP4` | `true` *(Full Single-Graph)* | **2,608.41** *(te_tp=1: **2,522.14**)* | **`-5.0G` + 8G/1G `+12.8 dB`!** 🔥 | **34.8 GiB** | 5.95× | **553.2×** | **`25.06 dB / 0.9703`** | **`39.35 dB / 0.9960` (`MAE 0.672`!)** |
| **BF16 40步无损 (Full-FP32 TE)** | `2048×2048` | `3.0` | `(2, 1, 4, 8, 4)` `CFG2×SP4` | `true` *(Full Single-Graph)* | **11,946.47** *(te_tp=1: 11,901.4)* | **`-5.0 GiB` 显存!** | **40.4 GiB** | 6.96× | **~558×** | *(CPU ETA ~111m)* | **`28.48 dB / 0.9862`** *(tp4 vs tp1: **32.36 dB**)* |
| **BF16 40步无损 (极速低显存备选)** | `2048×2048` | `3.0` | `(1, 1, 8, 8, 8)` `CFG1×SP8` | `false` *(te_tp=1: **11,798.5**)* | **11,876.42** *(te_tp=1: 11,798.5)* | **`-8.7 GiB` 显存!** | **30.8 GiB** | 7.00× | **~562×** | *(CPU ETA ~111m)* | `18.39 dB` *(te_tp=1 半FP32: **31.88 dB**)* |
| **FP8 40步优化 (W8)** | `512×512` | `1.0` | `(1, 1, 8, 8, 1)` `TP1×SP8` | `true` | **450.44** | *(W7: 448.4)* | 37.8 GiB | 3.04× / **4.37×** | **247.9×** | `19.06 dB / 0.8284` | `21.01 dB / 0.8918` |
| **FP8 40步优化 (亚秒级!)** | `1024×1024` | `1.0` | `(1, 1, 8, 8, 1)` `TP1×SP8` | `true` | **996.74** | *(W7: 987.5; 保持 `<1s`!)* | 38.4 GiB | 5.20× / **7.76×** | **756.2×** | **`21.20 dB / 0.8228`** | `21.52 dB / 0.8415` |
| **FP8 40步优化 (W7/W8)** | `2048×2048` | `1.0` | `(1, 1, 8, 8, 1)` `TP1×SP8` | `true` | **4,588.68** | *(W7 实测)* | 40.7 GiB | 6.75× / **9.06×** | **~734.2×** | *(CPU ETA 56.2m)* | **`27.25 dB / 0.9739`** |
| **FP8 40步优化 (W8) ★** | `512×512` | `3.0` | `(2, 1, 4, 8, 1)` `CFG2×SP4` | `true` *(Full Single-Graph)* | **617.90** | **`-29.6 ms` (`2.46×` vs W6!)** 🔥 | 37.5 GiB | 3.97× / **6.06×** | **323.8×** | `13.24 dB / 0.6056`* | `13.24 dB / 0.6044`* |
| **FP8 40步优化 (W8) ★** | `1024×1024` | `3.0` | `(2, 1, 4, 8, 1)` `CFG2×SP4` | `true` *(Full Single-Graph)* | **1,861.07** | **`-28.5 ms` + `+0.68 dB`** 🔥 | 38.2 GiB | 5.54× / **8.34×** | **775.4×** | **`22.22 dB / 0.9083`** | `22.48 dB / 0.9079` |
| **FP8 40步优化 (W7/W8)** | `2048×2048` | `3.0` | `(1, 1, 8, 8, 1)` `CFG1×SP8` | `true` | **9,079.19** | *(W7 实测)* | 40.7 GiB | 6.67× / **9.15×** | **~735×** | *(CPU ETA ~111m)* | `13.50 dB / 0.7216`* |
| **BF16 Track C1 亚秒级** | `512×512` | `1.0` | `(1, 1, 8, 8, 1)` `12F+10R` | `true` | **284.10** | *(W4B/W7 实测)* | ~39 GiB | 6.93× | **393.0×** | — | `25.26 dB / 0.9370` |
| **BF16 Track C1 亚秒级** | `1024×1024` | `1.0` | `(1, 1, 8, 8, 1)` `12F+10R` | `true` | **556.50** | *(W4B/W7 实测)* | ~40 GiB | 13.90× | **1,354.5×** | — | **`30.38 dB / 0.9623`** |
| **BF16 Track C1 亚秒级** | `2048×2048` | `1.0` | `(1, 1, 8, 8, 1)` `5F+12R` | `true` | **968.20** | *(W4B/W7 实测)* | ~44 GiB | 42.95× | **~3,479×** | — | `18.04 dB / 0.6751` |

> **选型速记**：
> - **Wave 8 Full-FP32 Text Encoder（`te_tp >= 4` 自动开启）三赢突破**：在 8 卡 BF16 下将 `--text_encoder_tp_size` 设为 `8`（`SP8`）或 `4`（`CFG2×SP4`）时，系统自动开启全 FP32 Qwen3-VL Text Encoder（原生 FP32 Causal GQA Attention + FP32 RMSNorm + FP32 SwiGLU + 精确 IEEE FP32 GEMM/AllReduce），相比 BF16 `te_tp=1` **显存直降 `-5.0 ~ -8.7 GiB`**（`SP8` 仅 **28.0–30.4 GiB**，`CFG2×SP4` 仅 **33.3–40.4 GiB**），彻底消除 BF16 TP AllReduce 漂移，同时将 `512 CFG=1.0` 推升至 **`31.67 dB / 0.9851`**（**+8.2 dB**）、`1024 CFG=1.0` 推升至 **`41.57 dB / 0.9953 (MAE 0.831)`**（较 W7 **+8.8 dB**、较半 FP32 **+4.35 dB**），`1024 CFG=3.0` 8G vs 1G 一致性跃升至 **`39.35 dB / 0.9960`**，端到端耗时仅增加 `+29 ~ +55 ms`。
> - **单卡 / `te_tp < 4` 与极限时延模式**：单卡与 `te_tp=1` 默认保持半 FP32 残差流（`XLLM_DIT_TE_FP32_RESIDUAL=1` + `XLLM_DIT_FP32_LATENTS=1`，+0 MiB 权重显存、0 ms 开销），`1G 1024 CFG=1.0` 达 **`39.31 dB / 0.9940`**、`2048 CFG=3.0` 显存仅 `64.0 GiB`；8 卡若追求极致极限时延（`512 609.8 ms` / `1024 1357.8 ms` / `CFG2×SP4 512 835.0 ms`）或跑 FP8 亚秒级（`987.5–996.7 ms`），使用 `--text_encoder_tp_size=1`（或显式 `XLLM_DIT_TE_FP32=0`）即可。
> - **注 `†`（`512 CFG=3.0 seed=42` 鞍点说明）**：该低分辨率高引导 Case 处于 BF16 DiT 40 步去噪环路本身的单行/双行排版临界鞍点（即便官方未改 `diffusers` GPU BF16 也绘制同一双行蓝粉招牌 `15.99 dB`）。在半 FP32 与 Full-FP32 TE 下，xLLM 1G 与 8G（`te_tp=1/4`）均高度一致地落入稳定的双行清晰排版（`te_tp=4 vs te_tp=1 = 38.02 dB / 0.9941`，`vs 1G = 30.42 dB / 0.9881`）；若特定回归需复现旧单行分支，设 `XLLM_DIT_TE_FP32=0 XLLM_DIT_TE_FP32_RESIDUAL=0` 即可。
> - **8-GPU 40步无损 / FP8 通用法则**：`CFG=1.0` 全分辨率选 **`TP1×SP8`**（BF16 推 `te_tp=8`、FP8 推 `te_tp=1`）；`CFG=3.0` 在 `512` / `1024` 选 **`CFG2×SP4`**（BF16 推 `te_tp=4`、FP8 推 `te_tp=1`），`2048` 选 `CFG2×SP4 (te_tp=4)` 或 `CFG1×SP8`；单服同时服务全分辨率时，BF16 `SP8` 选 `Eager`、`CFG2×SP4` 选 `Graph`，FP8 选 `Graph`。
> - **显存受限场景（Wave 5 拓扑）**：单卡显存 < 20 GiB 时，可配 `te_tp=8` + `TP8×SP1`（`512/1024` 显存砍半至 `11.2–14.7 GiB`）或 `TP2×SP4`（`2048` 显存 `-26%` 至 `19.2–23.5 GiB`）。
> - 注 `*`：FP8 量化在 `512/2048 CFG=3.0` 高引导尺度下存在招牌字号缩放/局部构图分支偏移，视觉清晰度均为满格，仅逐像素 PSNR 受排版偏移影响。

### 1.2 1-GPU 最优生产配置（单卡 X10000 80 GiB，Wave 8 最新实测）

| 场景 / 模式 | 分辨率 | CFG | 最优拓扑 `(cfg, tp, sp, vae, te_tp)` | `enable_graph` | Wave 8 HTTP Med (ms) | 相对 W7 变化 | 峰值显存 | vs 1G BF16 | vs 128核 CPU | vs CPU Ref (PSNR / SSIM) | vs 1G BF16 Ref |
|---|---|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 40步无损 (W8)** | `512×512` | `1.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **1,967.51** | **`-18.9 ms`** | 36.0 GiB | 1.00× | **56.7×** | `23.42 dB / 0.9126` | Ref (`∞`) |
| **BF16 40步无损 (W8) ★** | `1024×1024` | `1.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **7,735.68** | **`-86.6 ms` + `+6.04 dB`!** 🔥 | 39.9 GiB | 1.00× | **97.4×** | **`39.31 dB / 0.9940`** *(RoPE/T128关: **40.97 dB**)* | Ref (`∞`) |
| **BF16 40步无损 (W8)** | `2048×2048` | `1.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **41,585.76** | **`-404.5 ms`** 🔥 | 52.4 GiB | 1.00× | **~81.0×** | *(CPU ETA 56.2m)* | Ref (`∞`) |
| **BF16 40步无损 (W8)** | `512×512` | `3.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **3,745.96** | **`-36.3 ms`** | 36.6 GiB | 1.00× | **53.4×** | `15.82 dB / 0.7485`† | Ref (`∞`) |
| **BF16 40步无损 (W8)** | `1024×1024` | `3.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **15,526.63** | **`-92.1 ms`** | 42.2 GiB | 1.00× | **92.9×** | `24.02 dB / 0.9578` | Ref (`∞`) |
| **BF16 40步无损 (W8)** | `2048×2048` | `3.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager)* | **83,099.47** | **`-638.8 ms`** 🔥 | 64.0 GiB | 1.00× | **~80.3×** | *(CPU ETA ~111m)* | Ref (`∞`) |
| **FP8 40步优化 (W7)** | `512×512` | `1.0` | `(1, 1, 1, 1, 1)` | `true` *(Eager 1410.8)* | **1,368.76** | — | 36.0 GiB | **1.44×** | **81.6×** | `19.99 dB / 0.8482` | `21.71 dB / 0.9016` |
| **FP8 40步优化 (W7)** | `1024×1024` | `1.0` | `(1, 1, 1, 1, 1)` | `true` *(Eager 5282.7)* | **5,178.26** | — | 40.4 GiB | **1.49×** | **145.6×** | `21.58 dB / 0.8208` | `21.97 dB / 0.8405` |
| **FP8 40步优化 (W7)** | `2048×2048` | `1.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager, -18G!)* | **30,982.47** | — | 48.0 GiB | **1.34×** | **~108.7×** | *(CPU ETA 56.2m)* | `21.06 dB / 0.9286` |
| **FP8 40步优化 (W7)** | `512×512` | `3.0` | `(1, 1, 1, 1, 1)` | `true` *(Eager 2472.7/48G)* | **2,451.26** | — | 66.5 GiB | **1.53×** | **81.6×** | `12.80 dB / 0.5826`* | `12.80 dB / 0.5834`* |
| **FP8 40步优化 (W7)** | `1024×1024` | `3.0` | `(1, 1, 1, 1, 1)` | `true` *(Eager 10352.7/48G)* | **10,319.38** | — | 70.3 GiB | **1.50×** | **139.8×** | **`23.97 dB / 0.9246`** | `23.40 dB / 0.9189` |
| **FP8 40步优化 (W7)** | `2048×2048` | `3.0` | `(1, 1, 1, 1, 1)` | `false` *(Eager, -26G!)* | **60,569.04** | — | 51.5 GiB | **1.37×** | **~110×** | *(CPU ETA ~111m)* | `14.15 dB / 0.7502`* |

> **单卡重要提示**：Wave 7 修复了 `vae_size=1` 时 `vae_parallel_split` 返回非连续 5D view 触发 `torch_musa` ChannelsLast 复制花屏的缺陷（`7.35 dB -> 58.68 dB / 0.9999 SSIM`）。单卡场景下 **BF16 一律推荐 Eager**（无 Graph 显存池额外占用且略快）；**FP8 在 `512/1024` 选 Graph 最快，`2048` 或多分辨率混跑选 Eager 可省 `18–26 GiB` 显存且 `2048` 反而更快**。

---

## 2. 完整实测对比表

### 2.1 BF16 完整矩阵：1-GPU vs 8-GPU（`TP1×SP8` / `CFG2×SP4` / `CFG1×SP8`）

全部 30 个测试单元格均达到 `det=100%`，所有 8-GPU Graph 与 Eager 同配置均为像素级完全一致（`PSNR=∞, max_diff=0`）。下表为低显存 `te_tp=4/8` 对照基线（生产推荐 `--text_encoder_tp_size=1` 实测见 1.1 节，耗时持平或再快 `3–12 ms` 且 8G vs 1G 对齐度跃升至 `33.0–44.7 dB`）：

| 配置名称 | 拓扑 `(cfg,tp,sp,vae,te)` | CFG | 模式 | `512` Med (Min / Srv) ms | `1024` Med (Min / Srv) ms | `2048` Med (Min / Srv) ms | 峰值显存 (512 / 1024 / 2048) |
|---|---|---:|---|---:|---:|---:|---|
| `1gpu_bf16_cfg1_eager` | `(1,1,1,1,1)` | 1.0 | Eager | 1,986.44 (1,981.81 / 1,982.80) | 7,822.28 (7,822.23 / 7,816.02) | 41,990.26 (41,986.54 / 41,963.15) | 36.0 / 39.9 / 54.3 GiB |
| `1gpu_bf16_cfg1_graph` | `(1,1,1,1,1)` | 1.0 | Graph | 2,051.46 (2,049.83 / 2,047.74) | 8,057.58 (8,050.12 / 8,050.14) | 42,724.46 (42,718.66 / 42,693.25) | 37.3 / 44.5 / 72.8 GiB |
| `8gpu_sp8_bf16_cfg1_eager` | `(1,1,8,8,8)` | 1.0 | Eager | **614.34** (613.46 / 610.64) | **1,350.84** (1,346.85 / 1,344.91) | 5,969.77 (5,966.25 / 5,944.73) | **22.9 / 23.5 / 25.3 GiB** |
| `8gpu_sp8_bf16_cfg1_graph` | `(1,1,8,8,8)` | 1.0 | Graph | 617.70 (616.99 / 614.33) | 1,364.86 (1,360.99 / 1,358.99) | **5,963.36** (5,962.83 / 5,938.52) | 24.7 / 25.7 / 29.8 GiB |
| `1gpu_bf16_cfg3_eager` | `(1,1,1,1,1)` | 3.0 | Eager | 3,782.24 (3,778.28 / 3,778.82) | 15,618.72 (15,614.43 / 15,612.10) | 83,738.25 (83,729.44 / 83,706.15) | 36.6 / 42.2 / 64.0 GiB |
| `1gpu_bf16_cfg3_graph` | `(1,1,1,1,1)` | 3.0 | Graph | 3,936.53 (3,931.19 / 3,933.31) | 16,108.09 (16,096.79 / 16,101.70) | 83,649.27 (83,622.30 / 83,618.90) | 38.1 / 48.5 / 77.9 GiB |
| `8gpu_cfg2sp4_bf16_cfg3_eager` | `(2,1,4,8,4)` | 3.0 | Eager | **915.19** (914.38 / 911.98) | 2,558.04 (2,553.01 / 2,551.70) | 12,065.51 (12,062.15 / 12,034.95) | 24.5 / 25.2 / 28.1 GiB |
| `8gpu_cfg2sp4_bf16_cfg3_graph` | `(2,1,4,8,4)` | 3.0 | Graph | 917.15 (902.77 / 913.84) | **2,556.45** (2,556.39 / 2,549.56) | 11,950.62 (11,950.27 / 11,923.35) | 25.5 / 27.0 / 32.6 GiB |
| `8gpu_sp8_bf16_cfg3_eager` | `(1,1,8,8,8)` | 3.0 | Eager | 1,205.74 (1,202.55 / 1,202.53) | 2,675.49 (2,669.63 / 2,669.20) | **11,817.85** (11,816.47 / 11,792.85) | **23.0 / 23.7 / 26.5 GiB** |
| `8gpu_sp8_bf16_cfg3_graph` | `(1,1,8,8,8)` | 3.0 | Graph | 1,206.44 (1,203.97 / 1,203.24) | 2,695.84 (2,692.17 / 2,690.18) | 11,829.19 (11,826.61 / 11,805.85) | 24.8 / 26.1 / 31.1 GiB |

> **Wave 7 `CFG2×SP4` 2048 解锁收益**：将 `sp_size<=4` 的 IPC staging 槽扩容至 `288 MiB`（`2×(108+36) MiB`，`SP8` 保持 `160 MiB` 零改动）并加入 `HLocStatic=8` 专用 Direct Push V2 后，`CFG2×SP4 2048 Graph` 由 Wave 6 MCCL 回退时的 `13,326.0 ms / 55.69 GiB` 降至 **`11,950.6 ms / 32.62 GiB`**（**`-1,375.4 ms` / `-10.3%`**，显存直降 **`-23.07 GiB`**！）。

#### Wave 5 混合并行 `TP×SP` 权衡摘要（8× X10000, BF16 40步无损, `CFG=1.0`）

| 拓扑 | `512` 耗时 / 显存 | `1024` 耗时 / 显存 | `2048` 耗时 / 显存 | 核心物理特征与适用场景 |
|---|---:|---:|---:|---|
| **`TP1×SP8`** *(Wave 6/7)* | **614.3 ms** / 22.9G | **1,350.8 ms** / 23.5G | **5,963.4 ms** / 25.3–29.8G | **全分辨率时延冠军**：每层仅传 `0.5·S·D`（无 MLP 通信），Wave 6/7 Small-M MUTLASS 补齐 `M=128` 短板 |
| `TP2×SP4` *(Wave 5/6)* | 778.6 ms / 18.0G | 2,132.9 ms / 19.2G | 9,074.6 ms / 23.5G | **2048 低显存均衡档**（`-26%` 显存，全分辨率走 CustomAR 2-stage `<=36 MiB`），适合 >8 卡多机扩展 |
| `TP4×SP2` *(Wave 5)* | 931.2 ms / 14.6G | 2,685.5 ms / 15.8G | 10,519.3 ms / 20.7–37.8G | 2048 同时承受 64 MiB MCCL AllReduce + SP2 IPC，延迟高于 TP8 |
| `TP8×SP1` *(Wave 5)* | 1,082.8 ms / **12.8G** | 2,789.7 ms / **14.3G** | 10,339.2 ms / 20.4G* | **512/1024 半显存档**（显存砍半），但需 2 次全序列 AllReduce（`3.5·S·D`，7× 通信量）与 8× 重复 AdaLN/RoPE |

*(注：3D 混合并行 `CFG2×TP2×SP2` 已于 Wave 5 验证通过，支持 >8 卡横向扩展突破 32-head Ulysses SP 上限。)*

---

### 2.2 FP8 优化前 (W6 基线) vs 优化后 (W7) 全矩阵与 Kineto 瓶颈拆解

Wave 7 对 `Qwen-Image-2.1-FP8` 解锁了 8-GPU SP Direct Push V2、Small-M Rowwise FP8 MUTLASS SQMMA 算子与 128-bit 向量化 RoPE/AdaLN/Quant 融合算子。**全矩阵 30/30 单元格全部显著加速、`det=100%`，并实现 8-GPU `1024×1024` 40/40 满步亚秒级突破（`te_tp=8` `987.82 ms`；推荐 `te_tp=1` 再降至 `987.48 ms` 且 `2048` 精度升至 `27.25 dB`）！** 下表为同 `te_tp=4/8` 口径下的 W6→W7 严格对照：

#### A. 端到端全矩阵对比（W6 基线 → W7 优化）

| 配置 | CFG | 分辨率 | W6 基线 HTTP (Srv) ms | **W7 优化 HTTP (Min / Srv) ms** | **相对 W6 加速** | W7 峰值显存 (Δ vs W6) | vs 1G BF16 (PSNR / SSIM) | vs W7 BF16 同配置加速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`8gpu_sp8_graph`** | `1.0` | `512` | 943.28 (939.52) | **452.00** (447.09 / 448.55) | **2.09×** | 24.6 GiB (`-1.2G`) | `21.15 / 0.8935` | **1.37×** (vs 617.7) |
| **`8gpu_sp8_graph`** | `1.0` | `1024` | 1,670.95 (1,664.24) | **987.82** (984.41 / **981.37**) | **1.69×** | 25.2 GiB (`-2.8G`) | `21.54 / 0.8419` | **1.38×** (vs 1,364.9) |
| **`8gpu_sp8_graph`** | `1.0` | `2048` | 5,589.02 (5,564.06) | **4,596.18** (4,595.59 / 4,571.08) | **1.22×** | 27.4 GiB (**`-10.2G`**) | `19.10 / 0.8834` | **1.30×** (vs 5,963.4) |
| `8gpu_sp8_graph` | `3.0` | `512` | 1,788.33 (1,785.30) | **865.98** (864.70 / 862.92) | **2.07×** | 27.5 GiB (`-11.0G`) | `13.00 / 0.5715` | **1.39×** (vs 1,206.4) |
| `8gpu_sp8_graph` | `3.0` | `1024` | 3,293.96 (3,288.08) | **1,914.80** (1,913.87 / 1,909.01) | **1.72×** | 27.7 GiB (`-14.3G`) | `22.29 / 0.9033` | **1.41×** (vs 2,695.8) |
| **`8gpu_sp8_graph`** | `3.0` | `2048` | 10,979.78 (10,953.00) | **9,071.01** (9,068.92 / 9,048.59) | **1.21×** | 28.1 GiB (**`-33.0G`**) | `12.95 / 0.7137` | **1.30×** (vs 11,829.2) |
| `8gpu_sp8_eager` | `1.0` | `512/1024/2048` | 807.4 / 1,735.9 / 5,729.7 | **482.1 / 1,127.7 / 4,772.2** | **1.67 / 1.54 / 1.20×** | 22.3–22.8 GiB (`-3.7G`) | 与 Graph 像素级一致 | 1.27 / 1.20 / 1.25× |
| `8gpu_sp8_eager` | `3.0` | `512/1024/2048` | 1,586.6 / 3,429.2 / 11,361.1 | **938.8 / 2,203.5 / 9,430.5** | **1.69 / 1.56 / 1.20×** | 22.8–22.9 GiB (`-5.1G`) | 与 Graph 像素级一致 | 1.28 / 1.21 / 1.25× |
| **`8gpu_cfg2sp4_graph`** | `3.0` | `512` | 1,522.93 (1,519.59) | **654.71** (652.61 / 651.27) | **2.33×** | 25.3 GiB (`-1.1G`) | **`24.99 / 0.8987`** | **1.40×** (vs 917.2) |
| **`8gpu_cfg2sp4_graph`** | `3.0` | `1024` | 2,740.05 (2,733.57) | **1,881.12** (1,877.55 / 1,875.27) | **1.46×** | 26.0 GiB (`-4.8G`) | `24.08 / 0.9147` | **1.36×** (vs 2,556.5) |
| `8gpu_cfg2sp4_graph` | `3.0` | `2048` | 10,712.97 (10,684.05) | **9,212.53** (9,211.02 / 9,184.04) | **1.16×** | 28.9 GiB (**`-25.7G`**) | `16.98 / 0.8560` | **1.30×** (vs 11,950.6) |
| `8gpu_cfg2sp4_eager` | `3.0` | `512/1024/2048` | 1,195.9 / 2,873.1 / 10,894.5 | **741.3 / 2,116.7 / 9,603.3** | **1.61 / 1.36 / 1.13×** | 23.8–24.5 GiB (`-10.8G`) | 与 Graph 像素级一致 | 1.23 / 1.21 / 1.26× |
| `1gpu_graph` | `1.0` | `512/1024/2048` | 1,400.7 / 5,269.1 / 31,605.0 | **1,368.8 / 5,178.3 / 31,165.5** | `-32 / -91 / -440 ms` | 36.0 / 40.4 / 66.0 GiB | 21.71 / 21.97 / 18.97 dB | 1.45 / 1.51 / 1.35× |
| `1gpu_eager` | `1.0` | `512/1024/2048` | 1,447.8 / 5,411.3 / 31,195.0 | **1,410.8 / 5,282.7 / 30,982.5** | `-37 / -129 / -213 ms` | 34.1 / 36.0 / **48.0 GiB** | 21.95 / 22.13 / **21.06 dB** | 1.41 / 1.48 / **1.36×** |
| `1gpu_graph` | `3.0` | `512/1024/2048` | 2,513.8 / 10,467.4 / 61,634.3 | **2,451.3 / 10,319.4 / 60,632.5** | `-63 / -148 / -1,002 ms` | 66.5 / 70.3 / 77.8 GiB | 12.80 / 23.40 / 14.15 dB | 1.54 / 1.51 / 1.38× |
| `1gpu_eager` | `3.0` | `512/1024/2048` | 2,563.1 / 10,555.9 / 61,656.4 | **2,472.7 / 10,352.7 / 60,569.0** | `-90 / -203 / -1,087 ms` | **48.0 / 48.0 / 51.5 GiB** | 12.80 / 23.40 / 14.15 dB | 1.53 / 1.51 / **1.38×** |

#### B. Rank-0 Kineto 瓶颈拆解（FP8 W6 基线 → W7 优化，单位 `ms`）

| 场景 | GPU Wall (`W6 → W7`) | GPU Busy (`W6 → W7`) | Util | `MCCL_Comm` | `SP_IPC_Comm` | `GEMM` | `Attention_FA` | `RoPE_QKNorm` | `AdaLN_Fused` | `FP8_Quant` | `VAE_Conv` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8G SP8 `512`** | `1004.0 → 512.4` (**-491.5**) | `700.0 → 429.9` | `69.7 → 83.9%` | `265.5 → 0.46` (**-265.0**) | `28.2 → 61.4` | `279.7 → 267.1` (**-12.6**) | `39.8 → 38.1` | *(fused in SP)* | `25.9 → 23.8` | `22.8 → 19.4` | `7.9 → 7.9` |
| **8G SP8 `1024`** | `1780.7 → 1061.1` (**-719.6**) | `1488.3 → 1000.2` | `83.6 → 94.3%` | `512.4 → 0.96` (**-511.4**) | `74.5 → 158.6` | `526.2 → 497.0` (**-29.2**) | `212.5 → 206.6` | *(fused in SP)* | `57.5 → 40.3` (**-17.2**) | `52.1 → 45.4` (**-6.7**) | `18.0 → 17.7` |
| **8G SP8 `2048`** | `5558.6 → 4623.3` (**-935.2**) | `5250.6 → 4539.6` | `94.5 → 98.2%` | `1024.5 → 0.97` (**-1023.6**) | `277.0 → 563.3` | `1575.7 → 1597.5` | `1943.7 → 1996.0` | *(fused in SP)* | `160.8 → 127.7` (**-33.1**) | `177.2 → 162.6` (**-14.5**) | `57.1 → 57.7` |
| **1G CFG1 `1024`** | `5362.7 → 5218.4` (**-144.3**) | `5276.8 → 5142.1` | `98.4 → 98.5%` | `0` | `0` | `3215.9 → 3233.8` | `984.6 → 994.3` | `331.2 → 242.8` (**-88.4**) | `307.6 → 255.2` (**-52.4**) | `330.8 → 307.8` (**-23.0**) | `89.4 → 91.4` |
| **1G CFG1 `2048`** | `31675.7 → 31200.9` (**-474.8**) | `31589.5 → 31122.0` | `99.7 → 99.7%` | `0` | `0` | `12917.2 → 12989.7` | `14633.9 → 14688.1` | `1366.5 → 953.7` (**-412.8**) | `1110.2 → 964.7` (**-145.5**) | `1157.7 → 1123.4` (**-34.2**) | `356.8 → 355.1` |
| **1G CFG3 `1024`** | `10504.7 → 10354.6` (**-150.1**) | `10385.0 → 10241.6` | `98.9 → 98.9%` | `0` | `0` | `6426.4 → 6522.2` | `2003.5 → 2028.8` | `660.3 → 489.5` (**-170.8**) | `567.5 → 497.3` (**-70.2**) | `607.2 → 583.5` (**-23.7**) | `91.9 → 92.7` |

> **关键洞察**：W6 基线在 8-GPU FP8 下因 `(!output_fp8_)` 禁用 `sp_ipc`，导致每步被迫走 MCCL AllToAll（`512/1024/2048` 分别浪费 `265 / 512 / 1,025 ms` 通信 + `10–33 GiB` 显存！）。解锁 SP Direct Push V2 后 `MCCL_Comm` 清零至 `<1 ms`，2048 GPU 利用率高达 **98.2%**；单卡上 `TileT=16` 128-bit RoPE + `T128` AdaLN FP8 + Quant 融合合计在 2048 上消除了 **`-592.5 ms`** 非 GEMM/FA 开销！

---

### 2.3 官方 Case 全链路对照：128核 CPU (AVX-512 BF16) vs GPU BF16 vs GPU FP8

CPU 基准实测环境：`sj9` `2× AMD EPYC 9T34`（128 物理核绑核 `taskset -c 0-127`，`oneDNN v3.7.1 brg_matmul:avx512_core_bf16` 实测 11.1–19.2 TFLOP/s，`aten::_scaled_dot_product_flash_attention_for_cpu`，零 GPU）。全部 GPU 输出图像均与 `sj9` 真实 CPU 输出逐像素计算 PSNR / SSIM / MAE：

| 官方 Case | 平台 / 方案 | 总耗时 | 相对 CPU 加速 | vs CPU PSNR (dB) | vs CPU SSIM | vs CPU MAE | vs 1G BF16 PSNR / SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| **`512×512` `CFG=1.0`** | **128核 CPU AVX-512 BF16** | `111.65 s` *(1.86m; warm 126.1s)* | `1.0×` | Ref (`∞`) | `1.0000` | `0.000` | `24.36 dB / 0.9286` |
| | GPU 1G BF16 (Eager) | `1,986.44 ms` | **56.2×** | `24.36` | `0.9286` | `6.123` | Ref (`∞`) |
| | GPU 8G BF16 (`TP1×SP8`, `te_tp=1`) | **`610.91 ms`** | **182.8×** | `23.36` | `0.9135` | `7.032` | `33.44 dB / 0.9906` |
| | GPU 1G FP8 Opt (Graph) | `1,368.76 ms` | **81.6×** | `19.99` | `0.8482` | `11.370` | `21.71 dB / 0.9016` |
| | **GPU 8G FP8 Opt (`TP1×SP8`, `te_tp=1`)** | **`448.38 ms`** | **249.0×** | `19.41` | `0.8391` | `12.577` | `21.51 dB / 0.9041` |
| **`512×512` `CFG=3.0`** | **128核 CPU AVX-512 BF16** | `200.05 s` *(3.33m)* | `1.0×` | Ref (`∞`) | `1.0000` | `0.000` | `26.72 dB / 0.9751` |
| | GPU 1G BF16 (Eager) | `3,782.24 ms` | **52.9×** | `26.72` | `0.9751` | `2.344` | Ref (`∞`) |
| | **GPU 8G BF16 (`CFG2×SP4`, `te_tp=1`)** | **`914.41 ms`** | **218.8×** | **`32.07`** | **`0.9830`** | **`1.903`** | **`25.96 dB / 0.9712`** |
| | GPU 1G FP8 Opt (Graph) | `2,451.26 ms` | **81.6×** | `12.80`* | `0.5826`* | `23.402` | `12.80 dB / 0.5834`* |
| | **GPU 8G FP8 Opt (`CFG2×SP4`, `te_tp=1`)** | **`647.48 ms`** | **309.0×** | `13.48`* | `0.6799`* | `20.098` | `13.49 dB*` *(vs 1G FP8 `19.27 dB`)* |
| **`1024×1024` `CFG=1.0`** | **128核 CPU AVX-512 BF16** | `753.76 s` *(12.56m)* | `1.0×` | Ref (`∞`) | `1.0000` | `0.000` | `33.27 dB / 0.9764` |
| | GPU 1G BF16 (Eager) | `7,822.28 ms` | **96.4×** | `33.27` | `0.9764` | `1.812` | Ref (`∞`) |
| | **GPU 8G BF16 (`TP1×SP8`, `te_tp=1`)** | **`1,353.56 ms`** | **556.9×** | **`33.19`** | **`0.9761`** | **`1.832`** | **`44.73 dB / 0.9973`** |
| | GPU 1G FP8 Opt (Graph) | `5,178.26 ms` | **145.6×** | `21.58` | `0.8208` | `8.026` | `21.97 dB / 0.8405` |
| | **GPU 8G FP8 Opt (`TP1×SP8`, `te_tp=1`)** | **`987.48 ms` (<1s!)** | **763.3×** | **`21.77`** | **`0.8330`** | **`7.691`** | `22.14 dB / 0.8514` |
| **`1024×1024` `CFG=3.0`** | **128核 CPU AVX-512 BF16** | `1,443.02 s` *(24.05m)* | `1.0×` | Ref (`∞`) | `1.0000` | `0.000` | `24.61 dB / 0.9550` |
| | GPU 1G BF16 (Eager) | `15,618.72 ms` | **92.4×** | `24.61` | `0.9550` | `3.158` | Ref (`∞`) |
| | **GPU 8G BF16 (`CFG2×SP4`, `te_tp=1`)** | **`2,557.74 ms`** | **564.2×** | `24.45` | `0.9490` | `3.377` | **`38.24 dB / 0.9927`** |
| | GPU 8G BF16 (`CFG1×SP8`, `te_tp=1`) | `2,683.35 ms` | `537.8×` | `24.38` | `0.9526` | `3.345` | `31.68 dB / 0.9915` |
| | GPU 1G FP8 Opt (Graph) | `10,319.38 ms` | **139.8×** | `23.97` | `0.9246` | `4.529` | `23.40 dB / 0.9189` |
| | **GPU 8G FP8 Opt (`CFG2×SP4`, `te_tp=1`)** | **`1,889.54 ms`** | **763.7×** | `21.54` | `0.8997` | `5.689` | `22.48 dB / 0.9095` |
| **`2048×2048` `CFG=1.0`** | 128核 CPU AVX-512 BF16 (2步实测推算) | `3,368.85 s` ETA *(56.15m)* | `1.0×` | *(跳过全40步)* | — | — | — |
| | GPU 1G BF16 (Eager) | `41,990.26 ms` | **~80.2×** | — | — | — | Ref (`∞`) |
| | **GPU 8G BF16 (`TP1×SP8`, `te_tp=1`)** | **`5,958.12 ms`** | **~565.4×** | — | — | — | **`33.03 dB / 0.9915`** |
| | GPU 1G FP8 Opt (Eager) | `30,982.47 ms` | **~108.7×** | — | — | — | `21.06 dB / 0.9286` |
| | **GPU 8G FP8 Opt (`TP1×SP8`, `te_tp=1`)** | **`4,588.68 ms`** | **~734.2×** | — | — | — | **`27.25 dB / 0.9739`** |
| **`2048×2048` `CFG=3.0`** | 128核 CPU AVX-512 BF16 (推算) | `~6,670 s` ETA *(~111m)* | `1.0×` | — | — | — | — |
| | GPU 1G BF16 (Eager) | `83,738.25 ms` | **~79.6×** | — | — | — | Ref (`∞`) |
| | **GPU 8G BF16 (`CFG1×SP8`, `te_tp=1`)** | **`11,822.97 ms`** | **~564×** | — | — | — | **`29.85 dB / 0.9911`** |
| | GPU 8G BF16 (`CFG2×SP4`, `te_tp=1`) | `11,944.39 ms` | ~558× | — | — | — | **`29.85 dB / 0.9911`** |
| | GPU 1G FP8 Opt (Eager) | `60,569.04 ms` | **~110×** | — | — | — | `14.15 dB / 0.7502`* |
| | **GPU 8G FP8 Opt (`CFG1×SP8`, `te_tp=1`)** | **`9,079.19 ms`** | **~735×** | — | — | — | `13.50 dB / 0.7216`* |

---

## 3. 核心优化技术与硬件物理天花板总结

1. **SP Direct Push V2 融合通信（实测达 99.4% MTLink 硬件上限）**
   - **原理**：在 `xllm/core/kernels/musa/dit_rope.cu` 与 `transformer_qwen_image_21.h` 中将 QKV + QKNorm + RoPE 与跨卡 P2P 推送融合成单一 `TileT=32` 连续 `8 KiB __stwt` 突发写核，按循环错峰（peer-interleaved）并发打满 7 条 MTLink 链路；并行折叠 Prefix KV 拷贝，通过 `#pragma clang fp reassociate(off)` 保证严格 0-ULP 浮点次序；以 `NO_CFI` 1-CTA / 单 Leader 融合 Barrier 消除重复 L2 `flushInv_byp()` 清空。
   - **硬件标定**：8× X10000 48 MiB 裸双向 All-to-All 物理天花板为 **`344.9 GB/s`（`255.4 us`）**，Wave 6/7 2048 QKV V2 实测 **`341.1 GB/s`（`257.0 us`）**，已逼近 **99.4% 线速上限**。
   - **Wave 7 FP8 全面解锁**：移除 `(!output_fp8_)` 对 `sp_ipc` 的屏蔽并在 `fp8_blocks` 中初始化 TLS pair 状态，使 8-GPU FP8 直接享受 Direct Push V2，`MCCL_Comm` 由 `265–1,025 ms` 归零至 `<1 ms`，同时回收 `10–33 GiB` MCCL 缓冲显存。

2. **MP31 Small-M BF16 & FP8 MUTLASS SQMMA+TME 专用 GEMM（HBM 物理底线实证）**
   - **HBM 屋顶线**：实测 X10000 流式 HBM 读峰值 **`1,556.9 GB/s`**。512×512 (`M=128`) 下 BF16 40 步 1,280 层共读取 **558.3 GB** 权重，纯 HBM 权重读物理底线 **`368.5 ms`**。
   - **BF16 Small-M (`dit_smallm_bf16_gemm.{h,cu}`)**: 针对 `M=128` 下 `muDNN` 仅占 43/60 MP 的算力空洞，定制零权重重排、MUSA Graph 安全的 MP31 SQMMA+TME 核：`512_to_out` (`64×160 SK1`)、`512_mlp_out` (`128×224 SK3` + 严格 FP32 归约，达 83%+ HBM SOL)、`512_to_qkv` (`128×224 SK1`)；`M=512` 默认透传新版 `muDNN` (`XLLM_DIT_SMALLM_M512=0`)。
   - **FP8 Small-M (`dit_fp8_mutlass_gemm.{h,cu}`, `dit_fp8_gemm.cpp`)**: 定制 MP31 SQMMA Rowwise E4M3×E4M3→BF16 核：`M=128` 采用 `NP 128×224 s4 SK1/SK3 (CACHE_NONE)`，`M=256`（`CFG2×SP4 512`）采用 `NP 256×256 s3 SK3 (CACHE_NONE)`；`M>=512` 经冷权重实测 `muDNN` 占优，默认透传 (`XLLM_DIT_FP8_MUTLASS_LARGEM=0`)。两者均由 `DecodeGraph::ensure_stream` 预分配静态 workspace（Graph 捕获安全），CMake 动态探测 MATE/MUTLASS 并保留无 MUTLASS 时的安全 fallback stub。

3. **1-GPU VAE NHWC 花屏根因修复（`autoencoder_kl_qwenimage21.h`）**
   - `vae_size=1` 时 `vae_parallel_split(latent, 1)` 直接返回 `unpack_latents` 的非连续 5D view（`stride(0) == C = 64`），触发 `torch_musa 2.9.0` `.to(ChannelsLast)` 复制缺陷（首层卷积前即产生 `max_diff=11.13`，导致绿白噪块 `7.35 dB`）。
   - 修复：Eager 路径在 `.to(ChannelsLast)` 前加 `.contiguous()`（8-GPU 上零开销 no-op），Graph 路径将 `torch::empty_like(latent)` 改为 `torch::empty(latent.sizes(), latent.options())`。单卡全矩阵恢复至 `58.68 dB / 0.9999 SSIM` vs NCHW 参考。

4. **`CFG2×SP4` 288 MiB Staging 扩容、`HLocStatic=8` 特化与 `need_mccl_sync` 竞态修复**
   - `musa_process_group.h` 仅对 `!is_vae && rank_size <= 4` 将 IPC 缓冲升至 `288 MiB`（`2×(108+36) MiB`，`SP8` 严格保持 `160 MiB` 零改动），`transformer_qwen_image_21.h` 动态计算槽位，`dit_rope.cu` 新增 `dit_sp_attn_out_direct_push_bshd_h8_v2_kernel`（每 token 2 KiB 连续 `__stwt` + 融合 leader barrier）。
   - `pipeline_qwenimage_21.h` 在 `need_mccl_sync` 中补齐 `|| (use_cfg && cfg_size_ > 1)`（因为 `exec_with_cfg` 每步仍在 `caller_stream` 调用 `cfg_group_->allgather` MCCL），根治 `CFG2×SP4 512 Graph` 随机数据竞争并恢复 `PostFlush=0`，额外挽回 `-195 ms`。

5. **FP8 128-bit Elementwise 算子家族优化（`dit_rope.cu`, `dit_fp8.cu`, `dit_adaln_fused.cu`）**
   - **QKV+QKNorm+RoPE V2**（单路 & Batch-CFG `B=2` pair）：`TileT=16` 128-bit `bf16x8_t` 突发读写，提速 **`1.43×`**（`1G 2048` `-412.8 ms`，`1G CFG3 1024` `-170.8 ms`）。
   - **AdaLN-FP8 T128 (`dit_adaln_fused_fp8_t128_kernel`)**：`rows > 256` 特化 128 线程块、scale 提升至寄存器、精确 2-pass 方差，带宽 **`>1,500 GB/s`**，提速 **`1.29–1.46×`**（`1G 2048` `-145.5 ms`，`8G 2048` `-33.1 ms`）。
   - **FP8 Per-Row 量化与 SwiGLU**：`dit_quantize_fp8_per_row<4096, false>` (`T128`/`T64`) 提速 **`1.93–2.03×`**；`<12288, true>` 寄存器提升 + `exp2f` 省 `-14.1 ms`；`dit_bhsd(_pair)_to_fp8_per_row` `T64` 提速 **`1.34–1.50×`**。

6. **Track C1 亚秒级 RefreshGraph 与 NHWC+IPC VAE Graph（Wave 3B–Wave 4B）**
   - `DecodeGraph` + 局部深度 `RefreshGraph`（`1024`: `12F+10R`；`2048`: `5F+12R` / `6F+10R`）在单机 8 卡上将 40 步去噪压至 **`556.5 ms` (`1024`, 30.38 dB)** 与 **`968.2 ms` (`2048`, `<1.0s`!)**；VAE 采用全 NHWC + 零 MCCL 直接 IPC Halo 交换 + GPU uint8 RGBA + 16 线程快速 PNG 编码，将 2048 后处理压至 `~25 ms`。

7. **Wave 8 BF16 精度跃迁（Full-FP32 TE + 半 FP32 残差流 + FP32 Euler Latents）与 `CFG2×SP4` / 单卡全面再提速**
   - **Qwen3-VL Text Encoder 全 FP32 路径（`XLLM_DIT_TE_FP32`，默认 `te_tp >= 4` 自动开启，均可用环境变量覆盖）**：在 `pipeline_qwenimage_21.h`、`flashinfer_attention.cpp`（原生 FP32 Causal GQA Attention，绕过 MUSA FlashAttention 半精度限制）、`rms_norm.cpp`（Full-FP32 RMSNorm）、`activation.cu`（FP32 SwiGLU）与 `state_dict/utils.cpp`（`load_sharded_weight` CPU 端安全 BF16→FP32 转换）中打通非量化 Text Encoder 全链路 IEEE FP32 推理。8 卡 `te_tp=8`（`SP8`）/ `te_tp=4`（`CFG2×SP4`）下每卡 TE 权重仅 2.1 / 4.1 GiB，**峰值显存比 BF16 `te_tp=1` 还省 `5.0–8.7 GiB`**，仅增 `+29–55 ms` 耗时即把 `512 CFG=1.0` 提至 **`31.67 dB`**（`+8.2 dB`）、`1024 CFG=1.0` 提至 **`41.57 dB / 0.9953`**（`MAE 0.831`）、`1024 CFG=3.0` 8G vs 1G 提至 **`39.35 dB / 0.9960`**。
   - **Qwen3-VL Text Encoder 半 FP32 残差流 + FP32 RMSNorm（`XLLM_DIT_TE_FP32_RESIDUAL=1`，单卡/`te_tp < 4` 默认）**：在 `rms_norm.{h,cpp}` / `qwen2_decoder_layer.cpp` / `dit_adaln_fused.cu` 中通过 RAII `ScopedFp32ResidualGuard` 仅对 Text Encoder 启用 FP32 残差累积与 1-pass 精确 `1/sqrtf` RMSNorm（权重与 GEMM 保持 BF16，**+0 MiB 权重显存、0 ms 开销**），彻底消除 Qwen3-VL 异常值通道 BF16 累加漂移。
   - **40 步 Euler FP32 潜变量累积（`XLLM_DIT_FP32_LATENTS=1`）**：在 `dit_adaln_fused.cu`、`dit_rope.cu`、`qwen_image_21_graph.h` 与 `pipeline_qwenimage_21.h` 中将 FP32 潜变量原地累加融合进单个 Euler / CFG-IPC 算子，并完整接入 `DecodeGraph` 静态缓冲（`0.25–4 MiB`，零额外 kernel、零额外同步、Graph 与 Eager 逐字节一致），在 `1024 CFG=1.0` 上将 1G 精度推至 **`39.31 dB / 0.9940`**、8G 推至 **`37.22 dB / 0.9889`**（`T128=0` 时 **`39.01 dB / 0.9936`**）、8G vs 1G 高达 **`41.74 dB / 0.9944`**。
   - **SwiGLU 精确 `expf` + 移出 `-ffast-math`（`XLLM_DIT_SWIGLU_EXACT_EXP=1`）**：在 `CMakeLists.txt` 中将 `dit_adaln_fused.cu` 移出 `-ffast-math`，保证 IEEE 精度且零性能损失。
   - **2-Rank CFG P2P IPC 直传 + 39 步单图 `Full DecodeGraph`（`XLLM_DIT_CFG_IPC=1`）**：为 `cfg_group`（`rank_size=2`）分配仅 `4 MiB`（`2×2 MiB` 乒乓槽）IPC 缓冲，新增 1-CTA `dit_cfg_ipc_combine_euler(_fp32_acc)_bf16` 融合算子，彻底消除每步 MCCL AllGather 与 Host 同步，首次实现 `CFG2×SP4` 全程 39 步单图回放（BF16 与 FP8 双向受益：FP8 `CFG2×SP4` `512/1024` 额外省 `-29.6 / -28.5 ms`！）。
   - **BF16 `M=256` & `M=128 gate_up` MUTLASS SQMMA GEMM + BF16 `T128` AdaLN**：新增 `M=256` 4 组 MP31 SQMMA 核（冷权重 `+9.7%~+30.7%`，`max_diff=0.0000`）与 `M=128 gate_up` 核，配合 BF16 `T128` 预提升 AdaLN，将 `8G BF16 CFG2×SP4 512` 压至 **`835.0 ms`**（`-79.4 ms / +9.5%`）、`1024` 压至 **`2,522.1 ms`**（`-35.6 ms`）、`1G BF16 2048` 省 **`-405 ~ -639 ms`**。

---

## 4. 一键复现命令手册

### 4.0 编译构建（容器内，MUSA 4.3.10 + MP31 + MATE/MUTLASS）

```bash
# 1. 拉取 Wave 8 统一优化分支
git clone -b perf/qwen-image21-musa-wave8-bf16 git@github.com:fay85/xllm-musa.git /workspace/xllm-mt-main
cd /workspace/xllm-mt-main

# 2. 加载 MUSA + TorchMusa + MATE 工具链环境（按机器路径调整）
source /workspace/kineto-4310-2.9.0/activate.sh

# 3. 增量/全量编译 xllm（CMake 自动探测 MATE/MUTLASS 并启用 XLLM_HAS_MUTLASS=1）
#    首次编译可执行 ./_build_cuda_graph_musa.sh，已有 build/musa4310 目录可直接 ninja 编译：
cmake --build build/musa4310 --target xllm -j $(nproc)
ls -lh build/musa4310/xllm/xllm
```

**核心运行时环境变量一览（Wave 8 均已设好最优默认值，通常无需手动指定）**：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `QWEN_IMAGE21_CONDITION_AREA` | `4194304`（建议显式设置） | 支持最大 `2048×2048` 条件分辨率 |
| `XLLM_DIT_TE_FP32` | 自动（`te_tp >= 4` 为 `1`，否则 `0`） | Wave 8：非量化 Qwen3-VL Text Encoder 全 FP32 推理（`te_tp=4/8` 显存更低且 `1024` 达 `41.57 dB`；可显式设 `1`/`0` 覆盖） |
| `XLLM_DIT_TE_FP32_RESIDUAL` | `1` | Wave 8：半 FP32 模式（`te_tp < 4` 默认）下的 TE FP32 残差流 + FP32 RMSNorm（+0 MiB 权重显存） |
| `XLLM_DIT_FP32_LATENTS` | `1` | Wave 8：40 步 Euler FP32 潜变量累积（支持 Eager 与 `DecodeGraph` / CFG IPC） |
| `XLLM_DIT_SWIGLU_EXACT_EXP` | `1` | Wave 8：SwiGLU 精确 IEEE `expf`（`0`=`__expf`，`2`=`exp2f`） |
| `XLLM_DIT_CFG_IPC` | `1` | Wave 8：2-Rank `cfg_group` P2P IPC 直传 + 39 步单图 `Full DecodeGraph` |
| `XLLM_DIT_ADALN_BF16_T128_MIN_ROWS` | `256` | Wave 8：BF16 `T128` 预提升 AdaLN 启用行数阈值（`0` 关闭） |
| `XLLM_DIT_SMALLM_M256` / `M128_GATEUP` | `1` / `1` | Wave 8：`M=256`（`CFG2×SP4 512`）与 `M=128 gate_up` BF16 MUTLASS SQMMA 核 |
| `XLLM_DIT_SP_PUSH_V2` | `1` | 启用 SP Direct Push V2（BF16 & FP8 8-GPU 共享） |
| `XLLM_DIT_SP_PUSH_SYNC` | `fast` | `NO_CFI` 无 L2 全刷融合 Barrier（`safe` 为保守对照） |
| `XLLM_DIT_SMALLM_BF16_GEMM` | `1` | 启用 `M=128` BF16 MUTLASS SQMMA GEMM |
| `XLLM_DIT_SMALLM_SPLITK_FP32` | `1` | 严格 FP32 Split-K 归约（`0` 为 BF16 归约） |
| `XLLM_DIT_SMALLM_M512` | `0` | `M=512` 默认透传新版 `muDNN`（旧 SDK 可设 `1`） |
| `XLLM_DIT_FP8_MUTLASS_GEMM` | `1` | 启用 FP8 MUTLASS Rowwise GEMM 总开关 |
| `XLLM_DIT_FP8_MUTLASS_SMALLM` | `1` | 启用 `M=128/256` FP8 Small-M MUTLASS 核 |
| `XLLM_DIT_FP8_MUTLASS_LARGEM` | `0` | `M>=512` 默认透传 `muDNN`（冷权重实测更快） |
| `XLLM_DIT_ROPE_V2` | `1` | 启用 128-bit `TileT=16` QKV+QKNorm+RoPE V2 |

### 通用客户端请求脚本（适用于全部 7 个 GPU 服务场景）

```bash
# 通用请求脚本：支持 CFG=1.0 与 CFG=3.0，将返回 PNG 保存到指定文件
cat <<'EOF' > /tmp/req_qwen_image21.py
import base64, json, sys, time, urllib.request
from pathlib import Path

port = int(sys.argv[1])
res = int(sys.argv[2])
cfg = float(sys.argv[3])
out_png = Path(sys.argv[4])

inp = {"prompt": 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement'}
if cfg > 1.0:
    inp["negative_prompt"] = "blurry, distorted"

body = {
    "model": "qwen-image21",
    "input": inp,
    "parameters": {
        "size": f"{res}*{res}",
        "num_inference_steps": 40,
        "true_cfg_scale": cfg,
        "seed": "42",
        "output_type": "base64",
    },
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/image/generation",
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=600) as r:
    resp = json.loads(r.read())
dt_ms = (time.monotonic() - t0) * 1000.0
raw = base64.b64decode(resp["output"]["results"][0]["image"], validate=True)
out_png.write_bytes(raw)
print(f"[OK] {res}x{res} cfg={cfg} -> {out_png} ({len(raw)} bytes) in {dt_ms:.2f} ms")
EOF

# 等待服务就绪（curl 健康检查）：
# until curl -sf http://127.0.0.1:29100/v1/models >/dev/null; do sleep 1; done
```

---

### 场景 1：1-GPU BF16（`CFG=1.0` & `CFG=3.0`，Eager 最优）

- 预期热耗时（Wave 8）：`CFG=1.0` **`1,968 / 7,736 / 41,586 ms`**（`1024` vs CPU **`39.31 dB / 0.9940`**）；`CFG=3.0` **`3,746 / 15,527 / 83,099 ms`**

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_BF16=/mnt/nfs_shared/models/Qwen-Image-2.1
export MUSA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304

$BIN --model="$MODEL_BF16" --model_id=qwen-image21 --backend=dit \
  --host=127.0.0.1 --port=29160 \
  --nnodes=1 --node_rank=0 --tp_size=1 --sp_size=1 --cfg_size=1 \
  --vae_size=1 --text_encoder_tp_size=1 --dit_enable_text_encoder=true \
  --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
  --max_body_size=268435456 --enable_graph=false --enable_graph_vmm_pool=false \
  --enable_schedule_overlap=false --max_requests_per_batch=1 \
  --enable_online_profile=false --logtostderr=true &

# 预热 + 正式请求
python3 /tmp/req_qwen_image21.py 29160 1024 1.0 /tmp/1g_bf16_1024_cfg1.png
python3 /tmp/req_qwen_image21.py 29160 1024 3.0 /tmp/1g_bf16_1024_cfg3.png
```

---

### 场景 2：1-GPU FP8（`CFG=1.0` & `CFG=3.0`）

- 预期热耗时（`--enable_graph=true`，`512/1024` 最快）：`CFG=1.0` **`1,369 / 5,178 / 31,165 ms`**；`CFG=3.0` **`2,451 / 10,319 / 60,632 ms`**
- 若主跑 `2048` 或希望显存压至 `<=51.5 GiB`，将 `--enable_graph=true` 改为 **`--enable_graph=false`**（`2048` 更省 `18–26 GiB` 且更快：`30,982 / 60,569 ms`）。

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_FP8=/workspace/qwen-image21-1207/fp8-qualified
export MUSA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304

$BIN --model="$MODEL_FP8" --model_id=qwen-image21 --backend=dit \
  --host=127.0.0.1 --port=29161 \
  --nnodes=1 --node_rank=0 --tp_size=1 --sp_size=1 --cfg_size=1 \
  --vae_size=1 --text_encoder_tp_size=1 --dit_enable_text_encoder=true \
  --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
  --max_body_size=268435456 --enable_graph=true --enable_graph_vmm_pool=false \
  --enable_schedule_overlap=false --max_requests_per_batch=1 \
  --enable_online_profile=false --logtostderr=true &

python3 /tmp/req_qwen_image21.py 29161 1024 1.0 /tmp/1g_fp8_1024_cfg1.png
python3 /tmp/req_qwen_image21.py 29161 1024 3.0 /tmp/1g_fp8_1024_cfg3.png
```

---

### 场景 3：8-GPU BF16 `CFG=1.0`（`TP1×SP8`, `--text_encoder_tp_size=8` 自动全 FP32 TE 最优）

- 预期热耗时与显存（Wave 8，`te_tp=8` 自动开启 Full-FP32 TE）：`512` **`650.0 ms`**（`28.0 GiB`，vs CPU **`31.67 dB / 0.9851`**） | `1024` **`1,392.9 ms`**（`28.5 GiB`，vs CPU **`41.57 dB / 0.9953 / MAE 0.831`**，vs 1G **`41.25 dB / 0.9972`**） | `2048` **`5,988.0 ms`**（`30.4 GiB`）
- 若追求极致低延迟（`-30~40 ms`，显存 `36.7–39.1 GiB`），将 `--text_encoder_tp_size=8` 改为 `1`（自动走半 FP32：`609.8 / 1,357.8 / 5,958.6 ms`）。

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_BF16=/mnt/nfs_shared/models/Qwen-Image-2.1
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304
PORT=29130

for r in 0 1 2 3 4 5 6 7; do
  RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
  $BIN --model="$MODEL_BF16" --model_id=qwen-image21 --backend=dit \
    --host=127.0.0.1 --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
    --nnodes=8 --node_rank="$r" --tp_size=1 --sp_size=8 --cfg_size=1 \
    --vae_size=8 --text_encoder_tp_size=8 --dit_enable_text_encoder=true \
    --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
    --max_body_size=268435456 --enable_graph=false --enable_graph_vmm_pool=false \
    --enable_schedule_overlap=false --max_requests_per_batch=1 \
    --enable_online_profile=false --logtostderr=true > "/tmp/bf16_sp8_r${r}.log" 2>&1 &
done

# 预热 + 测试 512 / 1024 / 2048
for res in 512 1024 2048; do
  python3 /tmp/req_qwen_image21.py $PORT $res 1.0 "/tmp/8g_bf16_sp8_${res}_warm.png"
  python3 /tmp/req_qwen_image21.py $PORT $res 1.0 "/tmp/8g_bf16_sp8_${res}.png"
done
```

---

### 场景 4：8-GPU BF16 `CFG=3.0`（`CFG2×SP4` + `--text_encoder_tp_size=4` 自动全 FP32 TE 最优）

- **`CFG2×SP4`（`te_tp=4` 自动开启 Full-FP32 TE + Full Single-Graph + CFG P2P IPC + M=256 SQMMA）**：`512` **`890.3 ms`**（`33.3 GiB`，vs 1G **`30.42 dB / 0.9881`**） | `1024` **`2,608.4 ms`**（`34.8 GiB`，vs CPU `25.06 dB / 0.9703`，vs 1G **`39.35 dB / 0.9960`**！） | `2048` **`11,946.5 ms`**（`40.4 GiB`，vs 1G **`28.48 dB / 0.9862`**）
- 若追求极致低延迟（显存 `38.3–45.4 GiB`），将 `--text_encoder_tp_size=4` 改为 `1`（自动走半 FP32：`835.0 / 2,522.1 / 11,901.4 ms`，`2048` 复用 `SP8 te_tp=1` 达 **`11,798.5 ms`** / `31.88 dB` vs 1G）。

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_BF16=/mnt/nfs_shared/models/Qwen-Image-2.1
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304
PORT=29100

for r in 0 1 2 3 4 5 6 7; do
  RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
  $BIN --model="$MODEL_BF16" --model_id=qwen-image21 --backend=dit \
    --host=127.0.0.1 --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
    --nnodes=8 --node_rank="$r" --tp_size=1 --sp_size=4 --cfg_size=2 \
    --vae_size=8 --text_encoder_tp_size=4 --dit_enable_text_encoder=true \
    --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
    --max_body_size=268435456 --enable_graph=true --enable_graph_vmm_pool=false \
    --enable_schedule_overlap=false --max_requests_per_batch=1 \
    --enable_online_profile=false --logtostderr=true > "/tmp/bf16_cfg2sp4_r${r}.log" 2>&1 &
done

for res in 512 1024 2048; do
  python3 /tmp/req_qwen_image21.py $PORT $res 3.0 "/tmp/8g_bf16_cfg2sp4_${res}_warm.png"
  python3 /tmp/req_qwen_image21.py $PORT $res 3.0 "/tmp/8g_bf16_cfg2sp4_${res}.png"
done
```

---

### 场景 5：8-GPU FP8 `CFG=1.0`（`TP1×SP8` Graph, `te_tp=1` — 40/40 满步 `1024` 亚秒级 **`987.5 ms`**！）

- 预期热耗时：`512` **`448.4 ms`** | `1024` **`987.5 ms`**（srv `981.5 ms`，`763.3×` vs CPU） | `2048` **`4,588.7 ms`**（vs 1G BF16 **`27.25 dB / 0.9739`**，显存 `40.7 GiB`）

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_FP8=/workspace/qwen-image21-1207/fp8-qualified
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304
PORT=29200

for r in 0 1 2 3 4 5 6 7; do
  RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
  $BIN --model="$MODEL_FP8" --model_id=qwen-image21 --backend=dit \
    --host=127.0.0.1 --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
    --nnodes=8 --node_rank="$r" --tp_size=1 --sp_size=8 --cfg_size=1 \
    --vae_size=8 --text_encoder_tp_size=1 --dit_enable_text_encoder=true \
    --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
    --max_body_size=268435456 --enable_graph=true --enable_graph_vmm_pool=false \
    --enable_schedule_overlap=false --max_requests_per_batch=1 \
    --enable_online_profile=false --logtostderr=true > "/tmp/fp8_sp8_r${r}.log" 2>&1 &
done

for res in 512 1024 2048; do
  python3 /tmp/req_qwen_image21.py $PORT $res 1.0 "/tmp/8g_fp8_sp8_${res}_warm.png"
  python3 /tmp/req_qwen_image21.py $PORT $res 1.0 "/tmp/8g_fp8_sp8_${res}.png"
done
```

---

### 场景 6：8-GPU FP8 `CFG=3.0`（`te_tp=1`：`512/1024` 用 `CFG2×SP4`，`2048` 用 `CFG1×SP8`）

- **`CFG2×SP4`（512/1024 最优，Wave 8 Full Single-Graph + CFG P2P IPC）**：`512` **`617.9 ms`**（`2.46×` vs W6） | `1024` **`1,861.1 ms`**（`775.4×` vs CPU，vs CPU `22.22 dB / 0.9083`） | `2048` `9,210.9 ms`
- **`CFG1×SP8`（2048 最优）**：直接向场景 5 端口 `29200` 发送 `cfg=3.0` 请求，`2048` **`9,079.2 ms`**（`40.7 GiB`）。

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_FP8=/workspace/qwen-image21-1207/fp8-qualified
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304
PORT=29210

for r in 0 1 2 3 4 5 6 7; do
  RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
  $BIN --model="$MODEL_FP8" --model_id=qwen-image21 --backend=dit \
    --host=127.0.0.1 --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
    --nnodes=8 --node_rank="$r" --tp_size=1 --sp_size=4 --cfg_size=2 \
    --vae_size=8 --text_encoder_tp_size=1 --dit_enable_text_encoder=true \
    --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
    --max_body_size=268435456 --enable_graph=true --enable_graph_vmm_pool=false \
    --enable_schedule_overlap=false --max_requests_per_batch=1 \
    --enable_online_profile=false --logtostderr=true > "/tmp/fp8_cfg2sp4_r${r}.log" 2>&1 &
done

python3 /tmp/req_qwen_image21.py $PORT 512  3.0 /tmp/8g_fp8_cfg2sp4_512.png
python3 /tmp/req_qwen_image21.py $PORT 1024 3.0 /tmp/8g_fp8_cfg2sp4_1024.png
# 2048 CFG=3.0 最优（直接复用场景 5 的 SP8 服务）：
python3 /tmp/req_qwen_image21.py 29200 2048 3.0 /tmp/8g_fp8_sp8_2048_cfg3.png
```

---

### 场景 7：8-GPU BF16 Track C1 亚秒级 RefreshGraph（`1024: 556.5 ms` / `2048: 968.2 ms`）

- 同一套服务同时支持 `1024`（`12F+10R`，`30.38 dB`）与 `2048` 严格 `<1.0s`（`5F+12R`，`18.04 dB`）；若追求 `2048` 博物馆级画质（`1.11s`, `19.39 dB`），将 `2048` anchors/refresh 替换为 `2048:0,1,2,3,9,25` 与 `2048:5,6,12,15,18,21,29,33,36,38`。

```bash
source /workspace/kineto-4310-2.9.0/activate.sh
export BIN=/workspace/xllm-mt-main/build/musa4310/xllm/xllm
export MODEL_BF16=/mnt/nfs_shared/models/Qwen-Image-2.1
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 QWEN_IMAGE21_CONDITION_AREA=4194304

# Track C1 Sigma-Space RefreshGraph 参数（双分辨率统一亚秒级）
export QWEN_IMAGE21_TS_SPACE=sigma
export QWEN_IMAGE21_TS_ORDER=1
export QWEN_IMAGE21_TS_C1_SCALE="1024:1.0;2048:0.95"
export QWEN_IMAGE21_TS_MAX_RATIO=3.0
export QWEN_IMAGE21_TS_ANCHORS="1024:0,1,2,3,5,7,11,15,20,25,31,37;2048:0,1,2,3,18"
export QWEN_IMAGE21_TS_REFRESH_STEPS="1024:9,13,17,22,27,29,33,35,38,39;2048:5,6,8,10,13,15,21,24,27,31,35,38"
export QWEN_IMAGE21_TS_REFRESH_RANGE="1024:3,28;2048:0,30"
export QWEN_IMAGE21_TS_MID_ORDER="1024:1;2048:0"
PORT=29300

for r in 0 1 2 3 4 5 6 7; do
  RPORT=$([ "$r" -eq 0 ] && echo "$PORT" || echo $((PORT + 50 + r)))
  $BIN --model="$MODEL_BF16" --model_id=qwen-image21 --backend=dit \
    --host=127.0.0.1 --port="$RPORT" --master_node_addr="127.0.0.1:$((PORT + 100))" \
    --nnodes=8 --node_rank="$r" --tp_size=1 --sp_size=8 --cfg_size=1 \
    --vae_size=8 --text_encoder_tp_size=1 --dit_enable_text_encoder=true \
    --dit_vae_dtype=bfloat16 --dit_vae_image_size=4194304 --dit_cache_policy=None \
    --max_body_size=268435456 --enable_graph=true --enable_graph_vmm_pool=false \
    --enable_schedule_overlap=false --max_requests_per_batch=1 \
    --enable_online_profile=false --logtostderr=true > "/tmp/bf16_c1_r${r}.log" 2>&1 &
done

python3 /tmp/req_qwen_image21.py $PORT 1024 1.0 /tmp/8g_bf16_c1_1024.png
python3 /tmp/req_qwen_image21.py $PORT 2048 1.0 /tmp/8g_bf16_c1_2048.png
```

---

### 场景 8：128 核 CPU AVX-512 BF16 Diffusers 参考对照脚本（纯 CPU，零 GPU）

```bash
# 在支持 avx512_bf16 的 CPU 节点上执行（不挂载任何 GPU 设备）
export CUDA_VISIBLE_DEVICES="" MUSA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=128 MKL_NUM_THREADS=128
export OMP_PROC_BIND=close OMP_PLACES=cores

taskset -c 0-127 python3 - <<'PY'
import time, torch
from diffusers import QwenImage21Pipeline

torch.set_num_threads(128)
pipe = QwenImage21Pipeline.from_pretrained(
    "/data/nfs_shared/models/Qwen-Image-2.1",
    torch_dtype=torch.bfloat16,
)
pipe.to("cpu")

prompt = 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement'
for res, cfg, neg in [
    (512,  1.0, None),
    (512,  3.0, "blurry, distorted"),
    (1024, 1.0, None),
    (1024, 3.0, "blurry, distorted"),
]:
    gen = torch.Generator(device="cpu").manual_seed(42)
    t0 = time.monotonic()
    img = pipe(
        prompt=prompt,
        negative_prompt=neg,
        width=res, height=res,
        num_inference_steps=40,
        true_cfg_scale=cfg,
        generator=gen,
    ).images[0]
    dt = time.monotonic() - t0
    out = f"cpu_{res}_cfg{int(cfg)}.png"
    img.save(out)
    print(f"[CPU AVX-512 BF16] {res}x{res} cfg={cfg} -> {out} in {dt:.2f}s")
PY
```

---

## 5. 可视化展示页与延伸参考

- **官方 Case CPU vs GPU BF16 (Wave 8) vs GPU FP8 可视化对比页**：`http://10.20.34.28:8888/qwen-image-2.1/wave7_official_cpu_bf16_fp8_showcase.html`（已同步升级至 Wave 8 实测与出图，亦提供独立归档 `wave8_bf16_prec_perf_showcase.html`）
- **相关历史波次报告**：
  - Wave 4（8-GPU NHWC+IPC VAE & Track C1 亚秒级）：`http://10.20.34.28:8888/qwen-image-2.1/wave4_8gpu_gallery.html`
  - Wave 5（DiT TP8 vs 混合 TP×SP vs SP8 深度评测）：`http://10.20.34.28:8888/qwen-image-2.1/wave5_tp_vs_sp_report.html`
  - Wave 6（SP8 Direct Push V2 + Small-M BF16 MUTLASS GEMM）：`http://10.20.34.28:8888/qwen-image-2.1/wave6_sp_push_smallm_report.html`
