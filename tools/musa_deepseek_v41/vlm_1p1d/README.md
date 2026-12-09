# DeepSeek-V4.1-Flash VLM 1P1D (16× MT S5000) Optimization & Reproduction

This directory contains the 1P1D (8-card Prefill + 8-card Decode + Control Plane) launch scripts, high-concurrency benchmark client, and verified configurations built on top of `perf/dsv41-vlm-wave9-checkpoint-20261207` (`efcdda84`).

## Highlights

### Engine Optimizations (`xllm_1p1d_v9` -> `xllm_1p1d_v15`, env-gated, 100% lossless BF16 greedy)
- **1-Pass Custom AR + mHC (`custom_all_reduce.cuh`, `musa_custom_all_reduce.cpp`)**:
  - `w9l<128>` upgraded with SMEM `s_red[80]` all-128T Stage-1 P2P broadcast.
  - `w9q<256>` (`__launch_bounds__(256, 2)`) unlocked to `M<=120` via `XLLM_DSV41_W9Q_1PASS_256_MAX_M`.
  - Deadlock-free 1-pass Push2S AR+mHC & W4A8 combine+AR+mHC unlocked up to `M<=256` (`grid = min(M, 120)`), with outer `M <= 128` guards lifted via `XLLM_DSV41_W9M_1PASS_MAX_M` (keeping `w9g` `psq20` fallbacks guarded at `M <= 128`).
  - Lifted the 2 MiB `slot_limit` cap in `musa_allreduce_mhc_custom` and `musa_w4a8_combine_ar_mhc_custom` to `max_size_bytes_ / 8` when `XLLM_DSV41_W10_MAX_M > 128` (eliminating `M >= 205` fallback at `B >= 52, Q = 4`, paired with `XLLM_MUSA_CUSTOM_AR_MAX_BYTES=67108864`).
- **Complete High-Batch Decode Scaling up to `B<=64`, `M<=256` (`v10`–`v15`)**:
  - Unlocked DP1 DecodeGraph & DraftGraph precapture and runtime fast-path guards (`requests <= 64`, `M <= 256`) across `deepseek_v41_native.h`, `deepseek_v41_dspark_native.h` (including `do_w10d_1pass_lin`), `dspark_worker_impl.cpp`, `draft_model.h`, `engram_injection.h`, `hyper_connection.h`, `attention.h`, `indexer.h`, `moe.h` (`eff_w4_ar_max_m`, `eff_ep_ar_max_m`, paired with `XLLM_DSV41_PREFILL_DIRECT_BF16_MAX_ROWS=256`), `feed_forward.h` (`fused_mate_gate_vbias`), `gather_bits.h` (IPC AllGather), `deepseek_v41_gate_topk.cu` (`v41_gate_merge_six_kernel` / `v41_gate_block_kernel`), and `v13_musa_kernels.cu` (batched Engram hash + `w5x_mhc_1k_slot.done_cnt[32]`).
  - Lifted `W10B_RAGGED_{GU,DN}_16_SM_MULT=2` (120 blocks) row cap from `2048 -> 4096` in `deepseek_v41_w4a8_gemm.cpp` when `XLLM_DSV41_W10_MAX_M > 128`.
  - Env-gated tile-aligned even-`Q` adaptive speculation via `XLLM_DSV41_W10_MAX_M` (default `128`, set `256`) and `XLLM_DSV41_W10_K_B{20,32,64}` (`Q=6` for `B<=16`, `Q=4` for `B=24..64`, hitting `M=256 = 2 × BM=128` while avoiding odd-`Q` `2^B` pair-pool parity explosion in `decode_graph.h`).
- **Full-Attn & MoE Decode Fast Paths**:
  - `Q=6`/`Q=4` Adaptive Tree-2B / Linear + Ragged W4A8 MoE (`w10b_ragged_gu_swiglu_16x128_s5_live.so` + `w10b_ragged_dn_16x256_sB4A2_live.so`, `SM_MULT=2`).
  - 14-arg SQMMA `N1+N2` (`N2_MIN_Q=2`), `W9Y_SMEM1024_SELECT`, `W10B_FUSED_TOPK_U16_AG`, `W9Y_FUSED_PUB_SCATTER`, `W9Z_FUSED_PAIR_POOL_PUB`, `W9Y_FAST_IDX_HW=1`, `W9Y_DRAFT_LMHEAD_PAD16_ALL=1`.
  - Lossless BF16 greedy verification (`W6M_HW_FP8_ATTN=0`, `W9V_W8A16_SQMMA=0`, `W9Q/W9S/W9T_SQMMA=0`), zero cross-request suffix cache (`max_cached_requests=0`).
- **84-Graph Max-KV Decode & Hybrid SHM Prefill**:
  - `DECODE_MAX_TOKENS=2048` reclaims 240 unused SWA `burst_blocks` (`~1.35 GB` VRAM); setting `W6C_CACHE_BF16_MAX_MB=64` on Decode and trimming precaptured graphs from `102 -> 84` (`14` buckets × `6` caps `512..41216`, disabling `B<=2`-only Q10 suffix-skip-draft via `W8W_PRECAPTURE_Q10_BUCKETS=""`, `W9K_SKIP_DRAFT_K9_MAX_B=0`, `W8X_SUFFIX_UPGRADE_K9=0`, `W8N_DYNAMIC_K_MAX=5` and dropping unused `B=20`) reclaims another `~1.0 GB`, unlocking `MAX_MEM_UTIL=0.822` (`~23,258` Decode KV blocks) with **0 OOM, 0 mid-run dynamic captures, and `0.0ms` Router credit waits through `C=64`**.
  - Rock-solid single-stream SHM Prefill (`xllm_1p1d_v6`, `ENABLE_SHM=true`, `W8P_PACKED_LATE_PART=1`, `W9P_BATCHED_LATE_SWA=0`, `DISABLE_ALL_CUSTOM_COLL=1`, `MAX_MEM_UTIL=0.85` -> `11,097` KV blocks, `W6C_CACHE_BF16_MAX_MB=5400`, `PREFILL_CHUNK=32768`, `W7B_PACKED_MAX_TOKENS=16384`, `MAX_SEQS_PER_BATCH=5`).

## Verified Benchmark Results (`cases_real.jsonl`, 60s/tier)

All verified runs passed `QA_STRICT: OK=True DET=True REF=True MATH='391'`, 100% bit-exact `QA_Q1`, `ALIVE_RANKS: prefill=8 decode=8`, `Mid-run dynamic DecodeGraph captures: 0`, and `err=0`.

### Profile 1: Strict Low-Latency SLA (`C=1~16` TTFT < 800ms & TPOT < 15.0ms — `launch_v28b_final.py`)
- Nodes: `sj4` (8P, `5.3.0-server`) + `sj3` (8D, `5.3.0-server`).
- Config: `xllm_1p1d_v6` Prefill (`MAX_SEQS_PER_BATCH=3`) + `xllm_1p1d_v9` Decode + `FLOW_MAX_DISPATCHED=13`.
- Verified: `1,064/1,064` real requests + `522/522` simple requests, `err=0`.

| Workers | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS | OK / Total |
|---:|---:|---:|---:|---:|---:|
| 1 | 197.0 | 410.9 | 9.2 | 0.90 | 54 / 54 |
| 2 | 196.4 | 330.8 | 9.0 | 1.76 | 106 / 106 |
| 4 | 207.5 | 409.1 | 10.5 | 3.06 | 186 / 186 |
| 8 | 254.4 | 495.8 | 14.0 | 4.76 | 291 / 291 |
| 16 | **746.8** | 1186.5 | **14.9** | **6.85** | 427 / 427 |

### Profile 2: Peak Cluster RPS on Dual `5.3.0-server` (`launch_v36_peak_rps_60s.py`)
- Nodes: `sj4` (8P, `5.3.0-server`) + `sj3` (8D, `5.3.0-server`).
- Config: `xllm_1p1d_v6` Hybrid Prefill (`MAX_SEQS=5`, `MAX_MEM_UTIL=0.85`) + `xllm_1p1d_v12` Max-KV Decode (`DECODE_MAX_SEQS=56`, `DECODE_MAX_TOKENS=2048`, `MAX_MEM_UTIL=0.807` -> `20,667` KV blocks, `Q=6(B<=20)/Q=4(B=24..56)`) + `FLOW_MAX_DISPATCHED=80`, `MAX_GRANT_UNITS=262144`.
- Verified: **`3,630/3,630` requests (`err=0`)**, `0` mid-run dynamic captures, `0.0ms` Router credit wait.

| Benchmark Client & Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS | Cache Hit | OK / Total | vs Wave 9P4 (`4.25 RPS`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official `bench.py` (`C=16`, 60s) | **388.8** | 678.7 | **16.2** | **7.81** | 93.28% | 481 / 481 | **1.84×** |
| `bench_high_c.py` (`C=32`, 60s) | 493.8 | 1080.3 | 21.4 | **11.50** | 92.38% | 718 / 718 | **2.71×** |
| `bench_high_c.py` (`C=48`, 60s) | 790.0 | 2485.8 | 27.5 | **12.41** | 91.82% | 780 / 780 | **2.92×** |
| `bench_high_c.py` (`C=52`, 60s) | 1260.5 | 2202.6 | 27.2 | **12.62** | 91.28% | 801 / 801 | **2.97×** |
| `bench_high_c.py` (`C=56`, 60s, **Peak**) | **923.9** | 2134.3 | **30.1** | **13.50** | 92.17% | 850 / 850 | **3.18×** |

### Profile 3: Max-RPS `xllm_1p1d_v15` (`B<=64 / M<=256` + 84-Graph Max-KV — `launch_v49_v15_84g_maxkv_60s.py`)
- Nodes: `sj4` (8P, `5.3.0-server`) + `sj1` (8D, `3.3.10-server`; note: `sj3` was occupied during `v15` verification, and `3.3.10-server` carries ~`+20.4%` flat Decode step overhead vs `5.3.0-server`). Change `--decode-host sj3` to run directly on dual `5.3.0-server`.
- Config: `xllm_1p1d_v6` Prefill (`MAX_SEQS=5`, `MAX_MEM_UTIL=0.85`, `W6C=5400`) + `xllm_1p1d_v15` Decode (all 5 `M<=256` unlocks + `W10B_RAGGED SM_MULT=2` + `DECODE_MAX_SEQS=64`, `DECODE_MAX_TOKENS=2048`, `MAX_MEM_UTIL=0.822` -> `~23,258` KV blocks, `84` precaptured graphs, `Q=6(B<=16)/Q=4(B=24..64)`) + `FLOW_MAX_DISPATCHED=128`, `GRANT_CONC_UNITS=128`, `MAX_GRANT_UNITS=1048576`.
- Verified: **`4,039/4,039` requests (`err=0`)**, `QA_STRICT: OK=True DET=True DET_WARM=True REF=True MATH='391'`, `0` mid-run dynamic captures, **`0.0ms` Router credit wait (`q=0`) through `C=64`**.
- Apples-to-apples gain vs `v39a` (`xllm_1p1d_v14`, `B<=56`, `20.6k` KV) on the exact same `sj4 + sj1` hardware:

| Benchmark Client & Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS (`v49`) | `v39a` RPS | Gain vs `v39a` | Cache Hit | OK / Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official `bench.py` (`C=16`, 60s) | **373.7** | 728.1 | 20.0 | **6.52** | 6.53 | `-0.2%` | 93.28% | 405 / 405 |
| `bench_high_c.py` (`C=32`, 60s) | 429.2 | 883.8 | 26.3 | **10.05** | 8.83 | **`+13.8%`** | 92.59% | 626 / 626 |
| `bench_high_c.py` (`C=48`, 60s) | 511.5 | 1448.9 | 35.2 | **11.26** | 10.94 | **`+2.9%`** | 92.26% | 709 / 709 |
| `bench_high_c.py` (`C=56`, 60s) | 1058.7 | 2463.6 | 35.3 | **11.52** | 11.48 | `+0.3%` | 90.86% | 739 / 739 |
| `bench_high_c.py` (`C=60`, 60s) | 1140.2 | 2342.1 | 36.2 | **12.06** | — | **`+5.1%` vs peak** | 91.10% | 774 / 774 |
| `bench_high_c.py` (`C=64`, 60s, **Peak**) | 1212.3 | 2717.1 | 37.1 | **12.27** (`13.1` 30s steady) | — | **`+6.9%` vs peak** | 91.28% | 786 / 786 |

## Files
- `start_control.sh`: Launches `etcd`, `xllm_master_serving` COORDINATOR, and ROUTER.
- `start_prefill.sh`: Launches 8-rank PD Prefill (`TP8/EP8`, Mooncake PULL).
- `start_decode.sh`: Launches 8-rank PD Decode (`TP8/EP8`, Mooncake PULL, Full Decode/Draft Graph).
- `bench_high_c.py`: High-concurrency (`C>16`) benchmark client importing official `bench.py` (`cases_real.jsonl`, identical payload/images/stream/tools).
- `launch_v28b_final.py`: Verified C=1~16 SLA-passing configuration (`746.8ms / 14.9ms / 6.85 RPS`).
- `launch_v36_peak_rps_60s.py`: Verified Peak-RPS configuration on dual `5.3.0-server` (`7.81 RPS` at official `C=16`, `13.50 RPS` at `C=56`).
- `launch_v49_v15_84g_maxkv_60s.py`: Verified `xllm_1p1d_v15` `B<=64 / M<=256` + 84-graph `23,258`-KV-block Max-RPS configuration (`+13.8%` at `C=32`, `+6.9%` peak at `C=64` on `sj4+sj1`, `4,039/4,039 ok, err=0`).
