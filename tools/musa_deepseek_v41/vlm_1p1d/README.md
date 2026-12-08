# DeepSeek-V4.1-Flash VLM 1P1D (16× MT S5000) Optimization & Reproduction

This directory contains the 1P1D (8-card Prefill + 8-card Decode + Control Plane) launch scripts, high-concurrency benchmark client, and verified configurations built on top of `perf/dsv41-vlm-wave9-checkpoint-20261207` (`efcdda84`).

## Highlights

### Engine Optimizations (`xllm_1p1d_v9` -> `xllm_1p1d_v12`, env-gated, 100% lossless BF16 greedy)
- **1-Pass Custom AR + mHC (`custom_all_reduce.cuh`)**:
  - `w9l<128>` upgraded with SMEM `s_red[80]` all-128T Stage-1 P2P broadcast.
  - `w9q<256>` (`__launch_bounds__(256, 2)`) unlocked to `M<=120` via `XLLM_DSV41_W9Q_1PASS_256_MAX_M`.
  - Deadlock-free 1-pass Push2S AR+mHC unlocked up to `M<=256` with `grid = min(M, 120)` (2 blocks/SM × 60 SMs).
- **High-Batch Decode Scaling up to `B<=64`, `M<=256` (`v10`–`v12`)**:
  - Unlocked DP1 DecodeGraph & DraftGraph precapture and runtime fast-path guards (`requests <= 64`, `M <= 256`) across `deepseek_v41_native.h`, `deepseek_v41_dspark_native.h`, `dspark_worker_impl.cpp`, `draft_model.h`, `engram_injection.h`, `hyper_connection.h`, `attention.h`, `indexer.h`, and batched Engram hash (`v13_musa_kernels.cu`).
  - Env-gated adaptive speculation `XLLM_DSV41_W10_MAX_M` (default `128`, set `256`) and `XLLM_DSV41_W10_K_B{20,32,64}` (`Q=6` for `B<=20`, `Q=4` for `B=24..56/64`), eliminating both mid-run dynamic captures (`0`) and the `Q=2` TPOT cliff.
- **Full-Attn & MoE Decode Fast Paths**:
  - `Q=6`/`Q=4` Adaptive Tree-2B / Linear + Ragged W4A8 MoE (`w10b_ragged_gu_swiglu_16x128_s5_live.so` + `w10b_ragged_dn_16x256_sB4A2_live.so`, `SM_MULT=2`).
  - 14-arg SQMMA `N1+N2` (`N2_MIN_Q=2`), `W9Y_SMEM1024_SELECT`, `W10B_FUSED_TOPK_U16_AG`, `W9Y_FUSED_PUB_SCATTER`, `W9Z_FUSED_PAIR_POOL_PUB`, `W9Y_FAST_IDX_HW=1`.
  - Lossless BF16 greedy verification (`W6M_HW_FP8_ATTN=0`, `W9V_W8A16_SQMMA=0`), zero cross-request suffix cache (`max_cached_requests=0`).
- **Max-KV Decode & Hybrid SHM Prefill**:
  - Setting `DECODE_MAX_TOKENS=2048` on PD Decode reclaims 240 unused SWA `burst_blocks` (`~1.35 GB` VRAM), raising Decode KV capacity from `17,763 -> 20,667` blocks at `MAX_MEM_UTIL=0.807` (`~57+` concurrent requests with `0ms` Router credit waits and all 6 DecodeGraph caps `512..41216` precaptured -> `0` mid-run captures).
  - Rock-solid single-stream SHM Prefill (`xllm_1p1d_v6`, `ENABLE_SHM=true`, `W8P_PACKED_LATE_PART=1`, `W9P_BATCHED_LATE_SWA=0`, `DISABLE_ALL_CUSTOM_COLL=1`, `MAX_MEM_UTIL=0.85` -> `11,097` KV blocks, `PREFILL_CHUNK=32768`, `W7B_PACKED_MAX_TOKENS=16384`, `MAX_SEQS_PER_BATCH=5`).

## Verified Benchmark Results (`cases_real.jsonl`, 60s/tier, 16× MT S5000 = `sj4` 8P + `sj3` 8D)

All verified runs passed `QA_STRICT: OK=True DET=True REF=True MATH='391'`, 100% bit-exact `QA_Q1`, `ALIVE_RANKS: prefill=8 decode=8`, `Mid-run dynamic DecodeGraph captures: 0`, and `err=0`.

### Profile 1: Strict Low-Latency SLA (`C=1~16` TTFT < 800ms & TPOT < 15.0ms — `launch_v28b_final.py`)
- Config: `xllm_1p1d_v6` Prefill (`MAX_SEQS_PER_BATCH=3`) + `xllm_1p1d_v9` Decode + `FLOW_MAX_DISPATCHED=13`.
- Verified: `1,064/1,064` real requests + `522/522` simple requests, `err=0`.

| Workers | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS | OK / Total |
|---:|---:|---:|---:|---:|---:|
| 1 | 197.0 | 410.9 | 9.2 | 0.90 | 54 / 54 |
| 2 | 196.4 | 330.8 | 9.0 | 1.76 | 106 / 106 |
| 4 | 207.5 | 409.1 | 10.5 | 3.06 | 186 / 186 |
| 8 | 254.4 | 495.8 | 14.0 | 4.76 | 291 / 291 |
| 16 | **746.8** | 1186.5 | **14.9** | **6.85** | 427 / 427 |

### Profile 2: Peak Cluster RPS (`launch_v36_peak_rps_60s.py`)
- Config: `xllm_1p1d_v6` Hybrid Prefill (`MAX_SEQS=5`, `PREFILL_CHUNK=32768`, `W7B_PACKED_MAX_TOKENS=16384`, `MAX_MEM_UTIL=0.85`) + `xllm_1p1d_v12` Max-KV Decode (`DECODE_MAX_SEQS=56`, `DECODE_MAX_TOKENS=2048`, `MAX_MEM_UTIL=0.807` -> `20,667` KV blocks, `Q=6(B<=20)/Q=4(B=24..56)`) + `FLOW_MAX_DISPATCHED=80`, `MAX_GRANT_UNITS=262144`.
- Verified: **`3,630/3,630` requests (`err=0`)**, `0` mid-run dynamic captures, `0.0ms` Router credit wait.

| Benchmark Client & Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS | Cache Hit | OK / Total | vs Wave 9P4 (`4.25 RPS`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official `bench.py` (`C=16`, 60s) | **388.8** | 678.7 | **16.2** | **7.81** | 93.28% | 481 / 481 | **1.84×** |
| `bench_high_c.py` (`C=32`, 60s) | 493.8 | 1080.3 | 21.4 | **11.50** | 92.38% | 718 / 718 | **2.71×** |
| `bench_high_c.py` (`C=48`, 60s) | 790.0 | 2485.8 | 27.5 | **12.41** | 91.82% | 780 / 780 | **2.92×** |
| `bench_high_c.py` (`C=52`, 60s) | 1260.5 | 2202.6 | 27.2 | **12.62** | 91.28% | 801 / 801 | **2.97×** |
| `bench_high_c.py` (`C=56`, 60s, **Peak**) | **923.9** | 2134.3 | **30.1** | **13.50** | 92.17% | 850 / 850 | **3.18×** |

## Files
- `start_control.sh`: Launches `etcd`, `xllm_master_serving` COORDINATOR, and ROUTER.
- `start_prefill.sh`: Launches 8-rank PD Prefill (`TP8/EP8`, Mooncake PULL).
- `start_decode.sh`: Launches 8-rank PD Decode (`TP8/EP8`, Mooncake PULL, Full Decode/Draft Graph).
- `bench_high_c.py`: High-concurrency (`C>16`) benchmark client importing official `bench.py` (`cases_real.jsonl`, identical payload/images/stream/tools).
- `launch_v28b_final.py`: Verified C=1~16 SLA-passing configuration (`746.8ms / 14.9ms / 6.85 RPS`).
- `launch_v36_peak_rps_60s.py`: Verified Peak-RPS configuration (`7.81 RPS` at official `C=16`, `13.50 RPS` at `C=56`).
