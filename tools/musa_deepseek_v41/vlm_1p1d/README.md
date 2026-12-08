# DeepSeek-V4.1-Flash VLM 1P1D (16× MT S5000) Optimization & Reproduction

This directory contains the 1P1D (8-card Prefill + 8-card Decode + Control Plane) launch scripts and verified configurations built on top of `perf/dsv41-vlm-wave9-checkpoint-20261207` (`efcdda84`).

## Highlights
- **Decode (`xllm_1p1d_v9`)**:
  - `Q=6` (`W8R_Q8_MIN_B=99`) Adaptive Tree-2B / Linear-5 + Ragged W4A8 MoE (`w10b_ragged_gu_swiglu_16x128_s5_live.so` + `w10b_ragged_dn_16x256_sB4A2_live.so`, `SM_MULT=2`).
  - Upgraded 1-Pass Custom AR + mHC (`custom_all_reduce.cuh`): `w9q<256>` (`__launch_bounds__(256, 2)`, unlocked to `M<=120` via `XLLM_DSV41_W9Q_1PASS_256_MAX_M`) and `w9l<128>` upgraded with SMEM `s_red[80]` all-128-thread Stage-1 P2P broadcast.
  - Full-Attn 10-layer optimizations: 14-arg SQMMA `N1+N2` (`N2_MIN_Q=2`), `W9Y_SMEM1024_SELECT`, `W10B_FUSED_TOPK_U16_AG`, `W9Y_FUSED_PUB_SCATTER`, `W9Z_FUSED_PAIR_POOL_PUB`, `W9Y_FAST_IDX_HW=1`.
  - Lossless BF16 greedy verification (`W6M_HW_FP8_ATTN=0`, `W9V_W8A16_SQMMA=0`), zero cross-request suffix cache (`max_cached_requests=0`).
- **Prefill (`xllm_1p1d_v6`)**:
  - Rock-solid single-stream SHM Prefill (`MAX_SEQS_PER_BATCH=3`, `ENABLE_SHM=true`, `XLLM_KV_TRANSFER_THREADS=8`, `DISABLE_ALL_CUSTOM_COLL=1`, multi-stream overlap flags OFF to avoid MCCL deadlock).
- **Control Plane**:
  - `FLOW_MAX_DISPATCHED=13`, `TOOL_CALL_PARSER=deepseekv41`.

## Verified Official Benchmark Results (`cases_real.jsonl`, 60s/tier, `v28b`)
- `QA_STRICT`: `OK=True DET=True REF=True MATH='391'`, 100% bit-exact `QA_Q1`, `ALIVE_RANKS: prefill=8 decode=8`, `0` errors across `1,064/1,064` real requests + `522/522` simple requests.

| Workers | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | RPS | OK / Total |
|---:|---:|---:|---:|---:|---:|
| 1 | 197.0 | 410.9 | 9.2 | 0.90 | 54 / 54 |
| 2 | 196.4 | 330.8 | 9.0 | 1.76 | 106 / 106 |
| 4 | 207.5 | 409.1 | 10.5 | 3.06 | 186 / 186 |
| 8 | 254.4 | 495.8 | 14.0 | 4.76 | 291 / 291 |
| 16 | **746.8** | 1186.5 | **14.9** | **6.85** | 427 / 427 |
