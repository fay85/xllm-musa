#!/usr/bin/env bash
# Portable optimal environment profile for DeepSeek-V4.1-Flash-1214 (native MXFP4).
#
# Usage:
#   CUSTOM_KERNELS_DIR=/path/to/custom_kernels/prebuilt \
#   V41_ASSETS_DIR=/path/to/v41_assets \
#   source tools/musa_deepseek_v41/vlm_wave9p4/env_fp4_1214.sh
#
# Opt-in 16K/1K text throughput booster (greedy temp=0 workloads; export before sourcing):
#   export XLLM_DSV41_W7_ADAPTIVE_GREEDY_Q=1 XLLM_DSV41_W8R_PRECAPTURE_Q6_MIN_B=1
#   export W10E_TREE_2L_Q10_MAX_B=2 MAX_MEM_UTIL=0.78
#   source tools/musa_deepseek_v41/vlm_wave9p4/env_fp4_1214.sh
#
# Compatible with both MUSA 4.3.10 and MUSA 5.3.0 runtimes provided all `.so`
# artifacts under ${CUSTOM_KERNELS_DIR} and ${V41_ASSETS_DIR} were built inside
# the matching runtime container via:
#   bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh --with-v41-assets

_FP4_ENV_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${XLLM_DSV41_OPS_DIR:-}" ]]; then
  _FP4_OPS_BASE="${XLLM_DSV41_OPS_DIR}"
elif [[ -d /opt/xllm/v41_assets ]]; then
  _FP4_OPS_BASE="/opt/xllm/v41_assets"
else
  _FP4_OPS_BASE="/opt/xllm/ops/dsv41"
fi

export CUSTOM_KERNELS_DIR="${CUSTOM_KERNELS_DIR:-${_FP4_ENV_SCRIPT_DIR}/custom_kernels/prebuilt}"
export V41_ASSETS_DIR="${V41_ASSETS_DIR:-${_FP4_OPS_BASE}}"
export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/opt/xllm/ops/cached_ops}"
export MATE_MUBIN_DIR="${MATE_MUBIN_DIR:-/opt/xllm/ops/mate_mubin}"

_fp4_resolve_file() {
  local override="$1" rel="$2"
  if [[ -n "${override}" ]]; then
    echo "${override}"
  elif [[ -f "${CUSTOM_KERNELS_DIR}/${rel}" ]]; then
    echo "${CUSTOM_KERNELS_DIR}/${rel}"
  elif [[ -f "${V41_ASSETS_DIR}/${rel}" ]]; then
    echo "${V41_ASSETS_DIR}/${rel}"
  else
    echo "${CUSTOM_KERNELS_DIR}/${rel}"
  fi
}

_fp4_resolve_dir() {
  local override="$1" rel="$2"
  if [[ -n "${override}" ]]; then
    echo "${override}"
  elif [[ -d "${V41_ASSETS_DIR}/${rel}" ]]; then
    echo "${V41_ASSETS_DIR}/${rel}"
  elif [[ -d "${CUSTOM_KERNELS_DIR}/${rel}" ]]; then
    echo "${CUSTOM_KERNELS_DIR}/${rel}"
  else
    echo "${V41_ASSETS_DIR}/${rel}"
  fi
}

# === Native MXFP4 Format & Kernel Providers ===
export XLLM_DSV41_EXPERT_FORMAT=native_fp4
export XLLM_DSV41_FP4_MATE_DIR="$(_fp4_resolve_dir "${XLLM_DSV41_FP4_MATE_DIR:-}" "fp4_mubin_provider")"
export XLLM_DSV41_FP4_M32_MAX_CAP="${XLLM_DSV41_FP4_M32_MAX_CAP:-0}"

export XLLM_DSV41_FP4_V2_FUSED_DECODE="${XLLM_DSV41_FP4_V2_FUSED_DECODE:-1}"
_FP4_V4_SO="$(_fp4_resolve_file "${XLLM_DSV41_FP4_V2_GU_SO:-}" "fp4_v4/fp4_v4_fast.so")"
export XLLM_DSV41_FP4_V2_GU_SO="${_FP4_V4_SO}"
export XLLM_DSV41_FP4_V2_DN_SO="${XLLM_DSV41_FP4_V2_DN_SO:-${_FP4_V4_SO}}"
export XLLM_DSV41_FP4_V2_DOWN_INPUT_SCALE="${XLLM_DSV41_FP4_V2_DOWN_INPUT_SCALE:-0.25}"
export XLLM_DSV41_FP4_V2_COMPACT_MAX_CAP="${XLLM_DSV41_FP4_V2_COMPACT_MAX_CAP:-64}"
export XLLM_DSV41_FP4_V4_DYN_A2="${XLLM_DSV41_FP4_V4_DYN_A2:-0}"
export XLLM_DSV41_FP4_V4_BUMP_DN="${XLLM_DSV41_FP4_V4_BUMP_DN:-0}"

export XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS="${XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS:-8192}"
export XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_CAP="${XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_CAP:-256}"
export XLLM_DSV41_FP4_V0522_OPT="${XLLM_DSV41_FP4_V0522_OPT:-1}"
export XLLM_DSV41_FP4_PERSISTENT_WS="${XLLM_DSV41_FP4_PERSISTENT_WS:-1}"
export XLLM_DSV41_FP4_PREFILL_FP8_AG="${XLLM_DSV41_FP4_PREFILL_FP8_AG:-1}"
export XLLM_DSV41_FP4_FUSED_DISPATCH="${XLLM_DSV41_FP4_FUSED_DISPATCH:-1}"

# === Companion Prefill Operators (MegaMHC + BF16 Indexer + Hybrid MATE Dense) ===
export XLLM_DSV41_MEGAMHC_SO="$(_fp4_resolve_file "${XLLM_DSV41_MEGAMHC_SO:-}" "megamhc/libmegamhc.so")"
export XLLM_DSV41_PREFILL_BF16_INDEXER_SO="$(_fp4_resolve_file "${XLLM_DSV41_PREFILL_BF16_INDEXER_SO:-}" "idx_bf16_mutlass/bf16_indexer_mutlass.so")"
export XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_Q="${XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_Q:-16}"
export XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_KV="${XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_KV:-64}"

export XLLM_DSV41_HYBRID_MATE_DENSE_PREFILL="${XLLM_DSV41_HYBRID_MATE_DENSE_PREFILL:-1}"
export XLLM_DSV41_HYBRID_MATE_DENSE_KEEP_BF16="${XLLM_DSV41_HYBRID_MATE_DENSE_KEEP_BF16:-0}"
export XLLM_DSV41_MATE_GM1_DIRECT="${XLLM_DSV41_MATE_GM1_DIRECT:-1}"

# Keep W4A8/MK30 rowwise FP8 dense & Late128/Late19 graphs explicitly OFF under native_fp4
export XLLM_DSV41_MK_PF_FP8_DENSE=0
export XLLM_DSV41_MK_LATE128_FP8_DENSE=0
export XLLM_DSV41_MK_GLOBAL_RESP_SUFFIX=0
export XLLM_DSV41_MK_NG_WIDE_TREE=0
export XLLM_DSV41_MK_LATE_PREFILL_GRAPH=0
export XLLM_DSV41_MK_PRECAPTURE_LATE128=0
export XLLM_DSV41_MK_LATE128_MCCL_AR=1
export XLLM_DSV41_W4_LATE19_GRAPH=0
# Disable FP8 draft head by default on 1214 (recovers ~1% acceptance rate)
export XLLM_DSV41_MK_DRAFT_FP8_HEAD="${XLLM_DSV41_MK_DRAFT_FP8_HEAD:-0}"

# === All 8 Prefill Stability Invariants & Generic Zero-Delay Scheduling ===
export XLLM_MUSA_CUSTOM_AR_FLUSH_MODE=3
export XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE=3
export XLLM_DSV41_W7E_SUB4_FLUSH_MODE=3
export XLLM_DSV41_W9F_PUSH_COLL=0
export XLLM_DSV41_W6P_IPC_PREFILL_AG=0
export XLLM_DSV41_PREFILL_IPC_SMALL_COLL=0
export XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE=0
export XLLM_DSV41_W9K_PF_LATE_FUSED_AR_MHC=0
export XLLM_DSV41_W6G_PREFILL_FUSED_AR_MHC=0
export XLLM_DSV41_W6O_PREFILL_IPC_AR=0
export XLLM_DSV41_W9L_PF_FUSED_RES_AR_MHC=0
export XLLM_DSV41_W6S_PREFILL_IPC_RS_MAX_BYTES=0
export XLLM_DSV41_W6S_PREFILL_IPC_MOE_RS_MAX_BYTES=0
export XLLM_DSV41_W9_PREFILL_IPC_ATTN=0
export XLLM_DSV41_W5Q_MULTIBLOCK_SELECT=1
export XLLM_DSV41_W9G_SELECT_NOSORT=0
export XLLM_VLM_DECODE_PRIO_T0_WAIT_MS=0
export XLLM_VLM_DECODE_PRIO_T1_WAIT_MS=0
export XLLM_VLM_DECODE_PRIO_T2_WAIT_MS=0
export XLLM_VLM_DECODE_PRIO_T3_WAIT_MS=0
export XLLM_VLM_PREFILL_COALESCE_MAX_WAIT_MS=0
export XLLM_VLM_PREFILL_COALESCE_HIGH_MAX_WAIT_MS=0
export XLLM_VLM_PREFILL_CHUNK_WITH_DECODE="${XLLM_VLM_PREFILL_CHUNK_WITH_DECODE:-0}"
export XLLM_DSV41_PREFILL_TRIM_SWA="${XLLM_DSV41_PREFILL_TRIM_SWA:-1}"
export XLLM_DSV41_PREFILL_DECODE_BACKPRESSURE="${XLLM_DSV41_PREFILL_DECODE_BACKPRESSURE:-1}"
export XLLM_DSV41_B32_ROW128_GUARD="${XLLM_DSV41_B32_ROW128_GUARD:-1}"
export XLLM_DSV41_ENGRAM_SPLIT_B32="${XLLM_DSV41_ENGRAM_SPLIT_B32:-1}"
export XLLM_DSV41_DECODE_GRAPH_MAX_ENTRIES="${XLLM_DSV41_DECODE_GRAPH_MAX_ENTRIES:-80}"

# === DeepSeek-V4.1-Flash-1214 Tuned Decode & DSpark Tree-2L Speculative Schedule ===
export XLLM_DSV41_W9Z_AR_1PASS_M96_128T=1
export XLLM_DSV41_W4_SAMPLE_VERIFY_GRAPH=1
export XLLM_DSV41_W5_GPU_PENALTY_TABLE=1
# Default 0 for VLM plain-vs-logprobs parity; set =1 (+ W8R_PRECAPTURE_Q6_MIN_B=1,
# W10E_TREE_2L_Q10_MAX_B=2, MAX_MEM_UTIL=0.78) for optimal 16K/1K text throughput.
export XLLM_DSV41_W7_ADAPTIVE_GREEDY_Q="${XLLM_DSV41_W7_ADAPTIVE_GREEDY_Q:-0}"
export MAX_MEM_UTIL="${MAX_MEM_UTIL:-0.78}"

export W10D_Q7_MAX_B="${W10D_Q7_MAX_B:-0}"
export W10E_TREE_2L="${W10E_TREE_2L:-1}"
export W10E_TREE_2L_MIN_B="${W10E_TREE_2L_MIN_B:-1}"
export W10E_TREE_2L_MAX_B="${W10E_TREE_2L_MAX_B:-8}"
export W10E_TREE_2L_Q10_MAX_B="${W10E_TREE_2L_Q10_MAX_B:-0}"
export W10E_T0_MARGIN="${W10E_T0_MARGIN:-3.0}"
export W10E_T1_MARGIN="${W10E_T1_MARGIN:-2.5}"
export W10E_T0_Q6_MARGIN="${W10E_T0_Q6_MARGIN:-2.2}"
export W10E_T1_Q6_MARGIN="${W10E_T1_Q6_MARGIN:-1.5}"
export XLLM_DSV41_W9_1PASS_K_B16="${XLLM_DSV41_W9_1PASS_K_B16:-3}"
export W9_PRECAPTURE_SPEC="${W9_PRECAPTURE_SPEC:-1:7,2:7,3:7,4:7,5:5,6:5,7:5,8:5,12:3,16:3,20:3,24:3,28:3,32:3}"
export XLLM_DSV41_W10D_1PASS_LINEAR_Q7_MAX_B="${W10D_Q7_MAX_B}"
export XLLM_DSV41_W10E_TREE_2L="${W10E_TREE_2L}"
export XLLM_DSV41_W10E_TREE_2L_MIN_B="${W10E_TREE_2L_MIN_B}"
export XLLM_DSV41_W10E_TREE_2L_MAX_B="${W10E_TREE_2L_MAX_B}"
export XLLM_DSV41_W10E_TREE_2L_Q10_MAX_B="${W10E_TREE_2L_Q10_MAX_B}"
export XLLM_DSV41_W10E_T0_MARGIN="${W10E_T0_MARGIN}"
export XLLM_DSV41_W10E_T1_MARGIN="${W10E_T1_MARGIN}"
export XLLM_DSV41_W10E_T0_Q6_MARGIN="${W10E_T0_Q6_MARGIN}"
export XLLM_DSV41_W10E_T1_Q6_MARGIN="${W10E_T1_Q6_MARGIN}"
export XLLM_DSV41_W9_PRECAPTURE_SPEC="${W9_PRECAPTURE_SPEC}"

unset _FP4_ENV_SCRIPT_DIR _FP4_OPS_BASE _FP4_V4_SO
unset -f _fp4_resolve_file _fp4_resolve_dir
