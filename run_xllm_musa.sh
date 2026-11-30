#!/bin/bash
# Start xLLM on MUSA (MUSA-as-CUDA build + mate FlashInfer URI ops).
#
# Tested models on musa5.1_torchmusa2.7.1_0527 (container mount: /data/feihu -> /workspace):
#   Qwen3-8B        head_dim=128  (inference OK)
#   Qwen3.5-27B     head_dim=256  (loads + HTTP up; first-token still blocked on GDN path)
#   Qwen3.5-0.8B    head_dim=256
#
# Usage (inside container):
#   bash run_xllm_musa.sh
#   MODEL_NAME=Qwen3.5-27B MUSA_VISIBLE_DEVICES=3 bash run_xllm_musa.sh
#   bash run_xllm_musa.sh --model-name Qwen3.5-27B --background
#
# Usage (from host):
#   docker exec -it musa5.1_torchmusa2.7.1_0527 \
#     bash /workspace/xllm_qwen3.5/xllm_0526/xllm/run_xllm_musa.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ROOT="${MODEL_ROOT:-/data/nfs_shared/models}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4-Flash-FP8}"
PORT="${PORT:-8010}"
MASTER_NODE_ADDR="${MASTER_NODE_ADDR:-127.0.0.1:9748}"
COMMUNICATION_BACKEND="${COMMUNICATION_BACKEND:-mccl}"
DEVICE_INDEX="${DEVICE_INDEX:-0}"
DEVICES="${DEVICES:-}"
DP_SIZE="${DP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-}"
LOG_DIR="${LOG_DIR:-log}"
BACKGROUND=0
DRY_RUN=0
DECODE_PIECEWISE_GRAPH=0
MODEL_PATH="${MODEL_PATH:-}"
ENABLE_PREFIX_CACHE="${ENABLE_PREFIX_CACHE:-false}"
DSV4_PREFIX_CACHE_RATE="${DSV4_PREFIX_CACHE_RATE:-0.0}"
ENABLE_IN_BATCH_PREFIX_CACHE="${ENABLE_IN_BATCH_PREFIX_CACHE:-false}"
if [[ "${ENABLE_PREFIX_CACHE}" == "true" && "${DSV4_PREFIX_CACHE_RATE}" != "0.0" ]]; then
  ENABLE_IN_BATCH_PREFIX_CACHE="true"
fi

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --background              Run xLLM in the background (logs under LOG_DIR)
  --dry-run                 Print resolved command and exit without starting xLLM
  --decode-piecewise-graph  Isolate DeepSeek attention/TP and MegaMoE/EP from
                            decode Graph (experimental MUSA A/B switch)
  --model-path PATH         HuggingFace model directory
  --model-name NAME         Model folder name under MODEL_ROOT
                            (default: DeepSeek-V4-Flash-FP8)
  --port PORT               HTTP port (default: 8010)
  --device INDEX            Logical musa device index passed to xLLM (default: 0)
  --devices DEVICES         Full xLLM device list, e.g. musa:0,musa:1
  --dp-size SIZE            Data parallel size (default: 1)
  --ep-size SIZE            Expert parallel size (default: 1)
  --cp-size SIZE            Context parallel size (default: 1)
  --block-size SIZE         KV cache block size
  --max-memory-utilization N
                            KV/cache memory utilization passed to xLLM
  --max-seqs-per-batch N    Maximum sequences per scheduler batch
  --max-tokens-per-batch N  Maximum tokens per scheduler batch
  --max-concurrent-requests N
                            Maximum concurrent HTTP/generation requests
  --nnodes N                Number of nodes (default: 1)
  --node-rank R             Current node rank (default: 0)
  --master-node-addr ADDR   Master node address (default: 127.0.0.1:9748)
  --communication-backend NAME
                            Communication backend (default: mccl)
  --musa-visible-devices N  Physical GPU(s) for MUSA_VISIBLE_DEVICES (optional)
  -h, --help                Show this help

Environment overrides:
  MODEL_ROOT, MODEL_NAME, MODEL_PATH, XLLM_BIN, FLASHINFER_OPS_PATH,
  MUSA_BACKEND_INIT_SO, MUSA_VISIBLE_DEVICES, DEVICES, DP_SIZE, EP_SIZE,
  CP_SIZE, NNODES, NODE_RANK, MASTER_NODE_ADDR, ENABLE_SCHEDULE_OVERLAP,
  COMMUNICATION_BACKEND,
  BLOCK_SIZE, MAX_MEMORY_UTILIZATION, MAX_SEQS_PER_BATCH,
  MAX_TOKENS_PER_BATCH, ENABLE_CHUNKED_PREFILL,
  MAX_TOKENS_PER_CHUNK_FOR_PREFILL,
  MAX_CONCURRENT_REQUESTS,
  XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES, XLLM_DSV4_MUSA_SYNC_LAYER_STAGES,
  XLLM_DSV4_MUSA_SYNC_TRACE, XLLM_DSV4_MUSA_ATTENTION_TP_BARRIER,
  XLLM_DSV4_MUSA_CACHE_GATHER_SYNC, XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC,
  XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC,
  XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS,
  XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC,
  XLLM_DSV4_MUSA_INDEXER_QUERY_INT8,
  XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY,
  XLLM_DSV4_MUSA_INDEXER_INT8_ROUNDTRIP_FUSED,
  XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE,
  XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS,
  XLLM_DSV4_MUSA_CUDA_RMS_NORM,
  XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL,
  XLLM_DSV4_MUSA_PERSISTENT_COMPRESSOR_STATE,
  XLLM_DSV4_MUSA_PERSISTENT_INDEXER_STATE,
  XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP,
  XLLM_DSV4_MUSA_INDEXER_TOPK_OVERRIDE,
  XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8,
  XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8_SYNC,
  XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE,
  XLLM_DSV4_MUSA_MATE_C4_PREFILL,
  XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_USE_H16,
  XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_MAX_SEQ_LEN,
  XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS,
  XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS,
  XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT,
  XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP,
  XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP_BLOCKS,
  XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP,
  XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS,
  XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV,
  XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV_MAX_TOKENS,
  XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV_BLOCK_N,
  XLLM_DSV4_MUSA_FP8_ROUNDTRIP_FUSED,
  XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE,
  XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE,
  XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS,
  XLLM_DSV4_MUSA_FUSED_GATE_GEMV,
  XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS,
  XLLM_DSV4_MUSA_GATE_GEMV_THREADS,
  XLLM_DSV4_MUSA_MATE_FP8_LINEAR,
  XLLM_DSV4_MUSA_MATE_FP8_MOE, XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE,
  XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE, XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE,
  XLLM_DSV4_MUSA_FP8_MOE_CAPACITY_FACTOR,
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE,
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT,
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS,
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE,
  XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED,
  XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED,
  XLLM_DSV4_MUSA_FP8_MOE_REFERENCE,
  XLLM_DSV4_MUSA_MATE_HC_PRE, XLLM_DSV4_MUSA_MATE_HC_PRE_URI,
  XLLM_DSV4_MUSA_MATE_HC_FINISH_AOT,
  XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE, XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM,
  XLLM_DSV4_MUSA_MATE_FP8_LINEAR_SHAPE,
  XLLM_USE_CUSTOM_ALLREDUCE, XLLM_CUSTOM_ALLREDUCE_SO,
  XLLM_CUSTOM_ALLREDUCE_MAX_BYTES, XLLM_CUSTOM_ALLREDUCE_PCIE_ONLY,
  XLLM_CUSTOM_ALLREDUCE_GROUPS, XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS,
  XLLM_CUSTOM_ALLREDUCE_SIZE_AWARE_GROUPS,
  XLLM_CUSTOM_ALLREDUCE_1STAGE_MAX_BYTES,
  XLLM_CUSTOM_ALLREDUCE_GRAPH_WARP8_EAGER_1STAGE_GROUPS,
  XLLM_DISABLE_NUMA_AFFINITY,
  XLLM_FORCE_SPAWN_LOCAL_WORKERS,
  ENABLE_ONLINE_PROFILE, PROFILE_BACKEND, PROFILE_DIR,
  XLLM_DSV4_MUSA_PROFILE_DECODE, XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS,
  XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS,
  XLLM_DSV4_MUSA_PROFILE_MOE_DECODE,
  XLLM_DISABLE_MUSA_BACKEND_INIT, LD_PRELOAD, LOG_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --background) BACKGROUND=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --decode-piecewise-graph) DECODE_PIECEWISE_GRAPH=1; shift ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --device) DEVICE_INDEX="$2"; shift 2 ;;
    --devices) DEVICES="$2"; shift 2 ;;
    --dp-size) DP_SIZE="$2"; shift 2 ;;
    --ep-size) EP_SIZE="$2"; shift 2 ;;
    --cp-size) CP_SIZE="$2"; shift 2 ;;
    --block-size) BLOCK_SIZE="$2"; shift 2 ;;
    --max-memory-utilization) MAX_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --max-seqs-per-batch) MAX_SEQS_PER_BATCH="$2"; shift 2 ;;
    --max-tokens-per-batch) MAX_TOKENS_PER_BATCH="$2"; shift 2 ;;
    --max-concurrent-requests) MAX_CONCURRENT_REQUESTS="$2"; shift 2 ;;
    --nnodes) NNODES="$2"; shift 2 ;;
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --master-node-addr) MASTER_NODE_ADDR="$2"; shift 2 ;;
    --communication-backend) COMMUNICATION_BACKEND="$2"; shift 2 ;;
    --musa-visible-devices) MUSA_VISIBLE_DEVICES="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

resolve_model_path() {
  if [[ -n "$MODEL_PATH" ]]; then
    echo "$MODEL_PATH"
    return
  fi

  local candidates=(
    "${MODEL_ROOT}/${MODEL_NAME}"
    "${MODEL_ROOT}/DeepSeek-V4-Flash-FP8"
    "${MODEL_ROOT}/Qwen3-8B"
    "${MODEL_ROOT}/Qwen3.5-27B"
    "${MODEL_ROOT}/Qwen3.5-0.8B"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}/config.json" ]]; then
      echo "$candidate"
      return
    fi
  done

  echo "Could not find model weights under ${MODEL_ROOT} (MODEL_NAME=${MODEL_NAME})." >&2
  echo "Set --model-path or MODEL_PATH explicitly." >&2
  exit 1
}

detect_head_dim() {
  local model_path="$1"
  (
    unset LD_PRELOAD
    python3 - "$model_path/config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
tc = cfg.get("text_config", cfg)
hs = int(tc.get("hidden_size", 0) or 0)
nh = int(tc.get("num_attention_heads", 0) or 0)
hd = tc.get("head_dim")
if hd is None and nh:
    hd = hs // nh
print(int(hd or 0))
PY
  )
}

detect_model_type() {
  local model_path="$1"
  (
    unset LD_PRELOAD
    python3 - "$model_path/config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
tc = cfg.get("text_config", cfg)
print(str(tc.get("model_type", "") or ""))
PY
  )
}

resolve_devices_arg() {
  if [[ -n "$DEVICES" ]]; then
    echo "$DEVICES"
    return
  fi

  if [[ "$MUSA_VISIBLE_DEVICES" == *,* ]]; then
    IFS=',' read -r -a visible_devices <<< "$MUSA_VISIBLE_DEVICES"
    local logical_devices=()
    local i
    for ((i = 0; i < ${#visible_devices[@]}; ++i)); do
      logical_devices+=("musa:${i}")
    done
    local IFS=,
    echo "${logical_devices[*]}"
    return
  fi

  echo "musa:${DEVICE_INDEX}"
}

resolve_musa_backend_init_so() {
  if [[ "${XLLM_DISABLE_MUSA_BACKEND_INIT:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    return
  fi

  if [[ -n "${MUSA_BACKEND_INIT_SO:-}" && -f "$MUSA_BACKEND_INIT_SO" ]]; then
    echo "$MUSA_BACKEND_INIT_SO"
    return
  fi

  local candidate
  for candidate in \
    /workspace/libmusa_backend_init.so \
    /workspace/artifacts/libmusa_backend_init.so \
    /workspace/xllm_qwen3.5/xllm_0526/artifacts/libmusa_backend_init.so \
    /workspace/xllm_0526/artifacts/libmusa_backend_init.so; do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done
}

resolve_flashinfer_ops_path() {
  local head_dim="$1"
  local model_type="${2:-}"
  local candidate

  # DeepSeek-V4 uses the Mate 0.2.4 MegaMoE, DSA and mHC AOT bundle rather
  # than the Qwen FlashInfer URI set. The hot path needs the mt32 decode and
  # mt320 prefill MegaMoE stages in addition to the generic gemm/mHC bundles.
  # Never pick a cache that only contains the generic ops, because that forces
  # a slow fallback while still looking superficially valid.
  if [[ "$model_type" == "deepseek_v4" ]]; then
    for candidate in \
      "${FLASHINFER_OPS_PATH:-}" \
      /root/.cache/mate/0.2.4/mp31/cached_ops \
      /workspace/mate_cached_ops; do
      [[ -n "$candidate" && -d "$candidate" ]] || continue
      if check_deepseek_ops "$candidate"; then
        echo "$candidate"
        return
      fi
    done
    echo "ERROR: no DeepSeek-V4 MegaMoE cache with mt32/mt320 AOT bundles was found." >&2
    echo "       Set FLASHINFER_OPS_PATH to /root/.cache/mate/0.2.4/mp31/cached_ops or redeploy the required Mate ops." >&2
    exit 1
  fi

  for candidate in \
    "${FLASHINFER_OPS_PATH:-}" \
    /root/.cache/mate/0.2.2/mp31/cached_ops \
    /workspace/mate_cached_ops; do
    [[ -n "$candidate" && -d "$candidate" ]] || continue
    local probe="${candidate}/batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_${head_dim}_head_dim_vo_${head_dim}_posenc_0_use_swa_False_use_logits_cap_False/batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_${head_dim}_head_dim_vo_${head_dim}_posenc_0_use_swa_False_use_logits_cap_False.so"
    if [[ -f "$probe" ]]; then
      echo "$candidate"
      return
    fi
  done

  # Last resort: first existing directory (preflight will warn about missing URIs).
  for candidate in \
    "${FLASHINFER_OPS_PATH:-}" \
    /root/.cache/mate/0.2.2/mp31/cached_ops \
    /workspace/mate_cached_ops; do
    if [[ -n "$candidate" && -d "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done
  echo "/root/.cache/mate/0.2.2/mp31/cached_ops"
}

setup_runtime_env() {
  export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
  export CUDA_HOME="${CUDA_HOME:-/usr/local/musa}"
  export MUSAMAPPING_PATH="${MUSAMAPPING_PATH:-/usr/local/musa/tools/musamapping}"
  export MUDNN_HOME="${MUDNN_HOME:-/usr/local/mudnn}"
  export MCCL_HOME="${MCCL_HOME:-/workspace/MCCL_2.3.0/mccl}"
  export MUSA_LAUNCH_BLOCKING="${MUSA_LAUNCH_BLOCKING:-0}"
  export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS="${XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS:-120}"

  local default_ld_library_path="/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/usr/local/mudnn/lib:${MCCL_HOME}/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}"
  # Some MUSA images ship a matching torch/torch_musa pair outside
  # /usr/local. Allow the caller to select that complete ABI as one unit.
  export LD_LIBRARY_PATH="${XLLM_LD_LIBRARY_PATH:-$default_ld_library_path}"

  # Set after head_dim is known in main(); placeholder here for help text only.
  export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/root/.cache/mate/0.2.2/mp31/cached_ops}"

  local shim
  shim="$(resolve_musa_backend_init_so || true)"
  local musa_python="${XLLM_MUSA_PYTHON_LIB:-/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so}"
  local previous_preload="${LD_PRELOAD:-}"
  if [[ -f "$musa_python" && -n "$shim" ]]; then
    export XLLM_LD_PRELOAD="${musa_python}:${shim}${previous_preload:+:$previous_preload}"
  elif [[ -f "$musa_python" ]]; then
    export XLLM_LD_PRELOAD="${musa_python}${previous_preload:+:$previous_preload}"
    echo "WARNING: libmusa_backend_init.so not found; model load may fail." >&2
  elif [[ -n "$shim" ]]; then
    export XLLM_LD_PRELOAD="${shim}${previous_preload:+:$previous_preload}"
  else
    export XLLM_LD_PRELOAD=""
    echo "WARNING: neither libmusa_python.so nor libmusa_backend_init.so found." >&2
  fi
  unset LD_PRELOAD

  if [[ -n "$MUSA_VISIBLE_DEVICES" ]]; then
    export MUSA_VISIBLE_DEVICES
  fi
}

resolve_xllm_bin() {
  if [[ -n "${XLLM_BIN:-}" && -x "$XLLM_BIN" ]]; then
    echo "$XLLM_BIN"
    return
  fi

  local candidate
  for candidate in \
    "${SCRIPT_DIR}/build/lib.linux-x86_64-cpython-310/xllm/xllm" \
    /workspace/xllm-git-master/build/lib.linux-x86_64-cpython-310/xllm/xllm \
    /workspace/xllm_0526/xllm/build/lib.linux-x86_64-cpython-310/xllm/xllm; do
    if [[ -x "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done

  echo "xLLM binary not found. Build with _build_in_container_t27.sh first." >&2
  exit 1
}

binary_supports_flag() {
  local bin="$1"
  local flag="$2"
  "$bin" --help 2>&1 | grep -q -- "$flag"
}

check_flashinfer_ops() {
  local head_dim="$1"
  local ops_root="$2"
  local missing=0

  local uris=(
    "batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_${head_dim}_head_dim_vo_${head_dim}_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False"
    "batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_${head_dim}_head_dim_vo_${head_dim}_posenc_0_use_swa_False_use_logits_cap_False"
    "batch_attention_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_${head_dim}_head_dim_vo_${head_dim}_posenc_0_use_logits_soft_cap_false_use_profiler_false"
  )

  for uri in "${uris[@]}"; do
    local so="${ops_root}/${uri}/${uri}.so"
    if [[ ! -f "$so" ]]; then
      echo "WARNING: missing mate FlashInfer op: ${so}" >&2
      missing=1
    fi
  done

  if [[ "$missing" -eq 1 ]]; then
    echo "         Rebuild + deploy mate ops for head_dim=${head_dim}, e.g.:" >&2
    echo "           cd /workspace/xllm_qwen3.5/mate_feihu" >&2
    echo "           python scripts/build_flashinfer_ffi.py --head-dim ${head_dim}" >&2
    echo "           python scripts/deploy_flashinfer_ops.py --ops-root ${ops_root} --head-dim-qk ${head_dim} --head-dim-vo ${head_dim}" >&2
    echo "         Or deploy both Qwen presets:" >&2
    echo "           bash scripts/deploy_qwen_flashinfer_ops.sh --ops-root ${ops_root}" >&2
  fi
}

check_deepseek_ops() {
  local ops_root="$1"
  local missing=0

  local required=(
    "gemm_ops/gemm_ops.so"
    "mhc_prenorm_ops/mhc_prenorm_ops.so"
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt32_topk6_h4096_ih2048_mps60_fm1/mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt32_topk6_h4096_ih2048_mps60_fm1.so"
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt32_topk6_h4096_ih2048_mps60_fm1/mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt32_topk6_h4096_ih2048_mps60_fm1.so"
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt320_topk6_h4096_ih2048_mps60_fm1/mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt320_topk6_h4096_ih2048_mps60_fm1.so"
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt320_topk6_h4096_ih2048_mps60_fm1/mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt320_topk6_h4096_ih2048_mps60_fm1.so"
  )

  for rel in "${required[@]}"; do
    local so="${ops_root}/${rel}"
    if [[ ! -f "$so" ]]; then
      echo "WARNING: missing DeepSeek MegaMoE op: ${so}" >&2
      missing=1
    fi
  done

  if [[ "$missing" -eq 1 ]]; then
    echo "         DeepSeek-V4 hot path needs mt32 decode and mt320 prefill AOT bundles." >&2
    echo "         Rebuild or deploy the Mate cache that contains those URIs before benchmarking." >&2
  fi

  return "$missing"
}

model_runtime_flags() {
  local model_name="$1"
  local model_type="$2"
  MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-}"
  MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-}"

  if [[ "$model_type" == "deepseek_v4" ]]; then
    BLOCK_SIZE="${BLOCK_SIZE:-128}"
    MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-4}"
    MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-1}"
    MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.8}"
    # DeepSeek prefill is replicated across TP ranks unless sequence
    # parallelism is enabled.  The validated EP8 path partitions a 2.5K
    # prompt into roughly 313 rows per rank; leaving this off regresses TTFT
    # from seconds to tens of seconds without changing the model result.
    ENABLE_PREFILL_SP="${ENABLE_PREFILL_SP:-true}"
    # The current DeepSeek-V4 MUSA compressed-attention fallback keeps
    # per-layer compressor history. Scheduler overlap can advance/release
    # sequence state one step out of phase and contaminate repeated requests.
    ENABLE_SCHEDULE_OVERLAP="${ENABLE_SCHEDULE_OVERLAP:-false}"
    # The TP output projection is the largest decode stage on EP8.  The
    # repo-local IPC all-reduce reduced the validated 64/32 warm TPOT from
    # about 76 ms to 40-41 ms.  Enable it only for a single-node multi-rank
    # DeepSeek launch; an explicit caller setting still wins and the runtime
    # retains its MCCL fallback for unsupported shapes.
    if [[ -z "${XLLM_USE_CUSTOM_ALLREDUCE+x}" ]]; then
      if [[ "$NNODES" == "1" && "$EP_SIZE" -gt 1 &&
            -f "${SCRIPT_DIR}/third_party/custom-all_reduce/build/libxllm_custom_ar.so" ]]; then
        export XLLM_USE_CUSTOM_ALLREDUCE=1
      else
        export XLLM_USE_CUSTOM_ALLREDUCE=0
      fi
    fi
    export XLLM_CUSTOM_ALLREDUCE_GROUPS="${XLLM_CUSTOM_ALLREDUCE_GROUPS:-tp}"
    export XLLM_CUSTOM_ALLREDUCE_MAX_BYTES="${XLLM_CUSTOM_ALLREDUCE_MAX_BYTES:-8388608}"
    # The MUSA two-stage BF16 kernel reuses a two-slot IPC scratch buffer but
    # has no terminal barrier after all-gather consumes that buffer.  During
    # repeated Full-Graph replay a faster TP rank can overwrite an epoch that
    # a slower rank still expects, leaving the latter in a permanent device
    # spin.  The one-stage kernel reads peer inputs directly and has a terminal
    # cross-rank barrier.  Select it only for the affected TP communicator;
    # world/MoE communicators retain the faster two-stage path.
    if [[ "${ENABLE_GRAPH:-0}" == "1" &&
          "${XLLM_USE_CUSTOM_ALLREDUCE:-0}" == "1" &&
          -z "${XLLM_CUSTOM_ALLREDUCE_SIZE_AWARE_GROUPS:-}" &&
          -z "${XLLM_CUSTOM_ALLREDUCE_GRAPH_WARP8_EAGER_1STAGE_GROUPS:-}" ]]; then
      export XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS="${XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS:-tp}"
    fi
    # Full device fences are debugging aids. They serialize every decoder stage
    # and the MoE collective, so keep them opt-in for normal inference.
    if [[ -z "${XLLM_DSV4_MUSA_SYNC_LAYER_STAGES:-}" ]]; then
      export XLLM_DSV4_MUSA_SYNC_LAYER_STAGES="0"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC:-}" ]]; then
      export XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC="0"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_SPLIT_OB_PROJ:-}" ]]; then
      export XLLM_DSV4_MUSA_SPLIT_OB_PROJ="1"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES:-}" ]]; then
      export XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES="0"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS:-}" ]]; then
      export XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS="4096"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC:-}" ]]; then
      export XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC="0"
    fi
    # std::barrier is process-local and cannot align the separate spawn_worker
    # processes used by the normal EP launcher. Keep it disabled unless an
    # explicitly in-process worker configuration is being debugged.
    export XLLM_DSV4_MUSA_OUTPUT_PROJ_HOST_BARRIER="${XLLM_DSV4_MUSA_OUTPUT_PROJ_HOST_BARRIER:-0}"
    if [[ -z "${XLLM_DSV4_MUSA_FUSED_CACHE_GATHER:-}" ]]; then
      export XLLM_DSV4_MUSA_FUSED_CACHE_GATHER="1"
    fi
    # Cache gather/scatter are ordered by the caller's MUSA stream. A per-layer
    # device synchronize destroys decode pipelining; keep it opt-in for debug.
    export XLLM_DSV4_MUSA_CACHE_GATHER_SYNC="${XLLM_DSV4_MUSA_CACHE_GATHER_SYNC:-0}"
    export XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC="${XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC:-0}"
    export XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC="${XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC:-0}"
    # DeepSeek-V4-Flash requires the checkpoint compressor/indexer path for
    # long-context accuracy. The full-KV compatibility path is only a debug
    # fallback and does not preserve the model's compressed-attention behavior.
    export XLLM_DSV4_MUSA_COMPRESS_FALLBACK="${XLLM_DSV4_MUSA_COMPRESS_FALLBACK:-1}"
    export XLLM_DSV4_MUSA_INDEXER="${XLLM_DSV4_MUSA_INDEXER:-1}"
    export XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK="${XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK:-1}"
    export XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL="${XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL:-1}"
    # Decode compression uses a new fused state-update/pool kernel. Keep its
    # main-attention and indexer consumers independently opt-in until the long
    # decode gate passes; prefill compression remains controlled above.
    # State-update-only fused C4/C128 decode is now the validated default.
    # Boundary pooling remains the exact Torch path; the kernel is gated by
    # dtype/contiguity and can still be disabled explicitly for A/B.
    export XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE="${XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE:-1}"
    export XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE="${XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE:-0}"
    if [[ -z "${XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK:-}" ]]; then
      export XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK="1"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_INDEXER_WARP_SCORE:-}" ]]; then
      export XLLM_DSV4_MUSA_INDEXER_WARP_SCORE="1"
    fi
    export XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX="${XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX:-1}"
    export XLLM_DSV4_MUSA_INDEXER_QUERY_INT8="${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8:-1}"
    export XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY="${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY:-0}"
    export XLLM_DSV4_MUSA_INDEXER_INT8_ROUNDTRIP_FUSED="${XLLM_DSV4_MUSA_INDEXER_INT8_ROUNDTRIP_FUSED:-1}"
    export XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE="${XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE:-1}"
    export XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS="${XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS:-4}"
    # The generic MUSA RMSNorm removes the q-path FP32 cast/pow/mul chain.
    # Keep an explicit opt-out for devices or builds that need the reference
    # Torch composition during bring-up.
    export XLLM_DSV4_MUSA_CUDA_RMS_NORM="${XLLM_DSV4_MUSA_CUDA_RMS_NORM:-1}"
    export XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL="${XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL:-1}"
    export XLLM_DSV4_MUSA_PERSISTENT_COMPRESSOR_STATE="${XLLM_DSV4_MUSA_PERSISTENT_COMPRESSOR_STATE:-1}"
    export XLLM_DSV4_MUSA_PERSISTENT_INDEXER_STATE="${XLLM_DSV4_MUSA_PERSISTENT_INDEXER_STATE:-1}"
    # h16 Mate C4/C128 prefill and single-sequence DSA pass four-card
    # long-context accuracy. Mate DSA remains disabled for batch>1 because
    # concurrent decode can shift retrieval digits by one; the stable
    # compressed fallback handles those batches while Mate prefill remains on.
    export XLLM_DSV4_MUSA_MATE_PREFILL="${XLLM_DSV4_MUSA_MATE_PREFILL:-1}"
    export XLLM_DSV4_MUSA_MATE_C4_PREFILL="${XLLM_DSV4_MUSA_MATE_C4_PREFILL:-1}"
    export XLLM_DSV4_MUSA_MATE_FUSED_DSA="${XLLM_DSV4_MUSA_MATE_FUSED_DSA:-1}"
    export XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE="${XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE:-0}"
    # heads=16 C128 prefill passes the Torch reference at 4229 and 8192
    # tokens. Keep longer, unvalidated inputs on the correctness fallback.
    export XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN="${XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN:-8192}"
    # The h8 AOT passes isolated tolerance checks but changes long-decode
    # tokens end to end. Long h8 prefill is routed through the accurate h16
    # ABI instead of the unstable h8 long-sequence schedule.
    export XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8="${XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8:-0}"
    export XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8_SYNC="${XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8_SYNC:-0}"
    export XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_USE_H16="${XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_USE_H16:-1}"
    export XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP="${XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP:-0}"
    # The current Mate h8 C4 AOT is accurate through 512 tokens. Longer
    # sequences use the h16 ABI when the compatibility switch above is on.
    export XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_MAX_SEQ_LEN="${XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_MAX_SEQ_LEN:-512}"
    # Keep the vectorized cache scatter path opt-in until it has passed
    # full-service long-context validation on the target MUSA runtime.
    if [[ -z "${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE:-}" ]]; then
      export XLLM_DSV4_MUSA_PAGED_DENSE_DECODE="1"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN:-}" ]]; then
      export XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN="4096"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED:-}" ]]; then
      export XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED="1"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN:-}" ]]; then
      export XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN="512"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US:-}" ]]; then
      export XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US="0"
    fi
    if [[ -z "${XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS:-}" ]]; then
      if [[ "${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE:-0}" == "1" ]]; then
        export XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS="0"
      else
        export XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS="64"
      fi
    fi
    # Experimental T=1 Mate8 route. It keeps an 8-slot selected-expert FP8
    # cache and is disabled by default until model-level hit-rate A/B passes.
    export XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE="${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE:-0}"
    export XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE="${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE:-0}"
    export XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS="${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS:-8}"
    # T=1 decode uses xLLM's internal FP4 path. The warp-shuffle reduction
    # is fastest and stable on MP31 with 128 threads for DeepSeek-V4 shapes.
    export XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS="${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS:-1}"
    # Fuse HC combine and RMSNorm in the T=1 decode kernel. The path passed
    # the HC reference test and the DeepSeek-V4 math smoke A/B; set 0 to
    # bisect against the separate MUSA RMSNorm path.
    export XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM="${XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM:-1}"
    # Mate/Mutlass TF32 prenorm is essential for T=1 decode.  A same-binary,
    # same-service A/B on EP8 changed 64+32 TPOT from 181.951 ms with this
    # disabled to 41.078 ms with it enabled.  The flag also selects the
    # split-K + TileLang prefill path; missing or incompatible AOT artifacts
    # retain the guarded xLLM fallback in deepseek_v4_hc_pre.cu.
    if [[ -z "${XLLM_DSV4_MUSA_MATE_HC_PRE+x}" ]]; then
      export XLLM_DSV4_MUSA_MATE_HC_PRE=1
    fi
    if [[ -z "${XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS:-}" ]]; then
      export XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS="128"
    fi
    # Decode the two FP4 nibbles in each packed byte together and reuse the
    # block scale. This is the default T=1 path; set 0 for scalar tiled A/B.
    export XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT="${XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT:-1}"
    # A T=1 EP rank usually owns only one or two of the six selected experts.
    # Loop routes inside each W13 row block instead of launching empty blocks
    # for non-local experts.
    export XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP="${XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP:-1}"
    export XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP_BLOCKS="${XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP_BLOCKS:-2048}"
    # Reuse each E8M0 scale across its 32 FP4 values in the T=1 route loop.
    # Set to 0 to restore pair dequant while investigating regressions.
    export XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP="${XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP:-1}"
    # One-warp-per-row reduced block count but was slower on MP31.
    export XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS="${XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS:-0}"
    # Decode-only BF16 Gate GEMV. Set 0 to restore Torch cast + matmul.
    export XLLM_DSV4_MUSA_FUSED_GATE_GEMV="${XLLM_DSV4_MUSA_FUSED_GATE_GEMV:-1}"
    export XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS="${XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS:-4}"
    export XLLM_DSV4_MUSA_GATE_GEMV_THREADS="${XLLM_DSV4_MUSA_GATE_GEMV_THREADS:-256}"
    # Use Mate MegaMoE for low-M decode and grouped FP8 GEMM for prefill.
    # Set this to 0 explicitly to run the legacy per-expert debug path.
    export XLLM_DSV4_MUSA_MATE_FP8_LINEAR="${XLLM_DSV4_MUSA_MATE_FP8_LINEAR:-0}"
    # FP8 expert checkpoint path: prefer the Mate/SGLang-style grouped W13/W2
    # GEMM. The C++ bridge is capability-gated and returns to the existing
    # per-expert FP8/dequant path when its AOT library is unavailable or rejects
    # a shape, so enabling this is safe for the FP8 DeepSeek checkpoint.
    export XLLM_DSV4_MUSA_MATE_FP8_MOE="${XLLM_DSV4_MUSA_MATE_FP8_MOE:-1}"
    export XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE="${XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE:-0}"
    export XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE="${XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE:-0}"
    export XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE="${XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE:-0}"
    export XLLM_DSV4_MUSA_FP8_MOE_CAPACITY_FACTOR="${XLLM_DSV4_MUSA_FP8_MOE_CAPACITY_FACTOR:-8.0}"
    export XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE="${XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE:-1}"
    export XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT="${XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT:-1}"
    export XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS="${XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS:-1024}"
    export XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE="${XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE:-0}"
    export XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED="${XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED:-0}"
    # MegaMoE routed stages contain cross-rank progress waits. Running the
    # shared branch concurrently on another stream has a reproducible first
    # decode hang on EP8, so keep it opt-in for controlled experiments only.
    export XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED="${XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED:-0}"
    return
  fi

  BLOCK_SIZE="${BLOCK_SIZE:-64}"
  MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.8}"
  ENABLE_SCHEDULE_OVERLAP="${ENABLE_SCHEDULE_OVERLAP:-true}"

  case "$model_name" in
    Qwen3.5-27B|Qwen3.5-27b|qwen3.5-27b)
      MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-64}"
      MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-1}"
      ;;
    Qwen3.5-0.8B|Qwen3.5-0.8b)
      MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-64}"
      MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-1}"
      ;;
    *)
      ;;
  esac
}

preflight() {
  local model_path="$1"
  local xllm_bin="$2"
  local head_dim="$3"
  local model_type="$4"
  local devices_arg="$5"

  # TP custom-AR is the fastest decode path, but repeated Full-Graph requests
  # can cross a close-logit boundary after its final MoE reductions (for
  # example, deterministic counting occasionally emits 440 as 40).  Keeping
  # only the last four MoE layers on MCCL removed the failure in consecutive
  # 8192+1024 and 2500+1500 gates with about a 5% TPOT cost.  Apply that
  # measured safety tail by default only to the affected Graph/custom-AR path;
  # callers can still override it explicitly, including 0 for diagnostics.
  if [[ "$model_type" == "deepseek_v4" &&
        "${ENABLE_GRAPH:-0}" == "1" &&
        "${XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE:-0}" == "1" ]]; then
    export XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS="${XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS:-4}"
  fi

  model_runtime_flags "$MODEL_NAME" "$model_type"

  if [[ "${XLLM_USE_CUSTOM_ALLREDUCE:-0}" == "1" &&
        -z "${XLLM_CUSTOM_ALLREDUCE_SO:-}" ]]; then
    if [[ "$model_type" == "deepseek_v4" &&
          "${ENABLE_GRAPH:-0}" == "1" ]]; then
      # This backend exposes the per-communicator algorithm selector used by
      # XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS.  Keep the generic backend for
      # models and execution modes that do not need the Graph workaround.
      export XLLM_CUSTOM_ALLREDUCE_SO="${SCRIPT_DIR}/third_party/custom-all_reduce/build_sglang/libxllm_custom_ar_sglang.so"
    else
      export XLLM_CUSTOM_ALLREDUCE_SO="${SCRIPT_DIR}/third_party/custom-all_reduce/build/libxllm_custom_ar.so"
    fi
  fi
  if [[ "${XLLM_USE_CUSTOM_ALLREDUCE:-0}" == "1" ]]; then
    if [[ -z "${XLLM_FORCE_SPAWN_LOCAL_WORKERS+x}" ]]; then
      export XLLM_FORCE_SPAWN_LOCAL_WORKERS=1
    elif [[ ! "${XLLM_FORCE_SPAWN_LOCAL_WORKERS}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
      echo "ERROR: MUSA custom allreduce requires XLLM_FORCE_SPAWN_LOCAL_WORKERS=1; single-process multi-card execution can deadlock." >&2
      return 1
    fi
  fi
  if [[ "${XLLM_DSV4_MUSA_MATE_FP8_MOE:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    if [[ "${PYTORCH_MUSA_ALLOC_CONF:-}" =~ expandable_segments:[Tt]rue ]]; then
      echo "ERROR: Mate MegaMoE IPC buffers are incompatible with PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True." >&2
      echo "Unset PYTORCH_MUSA_ALLOC_CONF or use expandable_segments:False." >&2
      return 1
    fi
    if [[ -z "${XLLM_FORCE_SPAWN_LOCAL_WORKERS+x}" ]]; then
      export XLLM_FORCE_SPAWN_LOCAL_WORKERS=1
    elif [[ ! "${XLLM_FORCE_SPAWN_LOCAL_WORKERS}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
      echo "ERROR: MUSA Mate grouped FP8 MoE requires XLLM_FORCE_SPAWN_LOCAL_WORKERS=1; the Mate module is not multi-device safe within one process." >&2
      return 1
    fi
  fi

  echo "==> xLLM binary:           $xllm_bin"
  echo "==> Model path:           $model_path"
  echo "==> Model id:             $MODEL_NAME"
  echo "==> Model type:           ${model_type:-<unknown>}"
  echo "==> Attention head_dim:   $head_dim"
  echo "==> Devices:              ${devices_arg}"
  echo "==> Parallel:             dp=${DP_SIZE} ep=${EP_SIZE} cp=${CP_SIZE} nnodes=${NNODES} node_rank=${NODE_RANK}"
  echo "==> Communication:        ${COMMUNICATION_BACKEND} (torch_musa ProcessGroupMCCL)"
  echo "==> Custom allreduce:      ${XLLM_USE_CUSTOM_ALLREDUCE:-0} so=${XLLM_CUSTOM_ALLREDUCE_SO:-<unset>} max_bytes=${XLLM_CUSTOM_ALLREDUCE_MAX_BYTES:-8388608} group=${XLLM_CUSTOM_ALLREDUCE_GROUPS:-tp} one_stage=${XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS:-<none>} size_aware=${XLLM_CUSTOM_ALLREDUCE_SIZE_AWARE_GROUPS:-<none>} graph_warp8_eager_one_stage=${XLLM_CUSTOM_ALLREDUCE_GRAPH_WARP8_EAGER_1STAGE_GROUPS:-<none>} one_stage_max_bytes=${XLLM_CUSTOM_ALLREDUCE_1STAGE_MAX_BYTES:-65536}"
  echo "==> NUMA affinity:        $([[ ${XLLM_DISABLE_NUMA_AFFINITY:-0} == 1 ]] && echo disabled || echo enabled)"
  echo "==> Spawn local workers:  ${XLLM_FORCE_SPAWN_LOCAL_WORKERS:-0}"
  echo "==> Block size:           ${BLOCK_SIZE:-<auto>}"
  echo "==> Max batch tokens:     ${MAX_TOKENS_PER_BATCH:-<xLLM default>}"
  echo "==> Prefix cache:         enabled=${ENABLE_PREFIX_CACHE} dsv4_rate=${DSV4_PREFIX_CACHE_RATE} in_batch=${ENABLE_IN_BATCH_PREFIX_CACHE}"
  echo "==> Schedule overlap:     ${ENABLE_SCHEDULE_OVERLAP:-true}"
	  if [[ "$model_type" == "deepseek_v4" ]]; then
	    echo "==> DSV4 layer sync:      ${XLLM_DSV4_MUSA_SYNC_LAYER_STAGES:-<disabled>}"
	    echo "==> DSV4 attention sync:  ${XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES:-<disabled>}"
	    echo "==> DSV4 MoE AR sync:     ${XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC:-<disabled>}"
	    echo "==> DSV4 TP barrier:      ${XLLM_DSV4_MUSA_ATTENTION_TP_BARRIER:-<disabled>}"
	    echo "==> DSV4 split o_b proj:  ${XLLM_DSV4_MUSA_SPLIT_OB_PROJ:-0}"
	    echo "==> DSV4 output chunk:    ${XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS:-4096}"
	    echo "==> DSV4 prefill fence:   ${XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC:-1}"
	    echo "==> DSV4 output barrier:  ${XLLM_DSV4_MUSA_OUTPUT_PROJ_HOST_BARRIER:-0}"
	    echo "==> DSV4 fused gather:    ${XLLM_DSV4_MUSA_FUSED_CACHE_GATHER:-0}"
	    echo "==> DSV4 fused scatter:   ${XLLM_DSV4_MUSA_FUSED_CACHE_SCATTER:-0}"
	    echo "==> DSV4 cache sync:      gather=${XLLM_DSV4_MUSA_CACHE_GATHER_SYNC:-0} scatter=${XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC:-0}"
	    echo "==> DSV4 compressed attn: ${XLLM_DSV4_MUSA_COMPRESS_FALLBACK:-0}"
	    echo "==> DSV4 full indexer:    ${XLLM_DSV4_MUSA_INDEXER:-0} fused_topk=${XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK:-0}"
	    echo "==> DSV4 compress pool:   ${XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL:-0} sync=${XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC:-0}"
	    echo "==> DSV4 decode compress: main=${XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE:-0} indexer=${XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE:-0}"
	    echo "==> DSV4 indexer radix:   ${XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK:-1}"
	    echo "==> DSV4 indexer score:   warp=${XLLM_DSV4_MUSA_INDEXER_WARP_SCORE:-1} fused_radix=${XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX:-0}"
	    echo "==> DSV4 indexer query:   int8=${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8:-1} decode_only=${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY:-0} topk_override=${XLLM_DSV4_MUSA_INDEXER_TOPK_OVERRIDE:-<unset>}"
	    echo "==> DSV4 indexer int8:    fused=${XLLM_DSV4_MUSA_INDEXER_INT8_ROUNDTRIP_FUSED:-1}"
	    echo "==> DSV4 partial RoPE:    fused=${XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE:-1} max_tokens=${XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS:-4}"
	    echo "==> DSV4 q RMSNorm:       generic_cuda=${XLLM_DSV4_MUSA_CUDA_RMS_NORM:-1}"
	    echo "==> DSV4 indexer batch:   sparse_prefill=${XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL:-0} persistent=${XLLM_DSV4_MUSA_PERSISTENT_INDEXER_STATE:-1}"
    echo "==> DSV4 SP prefill:      packed_gather=${XLLM_DSV4_MUSA_SP_PACKED_COMPRESSOR_GATHER:-0} fused_projection=${XLLM_DSV4_MUSA_SP_FUSED_COMPRESSOR_PROJECTION:-0} reuse_ids=${XLLM_DSV4_MUSA_SP_REUSE_GLOBAL_INPUT_IDS:-0} moe_rs=${XLLM_DSV4_MUSA_SP_TP_MOE_REDUCE_SCATTER:-0} rs_direct=${XLLM_DSV4_MUSA_SP_TP_MOE_RS_DIRECT_OUTPUT:-0}"
    echo "==> DSV4 compressor state: persistent=${XLLM_DSV4_MUSA_PERSISTENT_COMPRESSOR_STATE:-1}"
    echo "==> DSV4 prefill overlap:  compressor/indexer=${XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP:-0}"
	    echo "==> DSV4 Mate prefill:    ${XLLM_DSV4_MUSA_MATE_PREFILL:-0} runs=${XLLM_DSV4_MUSA_MATE_PREFILL_REDUNDANT_RUNS:-1} max_seq=${XLLM_DSV4_MUSA_MATE_PREFILL_MAX_SEQ_LEN:-8192} sync=${XLLM_DSV4_MUSA_MATE_PREFILL_SYNC:-0} device_metadata=${XLLM_DSV4_MUSA_C128_DEVICE_METADATA:-1}"
    echo "==> DSV4 Mate C4 prefill: ${XLLM_DSV4_MUSA_MATE_C4_PREFILL:-0} h8_use_h16=${XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_USE_H16:-1} h8_max_seq=${XLLM_DSV4_MUSA_MATE_C4_PREFILL_H8_MAX_SEQ_LEN:-512} sync=${XLLM_DSV4_MUSA_MATE_C4_PREFILL_SYNC:-0}"
    echo "==> DSV4 Mate DSA:        ${XLLM_DSV4_MUSA_MATE_FUSED_DSA:-0} h8=${XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8:-0} h8_sync=${XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8_SYNC:-0} multi_sequence=${XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE:-0}"
	    echo "==> DSV4 Mate FlashMLA:   ${XLLM_DSV4_MUSA_MATE_FLASHMLA:-0} direct=${XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT:-1} layout=${XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT:-0} kv_range=${XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN:-192}..${XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN:-4096} zero_copy=${XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY:-0}"
	    echo "==> DSV4 fused HC pre:     ${XLLM_DSV4_MUSA_FUSED_HC_PRE_DECODE:-1} (T=1 decode; 0 disables)"
	    echo "==> DSV4 fused HC+norm:   ${XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM:-0} (experimental; 0 keeps MUSA RMSNorm)"
	    echo "==> DSV4 Mate HC pre:     ${XLLM_DSV4_MUSA_MATE_HC_PRE:-0} uri=${XLLM_DSV4_MUSA_MATE_HC_PRE_URI:-mhc_prenorm_ops}"
	    echo "==> DSV4 Mate HC finish:  ${XLLM_DSV4_MUSA_MATE_HC_FINISH_AOT:-0} (experimental T=1 big-fuse AOT)"
	    echo "==> DSV4 paged decode:    ${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE:-0} max_total=${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN:-0} warp=${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED:-0}/${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN:-0}"
	    echo "==> DSV4 sync delay us:   ${XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US:-0}"
	    echo "==> DSV4 FP4 MoE backend: ${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND:-internal}"
	    echo "==> DSV4 FP4 decode threads: ${XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS:-128}"
	    echo "==> DSV4 FP4 pair dequant: ${XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT:-1}"
	    echo "==> DSV4 FP4 T=1 route loop: ${XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP:-1} blocks=${XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP_BLOCKS:-2048}"
	    echo "==> DSV4 FP4 scale group: ${XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP:-1} (fallback=0)"
	    echo "==> DSV4 FP4 warp rows:   ${XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS:-0} (experimental)"
	    echo "==> DSV4 FP4 SGL GEMV:    ${XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV:-0} max_tokens=${XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV_MAX_TOKENS:-4} block_n=${XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV_BLOCK_N:-4} (experimental)"
	    echo "==> DSV4 FP8 KV roundtrip: ${XLLM_DSV4_MUSA_FP8_ROUNDTRIP_FUSED:-1} (fused MUSA kernel)"
	    echo "==> DSV4 Mate8 T=1 cache: ${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE:-0} static=${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE:-0} slots=${XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS:-8}"
	    echo "==> DSV4 Gate GEMV:       ${XLLM_DSV4_MUSA_FUSED_GATE_GEMV:-1} max_tokens=${XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS:-4} threads=${XLLM_DSV4_MUSA_GATE_GEMV_THREADS:-256}"
    echo "==> DSV4 Mate FP8 Linear: ${XLLM_DSV4_MUSA_MATE_FP8_LINEAR:-0}"
    echo "==> DSV4 Mate FP8 MoE:    ${XLLM_DSV4_MUSA_MATE_FP8_MOE:-1} capacity_factor=${XLLM_DSV4_MUSA_FP8_MOE_CAPACITY_FACTOR:-8.0} fused_prepare=${XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE:-1} fused_swiglu_quant=${XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT:-1}@${XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS:-1024} fused_restore_combine=${XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE:-0} reference=${XLLM_DSV4_MUSA_FP8_MOE_REFERENCE:-0}"
    echo "==> DSV4 TP grouped MoE:  decode=${XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE:-0} masked=${XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE:-0} gemv=${XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE:-0}"
    echo "==> DSV4 MoE overlap:     prefill_shared=${XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED:-0} decode_shared=${XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED:-0}"
    echo "==> DSV4 MoE TP custom AR: out_of_place=${XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE:-0} mccl_last_n=${XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS:-0}"
	    echo "==> DSV4 FP4 MoE tokens:  max=${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS:-1} fp8_min=${XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS:-0}"
	  fi
  echo "==> MUSA_VISIBLE_DEVICES: ${MUSA_VISIBLE_DEVICES:-<unset>}"
  echo "==> HTTP port:            ${PORT}"
  echo "==> FLASHINFER_OPS_PATH:  ${FLASHINFER_OPS_PATH}"
  echo "==> PG test timeout:      ${XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS}s"
  echo "==> LD_PRELOAD:           ${XLLM_LD_PRELOAD:-<unset>}"

  if [[ "${XLLM_USE_CUSTOM_ALLREDUCE:-0}" == "1" &&
        ! -f "${XLLM_CUSTOM_ALLREDUCE_SO:-}" ]]; then
    echo "WARNING: custom allreduce requested but .so is missing; xLLM will fall back to MCCL: ${XLLM_CUSTOM_ALLREDUCE_SO:-<unset>}" >&2
  fi

  if [[ ! -f "${model_path}/config.json" ]]; then
    echo "ERROR: missing ${model_path}/config.json" >&2
    exit 1
  fi

  if [[ "$head_dim" -le 0 ]]; then
    echo "ERROR: could not determine head_dim from ${model_path}/config.json" >&2
    exit 1
  fi

  if [[ ! -d "${FLASHINFER_OPS_PATH}" ]]; then
    echo "WARNING: FLASHINFER_OPS_PATH does not exist: ${FLASHINFER_OPS_PATH}" >&2
  elif [[ "$model_type" == "deepseek_v4" ]]; then
    if ! check_deepseek_ops "$FLASHINFER_OPS_PATH"; then
      return 1
    fi
  else
    check_flashinfer_ops "$head_dim" "$FLASHINFER_OPS_PATH"
  fi

  if [[ "$MODEL_NAME" == Qwen3.5-* || "$MODEL_NAME" == qwen3.5-* ]]; then
    echo "NOTE: Qwen3.5 hybrid (GDN + full-attn) may still fail on first token" >&2
    echo "      after startup (torch_musa IndexSelect on linear-attn path)." >&2
  fi
}

run_xllm() {
  local model_path="$1"
  local xllm_bin="$2"
  local log_file="$3"
  local model_type="$4"
  local devices_arg="$5"

  model_runtime_flags "$MODEL_NAME" "$model_type"

  local -a cmd=(
    "$xllm_bin"
    "--model=${model_path}"
    "--model_id=${MODEL_NAME}"
    "--backend=llm"
    "--devices=${devices_arg}"
    "--port=${PORT}"
    "--master_node_addr=${MASTER_NODE_ADDR}"
    "--nnodes=${NNODES}"
    "--node_rank=${NODE_RANK}"
    "--dp_size=${DP_SIZE}"
    "--ep_size=${EP_SIZE}"
    "--cp_size=${CP_SIZE}"
    "--communication_backend=${COMMUNICATION_BACKEND}"
    "--block_size=${BLOCK_SIZE}"
    "--max_memory_utilization=${MAX_MEMORY_UTILIZATION}"
    "--enable_prefix_cache=${ENABLE_PREFIX_CACHE}"
    "--enable_in_batch_prefix_cache=${ENABLE_IN_BATCH_PREFIX_CACHE}"
    "--enable_chunked_prefill=${ENABLE_CHUNKED_PREFILL:-false}"
    "--enable_prefill_sp=${ENABLE_PREFILL_SP:-false}"
    "--enable_schedule_overlap=${ENABLE_SCHEDULE_OVERLAP:-true}"
  )

  # Older prelinked xLLM binaries do not expose the optional DSV4 prefix
  # snapshot flag. Keep the launcher usable with those binaries while still
  # passing the flag to builds that implement it.
  if binary_supports_flag "$xllm_bin" "--dsv4_prefix_cache_rate"; then
    cmd+=("--dsv4_prefix_cache_rate=${DSV4_PREFIX_CACHE_RATE}")
  fi

  if [[ -n "$MAX_SEQS_PER_BATCH" ]]; then
    cmd+=("--max-seqs-per-batch=${MAX_SEQS_PER_BATCH}")
  fi

  if [[ -n "${MAX_TOKENS_PER_BATCH:-}" ]]; then
    cmd+=("--max_tokens_per_batch=${MAX_TOKENS_PER_BATCH}")
  fi

  if [[ -n "${MAX_TOKENS_PER_CHUNK_FOR_PREFILL:-}" ]]; then
    cmd+=("--max_tokens_per_chunk_for_prefill=${MAX_TOKENS_PER_CHUNK_FOR_PREFILL}")
  fi

  if [[ -n "$MAX_CONCURRENT_REQUESTS" ]]; then
    cmd+=("--max_concurrent_requests=${MAX_CONCURRENT_REQUESTS}")
  fi

  # The torch backend is the usable in-process profiler on MUSA. Keep it
  # opt-in because Kineto changes launch timing and can perturb latency.
  if [[ "${ENABLE_ONLINE_PROFILE:-0}" == "1" ]]; then
    cmd+=("--enable_online_profile=true")
    cmd+=("--profile_backend=${PROFILE_BACKEND:-torch}")
    cmd+=("--profile_dir=${PROFILE_DIR:-${LOG_DIR}/profile}")
    echo "==> Online profile: backend=${PROFILE_BACKEND:-torch} dir=${PROFILE_DIR:-${LOG_DIR}/profile}"
  fi

  # Graph mode (MUSA Graph / CUDA Graph API via torch_musa). Decode-only.
  #   ENABLE_GRAPH=1 bash run_xllm_musa.sh ...
  # Disable VMM pool on first bring-up if capture fails:
  #   ENABLE_GRAPH=1 ENABLE_GRAPH_VMM_POOL=0 bash run_xllm_musa.sh ...
  if [[ "${ENABLE_GRAPH:-0}" == "1" ]]; then
    cmd+=("--enable_graph=true")
    if [[ "$DECODE_PIECEWISE_GRAPH" == "1" ]]; then
      cmd+=("--enable_prefill_piecewise_graph=true")
      echo "==> Decode graph: DeepSeek piecewise attention/MoE isolation enabled"
    fi
    if [[ "${ENABLE_GRAPH_DECODE_NO_PADDING:-1}" == "1" ]]; then
      cmd+=("--enable_graph_mode_decode_no_padding=true")
    fi
    if [[ "${ENABLE_GRAPH_VMM_POOL:-0}" == "1" ]]; then
      cmd+=("--enable_graph_vmm_pool=true")
    else
      cmd+=("--enable_graph_vmm_pool=false")
    fi
    if [[ -n "${MAX_TOKENS_FOR_GRAPH_MODE:-}" ]]; then
      cmd+=("--max_tokens_for_graph_mode=${MAX_TOKENS_FOR_GRAPH_MODE}")
    fi
    echo "==> Graph mode: enable_graph=true vmm_pool=${ENABLE_GRAPH_VMM_POOL:-0}"
  fi

  # Speculative decoding. Defaults: off. To enable MTP for a model with
  # bundled draft weights (e.g. Qwen3.5-27B):
  #   NUM_SPECULATIVE_TOKENS=1 SPECULATIVE_ALGORITHM=MTP \
  #   DRAFT_MODEL_PATH="$model_path" DRAFT_DEVICES="musa:${DEVICE_INDEX}" \
  #     bash run_xllm_musa.sh ...
  # Suffix decoding needs no draft model; just set NUM_SPECULATIVE_TOKENS>0
  # and SPECULATIVE_ALGORITHM=Suffix.
  local num_spec="${NUM_SPECULATIVE_TOKENS:-0}"
  if [[ "$num_spec" -gt 0 ]]; then
    cmd+=("--num_speculative_tokens=${num_spec}")
    cmd+=("--speculative_algorithm=${SPECULATIVE_ALGORITHM:-MTP}")
    if [[ -n "${DRAFT_MODEL_PATH:-}" ]]; then
      cmd+=("--draft_model=${DRAFT_MODEL_PATH}")
    fi
    cmd+=("--draft_devices=${DRAFT_DEVICES:-musa:${DEVICE_INDEX}}")
    echo "==> Speculative decoding: algo=${SPECULATIVE_ALGORITHM:-MTP} k=${num_spec}"
    if [[ -n "${DRAFT_MODEL_PATH:-}" ]]; then
      echo "==> Draft model:           ${DRAFT_MODEL_PATH}"
      echo "==> Draft devices:         ${DRAFT_DEVICES:-musa:${DEVICE_INDEX}}"
    fi
  fi

  if [[ "$MODEL_NAME" == Qwen3.5-* || "$MODEL_NAME" == qwen3.5-* ]]; then
    if binary_supports_flag "$xllm_bin" "--enable_mate_gdn_decode"; then
      cmd+=("--enable_mate_gdn_decode")
      echo "==> Qwen3.5 GDN: mate decode enabled (prefill uses chunk_gated_delta_rule)"
    else
      echo "==> Qwen3.5 GDN: binary does not support --enable_mate_gdn_decode; skipping"
    fi
    # The in-house single-launch fused decode kernel is ON BY DEFAULT
    # (--enable_fused_gdn_decode=true in execution_config.cpp) and takes
    # precedence over the mate path at the layer level. Keep the mate flag
    # above so ENABLE_FUSED_GDN_DECODE=0 (the rollback path below) silently
    # lands on mate.
    if [[ "${ENABLE_FUSED_GDN_DECODE:-1}" -eq 0 ]]; then
      cmd+=("--noenable_fused_gdn_decode")
      echo "==> Qwen3.5 GDN: in-house fused decode DISABLED via ENABLE_FUSED_GDN_DECODE=0 (falling back to mate FFI decode)"
    else
      echo "==> Qwen3.5 GDN: in-house fused decode kernel enabled by default (overrides mate)"
    fi
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "==> Dry run; command:"
    if [[ -n "${XLLM_LD_PRELOAD:-}" ]]; then
      printf ' %q' env "LD_PRELOAD=${XLLM_LD_PRELOAD}"
    fi
    printf ' %q' "${cmd[@]}"
    echo
    return
  fi

  if [[ "$BACKGROUND" -eq 1 ]]; then
    mkdir -p "$LOG_DIR"
    echo "==> Starting xLLM in background; log: ${log_file}"
    if [[ -n "${XLLM_LD_PRELOAD:-}" ]]; then
      nohup env "LD_PRELOAD=${XLLM_LD_PRELOAD}" "${cmd[@]}" >"$log_file" 2>&1 < /dev/null &
    else
      nohup "${cmd[@]}" >"$log_file" 2>&1 < /dev/null &
    fi
    local pid="$!"
    echo "==> PID: ${pid}"
    echo "==> Tail log: tail -f ${log_file}"
    echo "==> After 'Application startup complete', test:"
    echo "curl http://127.0.0.1:${PORT}/v1/completions \\"
    echo "  -H 'Content-Type: application/json' \\"
    echo "  -d '{\"model\":\"${MODEL_NAME}\",\"prompt\":\"Hello\",\"max_tokens\":16,\"temperature\":0}'"
  else
    echo "==> Starting xLLM in foreground (model loads now; Ctrl+C to stop)"
    if [[ -n "${XLLM_LD_PRELOAD:-}" ]]; then
      exec env "LD_PRELOAD=${XLLM_LD_PRELOAD}" "${cmd[@]}"
    else
      exec "${cmd[@]}"
    fi
  fi
}

main() {
  setup_runtime_env
  local model_path head_dim model_type xllm_bin devices_arg log_slug
  model_path="$(resolve_model_path)"
  head_dim="$(detect_head_dim "$model_path")"
  model_type="$(detect_model_type "$model_path")"
  devices_arg="$(resolve_devices_arg)"
  export FLASHINFER_OPS_PATH="$(resolve_flashinfer_ops_path "$head_dim" "$model_type")"
  xllm_bin="$(resolve_xllm_bin)"
  preflight "$model_path" "$xllm_bin" "$head_dim" "$model_type" "$devices_arg"
  log_slug="$(echo "$MODEL_NAME" | tr '/ ' '__')"
  run_xllm "$model_path" "$xllm_bin" "${LOG_DIR}/xllm_${log_slug}.log" "$model_type" "$devices_arg"
}

main "$@"
