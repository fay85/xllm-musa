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
MODEL_ROOT="${MODEL_ROOT:-/workspace/model_weights}"
MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
PORT="${PORT:-8010}"
MASTER_NODE_ADDR="${MASTER_NODE_ADDR:-127.0.0.1:9748}"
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
MODEL_PATH="${MODEL_PATH:-}"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --background              Run xLLM in the background (logs under LOG_DIR)
  --dry-run                 Print resolved command and exit without starting xLLM
  --model-path PATH         HuggingFace model directory
  --model-name NAME         Model folder name under MODEL_ROOT (default: Qwen3-8B)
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
  --max-concurrent-requests N
                            Maximum concurrent HTTP/generation requests
  --nnodes N                Number of nodes (default: 1)
  --node-rank R             Current node rank (default: 0)
  --master-node-addr ADDR   Master node address (default: 127.0.0.1:9748)
  --musa-visible-devices N  Physical GPU(s) for MUSA_VISIBLE_DEVICES (optional)
  -h, --help                Show this help

Environment overrides:
  MODEL_ROOT, MODEL_NAME, MODEL_PATH, XLLM_BIN, FLASHINFER_OPS_PATH,
  MUSA_BACKEND_INIT_SO, MUSA_VISIBLE_DEVICES, DEVICES, DP_SIZE, EP_SIZE,
  CP_SIZE, NNODES, NODE_RANK, MASTER_NODE_ADDR, ENABLE_SCHEDULE_OVERLAP,
  BLOCK_SIZE, MAX_MEMORY_UTILIZATION, MAX_SEQS_PER_BATCH,
  MAX_CONCURRENT_REQUESTS,
  XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES, XLLM_DSV4_MUSA_SYNC_LAYER_STAGES,
  XLLM_DSV4_MUSA_SYNC_TRACE, XLLM_DSV4_MUSA_ATTENTION_TP_BARRIER,
  XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS,
  LD_PRELOAD, LOG_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --background) BACKGROUND=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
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
    --max-concurrent-requests) MAX_CONCURRENT_REQUESTS="$2"; shift 2 ;;
    --nnodes) NNODES="$2"; shift 2 ;;
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --master-node-addr) MASTER_NODE_ADDR="$2"; shift 2 ;;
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
}

detect_model_type() {
  local model_path="$1"
  python3 - "$model_path/config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
tc = cfg.get("text_config", cfg)
print(str(tc.get("model_type", "") or ""))
PY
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
  local candidate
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

  export LD_LIBRARY_PATH="/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/usr/local/mudnn/lib:${MCCL_HOME}/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}"

  # Set after head_dim is known in main(); placeholder here for help text only.
  export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/root/.cache/mate/0.2.2/mp31/cached_ops}"

  local shim
  shim="$(resolve_musa_backend_init_so || true)"
  local musa_python="/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so"
  if [[ -f "$musa_python" && -n "$shim" ]]; then
    export LD_PRELOAD="${musa_python}:${shim}${LD_PRELOAD:+:$LD_PRELOAD}"
  elif [[ -f "$musa_python" ]]; then
    export LD_PRELOAD="${musa_python}${LD_PRELOAD:+:$LD_PRELOAD}"
    echo "WARNING: libmusa_backend_init.so not found; model load may fail." >&2
  elif [[ -n "$shim" ]]; then
    export LD_PRELOAD="${shim}${LD_PRELOAD:+:$LD_PRELOAD}"
  else
    echo "WARNING: neither libmusa_python.so nor libmusa_backend_init.so found." >&2
  fi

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
    # The current DeepSeek-V4 MUSA compressed-attention fallback keeps
    # per-layer compressor history. Scheduler overlap can advance/release
    # sequence state one step out of phase and contaminate repeated requests.
    ENABLE_SCHEDULE_OVERLAP="${ENABLE_SCHEDULE_OVERLAP:-false}"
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
      export XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS="128"
    fi
    if [[ -z "${XLLM_DSV4_MUSA_FUSED_CACHE_GATHER:-}" ]]; then
      export XLLM_DSV4_MUSA_FUSED_CACHE_GATHER="1"
    fi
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
      export XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US="2000"
    fi
    if [[ -z "${XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS:-}" ]]; then
      export XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS="64"
    fi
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

  model_runtime_flags "$MODEL_NAME" "$model_type"

  echo "==> xLLM binary:           $xllm_bin"
  echo "==> Model path:           $model_path"
  echo "==> Model id:             $MODEL_NAME"
  echo "==> Model type:           ${model_type:-<unknown>}"
  echo "==> Attention head_dim:   $head_dim"
  echo "==> Devices:              ${devices_arg}"
  echo "==> Parallel:             dp=${DP_SIZE} ep=${EP_SIZE} cp=${CP_SIZE} nnodes=${NNODES} node_rank=${NODE_RANK}"
  echo "==> Block size:           ${BLOCK_SIZE:-<auto>}"
  echo "==> Schedule overlap:     ${ENABLE_SCHEDULE_OVERLAP:-true}"
	  if [[ "$model_type" == "deepseek_v4" ]]; then
	    echo "==> DSV4 layer sync:      ${XLLM_DSV4_MUSA_SYNC_LAYER_STAGES:-<disabled>}"
	    echo "==> DSV4 attention sync:  ${XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES:-<disabled>}"
	    echo "==> DSV4 MoE AR sync:     ${XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC:-<disabled>}"
	    echo "==> DSV4 TP barrier:      ${XLLM_DSV4_MUSA_ATTENTION_TP_BARRIER:-<disabled>}"
	    echo "==> DSV4 split o_b proj:  ${XLLM_DSV4_MUSA_SPLIT_OB_PROJ:-0}"
	    echo "==> DSV4 output chunk:    ${XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS:-128}"
	    echo "==> DSV4 fused gather:    ${XLLM_DSV4_MUSA_FUSED_CACHE_GATHER:-0}"
	    echo "==> DSV4 fused scatter:   ${XLLM_DSV4_MUSA_FUSED_CACHE_SCATTER:-0}"
	    echo "==> DSV4 paged decode:    ${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE:-0} max_total=${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN:-0} warp=${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED:-0}/${XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN:-0}"
	    echo "==> DSV4 sync delay us:   ${XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US:-0}"
	    echo "==> DSV4 FP4 MoE backend: ${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND:-internal}"
	    echo "==> DSV4 FP4 MoE tokens:  max=${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS:-1} fp8_min=${XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS:-0}"
	  fi
  echo "==> MUSA_VISIBLE_DEVICES: ${MUSA_VISIBLE_DEVICES:-<unset>}"
  echo "==> HTTP port:            ${PORT}"
  echo "==> FLASHINFER_OPS_PATH:  ${FLASHINFER_OPS_PATH}"
  echo "==> PG test timeout:      ${XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS}s"
  echo "==> LD_PRELOAD:           ${LD_PRELOAD:-<unset>}"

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
    echo "==> DeepSeek V4: skipping Qwen FlashInfer op preflight"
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
    "--block_size=${BLOCK_SIZE}"
    "--max_memory_utilization=${MAX_MEMORY_UTILIZATION}"
    "--enable_prefix_cache=false"
    "--enable_chunked_prefill=false"
    "--enable_schedule_overlap=${ENABLE_SCHEDULE_OVERLAP:-true}"
  )

  if [[ -n "$MAX_SEQS_PER_BATCH" ]]; then
    cmd+=("--max-seqs-per-batch=${MAX_SEQS_PER_BATCH}")
  fi

  if [[ -n "$MAX_CONCURRENT_REQUESTS" ]]; then
    cmd+=("--max_concurrent_requests=${MAX_CONCURRENT_REQUESTS}")
  fi

  # Graph mode (MUSA Graph / CUDA Graph API via torch_musa). Decode-only.
  #   ENABLE_GRAPH=1 bash run_xllm_musa.sh ...
  # Disable VMM pool on first bring-up if capture fails:
  #   ENABLE_GRAPH=1 ENABLE_GRAPH_VMM_POOL=0 bash run_xllm_musa.sh ...
  if [[ "${ENABLE_GRAPH:-0}" == "1" ]]; then
    cmd+=("--enable_graph=true")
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
    printf ' %q' "${cmd[@]}"
    echo
    return
  fi

  if [[ "$BACKGROUND" -eq 1 ]]; then
    mkdir -p "$LOG_DIR"
    echo "==> Starting xLLM in background; log: ${log_file}"
    nohup "${cmd[@]}" >"$log_file" 2>&1 < /dev/null &
    local pid="$!"
    echo "==> PID: ${pid}"
    echo "==> Tail log: tail -f ${log_file}"
    echo "==> After 'Application startup complete', test:"
    echo "curl http://127.0.0.1:${PORT}/v1/completions \\"
    echo "  -H 'Content-Type: application/json' \\"
    echo "  -d '{\"model\":\"${MODEL_NAME}\",\"prompt\":\"Hello\",\"max_tokens\":16,\"temperature\":0}'"
  else
    echo "==> Starting xLLM in foreground (model loads now; Ctrl+C to stop)"
    exec "${cmd[@]}"
  fi
}

main() {
  setup_runtime_env
  local model_path head_dim model_type xllm_bin devices_arg log_slug
  model_path="$(resolve_model_path)"
  head_dim="$(detect_head_dim "$model_path")"
  model_type="$(detect_model_type "$model_path")"
  devices_arg="$(resolve_devices_arg)"
  export FLASHINFER_OPS_PATH="$(resolve_flashinfer_ops_path "$head_dim")"
  xllm_bin="$(resolve_xllm_bin)"
  preflight "$model_path" "$xllm_bin" "$head_dim" "$model_type" "$devices_arg"
  log_slug="$(echo "$MODEL_NAME" | tr '/ ' '__')"
  run_xllm "$model_path" "$xllm_bin" "${LOG_DIR}/xllm_${log_slug}.log" "$model_type" "$devices_arg"
}

main "$@"
