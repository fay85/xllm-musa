#!/bin/bash
# Start DeepSeek-V4-Flash on MUSA and run deterministic accuracy cases.
# Optionally compare the fused path against the serial grouped reference path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --fused-only       Run only the fused path checks. This is the default.
  --with-fallback    Also run the serial grouped fallback reference and compare.
  --fallback-only    Run only the fallback path checks.
  --list-cases       Print the fixed accuracy cases and exit.
  -h, --help         Show this help.

Important environment variables:
  MODEL_PATH               Default: /data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash
  MODEL_NAME               Default: DeepSeek-V4-Flash
  XLLM_BIN                 Default: this repo's build/lib.../xllm binary
  FLASHINFER_OPS_PATH      Default: /workspace/mate_cached_ops
  MUSA_VISIBLE_DEVICES     Default: 2,5,6,7
  DP_SIZE, EP_SIZE, CP_SIZE Default: 1, <number of visible GPUs>, 1
  FUSED_PORT               Default: 8033
  FALLBACK_PORT            Default: 8034
  FUSED_MASTER_PORT        Default: 9798
  FALLBACK_MASTER_PORT     Default: 9799
  RESULT_DIR               Default: log/accuracy_smoke_<timestamp>
  ACCURACY_SUITE           Default: smoke; choices: smoke, extended, all
  ACCURACY_CASES           Optional comma-separated case names to run.
  ACCURACY_REPEAT          Repeat each selected case in one service; default: 1.
  ISOLATE_CASES            Default: 1; set to 0 to reuse one service for selected cases.
  XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES
                           Defaulted by run_xllm_musa.sh to 0 for DeepSeek-V4.
                           Set explicit stage names only when debugging async
                           attention/output-projection failures.
  XLLM_DSV4_MUSA_SPLIT_OB_PROJ
                           Defaulted by run_xllm_musa.sh to 1 for DeepSeek-V4 to split
                           wo_b into local matmul plus explicit TP reduce.
  XLLM_DSV4_MUSA_SYNC_LAYER_STAGES
                           Defaulted by run_xllm_musa.sh to 0 for DeepSeek-V4.
                           Set to all only when localizing asynchronous failures.
  XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC
                           Defaulted to 0. Set to 1 to fence before and after
                           the MoE EP all-reduce while debugging.
  XLLM_DSV4_MUSA_SYNC_TRACE=1 logs every enabled sync point.
  XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=0 disables the grouped FP4 MoE path.
                           It is enabled by default.
  XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS limits that path; default: 0
                           (unbounded).
  XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE=1 arms the optional cached Mate16
                           FP4 MoE backend inside fp4_moe_ops.so.
                           It is currently for single-op debugging only.
  XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_UNSAFE=1 is also required to run the
                           cached Mate16 path; do not enable it for accuracy
                           smoke/full-service validation yet.
  XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_ENTRY_BYTES
                           Limits one cached dequantized weight entry; default: 1GiB.
                           Full-size DSV4 entries normally exceed this and fall back.
  XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_ENTRIES
                           Limits cached dequantized weight entries; default: 1.
  XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_BYTES
                           Limits cached dequantized weight bytes; default: 4GiB.
  XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED=1 enables the experimental
                           short-sequence paged decode fused kernel.
  XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN
                           Limits the experimental paged decode path; default: 512.
                           Values above 512 are clamped unless
                           XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_ALLOW_UNSAFE_LONG=1
                           is also set for debugging.
  FALLBACK_GROUPED_FP4_GEMM=1 enables grouped FP4 in fallback mode; default: 1.
  FALLBACK_GROUPED_FP4_GEMM_SERIAL=1 uses the serial grouped reference kernels; default: 1.
  FALLBACK_FUSED_FP4_UNPACK=1 keeps the fused FP4 unpack kernel in non-grouped fallback mode.
  FALLBACK_DISABLE_ALL_FUSED=1 disables fused FP4 unpack, topk, and route in fallback.
  AGGRESSIVE_CLEANUP=1 kills all xllm/spawn_worker processes before/after modes.

Examples:
  bash $0
  MUSA_VISIBLE_DEVICES=2,5,6,7 bash $0
  XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=1 bash $0
  FALLBACK_DISABLE_ALL_FUSED=1 bash $0 --fallback-only
EOF
}

RUN_FUSED=1
RUN_FALLBACK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fused-only)
      RUN_FALLBACK=0
      shift
      ;;
    --with-fallback)
      RUN_FALLBACK=1
      shift
      ;;
    --fallback-only)
      RUN_FUSED=0
      RUN_FALLBACK=1
      shift
      ;;
    --list-cases)
      python3 tools/deepseek_v4_flash_accuracy_cases.py list
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# shellcheck source=kill_zombie_xllm.sh
source "${SCRIPT_DIR}/kill_zombie_xllm.sh"

count_visible_devices() {
  local visible="$1"
  if [[ -z "$visible" ]]; then
    echo 1
    return
  fi
  awk -F',' '{print NF}' <<< "$visible"
}

timestamp="$(date +%Y%m%d_%H%M%S)"
MODEL_PATH="${MODEL_PATH:-/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4-Flash}"
XLLM_BIN="${XLLM_BIN:-${SCRIPT_DIR}/build/lib.linux-x86_64-cpython-310/xllm/xllm}"
FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}"
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-2,5,6,7}"
DP_SIZE="${DP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-$(count_visible_devices "$MUSA_VISIBLE_DEVICES")}"
CP_SIZE="${CP_SIZE:-1}"
FUSED_PORT="${FUSED_PORT:-8033}"
FALLBACK_PORT="${FALLBACK_PORT:-8034}"
FUSED_MASTER_PORT="${FUSED_MASTER_PORT:-9798}"
FALLBACK_MASTER_PORT="${FALLBACK_MASTER_PORT:-9799}"
MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.70}"
MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-1}"
MAX_TOKENS_PER_BATCH="${MAX_TOKENS_PER_BATCH:-}"
MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-1}"
PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
START_TIMEOUT_SECONDS="${START_TIMEOUT_SECONDS:-600}"
REQUEST_TIMEOUT_SECONDS="${REQUEST_TIMEOUT_SECONDS:-300}"
RESULT_DIR="${RESULT_DIR:-${SCRIPT_DIR}/log/accuracy_smoke_${timestamp}}"
ACCURACY_SUITE="${ACCURACY_SUITE:-smoke}"
FALLBACK_DISABLE_ALL_FUSED="${FALLBACK_DISABLE_ALL_FUSED:-0}"
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM="${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM:-1}"
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS="${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS:-0}"
FALLBACK_FUSED_FP4_UNPACK="${FALLBACK_FUSED_FP4_UNPACK:-1}"
FALLBACK_GROUPED_FP4_GEMM="${FALLBACK_GROUPED_FP4_GEMM:-1}"
FALLBACK_GROUPED_FP4_GEMM_SERIAL="${FALLBACK_GROUPED_FP4_GEMM_SERIAL:-1}"
AGGRESSIVE_CLEANUP="${AGGRESSIVE_CLEANUP:-0}"
ISOLATE_CASES="${ISOLATE_CASES:-1}"
ACCURACY_CASES="${ACCURACY_CASES:-}"
ACCURACY_REPEAT="${ACCURACY_REPEAT:-1}"

current_port=""
current_master_port=""
current_pid=""
cleanup_current() {
  if [[ -n "$current_pid" ]]; then
    kill -INT -- "-${current_pid}" 2>/dev/null || kill -INT "$current_pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$current_pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$current_pid" 2>/dev/null; then
      kill -TERM -- "-${current_pid}" 2>/dev/null || kill -TERM "$current_pid" 2>/dev/null || true
      sleep 5
    fi
    if kill -0 "$current_pid" 2>/dev/null; then
      kill -KILL -- "-${current_pid}" 2>/dev/null || kill -KILL "$current_pid" 2>/dev/null || true
    fi
  fi

  if [[ -n "$current_port" || -n "$current_master_port" ]]; then
    wait_ports_free "$current_port" "$current_master_port" || {
      if [[ "$AGGRESSIVE_CLEANUP" == "1" ]]; then
        kill_zombie_xllm "$current_port" "$current_master_port" || true
      else
        true
      fi
    }
  fi
}
trap cleanup_current EXIT INT TERM

prepare_ports() {
  local port="$1"
  local master_port="$2"
  if port_in_use "$port" || port_in_use "$master_port"; then
    if [[ "$AGGRESSIVE_CLEANUP" == "1" ]]; then
      kill_zombie_xllm "$port" "$master_port" || return 1
    else
      echo "FAIL: port ${port} or ${master_port} is busy." >&2
      echo "      Stop that service first, or rerun with AGGRESSIVE_CLEANUP=1." >&2
      return 1
    fi
  fi
}

ready_probe() {
  local port="$1"
  python3 - "$port" "$MODEL_NAME" <<'PY'
import json
import sys
import urllib.request

port, model = sys.argv[1], sys.argv[2]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 2,
    "temperature": 0,
}
try:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    sys.exit(0 if data.get("choices") and data.get("usage") else 1)
except Exception:
    sys.exit(1)
PY
}

wait_ready() {
  local port="$1"
  local log_file="${2:-}"
  local waited=0
  until {
    if [[ -n "$log_file" && -f "$log_file" ]]; then
      grep -aq "Application startup complete" "$log_file"
    else
      ready_probe "$port"
    fi
  }; do
    if [[ -n "$current_pid" ]] && ! kill -0 "$current_pid" 2>/dev/null; then
      if ready_probe "$port"; then
        break
      fi
      if [[ -n "$log_file" && -f "$log_file" ]] &&
         grep -aq "Application startup complete" "$log_file"; then
        break
      fi
      echo "FAIL: server process ${current_pid} exited before port ${port} became ready" >&2
      if [[ -n "$log_file" && -f "$log_file" ]]; then
        echo "----- tail ${log_file} -----" >&2
        tail -n 80 "$log_file" >&2 || true
        echo "----- end tail -----" >&2
      fi
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
    if [[ "$waited" -ge "$START_TIMEOUT_SECONDS" ]]; then
      echo "FAIL: server on port ${port} did not become ready within ${START_TIMEOUT_SECONDS}s" >&2
      return 1
    fi
  done
  sleep 2
  echo "==> server on port ${port} ready after ${waited}s"
}

run_mode_once() {
  local mode="$1"
  local fp4_unpack="$2"
  local port="$3"
  local master_port="$4"
  local report="$5"
  local case_name="${6:-}"
  local case_suffix="_all"
  if [[ -n "$case_name" ]]; then
    case_suffix="_${case_name}"
  fi
  local mode_log_dir="${RESULT_DIR}/${mode}${case_suffix}_logs"
  local url="http://127.0.0.1:${port}/v1/chat/completions"
  local start_output=""
  local grouped_fp4="$XLLM_DSV4_MUSA_GROUPED_FP4_GEMM"
  local grouped_fp4_serial="0"

  echo
  echo "######## ${mode}${case_suffix}: start ########"
  current_port="$port"
  current_master_port="$master_port"
  current_pid=""
  prepare_ports "$port" "$master_port"

  local -a extra_env=()
  if [[ "$mode" == "fallback" && "$FALLBACK_DISABLE_ALL_FUSED" == "1" ]]; then
    extra_env+=(
      "XLLM_DSV4_MUSA_FUSED_TOPK=0"
      "XLLM_DSV4_MUSA_FUSED_ROUTE=0"
    )
    grouped_fp4="$FALLBACK_GROUPED_FP4_GEMM"
  elif [[ "$mode" == "fallback" ]]; then
    grouped_fp4="$FALLBACK_GROUPED_FP4_GEMM"
    grouped_fp4_serial="$FALLBACK_GROUPED_FP4_GEMM_SERIAL"
    extra_env+=(
      "XLLM_DSV4_MUSA_FUSED_TOPK=1"
      "XLLM_DSV4_MUSA_FUSED_ROUTE=1"
    )
  else
    extra_env+=(
      "XLLM_DSV4_MUSA_FUSED_TOPK=1"
      "XLLM_DSV4_MUSA_FUSED_ROUTE=1"
    )
  fi

  local -a start_args=(
    --background
    --dp-size "$DP_SIZE"
    --ep-size "$EP_SIZE"
    --cp-size "$CP_SIZE"
    --port "$port"
    --max-memory-utilization "$MAX_MEMORY_UTILIZATION"
    --max-seqs-per-batch "$MAX_SEQS_PER_BATCH"
    --max-concurrent-requests "$MAX_CONCURRENT_REQUESTS"
    --master-node-addr "127.0.0.1:${master_port}"
  )
  if [[ -n "$MAX_TOKENS_PER_BATCH" ]]; then
    start_args+=(--max-tokens-per-batch "$MAX_TOKENS_PER_BATCH")
  fi

  start_output="$(env \
    "XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1" \
    "XLLM_DSV4_MUSA_FUSED_FP4_UNPACK=${fp4_unpack}" \
    "XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=${grouped_fp4}" \
    "XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL=${grouped_fp4_serial}" \
    "XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS=${XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS}" \
    "${extra_env[@]}" \
    "PYTORCH_MUSA_ALLOC_CONF=${PYTORCH_MUSA_ALLOC_CONF}" \
    "XLLM_BIN=${XLLM_BIN}" \
    "MODEL_PATH=${MODEL_PATH}" \
    "MODEL_NAME=${MODEL_NAME}" \
    "FLASHINFER_OPS_PATH=${FLASHINFER_OPS_PATH}" \
    "MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES}" \
    "MAX_MEMORY_UTILIZATION=${MAX_MEMORY_UTILIZATION}" \
    "MAX_SEQS_PER_BATCH=${MAX_SEQS_PER_BATCH}" \
    "MAX_TOKENS_PER_BATCH=${MAX_TOKENS_PER_BATCH}" \
    "MAX_CONCURRENT_REQUESTS=${MAX_CONCURRENT_REQUESTS}" \
    "LOG_DIR=${mode_log_dir}" \
    bash run_xllm_musa.sh "${start_args[@]}")"
  printf '%s\n' "$start_output"
  current_pid="$(awk '/==> PID:/ {print $3}' <<< "$start_output" | tail -1)"
  if [[ -z "$current_pid" ]]; then
    echo "FAIL: could not parse xLLM PID from run_xllm_musa.sh output" >&2
    return 1
  fi

  wait_ready "$port" "${mode_log_dir}/xllm_${MODEL_NAME}.log"
  local -a accuracy_args=(
    tools/deepseek_v4_flash_accuracy_cases.py
    run
    --url "$url"
    --model "$MODEL_NAME"
    --suite "$ACCURACY_SUITE"
    --request-timeout "$REQUEST_TIMEOUT_SECONDS"
    --repeat "$ACCURACY_REPEAT"
    --output "$report"
  )
  if [[ -n "$case_name" ]]; then
    accuracy_args+=(--case "$case_name")
  elif [[ -n "$ACCURACY_CASES" ]]; then
    while IFS= read -r selected_case; do
      [[ -n "$selected_case" ]] || continue
      accuracy_args+=(--case "$selected_case")
    done < <(tr ',' '\n' <<< "$ACCURACY_CASES" | awk 'NF { print $1 }')
  fi
  python3 "${accuracy_args[@]}"

  echo "######## ${mode}${case_suffix}: stop ########"
  cleanup_current
  if [[ "$AGGRESSIVE_CLEANUP" == "1" ]]; then
    kill_zombie_xllm "$port" "$master_port" || true
  fi
  current_port=""
  current_master_port=""
  current_pid=""
  echo "==> wrote ${report}"
}

list_case_names() {
  if [[ -n "$ACCURACY_CASES" ]]; then
    tr ',' '\n' <<< "$ACCURACY_CASES" | awk 'NF { print $1 }'
    return
  fi
  python3 tools/deepseek_v4_flash_accuracy_cases.py list |
    awk -v suite="$ACCURACY_SUITE" 'BEGIN { FS = "\t" } suite == "all" || $2 == suite { print $1 }'
}

run_mode() {
  local mode="$1"
  local fp4_unpack="$2"
  local port="$3"
  local master_port="$4"
  local report="${RESULT_DIR}/${mode}.json"

  if [[ "$ISOLATE_CASES" != "1" ]]; then
    run_mode_once "$mode" "$fp4_unpack" "$port" "$master_port" "$report"
    return
  fi

  local -a case_names=()
  mapfile -t case_names < <(list_case_names)
  if [[ "${#case_names[@]}" -eq 0 ]]; then
    echo "FAIL: no cases selected for ACCURACY_SUITE=${ACCURACY_SUITE}" >&2
    return 1
  fi

  local -a case_reports=()
  local case_name
  for case_name in "${case_names[@]}"; do
    local case_report="${RESULT_DIR}/${mode}_${case_name}.json"
    run_mode_once "$mode" "$fp4_unpack" "$port" "$master_port" "$case_report" "$case_name"
    case_reports+=("$case_report")
    sleep 3
  done

  python3 tools/deepseek_v4_flash_accuracy_cases.py merge \
    --output "$report" \
    "${case_reports[@]}"
  echo "==> wrote ${report}"
}

mkdir -p "$RESULT_DIR"
echo "==> result dir: ${RESULT_DIR}"
echo "==> devices: ${MUSA_VISIBLE_DEVICES}; parallel dp=${DP_SIZE} ep=${EP_SIZE} cp=${CP_SIZE}"
echo "==> model: ${MODEL_PATH}"
echo "==> xllm: ${XLLM_BIN}"

fused_report="${RESULT_DIR}/fused.json"
fallback_report="${RESULT_DIR}/fallback.json"

if [[ "$RUN_FUSED" == "1" ]]; then
  run_mode "fused" "1" "$FUSED_PORT" "$FUSED_MASTER_PORT"
fi

if [[ "$RUN_FALLBACK" == "1" ]]; then
  fallback_fp4_unpack="$FALLBACK_FUSED_FP4_UNPACK"
  if [[ "$FALLBACK_DISABLE_ALL_FUSED" == "1" ]]; then
    fallback_fp4_unpack="0"
    FALLBACK_GROUPED_FP4_GEMM="0"
    FALLBACK_GROUPED_FP4_GEMM_SERIAL="0"
  fi
  run_mode "fallback" "$fallback_fp4_unpack" "$FALLBACK_PORT" "$FALLBACK_MASTER_PORT"
fi

if [[ "$RUN_FUSED" == "1" && "$RUN_FALLBACK" == "1" ]]; then
  python3 tools/deepseek_v4_flash_accuracy_cases.py compare "$fused_report" "$fallback_report"
fi

echo
echo "ACCURACY_SMOKE: PASS"
echo "Reports: ${RESULT_DIR}"
