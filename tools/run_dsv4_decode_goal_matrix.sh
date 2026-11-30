#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

set -euo pipefail

goal_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
goal_matrix_lock_file="${GOAL_MATRIX_LOCK_FILE:-${goal_repo_root}/logs/.dsv4_decode_goal_matrix.lock}"
if [[ "${GOAL_MATRIX_LOCK_HELD:-0}" != "1" ]]; then
  mkdir -p "$(dirname "${goal_matrix_lock_file}")"
  exec {goal_matrix_lock_fd}>"${goal_matrix_lock_file}"
  if ! flock -n "${goal_matrix_lock_fd}"; then
    echo "ERROR: another DeepSeek-V4 matrix owns ${goal_matrix_lock_file}" >&2
    exit 75
  fi
fi
goal_experiment_dir="${GOAL_EXPERIMENT_DIR:-${goal_repo_root}/logs/goal_decode_tpot28_20260730/schedule_off_combined}"
goal_http_port="${GOAL_HTTP_PORT:-18044}"
goal_master_port="${GOAL_MASTER_PORT:-41044}"
goal_model_path="${GOAL_MODEL_PATH:-/data/nfs_shared/models/DeepSeek-V4-Flash-FP8}"
goal_model_name="${GOAL_MODEL_NAME:-DeepSeek-V4-Flash-FP8}"
goal_xllm_bin="${GOAL_XLLM_BIN:-${goal_repo_root}/build/lib.linux-x86_64-cpython-310/xllm/xllm}"
goal_ops_path="${GOAL_OPS_PATH:-/root/.cache/mate/0.2.4/mp31/cached_ops}"
goal_ep_size="${GOAL_EP_SIZE:-8}"
goal_enable_prefill_sp="${GOAL_ENABLE_PREFILL_SP:-true}"
goal_run_short="${GOAL_RUN_SHORT:-1}"
goal_short_input_tokens="${GOAL_SHORT_INPUT_TOKENS:-64}"
goal_short_output_tokens="${GOAL_SHORT_OUTPUT_TOKENS:-32}"
goal_short_count_to="${GOAL_SHORT_COUNT_TO:-16}"
goal_run_2500="${GOAL_RUN_2500:-1}"
goal_run_128="${GOAL_RUN_128:-1}"
goal_run_strict="${GOAL_RUN_STRICT:-1}"
goal_run_strict_hot="${GOAL_RUN_STRICT_HOT:-1}"
goal_run_prefix_cache="${GOAL_RUN_PREFIX_CACHE:-0}"
goal_prefix_cache_rate="${GOAL_PREFIX_CACHE_RATE:-0.6}"
goal_concurrent_prefix_cache_rate="${GOAL_CONCURRENT_PREFIX_CACHE_RATE:-0.0}"
goal_prefix_repeat_count="${GOAL_PREFIX_REPEAT_COUNT:-6}"
goal_input_sweep="${GOAL_INPUT_SWEEP:-}"
goal_sweep_repeat_count="${GOAL_SWEEP_REPEAT_COUNT:-}"
goal_repeat_2500_count="${GOAL_REPEAT_2500_COUNT:-0}"
goal_profile_after_warmup="${GOAL_PROFILE_AFTER_WARMUP:-0}"
goal_profile_warmup_count="${GOAL_PROFILE_WARMUP_COUNT:-0}"
goal_profile_during_strict_delay="${GOAL_PROFILE_DURING_STRICT_DELAY_SECONDS:-0}"
goal_profile_during_strict_duration="${GOAL_PROFILE_DURING_STRICT_DURATION_SECONDS:-5}"
goal_ready_timeout="${GOAL_READY_TIMEOUT:-120}"
goal_service_pid=""
goal_launcher_args=()

if [[ "${DECODE_PIECEWISE_GRAPH:-0}" == "1" ]]; then
  # run_xllm_musa.sh intentionally exposes this experimental mode as a CLI
  # switch, not an environment override.  Translate the matrix environment
  # knob here so the resolved service options are unambiguous in service.log.
  goal_launcher_args+=("--decode-piecewise-graph")
fi

mkdir -p "${goal_experiment_dir}"
goal_service_log="${goal_experiment_dir}/service.log"

goal_cleanup() {
  local goal_wait_iteration
  set +e
  if [[ -n "${goal_service_pid}" ]] && kill -0 -- "-${goal_service_pid}" 2>/dev/null; then
    # The launcher is a setsid leader.  Stop the whole isolated group so that
    # an early leader failure cannot orphan spawn_worker processes on devices.
    kill -TERM -- "-${goal_service_pid}" 2>/dev/null
    for goal_wait_iteration in $(seq 1 30); do
      if ! kill -0 -- "-${goal_service_pid}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 -- "-${goal_service_pid}" 2>/dev/null; then
      echo "ERROR: service did not stop after 30 seconds; killing isolated process group ${goal_service_pid}" >&2
      kill -9 -- "-${goal_service_pid}" 2>/dev/null
    fi
    wait "${goal_service_pid}" 2>/dev/null
  fi
}

goal_abort() {
  local goal_signal="$1"
  local goal_exit_code=1

  if [[ "${goal_signal}" == "INT" ]]; then
    goal_exit_code=130
  elif [[ "${goal_signal}" == "TERM" ]]; then
    goal_exit_code=143
  fi

  echo "ERROR: experiment matrix interrupted by ${goal_signal}" >&2
  goal_cleanup
  trap - EXIT
  exit "${goal_exit_code}"
}

trap goal_cleanup EXIT
trap 'goal_abort INT' INT
trap 'goal_abort TERM' TERM

if ss -ltnH "sport = :${goal_http_port}" 2>/dev/null | grep -q .; then
  echo "ERROR: HTTP port ${goal_http_port} is already in use" >&2
  exit 1
fi

# TP8/DP1 uses master+1 for world, master+2 for TP and master+11..+18
# for the eight single-rank stores. EP configurations add MoE TP/EP stores
# after that window. Check the complete derived range rather than rank0 only;
# a collision on any other rank otherwise fails after all workers are spawned.
goal_store_port_max_offset=18
if [[ "${goal_ep_size}" != "1" ]]; then
  goal_moe_tp_size=$((8 / goal_ep_size))
  goal_store_port_max_offset=$((18 + goal_ep_size + goal_moe_tp_size))
fi
for goal_store_port_offset in $(seq 0 "${goal_store_port_max_offset}"); do
  goal_store_port=$((goal_master_port + goal_store_port_offset))
  if ss -ltnH "sport = :${goal_store_port}" 2>/dev/null | grep -q .; then
    echo "ERROR: distributed store port ${goal_store_port} is already in use" >&2
    exit 1
  fi
done

echo "==> Experiment dir: ${goal_experiment_dir}"
echo "==> Service log:    ${goal_service_log}"
echo "==> HTTP/master:    ${goal_http_port}/${goal_master_port}"
echo "==> EP size:        ${goal_ep_size}"
echo "==> Prefill SP:      ${goal_enable_prefill_sp}"

setsid env \
  XLLM_DISABLE_NUMA_AFFINITY="${XLLM_DISABLE_NUMA_AFFINITY:-1}" \
  XLLM_BIN="${goal_xllm_bin}" \
  MODEL_PATH="${goal_model_path}" \
  MODEL_NAME="${goal_model_name}" \
  PORT="${goal_http_port}" \
  MASTER_NODE_ADDR="127.0.0.1:${goal_master_port}" \
  MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  DEVICES=musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7 \
  DP_SIZE=1 \
  EP_SIZE="${goal_ep_size}" \
  CP_SIZE=1 \
  ENABLE_PREFILL_SP="${goal_enable_prefill_sp}" \
  ENABLE_SCHEDULE_OVERLAP="${ENABLE_SCHEDULE_OVERLAP:-false}" \
  ENABLE_GRAPH="${ENABLE_GRAPH:-0}" \
  ENABLE_ONLINE_PROFILE="${GOAL_ENABLE_ONLINE_PROFILE:-${ENABLE_ONLINE_PROFILE:-0}}" \
  MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-1}" \
  MAX_SEQS_PER_BATCH="${MAX_SEQS_PER_BATCH:-1}" \
  MAX_MEMORY_UTILIZATION="${MAX_MEMORY_UTILIZATION:-0.8}" \
  XLLM_USE_CUSTOM_ALLREDUCE="${XLLM_USE_CUSTOM_ALLREDUCE:-1}" \
  XLLM_CUSTOM_ALLREDUCE_GROUPS="${XLLM_CUSTOM_ALLREDUCE_GROUPS:-tp}" \
  XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8="${XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8:-1}" \
  XLLM_DSV4_MUSA_MATE_FLASHMLA="${XLLM_DSV4_MUSA_MATE_FLASHMLA:-1}" \
  XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT="${XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT:-1}" \
  XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT="${XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT:-1}" \
  XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA="${XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA:-0}" \
  XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH="${XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH:-0}" \
  XLLM_DSV4_MUSA_MATE_FUSED_DSA_TRACE="${XLLM_DSV4_MUSA_MATE_FUSED_DSA_TRACE:-0}" \
  XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE="${XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE:-1}" \
  XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE="${XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE:-1}" \
  XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM="${XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM:-1}" \
  XLLM_DSV4_MUSA_MATE_HC_PRE="${XLLM_DSV4_MUSA_MATE_HC_PRE:-1}" \
  XLLM_DSV4_MUSA_MATE_HC_FINISH_AOT="${XLLM_DSV4_MUSA_MATE_HC_FINISH_AOT:-0}" \
  XLLM_DSV4_MUSA_MATE_HC_FINISH_SPLIT="${XLLM_DSV4_MUSA_MATE_HC_FINISH_SPLIT:-0}" \
  XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM="${XLLM_DSV4_MUSA_FUSED_HC_PRE_NORM:-1}" \
  XLLM_DSV4_MUSA_PIECEWISE_GRAPH_HC_WORKSPACE="${XLLM_DSV4_MUSA_PIECEWISE_GRAPH_HC_WORKSPACE:-${DECODE_PIECEWISE_GRAPH:-0}}" \
  XLLM_DSV4_MUSA_PIECEWISE_MOE_ONLY="${XLLM_DSV4_MUSA_PIECEWISE_MOE_ONLY:-0}" \
  XLLM_DSV4_MUSA_SQRTSOFTPLUS_FAST_MATH="${XLLM_DSV4_MUSA_SQRTSOFTPLUS_FAST_MATH:-1}" \
  XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE="${XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE:-0}" \
  XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE="${XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE:-0}" \
  XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE="${XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE:-0}" \
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE="${XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE:-0}" \
  XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED="${XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED:-0}" \
  XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED="${XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED:-0}" \
  XLLM_MUSA_TVMFFI_HIGH_PRIORITY="${XLLM_MUSA_TVMFFI_HIGH_PRIORITY:-0}" \
  XLLM_DSV4_MUSA_MEGA_MOE_MT1_DECODE="${XLLM_DSV4_MUSA_MEGA_MOE_MT1_DECODE:-0}" \
  XLLM_DSV4_MUSA_PIECEWISE_WHOLE_MOE_RUNNER="${XLLM_DSV4_MUSA_PIECEWISE_WHOLE_MOE_RUNNER:-0}" \
  XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE="${XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE:-0}" \
  FLASHINFER_OPS_PATH="${goal_ops_path}" \
  LOG_DIR="${goal_experiment_dir}" \
  bash "${goal_repo_root}/run_xllm_musa.sh" "${goal_launcher_args[@]}" \
  >"${goal_service_log}" 2>&1 &
goal_service_pid="$!"
echo "==> Service PID/PGID: ${goal_service_pid}"

goal_ready=0
for goal_ready_iteration in $(seq 1 "${goal_ready_timeout}"); do
  if curl -fsS --max-time 2 "http://127.0.0.1:${goal_http_port}/health" >/dev/null 2>&1; then
    goal_ready=1
    break
  fi
  if ! kill -0 "${goal_service_pid}" 2>/dev/null; then
    echo "ERROR: service exited before becoming healthy" >&2
    tail -n 120 "${goal_service_log}" >&2
    exit 1
  fi
  sleep 1
done
if [[ "${goal_ready}" -ne 1 ]]; then
  echo "ERROR: service did not become healthy in ${goal_ready_timeout} seconds" >&2
  tail -n 120 "${goal_service_log}" >&2
  exit 1
fi
echo "==> Service ready"

goal_benchmark=(
  python3 "${goal_repo_root}/tools/deepseek_v4_stream_benchmark.py"
  --url "http://127.0.0.1:${goal_http_port}/v1/chat/completions"
  --model "${goal_model_name}"
  --model-path "${goal_model_path}"
  --ignore-eos
)
if [[ "${GOAL_ALLOW_ACCURACY_FAILURE:-0}" == "1" ]]; then
  goal_benchmark+=(--allow-accuracy-failure)
fi
if [[ "${GOAL_RECORD_STREAM_CHUNKS:-0}" == "1" ]]; then
  goal_benchmark+=(--record-stream-chunks)
fi
if [[ "${GOAL_NON_STREAM:-0}" == "1" ]]; then
  goal_benchmark+=(--non-stream)
fi

if [[ "${goal_run_short}" == "1" ]]; then
  "${goal_benchmark[@]}" \
    --input-tokens "${goal_short_input_tokens}" \
    --output-tokens "${goal_short_output_tokens}" \
    --count-to "${goal_short_count_to}" --timeout 300 \
    --output "${goal_experiment_dir}/short64_32_warm.json"
fi

if [[ "${goal_run_prefix_cache}" == "1" ]]; then
  [[ "${goal_prefix_repeat_count}" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: GOAL_PREFIX_REPEAT_COUNT must be a positive integer" >&2
    exit 2
  }
  "${goal_benchmark[@]}" \
    --input-tokens "${GOAL_PREFIX_INPUT_TOKENS:-2500}" \
    --output-tokens "${GOAL_PREFIX_OUTPUT_TOKENS:-1500}" \
    --count-to "${GOAL_PREFIX_COUNT_TO:-750}" --timeout 1200 \
    --prefix-cache-rate "${goal_prefix_cache_rate}" --prompt-variant 0 \
    --output "${goal_experiment_dir}/prefix_rate${goal_prefix_cache_rate}_warm_variant00.json"
  for goal_prefix_iteration in $(seq 1 "${goal_prefix_repeat_count}"); do
    printf -v goal_prefix_suffix '%02d' "${goal_prefix_iteration}"
    "${goal_benchmark[@]}" \
      --input-tokens "${GOAL_PREFIX_INPUT_TOKENS:-2500}" \
      --output-tokens "${GOAL_PREFIX_OUTPUT_TOKENS:-1500}" \
      --count-to "${GOAL_PREFIX_COUNT_TO:-750}" --timeout 1200 \
      --prefix-cache-rate "${goal_prefix_cache_rate}" \
      --prompt-variant "${goal_prefix_iteration}" \
      --output "${goal_experiment_dir}/prefix_rate${goal_prefix_cache_rate}_hit_variant${goal_prefix_suffix}.json"
  done
fi

if [[ "${goal_profile_after_warmup}" == "1" ]]; then
  # Keep graph construction and shape-specific allocator/JIT warmup out of the
  # measured window. The short request creates/replays the decode graph; the
  # optional 2500-token requests warm the target prefill shape before tracing.
  [[ "${goal_run_short}" == "1" ]] || {
    echo "ERROR: GOAL_PROFILE_AFTER_WARMUP=1 requires GOAL_RUN_SHORT=1" >&2
    exit 2
  }
  [[ "${goal_profile_warmup_count}" =~ ^[0-9]+$ ]] || {
    echo "ERROR: GOAL_PROFILE_WARMUP_COUNT must be a non-negative integer" >&2
    exit 2
  }
  for goal_profile_warmup_iteration in $(seq 1 "${goal_profile_warmup_count}"); do
    printf -v goal_profile_warmup_suffix '%02d' "${goal_profile_warmup_iteration}"
    "${goal_benchmark[@]}" \
      --input-tokens "${GOAL_PROFILE_INPUT_TOKENS:-2500}" \
      --output-tokens 1 --count-to 1 --timeout 600 \
      --output "${goal_experiment_dir}/profile_shape_warmup_${goal_profile_warmup_suffix}.json"
  done
  curl -fsS -X POST --max-time 30 \
    "http://127.0.0.1:${goal_http_port}/start_profile"
  "${goal_benchmark[@]}" \
    --input-tokens "${GOAL_PROFILE_INPUT_TOKENS:-2500}" \
    --output-tokens "${GOAL_PROFILE_OUTPUT_TOKENS:-64}" \
    --count-to "${GOAL_PROFILE_COUNT_TO:-32}" --timeout 600 \
    --output "${goal_experiment_dir}/profile_after_warmup.json"
  curl -fsS -X POST --max-time 120 \
    "http://127.0.0.1:${goal_http_port}/stop_profile"
fi

if [[ -n "${goal_input_sweep}" ]]; then
  IFS=',' read -r -a goal_sweep_input_tokens <<<"${goal_input_sweep}"
  for goal_sweep_input_token in "${goal_sweep_input_tokens[@]}"; do
    [[ "${goal_sweep_input_token}" =~ ^[1-9][0-9]*$ ]] || {
      echo "ERROR: GOAL_INPUT_SWEEP contains invalid token count: ${goal_sweep_input_token}" >&2
      exit 2
    }
    if [[ -n "${goal_sweep_repeat_count}" ]]; then
      [[ "${goal_sweep_repeat_count}" =~ ^[1-9][0-9]*$ ]] || {
        echo "ERROR: GOAL_SWEEP_REPEAT_COUNT must be a positive integer" >&2
        exit 2
      }
      for goal_sweep_iteration in $(seq 1 "${goal_sweep_repeat_count}"); do
        printf -v goal_sweep_suffix '%02d' "${goal_sweep_iteration}"
        "${goal_benchmark[@]}" \
          --input-tokens "${goal_sweep_input_token}" \
          --output-tokens "${GOAL_SWEEP_OUTPUT_TOKENS:-128}" \
          --count-to "${GOAL_SWEEP_COUNT_TO:-64}" --timeout 1200 \
          --output "${goal_experiment_dir}/prefill${goal_sweep_input_token}_decode${GOAL_SWEEP_OUTPUT_TOKENS:-128}_repeat${goal_sweep_suffix}.json"
      done
    else
      for goal_sweep_temperature in cold hot; do
        "${goal_benchmark[@]}" \
          --input-tokens "${goal_sweep_input_token}" \
          --output-tokens "${GOAL_SWEEP_OUTPUT_TOKENS:-128}" \
          --count-to "${GOAL_SWEEP_COUNT_TO:-64}" --timeout 600 \
          --output "${goal_experiment_dir}/prefill${goal_sweep_input_token}_decode${GOAL_SWEEP_OUTPUT_TOKENS:-128}_${goal_sweep_temperature}.json"
      done
    fi
  done
fi

if [[ "${goal_repeat_2500_count}" =~ ^[1-9][0-9]*$ ]]; then
  for goal_repeat_iteration in $(seq 1 "${goal_repeat_2500_count}"); do
    printf -v goal_repeat_suffix '%02d' "${goal_repeat_iteration}"
    "${goal_benchmark[@]}" \
      --input-tokens 2500 \
      --output-tokens "${GOAL_REPEAT_OUTPUT_TOKENS:-16}" \
      --count-to "${GOAL_REPEAT_COUNT_TO:-8}" --timeout 600 \
      --output "${goal_experiment_dir}/prefill2500_decode${GOAL_REPEAT_OUTPUT_TOKENS:-16}_repeat${goal_repeat_suffix}.json"
  done
elif [[ "${goal_repeat_2500_count}" != "0" ]]; then
  echo "ERROR: GOAL_REPEAT_2500_COUNT must be a non-negative integer" >&2
  exit 2
fi

if [[ "${goal_run_2500}" == "1" ]]; then
  if [[ "${goal_run_128}" == "1" ]]; then
    "${goal_benchmark[@]}" \
      --input-tokens 2500 --output-tokens 128 --count-to 64 --timeout 300 \
      --output "${goal_experiment_dir}/prefill2500_decode128_cold.json"

    "${goal_benchmark[@]}" \
      --input-tokens 2500 --output-tokens 128 --count-to 64 --timeout 300 \
      --output "${goal_experiment_dir}/prefill2500_decode128_hot.json"
  fi

  if [[ "${goal_run_strict}" == "1" ]]; then
    if [[ "${goal_profile_during_strict_delay}" =~ ^[1-9][0-9]*$ ]]; then
      [[ "${goal_profile_during_strict_duration}" =~ ^[1-9][0-9]*$ ]] || {
        echo "ERROR: GOAL_PROFILE_DURING_STRICT_DURATION_SECONDS must be a positive integer" >&2
        exit 2
      }
      "${goal_benchmark[@]}" \
        --input-tokens 2500 --output-tokens 1500 --count-to 750 --timeout 1200 \
        --output "${goal_experiment_dir}/prefill2500_decode1500_cold.json" &
      goal_strict_benchmark_pid="$!"
      for _ in $(seq 1 "${goal_profile_during_strict_delay}"); do
        kill -0 "${goal_strict_benchmark_pid}" 2>/dev/null || break
        sleep 1
      done
      if kill -0 "${goal_strict_benchmark_pid}" 2>/dev/null; then
        curl -fsS -X POST --max-time 30 \
          "http://127.0.0.1:${goal_http_port}/start_profile"
        for _ in $(seq 1 "${goal_profile_during_strict_duration}"); do
          kill -0 "${goal_strict_benchmark_pid}" 2>/dev/null || break
          sleep 1
        done
        curl -fsS -X POST --max-time 120 \
          "http://127.0.0.1:${goal_http_port}/stop_profile"
      fi
      wait "${goal_strict_benchmark_pid}"
    else
      "${goal_benchmark[@]}" \
        --input-tokens 2500 --output-tokens 1500 --count-to 750 --timeout 1200 \
        --output "${goal_experiment_dir}/prefill2500_decode1500_cold.json"
    fi

    if [[ "${goal_run_strict_hot}" == "1" ]]; then
      "${goal_benchmark[@]}" \
        --input-tokens 2500 --output-tokens 1500 --count-to 750 --timeout 1200 \
        --output "${goal_experiment_dir}/prefill2500_decode1500_hot.json"
    fi
  fi
fi

# Optional in-process service gates for real concurrent traffic.  Keeping
# these inside the matrix lifetime guarantees that they exercise the exact
# same Full-Graph service/configuration recorded in service.log.
if [[ "${GOAL_RUN_CONCURRENT_ACCURACY:-0}" == "1" ]]; then
  set +e
  timeout "${GOAL_CONCURRENT_ACCURACY_TIMEOUT:-600}" \
    python3 "${goal_repo_root}/tools/deepseek_v4_concurrent_accuracy.py" \
      --url "http://127.0.0.1:${goal_http_port}/v1/chat/completions" \
      --model "${goal_model_name}" \
      --repeat "${GOAL_CONCURRENT_ACCURACY_REPEAT:-3}" \
      --request-timeout "${GOAL_CONCURRENT_REQUEST_TIMEOUT:-300}" \
      --output "${goal_experiment_dir}/concurrent_accuracy.json" \
    2>&1 | tee "${goal_experiment_dir}/concurrent_accuracy.stdout.log"
  goal_concurrent_accuracy_status="${PIPESTATUS[0]}"
  set -e
  if [[ "${goal_concurrent_accuracy_status}" -ne 0 &&
        "${GOAL_ALLOW_CONCURRENT_ACCURACY_FAILURE:-0}" != "1" ]]; then
    exit "${goal_concurrent_accuracy_status}"
  fi
fi

if [[ "${GOAL_RUN_CONCURRENT_PERF:-0}" == "1" ]]; then
  mkdir -p "${goal_experiment_dir}/concurrent_perf_results"
  timeout "${GOAL_CONCURRENT_PERF_TIMEOUT:-1200}" \
    python3 "${goal_repo_root}/tools/benchmark_serving_parallel_xllm.py" \
      --backend openai-chat \
      --base-url "http://127.0.0.1:${goal_http_port}" \
      --endpoint /v1/chat/completions \
      --dataset-name counting \
      --model "${goal_model_name}" \
      --tokenizer "${goal_model_path}" \
      --num-prompts "${GOAL_CONCURRENT_NUM_PROMPTS:-4}" \
      --input-len "${GOAL_CONCURRENT_INPUT_TOKENS:-2500}" \
      --output-len "${GOAL_CONCURRENT_OUTPUT_TOKENS:-256}" \
      --count-to "${GOAL_CONCURRENT_COUNT_TO:-128}" \
      --prefix-cache-rate "${goal_concurrent_prefix_cache_rate}" \
      --request-rate "${GOAL_CONCURRENT_REQUEST_RATE:-2}" \
      --max-retries "${GOAL_CONCURRENT_MAX_RETRIES:-0}" \
      --retry-delay "${GOAL_CONCURRENT_RETRY_DELAY_SECONDS:-1}" \
      --disable-tqdm \
      --save-result \
      --result-dir "${goal_experiment_dir}/concurrent_perf_results" \
    2>&1 | tee "${goal_experiment_dir}/concurrent_perf.stdout.log"
fi

if ! curl -fsS --max-time 5 \
  --output "${goal_experiment_dir}/metrics.prom" \
  "http://127.0.0.1:${goal_http_port}/metrics"; then
  echo "WARNING: failed to capture service metrics" >&2
fi

echo "==> Experiment matrix complete"
