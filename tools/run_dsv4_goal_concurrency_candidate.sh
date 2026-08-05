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

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
experiment_dir="${1:?usage: $0 EXPERIMENT_DIR INPUT_TOKENS OUTPUT_TOKENS COUNT_TO HTTP_PORT MASTER_PORT}"
input_tokens="${2:?missing INPUT_TOKENS}"
output_tokens="${3:?missing OUTPUT_TOKENS}"
count_to="${4:?missing COUNT_TO}"
http_port="${5:?missing HTTP_PORT}"
master_port="${6:?missing MASTER_PORT}"

goal_enable_mtp="${GOAL_ENABLE_MTP:-0}"
goal_num_speculative_tokens="${NUM_SPECULATIVE_TOKENS:-0}"
goal_speculative_algorithm="${SPECULATIVE_ALGORITHM:-MTP}"
goal_draft_model_path="${DRAFT_MODEL_PATH:-}"
goal_draft_devices="${DRAFT_DEVICES:-}"
goal_compact_batched_dsa_default=0
goal_compact_mate_graph_default=0
if [[ "${goal_enable_mtp}" == "1" ]]; then
  goal_num_speculative_tokens="${NUM_SPECULATIVE_TOKENS:-1}"
  goal_draft_model_path="${DRAFT_MODEL_PATH:-${GOAL_MODEL_PATH:-/data/nfs_shared/models/DeepSeek-V4-Flash-FP8}}"
  goal_draft_devices="${DRAFT_DEVICES:-musa:0,musa:1,musa:2,musa:3,musa:4,musa:5,musa:6,musa:7}"
  goal_compact_batched_dsa_default=1
  goal_compact_mate_graph_default=1
fi

goal_service_prefix_cache_enabled="${ENABLE_PREFIX_CACHE:-false}"
goal_service_prefix_cache_rate="${DSV4_PREFIX_CACHE_RATE:-0.0}"
if [[ "${GOAL_RUN_PREFIX_CACHE:-0}" == "1" ]]; then
  goal_service_prefix_cache_enabled="${ENABLE_PREFIX_CACHE:-true}"
  goal_service_prefix_cache_rate="${DSV4_PREFIX_CACHE_RATE:-${GOAL_PREFIX_CACHE_RATE:-0.6}}"
elif [[ "${GOAL_CONCURRENT_PREFIX_CACHE_RATE:-0.0}" != "0.0" ]]; then
  goal_service_prefix_cache_enabled="${ENABLE_PREFIX_CACHE:-true}"
  goal_service_prefix_cache_rate="${DSV4_PREFIX_CACHE_RATE:-${GOAL_CONCURRENT_PREFIX_CACHE_RATE}}"
fi

# The fixed MegaMoE workspace is part of the measured short-prefill tuning,
# but 36096 rows are not enough for the 8192-token gate. Select the small
# workspace only for the validated <=2.5K target and retain the long-context
# capacity everywhere else.
default_padded_rows=81664
default_max_batch_tokens=16384
if (( input_tokens <= 2500 )); then
  default_padded_rows=36096
  default_max_batch_tokens=10240
fi

mkdir -p "${experiment_dir}"

# Reproduce the Full-Graph TP8/EP1 candidate.  The client keeps 16 requests in
# flight while the service's safe admission limit remains one; bounded retries
# ensure all 64 requests are executed instead of counting HTTP 429s as model
# failures.  This script deliberately contains no device-reset operation.
# Keep the proven Full-Graph fence phase used by the 8192+1024 64/64 gate.
# The host event alone only orders the output stream; draining the device every
# third decode step also prevents auxiliary Graph/world-AR streams from carrying
# a stale two-slot epoch into the next replay.
# Use the generic TP one-stage production backend. The Graph-warp8 candidate
# was faster in a short sample but hung in the 64-request long-context gate.
# Keep SP MoE reduce-scatter disabled as well: its changed prefill summation
# order reproduced a deterministic 40->41 counting error for variants 18/19.
env \
  GOAL_EXPERIMENT_DIR="${experiment_dir}" \
  GOAL_HTTP_PORT="${http_port}" \
  GOAL_MASTER_PORT="${master_port}" \
  GOAL_XLLM_BIN="${GOAL_XLLM_BIN:-${repo_root}/build/lib.linux-x86_64-cpython-310/xllm/xllm}" \
  GOAL_EP_SIZE=1 \
  GOAL_RUN_SHORT="${GOAL_RUN_SHORT:-1}" \
  GOAL_RUN_2500="${GOAL_RUN_2500:-0}" \
  GOAL_RUN_PREFIX_CACHE="${GOAL_RUN_PREFIX_CACHE:-0}" \
  GOAL_PREFIX_CACHE_RATE="${GOAL_PREFIX_CACHE_RATE:-0.6}" \
  GOAL_PREFIX_REPEAT_COUNT="${GOAL_PREFIX_REPEAT_COUNT:-4}" \
  GOAL_PREFIX_INPUT_TOKENS="${GOAL_PREFIX_INPUT_TOKENS:-${input_tokens}}" \
  GOAL_PREFIX_OUTPUT_TOKENS="${GOAL_PREFIX_OUTPUT_TOKENS:-${output_tokens}}" \
  GOAL_PREFIX_COUNT_TO="${GOAL_PREFIX_COUNT_TO:-${count_to}}" \
  GOAL_READY_TIMEOUT=240 \
  GOAL_RUN_CONCURRENT_PERF="${GOAL_RUN_CONCURRENT_PERF:-1}" \
  GOAL_CONCURRENT_PERF_TIMEOUT="${GOAL_CONCURRENT_PERF_TIMEOUT:-3600}" \
  GOAL_CONCURRENT_NUM_PROMPTS="${GOAL_CONCURRENT_NUM_PROMPTS:-64}" \
  GOAL_CONCURRENT_INPUT_TOKENS="${input_tokens}" \
  GOAL_CONCURRENT_OUTPUT_TOKENS="${output_tokens}" \
  GOAL_CONCURRENT_COUNT_TO="${count_to}" \
  GOAL_CONCURRENT_REQUEST_RATE="${GOAL_CONCURRENT_REQUEST_RATE:-16}" \
  GOAL_CONCURRENT_MAX_RETRIES="${GOAL_CONCURRENT_MAX_RETRIES:-2400}" \
  NUM_SPECULATIVE_TOKENS="${goal_num_speculative_tokens}" \
  SPECULATIVE_ALGORITHM="${goal_speculative_algorithm}" \
  DRAFT_MODEL_PATH="${goal_draft_model_path}" \
  DRAFT_DEVICES="${goal_draft_devices}" \
  ENABLE_GRAPH=1 \
  ENABLE_SCHEDULE_OVERLAP=true \
  ENABLE_PREFIX_CACHE="${goal_service_prefix_cache_enabled}" \
  DSV4_PREFIX_CACHE_RATE="${goal_service_prefix_cache_rate}" \
  MAX_SEQS_PER_BATCH=1 \
  MAX_CONCURRENT_REQUESTS=1 \
  MAX_TOKENS_PER_BATCH="${MAX_TOKENS_PER_BATCH:-${default_max_batch_tokens}}" \
  XLLM_USE_CUSTOM_ALLREDUCE=1 \
  XLLM_CUSTOM_ALLREDUCE_GROUPS=tp,world \
  XLLM_CUSTOM_ALLREDUCE_SO="${XLLM_CUSTOM_ALLREDUCE_SO:-${repo_root}/third_party/custom-all_reduce/build_sglang/libxllm_custom_ar_sglang.so}" \
  XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS="${XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS:-tp}" \
  XLLM_CUSTOM_ALLREDUCE_GRAPH_1STAGE_GROUPS="${XLLM_CUSTOM_ALLREDUCE_GRAPH_1STAGE_GROUPS:-none}" \
  SGLANG_CUSTOM_ALLREDUCE_1STAGE_THREADS=256 \
  SGLANG_CUSTOM_ALLREDUCE_1STAGE_WARP8="${SGLANG_CUSTOM_ALLREDUCE_1STAGE_WARP8:-0}" \
  XLLM_MUSA_SCHEDULE_OVERLAP_LAST_OUTPUT_HOST_SYNC_INTERVAL=3 \
  XLLM_MUSA_SCHEDULE_OVERLAP_PERIODIC_DEVICE_SYNC="${XLLM_MUSA_SCHEDULE_OVERLAP_PERIODIC_DEVICE_SYNC:-1}" \
  XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_SYNC=1 \
  XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_STREAM_WAIT="${XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_STREAM_WAIT:-1}" \
  XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_HOST_SYNC="${XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_HOST_SYNC:-1}" \
  XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_DEVICE_SYNC="${XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_DEVICE_SYNC:-1}" \
  XLLM_DSV4_MUSA_ATTENTION_REDUCE_DELAY_US=0 \
  XLLM_DSV4_MUSA_ATTENTION_TP_CUSTOM_AR_OUT_OF_PLACE=1 \
  XLLM_DSV4_MUSA_FP8_MOE_PADDED_ROWS_OVERRIDE="${XLLM_DSV4_MUSA_FP8_MOE_PADDED_ROWS_OVERRIDE:-${default_padded_rows}}" \
  XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE=1 \
  XLLM_DSV4_MUSA_FP8_MOE_RESTORE_COMBINE_2D=1 \
  XLLM_DSV4_MUSA_FP8_MOE_RESTORE_COMBINE_2D_BLOCK_H=512 \
  XLLM_DSV4_MUSA_FP8_MOE_RESTORE_COMBINE_2D_MIN_TOKENS=2 \
  XLLM_DSV4_MUSA_FP8_MOE_WARP_QUANT_SCATTER=1 \
  XLLM_DSV4_MUSA_FP8_MOE_WARP_QUANT_SCATTER_WARPS_PER_CTA=16 \
  XLLM_DSV4_MUSA_FUSED_SHARED_EXPERT_GATE=0 \
  XLLM_DSV4_MUSA_HC_POST_2D=1 \
  XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA="${XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA:-${goal_compact_batched_dsa_default}}" \
  XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH="${XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH:-${goal_compact_mate_graph_default}}" \
  XLLM_DSV4_MUSA_INDEXER_QUERY_INT8="${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8:-0}" \
  XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY="${XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY:-0}" \
  XLLM_DSV4_MUSA_QKV_A_DECODE_VIEWS="${XLLM_DSV4_MUSA_QKV_A_DECODE_VIEWS:-1}" \
  XLLM_DSV4_MUSA_MATE_HC_FINISH_SPLIT=1 \
  XLLM_DSV4_MUSA_DECODE_Q_KV_OVERLAP=1 \
  XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS="${XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS:-4}" \
  XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE=1 \
  XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC=1 \
  XLLM_DSV4_MUSA_OUTPUT_PROJ_PROCESS_GROUP_BARRIER=1 \
  XLLM_DSV4_MUSA_PIECEWISE_GRAPH_HC_WORKSPACE=1 \
  XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP=0 \
  XLLM_DSV4_MUSA_SP_FUSED_COMPRESSOR_PROJECTION="${XLLM_DSV4_MUSA_SP_FUSED_COMPRESSOR_PROJECTION:-1}" \
  XLLM_DSV4_MUSA_SP_PACKED_COMPRESSOR_GATHER="${XLLM_DSV4_MUSA_SP_PACKED_COMPRESSOR_GATHER:-1}" \
  XLLM_DSV4_MUSA_SP_REUSE_GLOBAL_INPUT_IDS="${XLLM_DSV4_MUSA_SP_REUSE_GLOBAL_INPUT_IDS:-1}" \
  XLLM_DSV4_MUSA_SP_TP_MOE_REDUCE_SCATTER="${XLLM_DSV4_MUSA_SP_TP_MOE_REDUCE_SCATTER:-0}" \
  XLLM_DSV4_MUSA_SP_TP_MOE_RS_DIRECT_OUTPUT="${XLLM_DSV4_MUSA_SP_TP_MOE_RS_DIRECT_OUTPUT:-0}" \
  XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE=1 \
  XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE=1 \
  XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE=1 \
  bash "${repo_root}/tools/run_dsv4_decode_goal_matrix.sh" \
  2>&1 | tee "${experiment_dir}/matrix.log"
