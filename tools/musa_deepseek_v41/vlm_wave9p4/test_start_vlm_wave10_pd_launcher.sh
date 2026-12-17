#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Offline regression checks for Wave 10 launch profiles and rank readiness.
set -euo pipefail

launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start_vlm_wave10_28c_musa4310.sh"
bash -n "${launcher}"
bash -n "${launcher%/*}/wave10_musa_env.sh"
echo "PASS launcher and runtime setup syntax"

tmp="$(mktemp -d "${TMPDIR:-$PWD}/wave10.XXXXXXXX")"
trap 'rm -rf -- "${tmp}"' EXIT
kernels="${tmp}/ops/custom_kernels"
mkdir -p "${tmp}/model" "${tmp}/bin" "${kernels}"/{w4a8_wave9p,w4a8_wave8,idx_sqmma_wave8k}
w9p="${kernels}/w4a8_wave9p"
touch "${w9p}"/w9p_gu_swiglu_{16x128_s5,16x256_s3,16x256_sB4A2,32x256_s3}.so \
  "${w9p}"/w9p_dn_vec_{16x256_sB4A2,32x256_s3}.so \
  "${w9p}"/w10d_rag_{gu_16x128_s5,gu_16x256_sB4A2,dn_16x256_sB4A2_g1}_live.so \
  "${w9p}"/w9w_rag_{gu_32x256_s3_live,dn_32x256_s3_dynm}.so \
  "${w9p}"/{w9t_dense_bf16,w9w_qb_rope_bf16,w9q_gate_bf16_sk10}.so \
  "${kernels}/w4a8_wave8"/w4a8_{16x128_s5,16x256_s3}_lookup.so \
  "${kernels}/idx_sqmma_wave8k"/bf16_paged_mqa_n{1,2}_ws4_fast.so

fail() {
  echo "FAIL $*" >&2
  exit 1
}

# Start with no inherited role, PD defaults, probe tools, xllm or curl.
port=18000
master=19000
preview() {
  env -i PATH="${tmp}/bin" MODEL="${tmp}/model" XLLM_BIN_DIR="${tmp}/bin" \
    XLLM_DSV41_OPS_DIR="${tmp}/ops" GPU_MP_COUNT=60 WAVE10_DRY_RUN=1 "$@" \
    "${BASH}" "${launcher}" "${tmp}/logs" 127.0.0.1 "${port}" "${master}"
}

expect_fields() {
  local text=" ${1//$'\n'/ } " field
  shift
  for field in "$@"; do
    [[ "${text}" == *" ${field} "* ]] || fail "missing ${field} in ${text:0:160}..."
  done
}

check_ranks() {
  local role="$1" rank rpc transfer mc field
  shift
  local -a commands flags=(--instance_role="${role}")
  mapfile -t commands < <(grep -F -- '--node_rank=' <<< "${output}")
  [[ "${#commands[@]}" == 8 ]] || fail "${role} expected eight commands"
  if [[ "${role}" == DEFAULT ]]; then
    flags+=(--enable_disagg_pd=false --enable_service_routing=false --port=18000)
    for field in enable_pd_ooc kv_cache_transfer_mode enable_mix_batch etcd_addr etcd_namespace \
      disagg_pd_port transfer_listen_port MC_MIN_RPC_PORT MC_MAX_RPC_PORT; do
      [[ "${output}" != *"${field}="* ]] || fail "unexpected ${field} in single-node mode"
    done
  else
    rpc="$1" transfer="$2" mc="$3"
    shift 3
    flags+=(--enable_disagg_pd=true --enable_pd_ooc=false --kv_cache_transfer_mode=PULL
      --enable_service_routing=true --enable_mix_batch=false --etcd_addr=127.0.0.1:2379
      --etcd_namespace=/wave10 --disagg_pd_port="${rpc}")
    expect_fields "${output}" XLLM_DSV41_SINGLE_NODE_HYBRID=0 XLLM_DSV41_SKIP_INTERMEDIATE_CED=0 \
      XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY=0
    [[ "${output}" != *XLLM_PD_PRECAPTURE_GRAPHS* ]] || fail "unexpected graph override"
  fi
  for rank in {0..7}; do
    expect_fields "${commands[rank]}" "MTHREADS_VISIBLE_DEVICES=${rank}" "--node_rank=${rank}" \
      "${flags[@]}" "$@"
    if [[ "${role}" != DEFAULT ]]; then
      expect_fields "${commands[rank]}" "--port=$((18000 + rank))" "--transfer_listen_port=$((transfer + rank))" \
        "MC_MIN_RPC_PORT=$((mc + rank))" "MC_MAX_RPC_PORT=$((mc + rank))"
    fi
  done
}

output="$(preview)"
check_ranks DEFAULT --enable_prefix_cache=true --max_tokens_per_batch=65536 \
  --max_seqs_per_batch=16 --max_tokens_per_chunk_for_prefill=16384
expect_fields "${output}" runtime_profile=single XLLM_DSV41_SINGLE_NODE_HYBRID=1 XLLM_DSV41_SKIP_INTERMEDIATE_CED=1
[[ "$(preview WAVE10_PD_ROLE= MC_TCP_PROTO=1 PD_ENABLE_PREFIX_CACHE=false)" == "${output}" ]] ||
  fail "empty role or PD options changed single-node mode"
echo "PASS single-node defaults and empty role"

etcd=(PD_ETCD_ADDR=127.0.0.1:2379 PD_ETCD_NAMESPACE=/wave10)
output="$(preview WAVE10_PD_ROLE=PREFILL "${etcd[@]}" XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY=1 PREFILL_CHUNK=8192)"
check_ranks PREFILL 19777 26100 27100 --enable_prefix_cache=true --max_tokens_per_batch=65536 \
  --max_seqs_per_batch=16 --max_tokens_per_chunk_for_prefill=8192
expect_fields "${output}" runtime_profile=prefill MC_GID_INDEX=3 \
  XLLM_DSV41_BOUNDED_PREFILL_REPLAY=1 XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY=1 \
  XLLM_DSV41_FULL_{DECODE,DRAFT}_GRAPH=0 XLLM_DSV41_DECODE_{3072,21504,41216}_BUCKET=0
echo "PASS PREFILL profile and eight rank commands"

output="$(preview WAVE10_PD_ROLE=DECODE "${etcd[@]}")"
check_ranks DECODE 19778 26200 27200 --enable_prefix_cache=false --max_tokens_per_batch=16384 \
  --max_seqs_per_batch=16 --max_tokens_per_chunk_for_prefill=512
expect_fields "${output}" runtime_profile=decode MC_GID_INDEX=3 \
  XLLM_DSV41_BOUNDED_PREFILL_REPLAY=0 XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY=0 \
  XLLM_DSV41_FULL_{DECODE,DRAFT}_GRAPH=1 XLLM_DSV41_DECODE_{3072,21504,41216}_BUCKET=1 \
  XLLM_DSV41_PREFILL_{QUERY,RESIDUAL,SHARED_ROW,CONTEXT_KV,GATE_ROW,COMPRESSOR_PROJECTION}_PARTITION=0 \
  XLLM_DSV41_PREFILL_COMPACT_EXPERTS=0 XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT=0 \
  XLLM_DSV41_WIDE_PREFILL_COMMIT=0 XLLM_DSV41_W7B_PACKED_PREFILL=0
echo "PASS DECODE profile and eight rank commands"

output="$(preview WAVE10_PD_ROLE=DECODE "${etcd[@]}" MC_GID_INDEX=4 \
  PD_RPC_PORT=1024 PD_TRANSFER_BASE=18008 PD_MC_PORT_BASE=65527 PD_ENABLE_PREFIX_CACHE=true \
  PD_MAX_TOKENS_PER_BATCH=4096 PD_MAX_SEQS_PER_BATCH=8 PD_PREFILL_CHUNK=256)"
check_ranks DECODE 1024 18008 65527 --enable_prefix_cache=true --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=8 --max_tokens_per_chunk_for_prefill=256
expect_fields "${output}" MC_GID_INDEX=4
echo "PASS explicit PD overrides and adjacent port ranges"

reject() {
  local reason="$1" error
  shift
  if error="$(preview "$@" 2>&1)"; then
    fail "accepted invalid settings for ${reason}"
  fi
  [[ "${error}" == "ERROR: "*"${reason}"* ]] || fail "expected ${reason}, got ${error}"
}

reject WAVE10_PD_ROLE WAVE10_PD_ROLE=INVALID
reject PD_ETCD_ADDR WAVE10_PD_ROLE=PREFILL PD_ETCD_NAMESPACE=/wave10
reject PD_ETCD_NAMESPACE WAVE10_PD_ROLE=DECODE PD_ETCD_ADDR=127.0.0.1:2379
pd=(WAVE10_PD_ROLE=PREFILL "${etcd[@]}")
reject PD_ETCD_ADDR "${pd[@]}" PD_ETCD_ADDR='bad address'
reject PD_ETCD_NAMESPACE "${pd[@]}" PD_ETCD_NAMESPACE=/
reject MC_TCP_PROTO "${pd[@]}" MC_TCP_PROTO=1
port=1023 reject PORT "${pd[@]}"
master=65528 reject MASTER_PORT "${pd[@]}"
reject PD_RPC_PORT "${pd[@]}" PD_RPC_PORT=1234x
reject PD_TRANSFER_BASE "${pd[@]}" PD_TRANSFER_BASE=65528
reject PD_MC_PORT_BASE "${pd[@]}" PD_MC_PORT_BASE=-1
reject overlap "${pd[@]}" PD_TRANSFER_BASE=18007
reject overlap "${pd[@]}" PD_MC_PORT_BASE=26093
reject overlap "${pd[@]}" PD_RPC_PORT=19000
reject overlap "${pd[@]}" PD_RPC_PORT=27107
master=18007 reject overlap "${pd[@]}"

reject overlap "${pd[@]}" PD_TRANSFER_BASE=19001
reject overlap "${pd[@]}" PD_RPC_PORT=19027
master=65509 reject MASTER_PORT "${pd[@]}"
master=65508 preview "${pd[@]}" >/dev/null
output="$(preview "${pd[@]}" PD_RPC_PORT=19028)"
check_ranks PREFILL 19028 26100 27100
echo "PASS master TCPStore port range"

for addr in : http:// 127.0.0.1:70000 127.0.0.1:0 127.0.0.1: \
  'host:1,' 'host:1,,host:2' 'host:1,other:bad' \
  10.42..7:2379 999.999.999.999:2379 1.2.3:2379 1.2.3.4.5:2379 \
  .example.com:2379 example..com:2379 example.:2379 etcd-.internal:2379 \
  '[:::]:2379' 'http://[1:2:3]:2379' 'etcd-a:2379,[:::]:2379' \
  'http://[::ffff:192.0.2.01]:2379'; do
  reject PD_ETCD_ADDR "${pd[@]}" "PD_ETCD_ADDR=${addr}"
done
for addr in http://127.0.0.1:24379 'https://etcd-a:1,[::1]:65535' \
  10.121.38.94:24679 etcd-0.internal:2379 http://10.121.38.94:24679; do
  output="$(preview "${pd[@]}" "PD_ETCD_ADDR=${addr}")"
  printf -v addr_flag '%q' "--etcd_addr=${addr}"
  expect_fields "${output}" "${addr_flag}"
done
echo "PASS etcd endpoint validation"
[[ ! -e "${tmp}/logs" ]] || fail "dry run created the log directory"
echo "PASS fail-fast validation"

# Exercise the actual background launch with an isolated PATH and no GPU or network.
touch "${tmp}/model/engram_hash_state.native"
for tool in bash dirname mkdir nohup setsid grep tail; do
  ln -s "$(command -v "${tool}")" "${tmp}/bin/${tool}"
done
cat > "${tmp}/bin/xllm" <<'MOCK'
#!/usr/bin/env bash
set -eu
rank="$MTHREADS_VISIBLE_DEVICES"
if [[ "$IGNORE_TERM" == 1 ]]; then
  trap '' TERM
fi
echo "$$" > "$LOGS/$rank.pid"
echo "prefill_only=${XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY-unset} precapture=${XLLM_PD_PRECAPTURE_GRAPHS-unset}"
if [[ "$rank" == "$EXIT_RANK" ]]; then
  exit 42
fi
if [[ "$rank" == 0 ]]; then
  if [[ "$SIGNALS" != etcd ]]; then
    echo "Brpc Server started on port 18000"
  fi
  case "$SIGNALS" in
    etcd|both) echo "Success register instance to etcd." ;;
    alternate) echo "Successfully registered instance" ;;
  esac
fi
exec -a "$LOGS/rank$rank" "$REAL_SLEEP" 30
MOCK

# Preserve the cancellation and cleanup windows, fast-forward ordinary readiness polls.
cat > "${tmp}/bin/sleep" <<'MOCK'
#!/usr/bin/env bash
if [[ "$SIGNALS" == cancel || "$1" == 0.2 ]]; then
  exec "$REAL_SLEEP" "$1"
fi
if [[ ! -e "$LOGS/polled" ]]; then
  : > "$LOGS/polled"
  exec "$REAL_SLEEP" 1
fi
MOCK
chmod +x "${tmp}/bin/"{xllm,sleep}

check_launch() (
  local role="$1" signals="$2" expected="$3" dead="${4:-}" status=0 prefill_only=1
  local logs="${tmp}/${role}-${signals}-${expected}" rank pid alive=0
  local -a settings=() runner=()
  if [[ "${expected}" == CANCELLED ]]; then
    runner=(timeout --preserve-status 2s)
  fi
  if [[ "${role}" != DEFAULT ]]; then
    settings=(WAVE10_PD_ROLE="${role}" "${etcd[@]}")
    prefill_only=0
  fi
  # Check a fresh export on PREFILL and an inherited override on DECODE and single-node.
  if [[ "${role}" != PREFILL ]]; then
    settings+=(XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY=1)
  fi
  trap 'for file in "$logs"/*.pid; do
    [[ -s "$file" ]] && kill -KILL "$(<"$file")" 2>/dev/null || :
  done' EXIT
  output="$("${runner[@]}" env -i PATH="${tmp}/bin" MODEL="${tmp}/model" XLLM_BIN_DIR="${tmp}/bin" \
    XLLM_DSV41_OPS_DIR="${tmp}/ops" GPU_MP_COUNT=60 ENABLE_NUMA_PIN=0 WAVE10_DRY_RUN=0 \
    XLLM_PYTHON_PLATLIB="${tmp}" XLLM_MUSA_PYTHON_LIB=: MUSA_BACKEND_INIT_SO=: \
    LOGS="${logs}" REAL_SLEEP="$(command -v sleep)" SIGNALS="${signals}" EXIT_RANK="${dead}" \
    IGNORE_TERM="${IGNORE_TERM:-0}" "${settings[@]}" \
    "${BASH}" "${launcher}" "${logs}" 127.0.0.1 "${port}" "${master}" 2>&1)" || status=$?
  if [[ "${expected}" == CANCELLED ]]; then
    [[ "${status}" == 130 ]] || fail "${role} expected cancellation status 130, got ${status}"
  else
    [[ "${output}" == *"XLLM_VLM_WAVE9P4_${expected}"* ]] ||
      fail "${role} ${signals} expected ${expected}, got ${output}"
  fi
  if [[ "${expected}" == READY ]]; then
    [[ "${status}" == 0 ]] || fail "${role} returned ${status}"
  else
    [[ "${status}" != 0 && "${output}" != *WAVE9P4_READY* ]] || fail "${role} falsely reported ready"
  fi
  [[ -z "${dead}" || "${output}" == *"rank=${dead} "* ]] || fail "missed dead rank ${dead}"
  for rank in {0..7}; do
    [[ -s "${logs}/${rank}.pid" ]] || fail "${role} missing PID for rank ${rank}"
    pid="$(<"${logs}/${rank}.pid")"
    if kill -0 "${pid}" 2>/dev/null; then
      alive=$((alive + 1))
    fi
    expect_fields "$(<"${logs}/rank${rank}.log")" "prefill_only=${prefill_only}" precapture=unset
  done
  if [[ "${expected}" == READY ]]; then
    [[ "${alive}" == 8 ]] || fail "${role} READY left only ${alive}/8 ranks alive"
  else
    [[ "${alive}" == 0 ]] || fail "${role} ${expected} left ${alive} rank(s) alive"
  fi
)

check_launch DEFAULT brpc READY
check_launch PREFILL both READY
check_launch DECODE alternate READY
check_launch DEFAULT etcd START_TIMEOUT
check_launch PREFILL brpc START_TIMEOUT
IGNORE_TERM=1 check_launch DECODE etcd START_TIMEOUT
echo "PASS readiness preserves eight ranks and startup timeouts leave none"
check_launch DEFAULT brpc DIED 3
IGNORE_TERM=1 check_launch DECODE both DIED 7
echo "PASS early rank death cleans up all siblings, including those ignoring TERM"
check_launch PREFILL cancel CANCELLED
echo "PASS external TERM during startup leaves no ranks alive"
echo "PASS all Wave 10 launcher checks"
