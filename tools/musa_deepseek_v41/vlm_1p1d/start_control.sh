#!/usr/bin/env bash
# Start 1P1D Control Plane (etcd + COORDINATOR + ROUTER) inside runtime container on sj3.
set -euo pipefail

OUT="${1:?Usage: $0 <LOG_DIR> <CTRL_IP>}"
CTRL_IP="${2:?Usage: $0 <LOG_DIR> <CTRL_IP>}"

PACK="${PACK:-/data/nfs_shared/zhangyu/xllm/xllm-build/packs/20261204T185752_dsv41-vlm-530-e486327ea}"
MODEL="${MODEL:-/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
ETCD_CLIENT_PORT="${ETCD_CLIENT_PORT:-24379}"
ETCD_PEER_PORT="${ETCD_PEER_PORT:-24380}"
ROUTER_HTTP_PORT="${ROUTER_HTTP_PORT:-24888}"
ROUTER_RPC_PORT="${ROUTER_RPC_PORT:-24889}"
COORD_HTTP_PORT="${COORD_HTTP_PORT:-24890}"
COORD_RPC_PORT="${COORD_RPC_PORT:-24891}"
GRANT_CONC_UNITS="${GRANT_CONC_UNITS:-32}"
BATCH_CREDIT_TARGET_REQS="${BATCH_CREDIT_TARGET_REQS:-32}"
MAX_GRANT_UNITS="${MAX_GRANT_UNITS:-32768}"
RECOVERY_HOLD_MS="${RECOVERY_HOLD_MS:-15000}"
FLOW_DISPATCH_MS="${FLOW_DISPATCH_MS:-1}"
LOAD_BALANCE_POLICY="${LOAD_BALANCE_POLICY:-RR}"
KV_ROUTE_MODE="${KV_ROUTE_MODE:-DISABLED}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
DECODE_HEADROOM_US="${DECODE_HEADROOM_US:-50000}"
DECODE_REQ_COST_US="${DECODE_REQ_COST_US:-25000}"
FLOW_MAX_DISPATCHED="${FLOW_MAX_DISPATCHED:-4096}"
ETCD_DATA_DIR="${ETCD_DATA_DIR:-/tmp/ag_1p1d_etcd_data}"

mkdir -p "${OUT}"
rm -rf "${ETCD_DATA_DIR}"
mkdir -p "${ETCD_DATA_DIR}"

export LD_LIBRARY_PATH="${PACK}/service/deepseek:/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/tilelang/lib:/usr/local/lib/python3.10/dist-packages/z3/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/opt/intel/oneapi/mkl/lib/intel64:/usr/local/lib:/usr/lib:/usr/lib/x86_64-linux-gnu"

nohup setsid "${PACK}/etcd/etcd" \
  --name=xllm-1p1d \
  --data-dir="${ETCD_DATA_DIR}" \
  --listen-client-urls="http://${CTRL_IP}:${ETCD_CLIENT_PORT}" \
  --advertise-client-urls="http://${CTRL_IP}:${ETCD_CLIENT_PORT}" \
  --listen-peer-urls="http://${CTRL_IP}:${ETCD_PEER_PORT}" \
  --initial-advertise-peer-urls="http://${CTRL_IP}:${ETCD_PEER_PORT}" \
  --initial-cluster="xllm-1p1d=http://${CTRL_IP}:${ETCD_PEER_PORT}" \
  --initial-cluster-token=ag_1p1d_ctrl \
  --initial-cluster-state=new \
  > "${OUT}/etcd.log" 2>&1 < /dev/null &

for i in $(seq 1 30); do
  if curl -sf "http://${CTRL_IP}:${ETCD_CLIENT_PORT}/health" >/dev/null 2>&1; then
    echo "ETCD_READY at ${i}s"
    break
  fi
  sleep 1
done

COMMON_FLAGS=(
  --etcd_addr="${CTRL_IP}:${ETCD_CLIENT_PORT}"
  --tokenizer_path="${MODEL}"
  --internal_api_token=lab-local-token
  --logtostderr=true
  --bthread_concurrency=64
  --output_thread_count=16
  --media_preprocessing_workers=16
  --batch_credit_grant_ttl_ms=15000
  --batch_credit_orphan_ttl_ms=15000
  --batch_credit_recovery_hold_ms="${RECOVERY_HOLD_MS}"
  --batch_credit_safety_permyriad=10000
  --batch_credit_max_grant_units_per_router_tenant="${MAX_GRANT_UNITS}"
  --batch_credit_grant_concurrency_units="${GRANT_CONC_UNITS}"
  --batch_credit_target_requests="${BATCH_CREDIT_TARGET_REQS}"
  --flow_dispatch_interval_ms="${FLOW_DISPATCH_MS}"
  --flow_max_dispatched_contexts="${FLOW_MAX_DISPATCHED}"
  --flow_max_model_dispatched_contexts="${FLOW_MAX_DISPATCHED}"
  --flow_max_queue_wait_ms=600000
  --flow_max_queued_tokens_per_tenant=8388608
  --load_balance_policy="${LOAD_BALANCE_POLICY}"
  --kv_route_mode="${KV_ROUTE_MODE}"
  --batch_credit_max_grant_units="${MAX_GRANT_UNITS}"
  --kv_route_decode_headroom_cost_us="${DECODE_HEADROOM_US}"
  --kv_route_decode_request_cost_us="${DECODE_REQ_COST_US}"
)
if [[ "${KV_ROUTE_MODE}" == "ENFORCED" ]]; then
  COMMON_FLAGS+=(--kv_route_enforced_gate_open=true --kv_route_enforced_bucket_permyriad=10000)
fi
if [[ -n "${TOOL_CALL_PARSER}" ]]; then
  COMMON_FLAGS+=(--tool_call_parser="${TOOL_CALL_PARSER}")
fi

nohup setsid "${PACK}/service/deepseek/xllm_master_serving" \
  "${COMMON_FLAGS[@]}" \
  --http_server_port="${COORD_HTTP_PORT}" \
  --rpc_server_port="${COORD_RPC_PORT}" \
  --service_deployment_role=COORDINATOR \
  > "${OUT}/coordinator.log" 2>&1 < /dev/null &

sleep 2

nohup setsid "${PACK}/service/deepseek/xllm_master_serving" \
  "${COMMON_FLAGS[@]}" \
  --http_server_port="${ROUTER_HTTP_PORT}" \
  --rpc_server_port="${ROUTER_RPC_PORT}" \
  --service_deployment_role=ROUTER \
  > "${OUT}/router.log" 2>&1 < /dev/null &

for i in $(seq 1 30); do
  if ! pgrep -f "xllm_master_serving" >/dev/null; then
    echo "CONTROL_DIED at ${i}s"
    cat "${OUT}/coordinator.log" "${OUT}/router.log" 2>/dev/null | tail -n 30
    exit 1
  fi
  if curl -sf "http://${CTRL_IP}:${ROUTER_HTTP_PORT}/v1/models" >/dev/null 2>&1 || \
     curl -sf "http://${CTRL_IP}:${COORD_HTTP_PORT}/health" >/dev/null 2>&1; then
    echo "CONTROL_READY at ${i}s"
    exit 0
  fi
  sleep 1
done
echo "CONTROL_TIMEOUT"
exit 1
