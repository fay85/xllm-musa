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

# Runtime discovery for Wave 10 MUSA containers. Sourced only for real launches.
export PYTHONPATH=""
_PY_PLATLIB="${XLLM_PYTHON_PLATLIB:-$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')}"

# Auto-detect GPU multiProcessorCount (56 = 28-core, 60 = 30-core).
if [[ -z "${GPU_MP_COUNT:-}" ]]; then
  _PROBED_MP="$(LD_PRELOAD="" MTHREADS_VISIBLE_DEVICES="${GPU_MP_PROBE_DEV:-0}" python3 -c \
    'import torch, torch_musa; print(torch.musa.get_device_properties(0).multi_processor_count)' \
    2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
  if [[ -n "${_PROBED_MP}" && "${_PROBED_MP}" -gt 0 ]]; then
    GPU_MP_COUNT="${_PROBED_MP}"
  else
    GPU_MP_COUNT=60
    echo "[WARN] GPU_MP_COUNT probe failed; defaulting to GPU_MP_COUNT=60 (30c-60mp)" >&2
  fi
fi

MUSA_BACKEND_INIT_SO="${MUSA_BACKEND_INIT_SO:-/opt/xllm/lib/libmusa_backend_init.so}"
export XLLM_MUSA_PYTHON_LIB="${XLLM_MUSA_PYTHON_LIB:-${_PY_PLATLIB}/torch_musa/lib/libmusa_python.so}"
export XLLM_TILELANG_LIB="${XLLM_TILELANG_LIB:-${_PY_PLATLIB}/tilelang/lib/libtilelang.so}"
export LD_PRELOAD="${XLLM_MUSA_PYTHON_LIB}:${MUSA_BACKEND_INIT_SO}"

wave10_prepare_engram_state() {
  if [[ -f "${OPS_BASE}/engram_hash_state.native" ]]; then
    export XLLM_DSV41_ENGRAM_HASH_STATE="${OPS_BASE}/engram_hash_state.native"
  elif declare -F xllm_ensure_engram_state >/dev/null 2>&1; then
    xllm_ensure_engram_state "${MODEL}"
  else
    local cache
    cache="/tmp/xllm_engram_state_$(sha256sum "${MODEL}/config.json" | awk '{print substr($1,1,16)}').native"
    python3 "${SCRIPT_DIR}/../prepare_native_engram_state.py" \
      --model-view "${MODEL}" --output "${cache}" --if-missing
    export XLLM_DSV41_ENGRAM_HASH_STATE="${cache}"
  fi
}
