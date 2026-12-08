#!/usr/bin/env bash
# Rebuild all Wave 9P4 custom MP31 .so kernels from committed sources.
#
# Can be invoked either:
#   1) Directly inside xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked:
#        bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
#   2) On a host with Docker (auto-launches the runtime container on CPU, no GPU needed):
#        IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
#        bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/prebuilt}"
JOBS="${JOBS:-6}"
IMAGE="${IMAGE:-xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked}"

if python3 -c "import mate, tvm_ffi" >/dev/null 2>&1 && command -v mcc >/dev/null 2>&1; then
  exec python3 "${SCRIPT_DIR}/build_custom_kernels.py" \
    --src-dir "${SCRIPT_DIR}/src" \
    --out-dir "${OUT_DIR}" \
    --jobs "${JOBS}" "$@"
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: Neither MATE/mcc environment nor docker is available." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
exec docker run --rm --network host \
  -v "${SCRIPT_DIR}:${SCRIPT_DIR}" \
  -v "${OUT_DIR}:${OUT_DIR}" \
  "${IMAGE}" \
  python3 "${SCRIPT_DIR}/build_custom_kernels.py" \
    --src-dir "${SCRIPT_DIR}/src" \
    --out-dir "${OUT_DIR}" \
    --jobs "${JOBS}" "$@"
