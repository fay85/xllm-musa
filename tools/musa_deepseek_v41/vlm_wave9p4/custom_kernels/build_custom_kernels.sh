#!/usr/bin/env bash
# Rebuild all Wave 9P4 custom MP31 .so kernels from committed sources.
#
# Can be invoked either:
#   1) Directly inside a MUSA runtime container (with mate, tvm_ffi, mcc):
#        bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
#   2) On a host with Docker (auto-launches the runtime container on CPU, no GPU needed):
#        IMAGE=xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
#        bash tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.sh
#
# Optional flags:
#   --with-v41-assets  Also rebuild v41_assets (MATE/TileLang .so + Triton .mubin)
#                      from generators/build_v41_assets_from_source.py into
#                      ${V41_ASSETS_OUT_DIR:-${OUT_DIR}/v41_assets}.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/prebuilt}"
V41_ASSETS_OUT_DIR="${V41_ASSETS_OUT_DIR:-${OUT_DIR}/v41_assets}"
JOBS="${JOBS:-6}"
IMAGE="${IMAGE:-xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked}"

WITH_V41_ASSETS=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--with-v41-assets" ]]; then
    WITH_V41_ASSETS=1
  else
    PASS_ARGS+=("${arg}")
  fi
done

if python3 -c "import mate, tvm_ffi" >/dev/null 2>&1 && command -v mcc >/dev/null 2>&1; then
  python3 "${SCRIPT_DIR}/build_custom_kernels.py" \
    --src-dir "${SCRIPT_DIR}/src" \
    --out-dir "${OUT_DIR}" \
    --jobs "${JOBS}" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
  if [[ "${WITH_V41_ASSETS}" -eq 1 ]]; then
    python3 "${SCRIPT_DIR}/generators/build_v41_assets_from_source.py" \
      --all --skip-triton-if-unavailable \
      --out-dir "${V41_ASSETS_OUT_DIR}"
  fi
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: Neither MATE/mcc environment nor docker is available." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
docker run --rm --network host \
  -v "${SCRIPT_DIR}:${SCRIPT_DIR}" \
  -v "${OUT_DIR}:${OUT_DIR}" \
  "${IMAGE}" \
  python3 "${SCRIPT_DIR}/build_custom_kernels.py" \
    --src-dir "${SCRIPT_DIR}/src" \
    --out-dir "${OUT_DIR}" \
    --jobs "${JOBS}" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}

if [[ "${WITH_V41_ASSETS}" -eq 1 ]]; then
  mkdir -p "${V41_ASSETS_OUT_DIR}"
  docker run --rm --network host \
    -v "${SCRIPT_DIR}:${SCRIPT_DIR}" \
    -v "${V41_ASSETS_OUT_DIR}:${V41_ASSETS_OUT_DIR}" \
    "${IMAGE}" \
    python3 "${SCRIPT_DIR}/generators/build_v41_assets_from_source.py" \
      --all --skip-triton-if-unavailable \
      --out-dir "${V41_ASSETS_OUT_DIR}"
fi
