#!/bin/bash
set -euo pipefail

MATE_ROOT="${MATE_ROOT:-/data/nfs_shared/jiaming.wang/test/workspace_ds/mate}"
OUT_ROOT="${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}"
OUT_DIR="${OUT_ROOT}/mla_ops"

if [[ ! -f "${MATE_ROOT}/mate/jit/mla_ops.py" ]]; then
  echo "Mate source tree not found under ${MATE_ROOT}. Set MATE_ROOT explicitly." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

MATE_SO="$({
  PYTHONPATH="${MATE_ROOT}:${PYTHONPATH:-}" \
  MATE_MUSA_ARCH_LIST="${MATE_MUSA_ARCH_LIST:-3.1}" \
  python3 - <<'PY'
from mate.jit.mla_ops import gen_mla_ops_spec

print(gen_mla_ops_spec().build())
PY
} | tail -n 1)"

if [[ ! -f "${MATE_SO}" ]]; then
  echo "Mate JIT completed without producing mla_ops.so: ${MATE_SO}" >&2
  exit 1
fi

cp -f "${MATE_SO}" "${OUT_DIR}/mla_ops.so"
echo "${OUT_DIR}/mla_ops.so"
