#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OPS_ROOT=${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}
HEADS=${HEADS:-16}

for seq_len in 131 255; do
  python3 "${SCRIPT_DIR}/smoke_mate_model1_prefill.py" \
    --ops-root "${OPS_ROOT}" \
    --heads "${HEADS}" \
    --seq-len "${seq_len}" \
    --compiled-compressed-kv-len 512

  python3 "${SCRIPT_DIR}/smoke_mate_model1_c4_prefill.py" \
    --ops-root "${OPS_ROOT}" \
    --heads "${HEADS}" \
    --seq-len "${seq_len}"
done

echo "MATE_PREFILL_TAIL_SMOKE_PASS heads=${HEADS} seqs=131,255"
