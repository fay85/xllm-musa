#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MATE_ROOT="${MATE_ROOT:-/data/nfs_shared/jiaming.wang/test/workspace_ds/mate}"
OUT_ROOT="${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}"
OUT_DIR="${OUT_ROOT}/mhc_prenorm_ops"
OUT_SO="${OUT_DIR}/mhc_prenorm_ops.so"

mkdir -p "${OUT_DIR}"

PYTHONPATH="${MATE_ROOT}:${PYTHONPATH:-}" python3 - "${OUT_SO}" <<'PY'
import shutil
import sys
from pathlib import Path

from mate.jit.gemm.deep_gemm.hyperconnection import (
    gen_hyperconnection_spec,
    select_hc_prenorm_config,
)

output = Path(sys.argv[1])
# DeepSeek-V4 decode uses M=1, N=24 and split-K=32 on MP31 (80 MPs).
config = select_hc_prenorm_config(1, 24, 32, 80)
spec = gen_hyperconnection_spec(config)
spec.build_and_load()
source = Path(spec.get_library_path())
if not source.is_file():
    raise FileNotFoundError(f"Mate HC prenorm AOT was not produced: {source}")
shutil.copy2(source, output)
print(output)
PY

echo "Built ${OUT_SO}"
