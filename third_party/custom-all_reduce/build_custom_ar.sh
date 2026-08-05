#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MCC_BIN="${MCC_BIN:-mcc}"
CXX_BIN="${CXX_BIN:-g++}"
CUSTOM_AR_BACKEND="${CUSTOM_AR_BACKEND:-vllm}"

OUT_SO="${OUT_SO:-${BUILD_DIR}/libxllm_custom_ar.so}"
OBJ_MUSA="${BUILD_DIR}/custom_all_reduce.o"
OBJ_BINDINGS="${BUILD_DIR}/custom_ar_bindings.o"

mkdir -p "${BUILD_DIR}"

mapfile -t TORCH_INCLUDES < <("${PYTHON_BIN}" - <<'PY'
import sysconfig
from torch.utils.cpp_extension import include_paths

seen = set()
for path in include_paths():
    if path not in seen:
        seen.add(path)
        print(path)
python_include = sysconfig.get_paths().get("include")
if python_include and python_include not in seen:
    print(python_include)
PY
)

mapfile -t TORCH_LIB_DIRS < <("${PYTHON_BIN}" - <<'PY'
from torch.utils.cpp_extension import library_paths

seen = set()
for path in library_paths():
    if path not in seen:
        seen.add(path)
        print(path)
PY
)

TORCH_MUSA_DIR="$("${PYTHON_BIN}" - <<'PY'
import os
import torch_musa

print(os.path.dirname(torch_musa.__file__))
PY
)"

EXTRA_INCLUDE_DIRS=(
  "${ROOT_DIR}/csrc/vllm_stable"
  "${ROOT_DIR}/csrc"
  "/usr/local/musa/include"
  "${TORCH_MUSA_DIR}"
  "${TORCH_MUSA_DIR}/.."
  "${TORCH_MUSA_DIR}/share/torch_musa_codegen"
  "${TORCH_MUSA_DIR}/share/generated_cuda_compatible/include"
  "${TORCH_MUSA_DIR}/share/generated_cuda_compatible/include/torch/csrc/api/include"
  "${TORCH_MUSA_DIR}/share/generated_cuda_compatible/include/torch/csrc/musa"
)

INCLUDE_FLAGS=()
for path in "${EXTRA_INCLUDE_DIRS[@]}" "${TORCH_INCLUDES[@]}"; do
  if [[ -d "${path}" ]]; then
    INCLUDE_FLAGS+=("-I${path}")
  fi
done

# Binding code must compile against the real PyTorch C++ headers.  The MUSA
# compatibility include tree intentionally shadows CUDA/PyTorch paths for .mu
# sources, but using it for TORCH_LIBRARY registration can corrupt dispatcher
# static initialization at dlopen time.
BINDING_INCLUDE_FLAGS=()
for path in "${TORCH_INCLUDES[@]}" "${TORCH_MUSA_DIR}" "${TORCH_MUSA_DIR}/.." "/usr/local/musa/include"; do
  if [[ -d "${path}" ]]; then
    BINDING_INCLUDE_FLAGS+=("-I${path}")
  fi
done

LIB_DIR_FLAGS=()
for path in "${TORCH_LIB_DIRS[@]}" "${TORCH_MUSA_DIR}/lib" "/usr/local/musa/lib"; do
  if [[ -d "${path}" ]]; then
    LIB_DIR_FLAGS+=("-L${path}")
  fi
done

COMMON_FLAGS=(
  -std=c++20
  -O3
  -DNDEBUG
  -fPIC
  -DCCCL_DISABLE_NVFP8_SUPPORT
)

case "${CUSTOM_AR_BACKEND}" in
  vllm)
    MUSA_SOURCE="${ROOT_DIR}/csrc/vllm_stable/custom_all_reduce.cu"
    BACKEND_FLAGS=(
      -fplugin=/usr/local/musa/tools/musamapping/libMusaMapping.so
    )
    ;;
  sglang)
    MUSA_SOURCE="${ROOT_DIR}/csrc/custom_all_reduce.mu"
    BACKEND_FLAGS=(-DUSE_MUSA)
    ;;
  *)
    echo "Unsupported CUSTOM_AR_BACKEND=${CUSTOM_AR_BACKEND}; use vllm or sglang" >&2
    exit 2
    ;;
esac

"${MCC_BIN}" \
  "${COMMON_FLAGS[@]}" \
  "${BACKEND_FLAGS[@]}" \
  --offload-arch=mp_31 \
  "${INCLUDE_FLAGS[@]}" \
  -x musa \
  -c "${MUSA_SOURCE}" \
  -o "${OBJ_MUSA}"

"${CXX_BIN}" \
  "${COMMON_FLAGS[@]}" \
  "${BINDING_INCLUDE_FLAGS[@]}" \
  -c "${ROOT_DIR}/custom_ar_bindings.cpp" \
  -o "${OBJ_BINDINGS}"

"${CXX_BIN}" \
  -shared \
  -Wl,--no-as-needed \
  "${OBJ_MUSA}" \
  "${OBJ_BINDINGS}" \
  "${LIB_DIR_FLAGS[@]}" \
  -ltorch \
  -ltorch_cpu \
  -ltorch_python \
  -lc10 \
  -l_ext_musa_kernels \
  -lmusart \
  -ldl \
  -o "${OUT_SO}"

echo "Built ${OUT_SO} (backend=${CUSTOM_AR_BACKEND})"
