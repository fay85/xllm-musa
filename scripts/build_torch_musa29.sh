#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${XLLM_TORCH29_BUILD_DIR:-${SCRIPT_DIR}/build/torch_musa29}"
OUTPUT_DIR="${XLLM_TORCH29_OUTPUT_DIR:-${SCRIPT_DIR}/build/torch_musa29_out}"
STAGE_DIR="${XLLM_TORCH29_STAGE_DIR:-${BUILD_DIR}/header_overlay}"
PYTORCH_ROOT="${PYTORCH29_ROOT:-/workspace/pytorch}"
TORCH_MUSA_ROOT="${TORCH_MUSA29_ROOT:-/workspace/torch_musa}"
MUSA_ROOT="${MUSA29_ROOT:-/workspace/MUSA_Toolkits_5.1.0/musa_toolkits_5.1.0}"
MCCL_ROOT="${MCCL29_ROOT:-/workspace/MCCL_2.3.0/mccl}"
MUDNN_LIB="${XLLM_MUDNN_LIB:-/usr/local/musa/lib/libmudnncxx.so}"
RUST_TOOLCHAIN_DIR="${RUST_TOOLCHAIN_DIR:-/root/.rustup/toolchains/1.96.0-x86_64-unknown-linux-gnu}"
VCPKG_ROOT="${VCPKG_ROOT:-/workspace/vcpkg-xllm}"
VCPKG_INSTALLED_DIR="${XLLM_VCPKG_INSTALLED_DIR:-${SCRIPT_DIR}/build/cmake.linux-x86_64-cpython-310/vcpkg_installed}"
MAX_JOBS="${MAX_JOBS:-16}"
CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
MODE="build"

usage() {
  cat <<'EOF'
Usage: scripts/build_torch_musa29.sh [--configure-only|--build-only] [target ...]

Environment overrides:
  PYTORCH29_ROOT, TORCH_MUSA29_ROOT, MUSA29_ROOT, MCCL29_ROOT
  RUST_TOOLCHAIN_DIR, CARGO_BUILD_JOBS
  XLLM_TORCH29_BUILD_DIR, XLLM_TORCH29_OUTPUT_DIR, XLLM_TORCH29_STAGE_DIR
  XLLM_VCPKG_INSTALLED_DIR, XLLM_MUDNN_LIB, MAX_JOBS
EOF
}

case "${1:-}" in
  --configure-only)
    MODE="configure"
    shift
    ;;
  --build-only)
    MODE="build-only"
    shift
    ;;
  -h|--help)
    usage
    exit 0
    ;;
esac

TARGETS=("$@")
if [ "${#TARGETS[@]}" -eq 0 ]; then
  TARGETS=(xllm spawn_worker)
fi

require_path() {
  if [ ! -e "$1" ]; then
    echo "Required TorchMUSA 2.9 build path not found: $1" >&2
    exit 1
  fi
}

require_path "${PYTORCH_ROOT}/torch/include"
require_path "${PYTORCH_ROOT}/torch/lib/libtorch.so"
require_path "${PYTORCH_ROOT}/torch/share/cmake/Torch/TorchConfig.cmake"
require_path "${TORCH_MUSA_ROOT}/torch_musa/lib/libmusa_python.so.2"
require_path "${TORCH_MUSA_ROOT}/torch_musa/share/generated_cuda_compatible/include"
require_path "${MUSA_ROOT}/include/musa_runtime_api.h"
require_path "${MUSA_ROOT}/lib/libmusart.so"
require_path "${MCCL_ROOT}/lib/libmccl.so"
require_path "${MUDNN_LIB}"
require_path "${RUST_TOOLCHAIN_DIR}/bin/cargo"
require_path "${RUST_TOOLCHAIN_DIR}/lib/rustlib/x86_64-unknown-linux-gnu/lib"
require_path "${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake"
require_path "${VCPKG_INSTALLED_DIR}"

stage_headers() {
  local source_dir="$1"
  local destination_dir="$2"
  mkdir -p "${destination_dir}"
  find "${destination_dir}" -mindepth 1 -delete
  tar -C "${source_dir}" --exclude='./google' -cf - . |
    tar -C "${destination_dir}" -xf -
}

stage_cuda_compat_header() {
  local header_dir="${STAGE_DIR}/torch_musa_compat/torch/csrc/api/include/torch"
  mkdir -p "${header_dir}"
  printf '%s\n' \
    '#pragma once' \
    '' \
    '// MUSA compatibility include for sources that explicitly include torch/cuda.h.' \
    '#include <torch/musa.h>' \
    > "${header_dir}/cuda.h"
}

if [ "${MODE}" != "build-only" ]; then
  mkdir -p "${STAGE_DIR}" "${OUTPUT_DIR}"
  stage_headers \
    "${PYTORCH_ROOT}/torch/include" \
    "${STAGE_DIR}/torch_prefix/include"
  stage_headers \
    "${TORCH_MUSA_ROOT}/torch_musa/share/generated_cuda_compatible/include" \
    "${STAGE_DIR}/torch_musa_compat"
  stage_cuda_compat_header
  ln -sfn "${PYTORCH_ROOT}/torch/lib" "${STAGE_DIR}/torch_prefix/lib"
fi

export PYTHONPATH="${PYTORCH_ROOT}:${TORCH_MUSA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTORCH_INSTALL_PATH="${PYTORCH_ROOT}/torch"
export PYTORCH_MUSA_INSTALL_PATH="${TORCH_MUSA_ROOT}/torch_musa"
export PYTORCH_MUSA_SOURCE_PATH="${TORCH_MUSA_ROOT}"
export XLLM_TORCH_MUSA_NATIVE_TORCH_API=1
export XLLM_TORCH_MUSA_COMPAT_INCLUDE_PATH="${STAGE_DIR}/torch_musa_compat"
export XLLM_TORCH29_API_ROOT_PATH="${STAGE_DIR}/torch_musa_compat"
export XLLM_TORCH29_API_INCLUDE_PATH="${STAGE_DIR}/torch_musa_compat/torch/csrc/api/include"
export XLLM_MUSA_TOOLKIT_ROOT="${MUSA_ROOT}"
export XLLM_MUSA_REAL_VERSION="${XLLM_MUSA_REAL_VERSION:-5010}"
export XLLM_MCCL_LIB_PATH="${MCCL_ROOT}/lib"
export XLLM_MUDNN_LIB="${MUDNN_LIB}"
export TORCH_INSTALL_PREFIX="${STAGE_DIR}/torch_prefix"
export LIBTORCH_ROOT="${PYTORCH_ROOT}/torch/share/cmake/Torch"
export TVM_FFI_INCLUDE_PATH="${TVM_FFI_INCLUDE_PATH:-/usr/local/lib/python3.10/dist-packages/tvm_ffi/include}"
export PYTHON_INCLUDE_PATH="${PYTHON_INCLUDE_PATH:-/usr/include/python3.10}"
export PYTHON_LIB_PATH="${PYTORCH_ROOT}/torch"
export MUSA_HOME="${MUSA_ROOT}"
export CUDA_HOME="${MUSA_ROOT}"
export CUDAToolkit_ROOT="${MUSA_ROOT}"
export MUSA_TOOLKIT_ROOT_DIR="${MUSA_ROOT}"
export MCCL_HOME="${MCCL_ROOT}"
export TORCH_MUSA_ARCH_LIST="${TORCH_MUSA_ARCH_LIST:-31}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export XLLM_TORCH_MUSA=1
export CARGO="${RUST_TOOLCHAIN_DIR}/bin/cargo"
export RUSTC="${RUST_TOOLCHAIN_DIR}/bin/rustc"
export CARGO_BUILD_JOBS
export PATH="${SCRIPT_DIR}/scripts/torch29_link_shim:/usr/local/musa/bin:${RUST_TOOLCHAIN_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${TORCH_MUSA_ROOT}/torch_musa/lib:${MCCL_ROOT}/lib:${MUSA_ROOT}/lib:${PYTORCH_ROOT}/torch/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [ "${MODE}" != "build-only" ]; then
  cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_MAKE_PROGRAM=/usr/local/bin/ninja \
    -DCMAKE_CXX_COMPILER=/usr/local/musa/tools/musamapping/mcc_wrapper \
    -DCMAKE_CUDA_COMPILER=/usr/local/musa/tools/musamapping/mcc_wrapper \
    -DCMAKE_MODULE_PATH=/usr/local/musa/tools/musamapping/cmake/Modules \
    -DCARGO_EXECUTABLE="${RUST_TOOLCHAIN_DIR}/bin/cargo" \
    -DRUSTC_EXECUTABLE="${RUST_TOOLCHAIN_DIR}/bin/rustc" \
    -DRUSTDOC_EXECUTABLE="${RUST_TOOLCHAIN_DIR}/bin/rustdoc" \
    -DCMAKE_TOOLCHAIN_FILE="${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" \
    -DVCPKG_INSTALLED_DIR="${VCPKG_INSTALLED_DIR}" \
    -DVCPKG_MANIFEST_INSTALL=OFF \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${OUTPUT_DIR}" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="${OUTPUT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DUSE_CCACHE=ON \
    -DUSE_CUDA=ON \
    -DUSE_MUSA=OFF \
    -DXLLM_TORCH_MUSA=ON \
    -DUSE_CXX11_ABI=ON \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -DGENERATE_SO=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DTORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DTorch_DIR="${PYTORCH_ROOT}/torch/share/cmake/Torch"
fi

if [ "${MODE}" = "configure" ]; then
  echo "TorchMUSA 2.9 configure complete: ${BUILD_DIR}"
  exit 0
fi

"${SCRIPT_DIR}/scripts/ninja_safe.sh" \
  "${BUILD_DIR}" -j"${MAX_JOBS}" "${TARGETS[@]}"

echo "TorchMUSA 2.9 build complete: ${OUTPUT_DIR}"
