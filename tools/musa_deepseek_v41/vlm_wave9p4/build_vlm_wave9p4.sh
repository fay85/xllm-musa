#!/usr/bin/env bash
# Build DeepSeek-V4.1-Flash VLM (Wave 9P4) binary inside the xllm-deps container.
#
# Usage (inside xllm-deps:720f2ac9294548fa container):
#   bash tools/musa_deepseek_v41/vlm_wave9p4/build_vlm_wave9p4.sh
#
# Incremental rebuild after initial CMake configure:
#   SKIP_CONFIGURE=1 bash tools/musa_deepseek_v41/vlm_wave9p4/build_vlm_wave9p4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ENGINE="${SRC_ENGINE:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${SRC_ENGINE}/../build_vlm_wave9p4}"
EOUT="${BUILD_DIR}/output"
JOBS="${JOBS:-32}"
SKIP_CONFIGURE="${SKIP_CONFIGURE:-0}"
MCC_WRAPPER_SRC="${MCC_WRAPPER_SRC:-}"
MCCL_HEADER="${MCCL_HEADER:-}"

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MUSA_VISIBLE_DEVICES=""
export CUDA_VISIBLE_DEVICES=""
export MTHREADS_VISIBLE_DEVICES=""
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export CUDA_HOME="${MUSA_HOME}"
export CUDAToolkit_ROOT="${MUSA_HOME}"
export MUSAMAPPING_PATH="${MUSAMAPPING_PATH:-${MUSA_HOME}/tools/musamapping}"
export VCPKG_ROOT="${VCPKG_ROOT:-/opt/vcpkg}"
export VCPKG_INSTALLED_DIR="${VCPKG_INSTALLED_DIR:-/opt/xllm-deps/vcpkg_installed}"
export XLLM_YLT_PREFIX="${XLLM_YLT_PREFIX:-/opt/xllm-deps/ylt}"
export VCPKG_FORCE_SYSTEM_BINARIES=1
export PATH="/opt/rust/cargo/bin:/usr/local/bin:${MUSA_HOME}/bin:/usr/local/openmpi/bin:${PATH}"

git config --global --add safe.directory '*' || true

if [[ -n "${MCCL_HEADER}" && -f "${MCCL_HEADER}" ]]; then
  cp -f "${MCCL_HEADER}" "${MUSA_HOME}/include/mccl.h"
fi

if [[ -d "${VCPKG_ROOT}" && ! -e "${VCPKG_ROOT}/.vcpkg-root" ]]; then
  touch "${VCPKG_ROOT}/.vcpkg-root"
fi

if [[ -d /opt/rust/cargo-registry-seed && -z "$(ls -A /opt/rust/cargo/registry/cache 2>/dev/null || true)" ]]; then
  mkdir -p /opt/rust/cargo/registry
  cp -a /opt/rust/cargo-registry-seed/. /opt/rust/cargo/registry/
fi

if [[ -n "${MCC_WRAPPER_SRC}" && -f "${MCC_WRAPPER_SRC}" && -d "${MUSA_HOME}/tools/musaMapping" ]]; then
  install -m 755 "${MCC_WRAPPER_SRC}" "${MUSA_HOME}/tools/musaMapping/mcc_wrapper"
fi

if [[ -d /opt/intel/oneapi/mkl ]]; then
  export MKLROOT=/opt/intel/oneapi/mkl
  export MKL_DIR=/opt/intel/oneapi/mkl/lib/cmake/mkl
elif [[ -d /opt/intel/lib ]]; then
  export MKLROOT=/opt/intel
  export MKL_DIR=/opt/intel/lib/cmake/mkl
fi

STUB_LD_PREFIX=""
STUB_LIB_PREFIX=""
if [[ ! -s /usr/lib/x86_64-linux-gnu/libmusa.so.1 && -e "${MUSA_HOME}/lib/stubs/libmusa.so" ]]; then
  mkdir -p /tmp/musa-stubs
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /tmp/musa-stubs/libmusa.so.1
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /tmp/musa-stubs/libmusa.so
  STUB_LD_PREFIX="/tmp/musa-stubs:"
  STUB_LIB_PREFIX="/tmp/musa-stubs:${MUSA_HOME}/lib/stubs:"
fi
if [[ ! -e /usr/lib/x86_64-linux-gnu/libmusa.so && -e "${MUSA_HOME}/lib/stubs/libmusa.so" ]]; then
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /usr/lib/x86_64-linux-gnu/libmusa.so
fi

# Prevent GCC 12 headers from clashing with GCC 11 when mcc resolves libstdc++
if [[ -d /usr/lib/gcc/x86_64-linux-gnu/11 && -d /usr/lib/gcc/x86_64-linux-gnu/12 ]] && \
   [[ "$(g++ -dumpversion 2>/dev/null || true)" == 11* ]]; then
  mv /usr/lib/gcc/x86_64-linux-gnu/12 /usr/lib/gcc/x86_64-linux-gnu/.12.xllm-hidden
fi

eval "$(LD_LIBRARY_PATH="${STUB_LD_PREFIX}${LD_LIBRARY_PATH:-}" python3 -c '
import importlib.util, os, sys, sysconfig, shlex, torch
ver = f"{sys.version_info.major}.{sys.version_info.minor}"
paths = sysconfig.get_paths()
platlib = paths["platlib"]
inc = paths["include"]
libdir = sysconfig.get_config_var("LIBDIR") or "/usr/lib/x86_64-linux-gnu"
ldlib = sysconfig.get_config_var("LDLIBRARY") or f"libpython{ver}.so"
cand = [os.path.join(libdir, ldlib), f"/usr/lib/x86_64-linux-gnu/libpython{ver}.so", os.path.join(libdir, f"libpython{ver}.so")]
pylib = next((p for p in cand if os.path.exists(p)), cand[1])
torch_root = os.path.dirname(os.path.abspath(torch.__file__))
spec = importlib.util.find_spec("torch_musa")
tmusa_root = os.path.dirname(os.path.abspath(spec.origin)) if spec and spec.origin else os.path.join(platlib, "torch_musa")
tmusa_cmake = os.path.join(tmusa_root, "share", "cmake")
tmusa_dir = os.path.join(tmusa_cmake, "TorchMusa")
tvm_ffi_root = os.path.join(platlib, "tvm_ffi")
for k, v in [
  ("PYTHON_EXECUTABLE", sys.executable), ("PYTHON_VERSION", ver), ("PYTHON_INCLUDE_PATH", inc),
  ("PYTHON_LIB_PATH", os.path.dirname(pylib)), ("PYTHON_LIBRARY", pylib), ("PYTHON_PLATLIB", platlib),
  ("LIBTORCH_ROOT", torch_root), ("PYTORCH_INSTALL_PATH", torch_root),
  ("TORCH_MUSA_PYTHONPATH", tmusa_cmake), ("TorchMusa_DIR", tmusa_dir),
  ("TORCH_MUSA_ROOT", tmusa_root), ("XLLM_TVM_FFI_ROOT", tvm_ffi_root),
]:
  print(f"export {k}={shlex.quote(v)}")
')"

export LD_LIBRARY_PATH="${STUB_LD_PREFIX}${MUSA_HOME}/lib:${TORCH_MUSA_ROOT}/lib:${LIBTORCH_ROOT}/lib:${XLLM_TVM_FFI_ROOT}/lib:${MKLROOT:-/opt/intel}/lib:${MKLROOT:-/opt/intel}/lib/intel64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${STUB_LIB_PREFIX}${BUILD_DIR}/xllm/core/layers/musa:${MUSA_HOME}/lib:${MKLROOT:-/opt/intel}/lib:${MKLROOT:-/opt/intel}/lib/intel64"

CMAKE_RUST_UUID="3cc9b32c-47d3-4056-8953-d74e69fc0d6c"
mkdir -p "${BUILD_DIR}" "${EOUT}"
ln -sfn "${MUSA_HOME}/include/cuda_runtime_api.h" "${BUILD_DIR}/cuda_runtime_api.h"

if [[ "${SKIP_CONFIGURE}" != "1" || ! -f "${BUILD_DIR}/build.ninja" ]]; then
  echo "=== Running cmake configure (${SRC_ENGINE} -> ${BUILD_DIR}) ==="
  cmake -S "${SRC_ENGINE}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DUSE_MUSA=ON \
    -DUSE_CUDA=OFF \
    -DUSE_NPU=OFF \
    -DUSE_CXX11_ABI=ON \
    -DGENERATE_SO=OFF \
    -DBUILD_TESTING=OFF \
    -DXLLM_DSV4_PD_ROLE=prefill \
    -DUSE_ETCD=OFF \
    -DSTORE_USE_ETCD=OFF \
    -DUSE_ETCD_LEGACY=OFF \
    -DVCPKG_MANIFEST_INSTALL=OFF \
    -DVCPKG_INSTALLED_DIR="${VCPKG_INSTALLED_DIR}" \
    -DCMAKE_TOOLCHAIN_FILE="${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" \
    -DCMAKE_CUDA_COMPILER="${MUSAMAPPING_PATH}/mcc_wrapper" \
    -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DTORCH_CUDA_ARCH_LIST=9.0 \
    "-DCMAKE_MODULE_PATH=${MUSAMAPPING_PATH}/cmake/Modules" \
    "-DCMAKE_CUDA_FLAGS:STRING=-I${PYTHON_INCLUDE_PATH}" \
    "-DCMAKE_CXX_FLAGS:STRING=-I${PYTHON_INCLUDE_PATH}" \
    -DCMAKE_EXPERIMENTAL_RUST="${CMAKE_RUST_UUID}" \
    "-DCMAKE_PREFIX_PATH=${XLLM_YLT_PREFIX};${MKL_DIR:-/opt/intel/lib/cmake/mkl}" \
    -DPython_EXECUTABLE="${PYTHON_EXECUTABLE}" \
    -DPython_INCLUDE_DIR="${PYTHON_INCLUDE_PATH}" \
    -DPython_LIBRARY="${PYTHON_LIBRARY}" \
    -DOMP_LIBRARY="${MUSA_HOME}/lib/libiomp5.so" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="${EOUT}" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${EOUT}"
fi

echo "=== Running ninja -j${JOBS} xllm ==="
nice -n 15 ninja -C "${BUILD_DIR}" -j"${JOBS}" xllm

if [[ -f "${BUILD_DIR}/mooncake-common/libasio.so" ]] && [[ ! "${BUILD_DIR}/mooncake-common/libasio.so" -ef "${EOUT}/libasio.so" ]]; then
  cp -L "${BUILD_DIR}/mooncake-common/libasio.so" "${EOUT}/libasio.so"
fi

test -s "${EOUT}/xllm"
sha256sum "${EOUT}/xllm" "${EOUT}/libasio.so" 2>/dev/null || sha256sum "${EOUT}/xllm"
LD_LIBRARY_PATH="${STUB_LD_PREFIX}${EOUT}:${LD_LIBRARY_PATH}" ldd -r "${EOUT}/xllm" | tee "${BUILD_DIR}/ldd.txt" | grep -E "not found|undefined symbol" && exit 1 || echo "LDD_CLEAN_OK"
