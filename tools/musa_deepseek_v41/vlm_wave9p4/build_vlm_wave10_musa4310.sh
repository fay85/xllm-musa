#!/usr/bin/env bash
# Build DeepSeek-V4.1-Flash VLM (Wave 10, 28-Core / 56-MP) on MUSA 4.3.10
# (Python 3.12 / TorchMUSA 2.9.0.post1 / training-suite:v2.2.0 ecosystem).
#
# Usage (inside MUSA 4.3.10 build container with vcpkg & xllm-deps):
#   SRC_DIR=/path/to/xllm BUILD_DIR=/tmp/build_4310 OUT_DIR=/tmp/xllm_bin \
#     bash tools/musa_deepseek_v41/vlm_wave9p4/build_vlm_wave10_musa4310.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SRC_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${SRC_DIR}/build_musa4310}"
OUT_DIR="${OUT_DIR:-${BUILD_DIR}/stage_bin}"
JOBS="${JOBS:-$(nproc)}"
EOUT="${BUILD_DIR}/output"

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
git config --global --add safe.directory '*' || true

if [[ -d /opt/intel/oneapi/mkl ]]; then
  export MKLROOT=/opt/intel/oneapi/mkl
  export MKL_DIR=/opt/intel/oneapi/mkl/lib/cmake/mkl
elif [[ -d /opt/intel/lib ]]; then
  export MKLROOT=/opt/intel
  export MKL_DIR=/opt/intel/lib/cmake/mkl
fi

# Support CPU-only build containers by exposing stub libmusa.so during link
_CLEANUP_STUBS=0
_CLEANUP_SYS_LIBMUSA=0
_RESTORE_GCC12=0
STUB_LD_PREFIX=""
STUB_LIB_PREFIX=""
if [[ ! -s /usr/lib/x86_64-linux-gnu/libmusa.so.1 && -e "${MUSA_HOME}/lib/stubs/libmusa.so" ]]; then
  mkdir -p /tmp/musa-stubs
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /tmp/musa-stubs/libmusa.so.1
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /tmp/musa-stubs/libmusa.so
  STUB_LD_PREFIX="/tmp/musa-stubs:"
  STUB_LIB_PREFIX="/tmp/musa-stubs:${MUSA_HOME}/lib/stubs:"
  _CLEANUP_STUBS=1
fi
if [[ ! -s /usr/lib/x86_64-linux-gnu/libmusa.so && -e "${MUSA_HOME}/lib/stubs/libmusa.so" ]]; then
  ln -sfn "${MUSA_HOME}/lib/stubs/libmusa.so" /usr/lib/x86_64-linux-gnu/libmusa.so
  _CLEANUP_SYS_LIBMUSA=1
fi
if [[ -d /usr/lib/gcc/x86_64-linux-gnu/11 && -d /usr/lib/gcc/x86_64-linux-gnu/12 ]] && \
   [[ "$(g++ -dumpversion 2>/dev/null || true)" == 11* ]]; then
  mv /usr/lib/gcc/x86_64-linux-gnu/12 /usr/lib/gcc/x86_64-linux-gnu/.12.xllm-hidden
  _RESTORE_GCC12=1
fi
trap '[[ "$_CLEANUP_STUBS" == "1" ]] && rm -rf /tmp/musa-stubs; [[ "$_CLEANUP_SYS_LIBMUSA" == "1" ]] && rm -f /usr/lib/x86_64-linux-gnu/libmusa.so; [[ "$_RESTORE_GCC12" == "1" ]] && mv /usr/lib/gcc/x86_64-linux-gnu/.12.xllm-hidden /usr/lib/gcc/x86_64-linux-gnu/12' EXIT

eval "$(LD_LIBRARY_PATH="${STUB_LD_PREFIX}${LD_LIBRARY_PATH:-}" python3 -c '
import importlib.util, os, sys, sysconfig, shlex, torch
ver = f"{sys.version_info.major}.{sys.version_info.minor}"
paths = sysconfig.get_paths()
platlib = paths["platlib"]
inc = paths["include"]
libdir = sysconfig.get_config_var("LIBDIR") or "/usr/lib/x86_64-linux-gnu"
ldlib = sysconfig.get_config_var("LDLIBRARY") or f"libpython{ver}.so"
cand = [
    os.path.join(libdir, ldlib),
    f"/usr/lib/x86_64-linux-gnu/libpython{ver}.so",
    os.path.join(libdir, f"libpython{ver}.so"),
]
pylib = next((p for p in cand if os.path.exists(p)), cand[1])
torch_root = os.path.dirname(os.path.abspath(torch.__file__))
spec = importlib.util.find_spec("torch_musa")
tmusa_root = os.path.dirname(os.path.abspath(spec.origin)) if spec and spec.origin else os.path.join(platlib, "torch_musa")
tmusa_cmake = os.path.join(tmusa_root, "share", "cmake")
tmusa_dir = os.path.join(tmusa_cmake, "TorchMusa")
tvm_ffi_root = os.path.join(platlib, "tvm_ffi")
print(f"export PYTHON_EXECUTABLE={shlex.quote(sys.executable)}")
print(f"export PYTHON_VERSION={shlex.quote(ver)}")
print(f"export PYTHON_INCLUDE_PATH={shlex.quote(inc)}")
print(f"export PYTHON_LIB_PATH={shlex.quote(os.path.dirname(pylib))}")
print(f"export PYTHON_LIBRARY={shlex.quote(pylib)}")
print(f"export PYTHON_PLATLIB={shlex.quote(platlib)}")
print(f"export LIBTORCH_ROOT={shlex.quote(torch_root)}")
print(f"export PYTORCH_INSTALL_PATH={shlex.quote(torch_root)}")
print(f"export TORCH_MUSA_PYTHONPATH={shlex.quote(tmusa_cmake)}")
print(f"export TorchMusa_DIR={shlex.quote(tmusa_dir)}")
print(f"export TORCH_MUSA_ROOT={shlex.quote(tmusa_root)}")
print(f"export XLLM_TVM_FFI_ROOT={shlex.quote(tvm_ffi_root)}")
')"

export LD_LIBRARY_PATH="${STUB_LD_PREFIX}${MUSA_HOME}/lib:${TORCH_MUSA_ROOT}/lib:${LIBTORCH_ROOT}/lib:${XLLM_TVM_FFI_ROOT}/lib:${MKLROOT:-/opt/intel}/lib:${MKLROOT:-/opt/intel}/lib/intel64:${LD_LIBRARY_PATH:-}"

if [[ -f "${MUSA_HOME}/include/mccl.h" && -L "${MUSA_HOME}/lib/libmccl.so.2" ]]; then
  _mccl_real=$(basename "$(readlink -f "${MUSA_HOME}/lib/libmccl.so.2")")
  if [[ "$_mccl_real" =~ ^libmccl\.so\.([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
    _mj="${BASH_REMATCH[1]}"; _mn="${BASH_REMATCH[2]}"; _pt="${BASH_REMATCH[3]}"
    _vcode=$(( _mj * 10000 + _mn * 100 + _pt ))
    sed -i -E "s/^#define MCCL_MAJOR .*/#define MCCL_MAJOR ${_mj}/; s/^#define MCCL_MINOR .*/#define MCCL_MINOR ${_mn}/; s/^#define MCCL_PATCH .*/#define MCCL_PATCH ${_pt}/; s/^#define MCCL_VERSION_CODE .*/#define MCCL_VERSION_CODE ${_vcode}/" "${MUSA_HOME}/include/mccl.h"
  fi
fi

# Fix missing leading space in musaMapping CMakeCUDAInformation.cmake
# (CMake 4.4 strips trailing space from -DCMAKE_CUDA_FLAGS:STRING="... ",
# otherwise producing -I/usr/local/include/python3.12-Od3 and -O0 device code!)
if [[ -f "${MUSAMAPPING_PATH}/cmake/Modules/CMakeCUDAInformation.cmake" ]]; then
  sed -i 's/string(APPEND CMAKE_CUDA_FLAGS "-Od3")/string(APPEND CMAKE_CUDA_FLAGS " -Od3")/' \
    "${MUSAMAPPING_PATH}/cmake/Modules/CMakeCUDAInformation.cmake"
fi

CMAKE_RUST_UUID="3cc9b32c-47d3-4056-8953-d74e69fc0d6c"
_cmake_ver=$(cmake --version | head -n1 | awk '{print $3}')
if [[ "$_cmake_ver" == 4.4.* ]]; then
  CMAKE_RUST_UUID="b6fdddce-bf66-41a5-bc5f-077f6fa4d2a1"
fi

mkdir -p "${BUILD_DIR}" "${EOUT}" "${OUT_DIR}"
ln -sfn "${MUSA_HOME}/include/cuda_runtime_api.h" "${BUILD_DIR}/cuda_runtime_api.h"
export LIBRARY_PATH="${STUB_LIB_PREFIX}${BUILD_DIR}/xllm/core/layers/musa:${MUSA_HOME}/lib:${MKLROOT:-/opt/intel}/lib:${MKLROOT:-/opt/intel}/lib/intel64"

# CRITICAL: Trailing space in CMAKE_CUDA_FLAGS prevents CMake from glomming
# -I${PYTHON_INCLUDE_PATH} with appended -Od3 (which silently falls back to -O0!).
if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
  echo "=== Configuring CMake (jobs=${JOBS}, cmake=${_cmake_ver}) ==="
  cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DUSE_MUSA=ON \
    -DUSE_CUDA=OFF \
    -DUSE_NPU=OFF \
    -DUSE_CXX11_ABI=ON \
    -DGENERATE_SO=OFF \
    -DBUILD_TESTING=OFF \
    -DXLLM_DSV4_PD_ROLE="prefill" \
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
    "-DCMAKE_CUDA_FLAGS:STRING=-I${PYTHON_INCLUDE_PATH} " \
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

echo "=== Building xllm (jobs=${JOBS}) ==="
ninja -C "${BUILD_DIR}" -j"${JOBS}" xllm

if [[ -f "${BUILD_DIR}/mooncake-common/libasio.so" ]] && [[ ! "${BUILD_DIR}/mooncake-common/libasio.so" -ef "${EOUT}/libasio.so" ]]; then
  cp -L "${BUILD_DIR}/mooncake-common/libasio.so" "${EOUT}/libasio.so"
fi
test -s "${EOUT}/xllm"
test -s "${EOUT}/libasio.so"

install -m 755 "${EOUT}/xllm" "${OUT_DIR}/xllm"
install -m 755 "${EOUT}/libasio.so" "${OUT_DIR}/libasio.so"
if [[ -f /usr/lib/x86_64-linux-gnu/libxxhash.so.0 ]]; then
  cp -L /usr/lib/x86_64-linux-gnu/libxxhash.so.0 "${OUT_DIR}/libxxhash.so.0"
fi

echo "=== ldd -r check ==="
LD_LIBRARY_PATH="${STUB_LD_PREFIX}${OUT_DIR}:${LD_LIBRARY_PATH}" ldd -r "${OUT_DIR}/xllm" | tee "${OUT_DIR}/ldd.txt"
! grep -qE "not found|undefined symbol" "${OUT_DIR}/ldd.txt"
sha256sum "${OUT_DIR}/xllm" "${OUT_DIR}/libasio.so" | tee "${OUT_DIR}/sha256.txt"
echo "=== BUILD_SUCCESS (${OUT_DIR}) ==="
