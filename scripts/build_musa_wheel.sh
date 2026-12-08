#!/usr/bin/env bash
# Build the xLLM CUDA graph implementation with the system MUSA toolkit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$(pwd -P)
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export MUDNN_HOME="${MUDNN_HOME:-$MUSA_HOME}"
export MUSA_INCLUDE_PATH="$MUSA_HOME/include"
export MUSAMAPPING_PATH="$MUSA_HOME/tools/musamapping"
export CUDA_HOME="$MUSA_HOME" CUDAToolkit_ROOT="$MUSA_HOME"
export PATH="$root/scripts/ninja_guard:$MUSA_HOME/bin:$PATH"

python=$(command -v python3)
platlib=$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
python_tag=$("$python" -c 'import sys, sysconfig; print(f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}")')
build_dir="$root/build/cmake.$python_tag"
output_dir="$root/build/lib.$python_tag/xllm"
export PYTORCH_INSTALL_PATH="$platlib/torch"
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH" PYTHON_LIB_PATH="$PYTORCH_INSTALL_PATH"
export TORCH_MUSA_PYTHONPATH="$platlib/torch_musa/share/cmake"
python_include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
export PYTHON_INCLUDE_PATH="$python_include"
export MATE_HOME="$platlib/mate" MATE_MUBIN_DIR="$platlib/mate_mubin/mubin"
export CPATH="$python_include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$platlib/torch_musa/lib:$platlib/torch/lib:$platlib/tvm_ffi/lib:$MUDNN_HOME/lib:$MUSA_HOME/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$build_dir/xllm/core/layers/musa:$MUDNN_HOME/lib:$MUSA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$MUDNN_HOME:/usr/local/xllm-deps:/usr/local${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

mkdir -p "$root/build_logs"
log="$root/build_logs/build_cuda_graph_musa_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Logging to $log"
build() {
  mate_version=$("$python" -c 'from importlib.metadata import version; print(version("mate"))')
  "$python" - <<'CHECK_MATE'
from importlib.metadata import requires, version
from packaging.requirements import Requirement

if version("mate-mubin") != version("mate"):
    raise SystemExit("mate-mubin must match the installed Mate version")
for spec in requires("mate") or ():
    req = Requirement(spec)
    if req.name in {"tilelang-musa", "apache-tvm-ffi"} and version(req.name) not in req.specifier:
        raise SystemExit(f"Mate requires {req}, found {version(req.name)}")
CHECK_MATE
  export MATE_MUSA_ARCH_LIST="${MATE_MUSA_ARCH_LIST:-3.1}"
  if [[ -z "${FLASHINFER_OPS_PATH:-}" ]]; then
    FLASHINFER_OPS_PATH=$("$python" -c 'from mate.jit.env import MATE_JIT_DIR; print(MATE_JIT_DIR)')
  fi
  export FLASHINFER_OPS_PATH
  echo "Mate $mate_version at $MATE_HOME, ops=$FLASHINFER_OPS_PATH"
  for path in "$MATE_HOME/data/include" "$MATE_MUBIN_DIR" "$MUDNN_HOME/lib/libmudnn.so" \
      "$MUSAMAPPING_PATH/libMusaMapping.so" "$MUSAMAPPING_PATH/mcc_wrapper"; do
    if [[ ! -e "$path" ]]; then
      echo "Missing build dependency: $path" >&2
      return 1
    fi
  done
  echo "MUSA=$MUSA_HOME muDNN=$MUDNN_HOME Python=$python build=$build_dir"
  case $(uname -m) in
    x86_64) device_arch=X86 ;;
    aarch64) device_arch=ARM ;;
    *) echo "Unsupported CPU architecture: $(uname -m)" >&2; return 1 ;;
  esac
  cxx11_abi=$("$python" -c 'import torch; print("ON" if torch.compiled_with_cxx11_abi() else "OFF")')
  cmake_args=(
    -S "$root" -B "$build_dir" -G Ninja
    "-DCMAKE_MAKE_PROGRAM=$root/scripts/ninja_guard/ninja"
    "-DCMAKE_CUDA_COMPILER=$MUSAMAPPING_PATH/mcc_wrapper"
    "-DCMAKE_MODULE_PATH=$MUSAMAPPING_PATH/cmake/Modules;/usr/local/xllm-deps/share/ffmpeg${XLLM_EXTRA_CMAKE_MODULE_PATH:+;$XLLM_EXTRA_CMAKE_MODULE_PATH}"
    "-DPython_EXECUTABLE=$python"
    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$output_dir"
    "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$output_dir"
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    -DCMAKE_EXPERIMENTAL_RUST=3cc9b32c-47d3-4056-8953-d74e69fc0d6c
    -DUSE_MUSA=ON -DUSE_CUDA=OFF -DDEVICE_TYPE=USE_MUSA
    "-DDEVICE_ARCH=$device_arch" "-DUSE_CXX11_ABI=$cxx11_abi"
    -DBoost_NO_BOOST_CMAKE=ON -DGENERATE_SO=OFF -DCMAKE_CUDA_ARCHITECTURES=90 -DTORCH_CUDA_ARCH_LIST=9.0
    "-DBUILD_TESTING=${XLLM_BUILD_TESTING:-0}" -DXLLM_USE_VCPKG=OFF
  )
  # Load Torch's versioned MKL libraries from the system prefix even when
  # the wheel embeds a vendor RUNPATH for these indirect dependencies.
  mkl_sonames=$(objdump -p "$LIBTORCH_ROOT/lib/libtorch_cpu.so" | awk '$1 == "NEEDED" && $2 ~ /^libmkl_/ {print $2}')
  mkl_libs=()
  for soname in $mkl_sonames; do
    mkl_libs+=("/usr/local/lib/$soname")
  done
  mkl_list=$(IFS=';'; echo "${mkl_libs[*]}")
  cmake_args+=("-DXLLM_TORCH_MKL_LIBRARIES=$mkl_list")
  if [[ "${FULL_RESET:-0}" == 1 ]]; then
    cmake_args+=(--fresh)
  fi
  if [[ "$root/scripts/build_musa_wheel.sh" -nt "$build_dir/build.ninja" || "$root/_build_cuda_graph_musa.sh" -nt "$build_dir/build.ninja" || ! -f "$build_dir/build.ninja" || "${FORCE_CMAKE:-0}" == 1 || "${FULL_RESET:-0}" == 1 ]]; then
    cmake "${cmake_args[@]}"
  fi
  ninja_args=(-j"${MAX_JOBS:-16}")
  if [[ -n "${NINJA_FILE:-}" ]]; then
    ninja_args+=(-f "$NINJA_FILE")
  fi
  "$root/scripts/ninja_safe.sh" "$build_dir" "${ninja_args[@]}" "${NINJA_TARGET:-xllm}"
}
build 2>&1 | tee "$log"
if grep -Eq 'FAILED:|:[[:space:]]+(fatal )?error:|collect2: error:|ninja: build stopped' "$log"; then
  exit 1
fi
