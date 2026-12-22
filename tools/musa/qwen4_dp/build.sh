#!/usr/bin/env bash
set -eo pipefail

source_dir=/workspace/xllm-mt-main
bash "$source_dir/tools/musa/qwen4_dp/prepare.sh"
build_dir="$source_dir/build/musa4310"
deps=/workspace/xllm-deps
compat="$deps/musa4310-compat"
rust=/workspace/pr6_validation_20261117/tools/rust/usr
source /workspace/musa4310_1202/activate.sh

export XLLM_MUSA_DEVICE_GUARD_OBJ="$build_dir/device_guard_4310.o"
export PATH="$compat:$rust/bin:/usr/local/openmpi/bin:$PATH"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$rust/lib/x86_64-linux-gnu"
export PYTHON_INCLUDE_PATH=/usr/include/python3.10
export MKLROOT=/opt/intel/oneapi/mkl
export CPATH=/usr/local/openmpi/include
export TMPDIR="$build_dir/tmp" XDG_CACHE_HOME="$build_dir/cache"
export CARGO_HOME="$build_dir/cargo" CARGO_TARGET_DIR="$build_dir/cargo-target"
export CCACHE_DIR="$build_dir/ccache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CARGO_HOME" "$CARGO_TARGET_DIR" "$CCACHE_DIR"

if [[ ! -f "$XLLM_MUSA_DEVICE_GUARD_OBJ" || "$compat/device_guard_4310.cpp" -nt "$XLLM_MUSA_DEVICE_GUARD_OBJ" ]]; then
  /usr/bin/g++ -fPIC -I"$MUSA_HOME/include" -c "$compat/device_guard_4310.cpp" \
    -o "$XLLM_MUSA_DEVICE_GUARD_OBJ"
fi
mkdir -p "$build_dir/proto-include"
ln -sfnT "$deps/vcpkg_installed/x64-linux/include/google" "$build_dir/proto-include/google"
"$deps/configure_musa4310.sh" "$source_dir" "$build_dir" -DCMAKE_CXX_FLAGS="-I$build_dir/proto-include -I/usr/include/python3.10" -DMUSAToolkit_ROOT="$MUSA_HOME" -DMUSAToolkit_MCC_EXECUTABLE="$MUSA_HOME/bin/mcc" "$@"
cmake --build "$build_dir" --target xllm --parallel "${JOBS:-16}"
printf 'xLLM binary: %s\n' "$build_dir/xllm/xllm"
