#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}"
OUT_DIR="${OUT_ROOT}/fp4_moe_ops"
SRC="${SCRIPT_DIR}/fp4_moe_ops.mu"
OBJ="${OUT_DIR}/fp4_moe_ops.cuda.o"
SO="${OUT_DIR}/fp4_moe_ops.so"

MCC="${MCC:-/usr/local/musa/bin/mcc}"
CXX="${CXX:-c++}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
TVM_FFI_PREFIX="${TVM_FFI_PREFIX:-/usr/local/lib/python3.10/dist-packages/tvm_ffi}"
MUTLASS_INCLUDE="${MUTLASS_INCLUDE:-/usr/local/musa/tools/mutlass/include}"

mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/build.ninja" <<EOF
ninja_required_version = 1.3
cxx = ${CXX}
mcc = ${MCC}
cuda_cflags = -fPIC -std=c++17 -O2 --offload-arch=mp_31 -DNDEBUG -I${TVM_FFI_PREFIX}/include -I${MUSA_HOME}/include -I${MUTLASS_INCLUDE}
ldflags = -shared -L${TVM_FFI_PREFIX}/lib -ltvm_ffi -L${MUSA_HOME}/lib -lmusa -lmusart

rule compile_cuda
  depfile = \$out.d
  deps = gcc
  command = \$mcc -MD -MF \$out.d \$cuda_cflags -c \$in -o \$out

rule link
  command = \$cxx \$in \$ldflags -o \$out

build ${OBJ}: compile_cuda ${SRC}
build ${SO}: link ${OBJ}
default ${SO}
EOF

ninja -C "${OUT_DIR}"
echo "${SO}"
