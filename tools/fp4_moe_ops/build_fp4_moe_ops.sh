#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="${FLASHINFER_OPS_PATH:-/workspace/mate_cached_ops}"
OUT_DIR="${OUT_ROOT}/fp4_moe_ops"
SRC="${SCRIPT_DIR}/fp4_moe_ops.mu"
OBJ="${OUT_DIR}/fp4_moe_ops.cuda.o"
MATE_ROOT="${MATE_ROOT:-/data/nfs_shared/jiaming.wang/test/workspace_ds/mate}"
MATE_CSRC="${MATE_CSRC:-${MATE_ROOT}/csrc}"
MATE_MOE_ORIG_SRC="${MATE_CSRC}/moe_gemm_asm.mu"
MATE_MOE_SRC="${OUT_DIR}/moe_gemm_asm.device_cache.mu"
MATE_MOE_OBJ="${OUT_DIR}/mate_moe_gemm_asm.cuda.o"
MATE_MUBIN_GEMM_DIR="${MATE_MUBIN_GEMM_DIR:-${MATE_CSRC}/mubin/mp31/gemm}"
MATE_MOE_DEVICE_CACHE_PATCH="${SCRIPT_DIR}/mate_moe_gemm_device_cache.patch"
SO="${OUT_DIR}/fp4_moe_ops.so"

MCC="${MCC:-/usr/local/musa/bin/mcc}"
CXX="${CXX:-c++}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
TVM_FFI_PREFIX="${TVM_FFI_PREFIX:-/usr/local/lib/python3.10/dist-packages/tvm_ffi}"
MUTLASS_INCLUDE="${MUTLASS_INCLUDE:-/usr/local/musa/tools/mutlass/include}"

mkdir -p "${OUT_DIR}"

cp -f "${MATE_MOE_ORIG_SRC}" "${MATE_MOE_SRC}"
if ! grep -q "struct KernelMapKey" "${MATE_MOE_SRC}"; then
  patch --forward --batch "${MATE_MOE_SRC}" < "${MATE_MOE_DEVICE_CACHE_PATCH}"
fi

cat > "${OUT_DIR}/build.ninja" <<EOF
ninja_required_version = 1.3
cxx = ${CXX}
mcc = ${MCC}
cuda_cflags = -fPIC -std=c++17 -O2 --offload-arch=mp_31 -DNDEBUG -I${TVM_FFI_PREFIX}/include -I${MUSA_HOME}/include -I${MUTLASS_INCLUDE} -I${MATE_CSRC}
cxx_cflags = -fPIC -std=c++17 -O2 -DNDEBUG -I${TVM_FFI_PREFIX}/include -I${MUSA_HOME}/include -I${MUTLASS_INCLUDE} -I${MATE_CSRC}
ldflags = -shared -L${TVM_FFI_PREFIX}/lib -ltvm_ffi -L${MUSA_HOME}/lib -lmusa -lmusart

rule compile_cuda
  depfile = \$out.d
  deps = gcc
  command = \$mcc -MD -MF \$out.d \$cuda_cflags -c \$in -o \$out

rule compile_cxx
  depfile = \$out.d
  deps = gcc
  command = \$cxx -MD -MF \$out.d \$cxx_cflags -c \$in -o \$out

rule link
  command = \$cxx \$in \$ldflags -o \$out

build ${OBJ}: compile_cuda ${SRC}
build ${MATE_MOE_OBJ}: compile_cuda ${MATE_MOE_SRC}
EOF

mubin_objs=()
for mubin_src in "${MATE_MUBIN_GEMM_DIR}"/*.cpp; do
  mubin_name="$(basename "${mubin_src}" .cpp)"
  mubin_obj="${OUT_DIR}/mubin_${mubin_name}.o"
  mubin_objs+=("${mubin_obj}")
  printf 'build %s: compile_cxx %s\n' "${mubin_obj}" "${mubin_src}" >> "${OUT_DIR}/build.ninja"
done

{
  printf 'build %s: link %s %s' "${SO}" "${OBJ}" "${MATE_MOE_OBJ}"
  for mubin_obj in "${mubin_objs[@]}"; do
    printf ' %s' "${mubin_obj}"
  done
  printf '\ndefault %s\n' "${SO}"
} >> "${OUT_DIR}/build.ninja"

ninja -C "${OUT_DIR}"
echo "${SO}"
