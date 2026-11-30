#include <musa51_tilelang_compat.h>
extern "C" __global__ void compat_smoke(__bf16* out, const __half4* lhs,
                                         const _Float4* rhs) {
  if (threadIdx.x == 0) {
    _BFloat16_4 value = __musa_mul_bhf_bst4_vv(lhs[0], rhs[0]);
    *reinterpret_cast<_BFloat16_4*>(out) = value;
    __musa_lma_wait();
  }
}
