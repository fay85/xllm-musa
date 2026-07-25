#pragma once

// TileLang's current MUSA templates were authored against a newer toolkit
// than the MUSA 5.1 image used by xLLM. Keep the compatibility aliases local
// to AOT compilation instead of modifying the installed TileLang package.
#include <musa_bf16.h>
#include <musa_fp16.h>

#ifndef __musa_mul_bhf_bst4_vv
__device__ __forceinline__ _BFloat16_4 __musa_mul_bhf_bst4_vv(
    __half4 lhs, _Float4 rhs) {
  const _Float4 lhs_float = __builtin_convertvector(lhs.data, _Float4);
  return __builtin_convertvector(lhs_float * rhs, _BFloat16_4);
}
#endif

#if !defined(__has_builtin) || !__has_builtin(__musa_lma_wait)
__device__ __forceinline__ void __musa_lma_wait() { __musa_sqmma_wait(); }
#endif
