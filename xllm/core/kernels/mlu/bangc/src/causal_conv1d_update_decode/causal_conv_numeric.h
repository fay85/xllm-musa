/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    https://github.com/xLLM-AI/xllm/blob/main/LICENSE
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#pragma once
#include <bang.h>

#include <cstdint>

namespace causal_conv_numeric {

// The runtime codes are shared with the standalone host wrappers.
enum class Dtype : int32_t {
  F32,
  F16,
  BF16,
  I8,
  U8,
  I16,
  I32,
  I64,
  U16,
  U32,
  U64,
  Bool
};

__mlu_func__ inline int32_t integer_width(Dtype type) {
  switch (type) {
    case Dtype::Bool:
      return 1;
    case Dtype::I8:
    case Dtype::U8:
      return 8;
    case Dtype::I16:
    case Dtype::U16:
      return 16;
    case Dtype::I32:
    case Dtype::U32:
      return 32;
    default:
      return 64;
  }
}

__mlu_func__ inline bool signed_type(Dtype type) {
  return type == Dtype::I8 || type == Dtype::I16 || type == Dtype::I32 ||
         type == Dtype::I64;
}

__mlu_func__ inline uint64_t read_integer(const void* ptr,
                                          Dtype type,
                                          int64_t idx) {
  switch (type) {
    case Dtype::Bool:
      return static_cast<const bool*>(ptr)[idx];
    case Dtype::I8:
      return static_cast<const int8_t*>(ptr)[idx];
    case Dtype::U8:
      return static_cast<const uint8_t*>(ptr)[idx];
    case Dtype::I16:
      return static_cast<const int16_t*>(ptr)[idx];
    case Dtype::U16:
      return static_cast<const uint16_t*>(ptr)[idx];
    case Dtype::I32:
      return static_cast<const int32_t*>(ptr)[idx];
    case Dtype::U32:
      return static_cast<const uint32_t*>(ptr)[idx];
    case Dtype::I64:
      return static_cast<const int64_t*>(ptr)[idx];
    default:
      return static_cast<const uint64_t*>(ptr)[idx];
  }
}

struct Wide {
  uint32_t lo;
  uint32_t hi;
};

__mlu_func__ inline bool wide_type(Dtype type) {
  return type == Dtype::I64 || type == Dtype::U64;
}

__mlu_func__ inline Wide read_wide(const void* ptr, Dtype type, int64_t idx) {
  if (wide_type(type)) {
    const auto* words = static_cast<const uint32_t*>(ptr) + 2 * idx;
    return {words[0], words[1]};
  }
  const uint32_t lo = static_cast<uint32_t>(read_integer(ptr, type, idx));
  return {lo, signed_type(type) && (lo >> 31) ? UINT32_MAX : 0u};
}

__mlu_func__ inline Wide negate_wide(Wide value) {
  value.lo = ~value.lo + 1u;
  value.hi = ~value.hi + (value.lo == 0);
  return value;
}

__mlu_func__ inline Wide mul_wide(Wide a, Wide b) {
  const uint32_t a0 = a.lo & 65535u;
  const uint32_t a1 = a.lo >> 16;
  const uint32_t b0 = b.lo & 65535u;
  const uint32_t b1 = b.lo >> 16;
  const uint32_t carry = a1 * b0 + ((a0 * b0) >> 16);
  const uint32_t upper =
      a1 * b1 + (carry >> 16) + (((carry & 65535u) + a0 * b1) >> 16);
  return {a.lo * b.lo, upper + a.hi * b.lo + a.lo * b.hi};
}

// Convert with round-to-nearest-even using only 32-bit scalar ALU results.
__mlu_func__ inline float wide_to_float(Wide value, bool signed_value) {
  const bool negative = signed_value && (value.hi >> 31);
  if (negative) {
    value = negate_wide(value);
  }
  if (!value.hi) {
    const float result = static_cast<float>(value.lo);
    return negative ? -result : result;
  }
  const int32_t shift = 40 - __builtin_clz(value.hi);
  uint32_t mantissa;
  bool guard;
  bool sticky;
  float scale;
  if (shift < 32) {
    const uint32_t midpoint = uint32_t{1} << (shift - 1);
    mantissa = (value.lo >> shift) | (value.hi << (32 - shift));
    guard = (value.lo & midpoint) != 0;
    sticky = (value.lo & (midpoint - 1)) != 0;
    scale = static_cast<float>(uint32_t{1} << shift);
  } else {
    const int32_t high_shift = shift - 32;
    mantissa = value.hi >> high_shift;
    if (high_shift == 0) {
      guard = (value.lo >> 31) != 0;
      sticky = (value.lo & 0x7fffffffu) != 0;
    } else {
      const uint32_t midpoint = uint32_t{1} << (high_shift - 1);
      guard = (value.hi & midpoint) != 0;
      sticky = value.lo != 0 || (value.hi & (midpoint - 1)) != 0;
    }
    scale = 0x1p32f * static_cast<float>(uint32_t{1} << high_shift);
  }
  const uint32_t rounded = mantissa + (guard && (sticky || (mantissa & 1u)));
  const float result = static_cast<float>(rounded) * scale;
  return negative ? -result : result;
}

__mlu_func__ inline void write_wide(void* ptr, int64_t idx, Wide value) {
  auto* words = static_cast<uint32_t*>(ptr) + 2 * idx;
  words[0] = value.lo;
  words[1] = value.hi;
}

__mlu_func__ inline Wide float_to_wide(float value, bool signed_value) {
  if (signed_value && value <= -0x1p63f) {
    return {0, uint32_t{1} << 31};
  }
  if (signed_value && value >= 0x1p63f) {
    return {UINT32_MAX, INT32_MAX};
  }
  if (!signed_value && value >= 0x1p64f) {
    return {UINT32_MAX, UINT32_MAX};
  }
  if (!signed_value && value <= 0.0f) {
    return {0, 0};
  }
  const bool negative = value < 0;
  const float magnitude = negative ? -value : value;
  const uint32_t high = static_cast<uint32_t>(magnitude * 0x1p-32f);
  const uint32_t low =
      static_cast<uint32_t>(magnitude - static_cast<float>(high) * 0x1p32f);
  const Wide result{low, high};
  return negative ? negate_wide(result) : result;
}

__mlu_func__ inline float read_float(const void* ptr, Dtype type, int64_t idx) {
  if (type == Dtype::F32) {
    return static_cast<const float*>(ptr)[idx];
  }
  if (type == Dtype::F16) {
    return static_cast<float>(static_cast<const half*>(ptr)[idx]);
  }
  if (type == Dtype::BF16) {
    return static_cast<float>(static_cast<const bfloat16_t*>(ptr)[idx]);
  }
  if (wide_type(type)) {
    return wide_to_float(read_wide(ptr, type, idx), signed_type(type));
  }
  const uint64_t value = read_integer(ptr, type, idx);
  return signed_type(type) ? static_cast<float>(static_cast<int32_t>(value))
                           : static_cast<float>(static_cast<uint32_t>(value));
}

__mlu_func__ inline void write_integer(void* ptr,
                                       Dtype type,
                                       int64_t idx,
                                       uint64_t bits) {
  switch (type) {
    case Dtype::Bool:
      static_cast<bool*>(ptr)[idx] = bits != 0;
      break;
    case Dtype::I8:
    case Dtype::U8:
      static_cast<uint8_t*>(ptr)[idx] = static_cast<uint8_t>(bits);
      break;
    case Dtype::I16:
    case Dtype::U16:
      static_cast<uint16_t*>(ptr)[idx] = static_cast<uint16_t>(bits);
      break;
    case Dtype::I32:
    case Dtype::U32:
      static_cast<uint32_t*>(ptr)[idx] = static_cast<uint32_t>(bits);
      break;
    default:
      static_cast<uint64_t*>(ptr)[idx] = bits;
      break;
  }
}

__mlu_func__ inline void write_float(void* ptr,
                                     Dtype type,
                                     int64_t idx,
                                     float value) {
  switch (type) {
    case Dtype::F32:
      static_cast<float*>(ptr)[idx] = value;
      break;
    case Dtype::F16:
      static_cast<half*>(ptr)[idx] = static_cast<half>(value);
      break;
    case Dtype::BF16:
      static_cast<bfloat16_t*>(ptr)[idx] = static_cast<bfloat16_t>(value);
      break;
    case Dtype::I32: {
      const int32_t result = value >= 0x1p31f    ? INT32_MAX
                             : value <= -0x1p31f ? INT32_MIN
                                                 : static_cast<int32_t>(value);
      static_cast<int32_t*>(ptr)[idx] = result;
      break;
    }
    case Dtype::U32: {
      const uint32_t result = value >= 0x1p32f ? UINT32_MAX
                              : value <= 0.0f  ? 0
                                               : static_cast<uint32_t>(value);
      static_cast<uint32_t*>(ptr)[idx] = result;
      break;
    }
    case Dtype::I64:
    case Dtype::U64:
      write_wide(ptr, idx, float_to_wide(value, type == Dtype::I64));
      break;
    default:
      write_integer(ptr, type, idx, static_cast<int64_t>(value));
      break;
  }
}

__mlu_func__ inline void copy_value(void* dst,
                                    Dtype dst_type,
                                    int64_t dst_idx,
                                    const void* src,
                                    Dtype src_type,
                                    int64_t src_idx) {
  if (dst_type >= Dtype::I8 && src_type >= Dtype::I8) {
    const Wide value = read_wide(src, src_type, src_idx);
    if (wide_type(dst_type)) {
      write_wide(dst, dst_idx, value);
    } else {
      write_integer(dst, dst_type, dst_idx, value.lo);
    }
  } else {
    write_float(dst, dst_type, dst_idx, read_float(src, src_type, src_idx));
  }
}

__mlu_func__ inline float rounded_float(float v, Dtype type) {
  if (type == Dtype::F16) {
    return static_cast<float>(static_cast<half>(v));
  }
  if (type == Dtype::BF16) {
    return static_cast<float>(static_cast<bfloat16_t>(v));
  }
  return v;
}

// The integer multiply wraps in the promoted Triton product dtype before
// conversion into the FP32 accumulator. Use unsigned arithmetic for wrapping.
__mlu_func__ inline float product(const void* a,
                                  Dtype at,
                                  int64_t ai,
                                  const void* b,
                                  Dtype bt,
                                  int64_t bi) {
  if (at >= Dtype::I8 && bt >= Dtype::I8) {
    const int32_t aw = integer_width(at);
    const int32_t bw = integer_width(bt);
    const int32_t width = aw > bw ? aw : bw;
    const bool sign = aw == bw ? signed_type(at) && signed_type(bt)
                               : signed_type(aw > bw ? at : bt);
    const Wide av = read_wide(a, at, ai);
    const Wide bv = read_wide(b, bt, bi);
    if (width == 64) {
      return wide_to_float(mul_wide(av, bv), sign);
    }
    uint32_t bits = av.lo * bv.lo;
    if (width < 32) {
      const uint32_t limit = uint32_t{1} << width;
      bits &= limit - 1;
      if (sign && (bits & (limit >> 1))) {
        bits |= ~(limit - 1);
      }
    }
    return sign ? static_cast<float>(static_cast<int32_t>(bits))
                : static_cast<float>(bits);
  }
  // Triton promotes mixed integer/BF16 products to FP32. Mixed integer/FP16
  // rounds both operands and the product in FP16.
  const Dtype common =
      at >= Dtype::I8 ? bt
                      : (bt >= Dtype::I8 ? at : (at == bt ? at : Dtype::F32));
  const Dtype kind = common == Dtype::BF16 ? Dtype::F32 : common;
  const float af = rounded_float(read_float(a, at, ai), kind);
  const float bf = rounded_float(read_float(b, bt, bi), kind);
  return rounded_float(af * bf, kind);
}

__mlu_func__ inline void silu(float* acc, float* scratch, int32_t channels) {
  __bang_mul_scalar(scratch, acc, -1.4426950408889634f, channels);
  __bang_pow2(scratch, scratch, channels);
  __bang_add_scalar(scratch, scratch, 1.0f, channels);
  __bang_recip(scratch, scratch, channels);
  __bang_mul(acc, acc, scratch, channels);
  __sync_compute();
}
}  // namespace causal_conv_numeric
