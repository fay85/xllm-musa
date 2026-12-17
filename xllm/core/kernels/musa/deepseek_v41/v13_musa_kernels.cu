#include <mutex>
#include <set>
#include <tuple>
#include <mutex>
#include <unordered_map>

#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <musa_bf16.h>
#include <filesystem>
#include <string>
#include <tuple>

#include <c10/core/DeviceGuard.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm::kernel::musa {
namespace {
// Wave 5L-1: Bit-exact 1-cycle BF16<->FP32 hardware intrinsics!
// Eliminates c10::BFloat16 30-instruction software emulation across all MUSA kernels.
__host__ __device__ __forceinline__ float w5l_to_f32(c10::BFloat16 b) {
#if defined(__MUSA_ARCH__)
  uint16_t raw;
  memcpy(&raw, &b, sizeof(raw));
  return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#else
  return static_cast<float>(b);
#endif
}
__host__ __device__ __forceinline__ float w5l_to_f32(c10::Float8_e4m3fn q) {
  return static_cast<float>(q);
}
__host__ __device__ __forceinline__ float w5l_to_f32(int32_t v) { return static_cast<float>(v); }
__host__ __device__ __forceinline__ float w5l_to_f32(int64_t v) { return static_cast<float>(v); }
__host__ __device__ __forceinline__ float w5l_to_f32(uint32_t v) { return static_cast<float>(v); }
__host__ __device__ __forceinline__ float w5l_to_f32(size_t v) { return static_cast<float>(v); }
__host__ __device__ __forceinline__ float w5l_to_f32(float v) { return v; }
__host__ __device__ __forceinline__ float w5l_to_f32(double v) { return static_cast<float>(v); }

__host__ __device__ __forceinline__ c10::BFloat16 w5l_to_bf16(float f) {
#if defined(__MUSA_ARCH__)
  __mt_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t raw;
  memcpy(&raw, &b, sizeof(raw));
  return c10::BFloat16(raw, c10::BFloat16::from_bits());
#else
  return static_cast<c10::BFloat16>(f);
#endif
}
__host__ __device__ __forceinline__ c10::BFloat16 w5l_to_bf16(double d) {
  return w5l_to_bf16(static_cast<float>(d));
}


inline musaStream_t current_musa_stream(const c10::Device& device) {
  return c10::musa::getCurrentMUSAStream(device.index()).stream();
}

inline int32_t v13_get_mp_count(const c10::Device& device) {
  int32_t dev = static_cast<int32_t>(device.index());
  if (dev < 0) {
    int cur = 0;
    if (musaGetDevice(&cur) == musaSuccess && cur >= 0) {
      dev = cur;
    } else {
      return 60;
    }
  }
  static thread_local int32_t cached_dev = -1;
  static thread_local int32_t cached_mps = 60;
  if (cached_dev != dev) {
    int mps = 60;
    if (musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev) ==
            musaSuccess &&
        mps > 0) {
      cached_mps = mps;
    }
    cached_dev = dev;
  }
  return cached_mps;
}

inline void check_musa_kernel_launch(const char* operation) {
  const musaError_t status = musaGetLastError();
  CHECK(status == musaSuccess)
      << operation << " failed: " << musaGetErrorString(status);
}

template <typename index_t>
__global__ void v13_gather_cache_vec4_kernel(
    const uint4* __restrict__ cache,
    const index_t* __restrict__ block_table,
    uint4* __restrict__ output,
    int64_t sequence_index,
    int64_t gather_len,
    int64_t vec_width,
    int64_t block_size,
    int64_t num_blocks,
    int64_t max_blocks_per_seq) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= gather_len) {
    return;
  }
  const int64_t table_idx = row / block_size;
  const int64_t block_offset = row % block_size;
  if (table_idx >= max_blocks_per_seq) {
    return;
  }
  const int64_t block_id = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_seq + table_idx]);
  int64_t flat = block_id * block_size + block_offset;
  if ((flat < 0 || flat >= num_blocks * block_size) && block_id > 0) {
    flat = (block_id - 1) * block_size + block_offset;
  }
  uint4* dst = output + row * vec_width;
  const int64_t col = static_cast<int64_t>(threadIdx.x);
  if (col < vec_width) {
    if (flat < 0 || flat >= num_blocks * block_size) {
      dst[col] = make_uint4(0u, 0u, 0u, 0u);
    } else {
      dst[col] = cache[flat * vec_width + col];
    }
  }
}

__global__ void v13_mhc_reduce_meta_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ square_sum,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int64_t rows,
    int64_t splits,
    float hidden_width,
    float norm_eps,
    int64_t sinkhorn_iters,
    float sinkhorn_eps) {
  __shared__ float smem[8][25];
  __shared__ float smix[24];
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  float acc = 0.0f;
  if (lane < 24) {
    for (int64_t sp = warp; sp < splits; sp += 8) {
      acc += partial[(sp * rows + token) * 24 + lane];
    }
    smem[warp][lane] = acc;
  } else if (lane == 24) {
    for (int64_t sp = warp; sp < splits; sp += 8) {
      acc += square_sum[sp * rows + token];
    }
    smem[warp][24] = acc;
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }

  float total = 0.0f;
  if (lane <= 24) {
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      total += smem[w][lane];
    }
  }
  const float sq = __shfl_sync(0xffffffffu, total, 24, 32);
  const float inv = rsqrtf(sq / hidden_width + norm_eps);
  if (lane < 24) {
    smix[lane] = total * inv;
  }
  __syncwarp();

  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = smix[lane] * scale[0] + base[lane];
    const float post_value = smix[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + sinkhorn_eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, smix[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(smix[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + sinkhorn_eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + sinkhorn_eps);
  }
  for (int64_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + sinkhorn_eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__device__ __forceinline__ c10::BFloat16 v13_qdq_group32(float value) {
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  const float scale = ldexpf(1.0f, exponent);
  const c10::Float8_e4m3fn quantized =
      scaled_fp8_conversion<false, c10::Float8_e4m3fn>(value, scale);
  return w5l_to_bf16(w5l_to_f32(quantized) * scale);
}

__global__ void v13_shared_swiglu_qdq_split_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    c10::BFloat16* __restrict__ output,
    int64_t rows,
    int64_t width,
    float limit) {
  const int64_t groups_per_row = width / 32;
  const int64_t total_groups = rows * groups_per_row;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (group >= total_groups) {
    return;
  }
  const int64_t row = group / groups_per_row;
  const int64_t col = (group % groups_per_row) * 32 + threadIdx.x;
  const int64_t in_base = row * (width * 2);
  float g = w5l_to_f32(gate_up[in_base + col]);
  float u = w5l_to_f32(gate_up[in_base + width + col]);
  g = g > limit ? limit : g;
  u = u < -limit ? -limit : u;
  u = u > limit ? limit : u;
  const c10::BFloat16 act =
      w5l_to_bf16(g / (1.0f + expf(-g)) * u);
  output[row * width + col] = v13_qdq_group32(w5l_to_f32(act));
}

__global__ void v13_rmsnorm_split2_kernel(
    const c10::BFloat16* __restrict__ qkv_a,
    const c10::BFloat16* __restrict__ w_q,
    const c10::BFloat16* __restrict__ w_kv,
    c10::BFloat16* __restrict__ out_q,
    c10::BFloat16* __restrict__ out_kv,
    int64_t q_dim,
    int64_t kv_dim,
    float eps) {
  __shared__ float warp_sums[8];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t branch = static_cast<int32_t>(blockIdx.y);
  const int64_t total_dim = q_dim + kv_dim;
  const int64_t dim = (branch == 0) ? q_dim : kv_dim;
  const c10::BFloat16* src = qkv_a + row * total_dim + ((branch == 0) ? 0 : q_dim);
  const c10::BFloat16* w = (branch == 0) ? w_q : w_kv;
  c10::BFloat16* dst = (branch == 0) ? (out_q + row * q_dim) : (out_kv + row * kv_dim);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  float sq = 0.0f;
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const float v = w5l_to_f32(src[c]);
    sq += v * v;
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
  }
  if (lane == 0) {
    warp_sums[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = 4; delta > 0; delta /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, delta);
    }
    if (lane == 0) {
      warp_sums[0] = rsqrtf(s / w5l_to_f32(dim) + eps);
    }
  }
  __syncthreads();
  const float inv = warp_sums[0];
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const float v = w5l_to_f32(src[c]);
    dst[c] = w5l_to_bf16(v * inv * w5l_to_f32(w[c]));
  }
}


template <typename index_t, typename vis_t>
__global__ void v13_gather_cache_visible_vec4_kernel(
    const uint4* __restrict__ cache,
    const index_t* __restrict__ block_table,
    const vis_t* __restrict__ visible_ptr,
    uint4* __restrict__ out,
    int64_t capacity,
    int64_t vec_width,
    int64_t block_size,
    int64_t num_blocks,
    int64_t max_blocks_per_seq) {
  const int64_t pos = static_cast<int64_t>(blockIdx.x);
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  if (pos >= capacity || tid >= vec_width) return;
  const int64_t vis = static_cast<int64_t>(visible_ptr[0]);
  if (pos >= vis) {
    out[pos * vec_width + tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t block_idx = pos / block_size;
  const int64_t block_off = pos % block_size;
  if (block_idx >= max_blocks_per_seq) {
    out[pos * vec_width + tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t phys_block = static_cast<int64_t>(block_table[block_idx]);
  if (phys_block < 0 || phys_block >= num_blocks) {
    out[pos * vec_width + tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t cache_row = phys_block * block_size + block_off;
  out[pos * vec_width + tid] = cache[cache_row * vec_width + tid];
}

__global__ void v13_mhc_bf16_rms_meta_kernel(
    const uint4* __restrict__ residual_vec,
    const c10::BFloat16* __restrict__ raw_mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int64_t vec_cols,
    float hidden_width,
    float norm_eps,
    int64_t sinkhorn_iters,
    float sinkhorn_eps) {
  __shared__ float warp_sq[8];
  __shared__ float smix[24];
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const uint4* row_vec = residual_vec + token * vec_cols;
  float sq = 0.0f;
  for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
    const uint4 v = row_vec[c];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t bits = static_cast<uint32_t>(h[k]) << 16;
      const float fv = __uint_as_float(bits);
      sq += fv * fv;
    }
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
  }
  if (lane == 0) {
    warp_sq[warp] = sq;
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }

  float total_sq = (lane < 8) ? warp_sq[lane] : 0.0f;
#pragma unroll
  for (int32_t delta = 4; delta > 0; delta /= 2) {
    total_sq += __shfl_xor_sync(0xffffffffu, total_sq, delta);
  }
  const float inv = rsqrtf(total_sq / hidden_width + norm_eps);
  if (lane < 24) {
    smix[lane] = w5l_to_f32(raw_mixes[token * 24 + lane]) * inv;
  }
  __syncwarp();

  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = smix[lane] * scale[0] + base[lane];
    const float post_value = smix[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + sinkhorn_eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, smix[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(smix[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + sinkhorn_eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + sinkhorn_eps);
  }
  for (int64_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + sinkhorn_eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__global__ void v13_engram_map_kernel(
    const int64_t* __restrict__ ids,
    const int64_t* __restrict__ token_map,
    int64_t* __restrict__ mapped,
    bool* __restrict__ active,
    int64_t n,
    int64_t map_size) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t tok = ids[i];
  const bool dead = (tok == 129264LL);
  active[i] = !dead;
  if (dead) {
    mapped[i] = -1LL;
  } else {
    const int64_t clamped = tok < 0 ? 0 : (tok >= map_size ? map_size - 1 : tok);
    mapped[i] = token_map[clamped];
  }
}

__global__ void v13_engram_hash_kernel(
    const int64_t* __restrict__ pos,
    const int64_t* __restrict__ mapped,
    const int64_t* __restrict__ swa_table,
    const int32_t* __restrict__ history,
    const int64_t* __restrict__ token_map,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ lookback,
    int32_t* __restrict__ output,
    int64_t n,
    int64_t map_size,
    int64_t table_size,
    int64_t history_size,
    int64_t lookback_depth,
    int64_t pad_id,
    int64_t block_size,
    int64_t start_position) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t p = pos[i];
  bool blocked = false;
  int64_t rolling0 = 0;
  int64_t rolling1 = 0;
  int32_t* out_row = output + i * 48;
  for (int shift = 0; shift < 4; ++shift) {
    const int64_t prev_p = p - shift;
    int64_t src = -1LL;
    if (prev_p >= start_position) {
      int64_t idx = i - shift;
      if (idx < 0) idx = 0;
      if (idx >= n) idx = n - 1;
      src = mapped[idx];
    } else {
      bool from_lb = false;
      if (lookback != nullptr && lookback_depth > 0) {
        const int64_t col = start_position - 1 - prev_p;
        if (col >= 0 && col < lookback_depth) {
          const int64_t lt = lookback[col];
          if (lt >= 0) {
            from_lb = true;
            if (lt == 129264LL) {
              src = -1LL;
            } else {
              const int64_t cl = lt >= map_size ? map_size - 1 : lt;
              src = token_map[cl];
            }
          }
        }
      }
      if (!from_lb) {
        const int64_t pp = prev_p < 0 ? 0 : prev_p;
        const int64_t col = (pp / block_size) % table_size;
        const int64_t blk = swa_table[col];
        const int64_t slot = blk * block_size + (pp % block_size);
        if (slot >= 0) {
          const int64_t hs = slot < history_size ? slot : history_size - 1;
          src = static_cast<int64_t>(history[hs]);
        } else {
          src = -1LL;
        }
      }
    }
    if (prev_p < 0 || src == -1LL) {
      blocked = true;
    }
    const int64_t val = blocked ? pad_id : src;
    rolling0 ^= (val * multipliers[shift]);
    rolling1 ^= (val * multipliers[4 + shift]);
    if (shift > 0) {
      const int base_h = (shift - 1) * 8;
      for (int h = 0; h < 8; ++h) {
        const int64_t pr0 = primes[base_h + h];
        int64_t r0 = rolling0 % pr0;
        if (r0 < 0) r0 += pr0;
        out_row[base_h + h] = static_cast<int32_t>(r0 + offsets[base_h + h]);

        const int64_t pr1 = primes[24 + base_h + h];
        int64_t r1 = rolling1 % pr1;
        if (r1 < 0) r1 += pr1;
        out_row[24 + base_h + h] = static_cast<int32_t>(r1 + offsets[24 + base_h + h]);
      }
    }
  }
}

__global__ void v13_engram_write_history_kernel(
    const int64_t* __restrict__ pos,
    const int64_t* __restrict__ mapped,
    const int64_t* __restrict__ swa_table,
    int32_t* __restrict__ history,
    int64_t n,
    int64_t start_i,
    int64_t table_size,
    int64_t history_size,
    int64_t block_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t i = start_i + idx;
  if (i >= n) return;
  const int64_t p = pos[i];
  if (p < 0) return;
  const int64_t col = (p / block_size) % table_size;
  const int64_t blk = swa_table[col];
  const int64_t slot = blk * block_size + (p % block_size);
  if (slot >= 0 && slot < history_size) {
    history[slot] = static_cast<int32_t>(mapped[i]);
  }
}

}  // namespace

torch::Tensor v13_gather_cache_vec4(const torch::Tensor& cache,
                                    const torch::Tensor& block_table,
                                    int64_t sequence_index,
                                    int64_t kv_len) {
  if (cache.defined() && block_table.defined() &&
      cache.device().type() == torch::kPrivateUse1 &&
      cache.scalar_type() == torch::kBFloat16 &&
      cache.dim() >= 3 && cache.is_contiguous() &&
      block_table.dim() == 2 && block_table.is_contiguous() &&
      kv_len > 0 && sequence_index >= 0 && sequence_index < block_table.size(0)) {
    const int64_t num_blocks = cache.size(0);
    const int64_t block_size = cache.size(1);
    const int64_t max_blocks_per_seq = block_table.size(1);
    const int64_t gather_len = std::min<int64_t>(kv_len, max_blocks_per_seq * block_size);
    const int64_t row_width = cache.numel() / (num_blocks * block_size);
    if (gather_len > 0 && (row_width & 7) == 0 && (row_width >> 3) <= 256) {
      torch::DeviceGuard guard(cache.device());
      torch::Tensor out = torch::empty({gather_len, row_width}, cache.options());
      const uintptr_t cp = reinterpret_cast<uintptr_t>(cache.data_ptr());
      const uintptr_t op = reinterpret_cast<uintptr_t>(out.data_ptr());
      if (((cp | op) & 15u) == 0u) {
        const int64_t vec_width = row_width >> 3;
        const uint32_t threads = static_cast<uint32_t>(std::max<int64_t>(vec_width, 32));
        const musaStream_t stream = current_musa_stream(cache.device());
        if (block_table.scalar_type() == torch::kInt32) {
          v13_gather_cache_vec4_kernel<int32_t>
              <<<static_cast<uint32_t>(gather_len), threads, 0, stream>>>(
                  reinterpret_cast<const uint4*>(cache.data_ptr()),
                  block_table.data_ptr<int32_t>(),
                  reinterpret_cast<uint4*>(out.data_ptr()),
                  sequence_index, gather_len, vec_width, block_size,
                  num_blocks, max_blocks_per_seq);
          check_musa_kernel_launch("v13_gather_cache_vec4_i32");
          return out;
        } else if (block_table.scalar_type() == torch::kInt64) {
          v13_gather_cache_vec4_kernel<int64_t>
              <<<static_cast<uint32_t>(gather_len), threads, 0, stream>>>(
                  reinterpret_cast<const uint4*>(cache.data_ptr()),
                  block_table.data_ptr<int64_t>(),
                  reinterpret_cast<uint4*>(out.data_ptr()),
                  sequence_index, gather_len, vec_width, block_size,
                  num_blocks, max_blocks_per_seq);
          check_musa_kernel_launch("v13_gather_cache_vec4_i64");
          return out;
        }
      }
    }
  }
  return deepseek_v4_gather_cache(
      cache, block_table, sequence_index, kv_len, std::nullopt);
}


torch::Tensor v13_gather_cache_visible_vec4(const torch::Tensor& cache,
                                            const torch::Tensor& block_table,
                                            const torch::Tensor& visible,
                                            int64_t capacity) {
  CHECK(cache.defined() && block_table.defined() && visible.defined());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK(cache.is_contiguous() && block_table.is_contiguous() && visible.is_contiguous());
  const int64_t num_blocks = cache.size(0);
  const int64_t block_size = cache.size(1);
  const int64_t row_width = cache.size(2);
  const int64_t max_blocks_per_seq = block_table.size(1);
  torch::DeviceGuard guard(cache.device());
  torch::Tensor out = torch::empty({capacity, row_width}, cache.options());
  if (capacity == 0) return out;
  CHECK((row_width & 7) == 0);
  const int64_t vec_width = row_width >> 3;
  CHECK_LE(vec_width, 256);
  const uint32_t threads = static_cast<uint32_t>(std::max<int64_t>(vec_width, 32));
  const musaStream_t stream = current_musa_stream(cache.device());
  auto launch = [&](auto idx_tag, auto vis_tag) {
    using idx_t = decltype(idx_tag);
    using vis_t = decltype(vis_tag);
    v13_gather_cache_visible_vec4_kernel<idx_t, vis_t>
        <<<static_cast<uint32_t>(capacity), threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(cache.data_ptr()),
            block_table.data_ptr<idx_t>(),
            visible.data_ptr<vis_t>(),
            reinterpret_cast<uint4*>(out.data_ptr()),
            capacity, vec_width, block_size, num_blocks, max_blocks_per_seq);
    check_musa_kernel_launch("v13_gather_cache_visible_vec4");
  };
  if (block_table.scalar_type() == torch::kInt32) {
    if (visible.scalar_type() == torch::kInt32) launch(int32_t{}, int32_t{});
    else launch(int32_t{}, int64_t{});
  } else {
    if (visible.scalar_type() == torch::kInt32) launch(int64_t{}, int32_t{});
    else launch(int64_t{}, int64_t{});
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const std::string& library_directory,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps) {
  CHECK(residual_flat.defined() && fn.defined() && hc_scale.defined() && hc_base.defined());
  CHECK(residual_flat.device().type() == torch::kPrivateUse1);
  CHECK_EQ(residual_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(fn.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_base.scalar_type(), torch::kFloat32);
  CHECK_EQ(residual_flat.dim(), 2);
  CHECK_EQ(fn.dim(), 2);
  CHECK_EQ(fn.size(0), 24);
  CHECK_EQ(fn.size(1), residual_flat.size(1));
  CHECK(residual_flat.is_contiguous() && fn.is_contiguous());
  CHECK(hc_scale.is_contiguous() && hc_base.is_contiguous());
  const int64_t rows = residual_flat.size(0);
  CHECK_GT(rows, 0);
  CHECK_LE(rows, 4096);
  torch::DeviceGuard guard(residual_flat.device());
  static const int64_t prefill_splits = []() -> int64_t {
    const char* env = std::getenv("XLLM_DSV41_MHC_PREFILL_SPLITS");
    if (env != nullptr && env[0] != '\0') {
      const int64_t v = std::atoll(env);
      if (v >= 1 && v <= 32) return v;
    }
    return 4;
  }();
  const int64_t splits =
      rows <= 64 ? 32 : (rows >= 1024 ? prefill_splits : 16);
  const std::filesystem::path library =
      std::filesystem::path(library_directory) /
      (rows <= 32 ? "libdeepseek_v41_mhc_m32.so" : "libdeepseek_v41_mhc_m64.so");
  const ffi::Function run =
      get_function_from_file(library.string(), "tf32_hc_prenorm_gemm");
  const auto f32_opts = residual_flat.options().dtype(torch::kFloat32);
  const torch::Tensor partial = torch::empty({splits, rows, 24}, f32_opts);
  const torch::Tensor square_sum = torch::empty({splits, rows}, f32_opts);
  {
    TvmffiStreamGuard stream_guard(residual_flat.device());
    run(to_ffi_tensor(residual_flat),
        to_ffi_tensor(fn),
        to_ffi_tensor(partial),
        to_ffi_tensor(square_sum),
        splits);
  }
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows),
                               256,
                               0,
                               current_musa_stream(residual_flat.device())>>>(
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows,
      splits,
      w5l_to_f32(residual_flat.size(1)),
      w5l_to_f32(norm_eps),
      sinkhorn_iters,
      w5l_to_f32(sinkhorn_eps));
  check_musa_kernel_launch("v13_mhc_reduce_meta");
  return {std::move(pre), std::move(post), std::move(comb)};
}

torch::Tensor v13_shared_swiglu_qdq_split(const torch::Tensor& gate_up,
                                          double limit) {
  CHECK(gate_up.defined() && gate_up.is_contiguous());
  CHECK_EQ(gate_up.device().type(), torch::kPrivateUse1);
  CHECK_EQ(gate_up.scalar_type(), torch::kBFloat16);
  CHECK_EQ(gate_up.dim(), 2);
  CHECK_EQ(gate_up.size(1) % 64, 0);
  const int64_t rows = gate_up.size(0);
  const int64_t width = gate_up.size(1) / 2;
  torch::DeviceGuard guard(gate_up.device());
  torch::Tensor out = torch::empty({rows, width}, gate_up.options());
  const int64_t total_groups = rows * (width / 32);
  if (total_groups > 0) {
    const dim3 block(32, 4, 1);
    const dim3 grid(static_cast<uint32_t>((total_groups + 3) / 4), 1, 1);
    v13_shared_swiglu_qdq_split_kernel<<<grid, block, 0, current_musa_stream(gate_up.device())>>>(
        gate_up.data_ptr<c10::BFloat16>(),
        out.data_ptr<c10::BFloat16>(),
        rows,
        width,
        w5l_to_f32(limit));
    check_musa_kernel_launch("v13_shared_swiglu_qdq_split");
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    int64_t q_dim,
    double eps) {
  CHECK(qkv_a.defined() && w_q.defined() && w_kv.defined());
  CHECK(qkv_a.is_contiguous() && w_q.is_contiguous() && w_kv.is_contiguous());
  CHECK_EQ(qkv_a.device().type(), torch::kPrivateUse1);
  CHECK_EQ(qkv_a.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w_q.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(qkv_a.dim(), 2);
  const int64_t rows = qkv_a.size(0);
  const int64_t kv_dim = qkv_a.size(1) - q_dim;
  CHECK_GT(q_dim, 0);
  CHECK_GT(kv_dim, 0);
  CHECK_EQ(w_q.numel(), q_dim);
  CHECK_EQ(w_kv.numel(), kv_dim);
  torch::DeviceGuard guard(qkv_a.device());
  torch::Tensor out_q = torch::empty({rows, q_dim}, qkv_a.options());
  torch::Tensor out_kv = torch::empty({rows, kv_dim}, qkv_a.options());
  if (rows > 0) {
    const dim3 grid(static_cast<uint32_t>(rows), 2, 1);
    v13_rmsnorm_split2_kernel<<<grid, 256, 0, current_musa_stream(qkv_a.device())>>>(
        qkv_a.data_ptr<c10::BFloat16>(),
        w_q.data_ptr<c10::BFloat16>(),
        w_kv.data_ptr<c10::BFloat16>(),
        out_q.data_ptr<c10::BFloat16>(),
        out_kv.data_ptr<c10::BFloat16>(),
        q_dim,
        kv_dim,
        w5l_to_f32(eps));
    check_musa_kernel_launch("v13_rmsnorm_split2");
  }
  return {std::move(out_q), std::move(out_kv)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_bf16_rms_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& raw_mixes_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps) {
  CHECK(residual_flat.defined() && raw_mixes_bf16.defined());
  CHECK_EQ(residual_flat.dim(), 2);
  CHECK_EQ(residual_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(residual_flat.size(1) % 8, 0);
  CHECK_EQ(raw_mixes_bf16.dim(), 2);
  CHECK_EQ(raw_mixes_bf16.size(0), residual_flat.size(0));
  CHECK_EQ(raw_mixes_bf16.size(1), 24);
  CHECK_EQ(raw_mixes_bf16.scalar_type(), torch::kBFloat16);
  torch::DeviceGuard guard(residual_flat.device());
  const torch::Tensor flat_c = residual_flat.contiguous();
  const torch::Tensor raw_c = raw_mixes_bf16.contiguous();
  const int64_t rows = flat_c.size(0);
  const auto f32_opts = flat_c.options().dtype(torch::kFloat32);
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  if (rows > 0) {
    v13_mhc_bf16_rms_meta_kernel<<<static_cast<uint32_t>(rows),
                                   256,
                                   0,
                                   current_musa_stream(flat_c.device())>>>(
        reinterpret_cast<const uint4*>(flat_c.data_ptr<c10::BFloat16>()),
        raw_c.data_ptr<c10::BFloat16>(),
        hc_scale.contiguous().data_ptr<float>(),
        hc_base.contiguous().data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        flat_c.size(1) / 8,
        w5l_to_f32(flat_c.size(1)),
        w5l_to_f32(norm_eps),
        sinkhorn_iters,
        w5l_to_f32(sinkhorn_eps));
    check_musa_kernel_launch("v13_mhc_bf16_rms_meta");
  }
  return {std::move(pre), std::move(post), std::move(comb)};
}

std::pair<torch::Tensor, torch::Tensor> v13_paged_engram_hash(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback) {
  CHECK(ids.defined() && positions.defined() && table.defined() && history.defined());
  CHECK_EQ(ids.dim(), 1);
  CHECK_EQ(positions.sizes(), ids.sizes());
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_EQ(multipliers.sizes(), torch::IntArrayRef({2, 4}));
  CHECK_EQ(primes.sizes(), torch::IntArrayRef({2, 3, 8}));
  CHECK_EQ(offsets.sizes(), torch::IntArrayRef({2, 24}));
  torch::DeviceGuard guard(ids.device());
  const int64_t n = ids.numel();
  torch::Tensor output =
      torch::empty({n, 2, 24}, ids.options().dtype(torch::kInt32));
  torch::Tensor active =
      torch::empty({n}, ids.options().dtype(torch::kBool));
  if (n == 0) {
    return {std::move(output), std::move(active)};
  }
  const torch::Tensor ids_i64 = ids.to(torch::kInt64).contiguous();
  const torch::Tensor pos_i64 = positions.to(torch::kInt64).contiguous();
  const torch::Tensor tbl_i64 = table.select(0, 0).to(torch::kInt64).contiguous();
  torch::Tensor lb_i64;
  const int64_t* lb_ptr = nullptr;
  int64_t lb_depth = 0;
  if (lookback.has_value()) {
    lb_i64 = lookback->select(0, 0).to(torch::kInt64).contiguous();
    lb_ptr = lb_i64.data_ptr<int64_t>();
    lb_depth = lb_i64.numel();
  }
  torch::Tensor mapped = torch::empty({n}, ids_i64.options());
  const auto stream = current_musa_stream(ids.device());
  const uint32_t block_sz = 256;
  const uint32_t grid_n = static_cast<uint32_t>((n + block_sz - 1) / block_sz);
  v13_engram_map_kernel<<<grid_n, block_sz, 0, stream>>>(
      ids_i64.data_ptr<int64_t>(),
      token_map.contiguous().data_ptr<int64_t>(),
      mapped.data_ptr<int64_t>(),
      active.data_ptr<bool>(),
      n,
      token_map.numel());
  v13_engram_hash_kernel<<<grid_n, block_sz, 0, stream>>>(
      pos_i64.data_ptr<int64_t>(),
      mapped.data_ptr<int64_t>(),
      tbl_i64.data_ptr<int64_t>(),
      history.data_ptr<int32_t>(),
      token_map.contiguous().data_ptr<int64_t>(),
      multipliers.contiguous().data_ptr<int64_t>(),
      primes.contiguous().data_ptr<int64_t>(),
      offsets.contiguous().data_ptr<int64_t>(),
      lb_ptr,
      output.data_ptr<int32_t>(),
      n,
      token_map.numel(),
      tbl_i64.numel(),
      history.numel(),
      lb_depth,
      pad_id,
      block_size,
      start);
  const int64_t ring_cap = tbl_i64.numel() * block_size;
  const int64_t start_i = n > ring_cap ? (n - ring_cap) : 0;
  const int64_t write_n = n - start_i;
  if (write_n > 0) {
    const uint32_t grid_w =
        static_cast<uint32_t>((write_n + block_sz - 1) / block_sz);
    v13_engram_write_history_kernel<<<grid_w, block_sz, 0, stream>>>(
        pos_i64.data_ptr<int64_t>(),
        mapped.data_ptr<int64_t>(),
        tbl_i64.data_ptr<int64_t>(),
        history.data_ptr<int32_t>(),
        n,
        start_i,
        tbl_i64.numel(),
        history.numel(),
        block_size);
  }
  check_musa_kernel_launch("v13_paged_engram_hash");
  return {std::move(output), std::move(active)};
}

namespace {

__device__ __forceinline__ float v13_pow2_scale128(float maximum) {
  const float raw = fmaxf(maximum, 1.0e-10f) * (1.0f / 448.0f);
  const int32_t bits = __float_as_int(raw);
  return __int_as_float((bits + 0x7FFFFF) & -0x800000);
}

__device__ __forceinline__ float v13_warp_block32_qdq(float value) {
  constexpr uint32_t kFullWarp = 0xffffffffu;
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, delta));
  }
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  const float scale = ldexpf(1.0f, exponent);
  const torch::Float8_e4m3fn quantized =
      scaled_fp8_conversion<false, torch::Float8_e4m3fn>(value, scale);
  return w5l_to_f32(
      w5l_to_bf16(w5l_to_f32(quantized) * scale));
}

template <typename Position, bool DoBlock32Qdq>
__global__ void __launch_bounds__(256) v13_out_rope_transpose_quant128_kernel(
    const torch::BFloat16* __restrict__ attention,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    c10::Float8_e4m3fn* __restrict__ q_fp8,
    float* __restrict__ q_scale,
    int64_t n_tokens,
    int64_t table_rows) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kRotary = 64;
  constexpr uint32_t kFullWarp = 0xffffffffu;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t token = row >> 6;
  const int32_t head = static_cast<int32_t>(row & 63);
  const int32_t group = head >> 3;
  const int32_t local_head = head & 7;

  int64_t position = static_cast<int64_t>(positions[token]);
  if (position < 0) position = 0;
  if (position >= table_rows) position = table_rows - 1;
  const float* values = table + position * kRotary;
  const torch::BFloat16* input_row = attention + row * kHidden;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Pass 0: columns 0..255 (no inverse RoPE)
  const int32_t c0 = tid;
  float v0 = w5l_to_f32(input_row[c0]);
  if constexpr (DoBlock32Qdq) {
    v0 = v13_warp_block32_qdq(v0);
  }
  float wmax0 = fabsf(v0);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    wmax0 = fmaxf(wmax0, __shfl_xor_sync(kFullWarp, wmax0, delta));
  }

  // Pass 1: columns 256..511 (inverse RoPE on 448..511)
  const int32_t c1 = tid + 256;
  float v1 = w5l_to_f32(input_row[c1]);
  if (c1 >= kHidden - kRotary) {
    const float neighbor = __shfl_xor_sync(kFullWarp, v1, 1);
    const bool odd = (lane & 1) != 0;
    float rotated_even = 0.0f;
    float rotated_odd = 0.0f;
    if (!odd) {
      const int32_t pair = (c1 - (kHidden - kRotary)) >> 1;
      const float x = v1;
      const float y = neighbor;
      const float c = values[pair];
      const float s = -values[(kRotary >> 1) + pair];
      const auto even_value = w5l_to_bf16(x * c - y * s);
      const auto odd_value = w5l_to_bf16(y * c + x * s);
      rotated_even = w5l_to_f32(even_value);
      rotated_odd = w5l_to_f32(odd_value);
    }
    const float odd_from_even = __shfl_xor_sync(kFullWarp, rotated_odd, 1);
    v1 = odd ? odd_from_even : rotated_even;
  }
  if constexpr (DoBlock32Qdq) {
    v1 = v13_warp_block32_qdq(v1);
  }
  float wmax1 = fabsf(v1);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    wmax1 = fmaxf(wmax1, __shfl_xor_sync(kFullWarp, wmax1, delta));
  }

  __shared__ float s_wmax[16];
  if (lane == 0) {
    s_wmax[warp] = wmax0;
    s_wmax[8 + warp] = wmax1;
  }
  __syncthreads();

  const int32_t kb0 = warp >> 2;  // 0 for warps 0..3, 1 for warps 4..7
  const int32_t base_w = kb0 * 4;
  const float m0 = fmaxf(fmaxf(s_wmax[base_w], s_wmax[base_w + 1]),
                         fmaxf(s_wmax[base_w + 2], s_wmax[base_w + 3]));
  const float m1 = fmaxf(fmaxf(s_wmax[8 + base_w], s_wmax[8 + base_w + 1]),
                         fmaxf(s_wmax[8 + base_w + 2], s_wmax[8 + base_w + 3]));
  const float s0 = v13_pow2_scale128(m0);
  const float s1 = v13_pow2_scale128(m1);
  const float inv_s0 = 1.0f / s0;
  const float inv_s1 = 1.0f / s1;

  const int64_t dst_row = static_cast<int64_t>(group) * n_tokens + token;
  const int64_t dst_base = dst_row * 4096 + static_cast<int64_t>(local_head) * 512;
  q_fp8[dst_base + c0] =
      c10::Float8_e4m3fn(fminf(448.0f, fmaxf(-448.0f, v0 * inv_s0)));
  q_fp8[dst_base + c1] =
      c10::Float8_e4m3fn(fminf(448.0f, fmaxf(-448.0f, v1 * inv_s1)));

  if (lane == 0 && (warp & 3) == 0) {
    const int64_t sc_base = dst_row * 32 + static_cast<int64_t>(local_head) * 4;
    q_scale[sc_base + kb0] = s0;
    q_scale[sc_base + 2 + kb0] = s1;
  }
}

__global__ void __launch_bounds__(256) v13_transpose_quant128_kernel(
    const torch::BFloat16* __restrict__ low_grouped,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t n_tokens) {
  // low_grouped: [8, N, 1024] BF16 -> out_fp8: [N, 8192] FP8, out_scale: [N, 64] FP32
  // 1 block per (group, token); 8 warps = 8 blocks of 128 elements (1024 total).
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  const int64_t group = idx / n_tokens;
  const int64_t token = idx - group * n_tokens;
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  const int64_t src_off = idx * 1024 + warp * 128 + lane * 4;
  const uint2 raw = *reinterpret_cast<const uint2*>(low_grouped + src_off);
  const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&raw);
  float vals[4];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = w5l_to_f32(b[i]);
    local_max = fmaxf(local_max, fabsf(vals[i]));
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(kFullWarp, local_max, delta));
  }
  const float scale = v13_pow2_scale128(local_max);
  const float inv_scale = 1.0f / scale;
  uint32_t packed = 0u;
  c10::Float8_e4m3fn* q = reinterpret_cast<c10::Float8_e4m3fn*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q[i] = c10::Float8_e4m3fn(fminf(448.0f, fmaxf(-448.0f, vals[i] * inv_scale)));
  }
  const int64_t dst_off =
      token * 8192 + group * 1024 + warp * 128 + lane * 4;
  *reinterpret_cast<uint32_t*>(out_fp8 + dst_off) = packed;
  if (lane == 0) {
    out_scale[token * 64 + group * 8 + warp] = scale;
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> v13_out_rope_transpose_quant128_fp8(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    bool do_block32_qdq) {
  CHECK_EQ(attention.dim(), 3);
  CHECK_EQ(attention.size(1), 64);
  CHECK_EQ(attention.size(2), 512);
  CHECK_EQ(attention.scalar_type(), torch::kBFloat16);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(1), 64);
  CHECK_EQ(table.scalar_type(), torch::kFloat32);
  CHECK(attention.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous());
  const int64_t n = attention.size(0);
  c10::DeviceGuard guard(attention.device());
  const auto stream = current_musa_stream(attention.device());
  auto q_fp8 = torch::empty(
      {8 * n, 4096}, attention.options().dtype(torch::kFloat8_e4m3fn));
  auto q_scale = torch::empty(
      {8 * n, 32}, attention.options().dtype(torch::kFloat32));
  const uint32_t grid = static_cast<uint32_t>(n * 64);
  if (positions.scalar_type() == torch::kInt64) {
    if (do_block32_qdq) {
      v13_out_rope_transpose_quant128_kernel<int64_t, true>
          <<<grid, 256, 0, stream>>>(
              attention.data_ptr<torch::BFloat16>(),
              positions.data_ptr<int64_t>(),
              table.data_ptr<float>(),
              q_fp8.data_ptr<c10::Float8_e4m3fn>(),
              q_scale.data_ptr<float>(),
              n,
              table.size(0));
    } else {
      v13_out_rope_transpose_quant128_kernel<int64_t, false>
          <<<grid, 256, 0, stream>>>(
              attention.data_ptr<torch::BFloat16>(),
              positions.data_ptr<int64_t>(),
              table.data_ptr<float>(),
              q_fp8.data_ptr<c10::Float8_e4m3fn>(),
              q_scale.data_ptr<float>(),
              n,
              table.size(0));
    }
  } else {
    CHECK_EQ(positions.scalar_type(), torch::kInt32);
    if (do_block32_qdq) {
      v13_out_rope_transpose_quant128_kernel<int32_t, true>
          <<<grid, 256, 0, stream>>>(
              attention.data_ptr<torch::BFloat16>(),
              positions.data_ptr<int32_t>(),
              table.data_ptr<float>(),
              q_fp8.data_ptr<c10::Float8_e4m3fn>(),
              q_scale.data_ptr<float>(),
              n,
              table.size(0));
    } else {
      v13_out_rope_transpose_quant128_kernel<int32_t, false>
          <<<grid, 256, 0, stream>>>(
              attention.data_ptr<torch::BFloat16>(),
              positions.data_ptr<int32_t>(),
              table.data_ptr<float>(),
              q_fp8.data_ptr<c10::Float8_e4m3fn>(),
              q_scale.data_ptr<float>(),
              n,
              table.size(0));
    }
  }
  check_musa_kernel_launch("v13_out_rope_transpose_quant128_fp8");
  return {std::move(q_fp8), std::move(q_scale)};
}

std::pair<torch::Tensor, torch::Tensor> v13_transpose_quant128_fp8(
    const torch::Tensor& low_grouped) {
  CHECK_EQ(low_grouped.dim(), 3);
  CHECK_EQ(low_grouped.size(0), 8);
  CHECK_EQ(low_grouped.size(2), 1024);
  CHECK_EQ(low_grouped.scalar_type(), torch::kBFloat16);
  CHECK(low_grouped.is_contiguous());
  const int64_t n = low_grouped.size(1);
  c10::DeviceGuard guard(low_grouped.device());
  const auto stream = current_musa_stream(low_grouped.device());
  auto out_fp8 = torch::empty(
      {n, 8192}, low_grouped.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty(
      {n, 64}, low_grouped.options().dtype(torch::kFloat32));
  v13_transpose_quant128_kernel<<<static_cast<uint32_t>(8 * n), 256, 0, stream>>>(
      low_grouped.data_ptr<torch::BFloat16>(),
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      n);
  check_musa_kernel_launch("v13_transpose_quant128_fp8");
  return {std::move(out_fp8), std::move(out_scale)};
}

// ============================================================================
// Wave 5A: Claude R25 Paged-Index Fused Kernels + Fused ViT Kernels
// ============================================================================
namespace {

constexpr int32_t kW5SlotThreads = 128;

__device__ __forceinline__ int64_t w5_floor_div_i64(int64_t value, int64_t divisor) {
  const int64_t q = value / divisor;
  const int64_t r = value % divisor;
  return (r != 0 && ((r < 0) != (divisor < 0))) ? q - 1 : q;
}

template <typename TableType, typename RowsType>
__global__ void w5_paged_scatter_rows_kernel(c10::BFloat16* __restrict__ cache,
                                             const TableType* __restrict__ table,
                                             const c10::BFloat16* __restrict__ values,
                                             const RowsType* __restrict__ rows,
                                             int64_t rows_ratio,
                                             int64_t block_size,
                                             int64_t table_columns,
                                             int64_t cache_rows,
                                             int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t logical = w5_floor_div_i64(static_cast<int64_t>(rows[row]), rows_ratio);
  const int64_t page_column = w5_floor_div_i64(logical, block_size);
  const int64_t in_block = logical - page_column * block_size;
  if (page_column < 0 || page_column >= table_columns) return;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  const int64_t target = page * block_size + in_block;
  if (target < 0 || target >= cache_rows) return;
  const c10::BFloat16* src = values + row * channels;
  c10::BFloat16* dst = cache + target * channels;
  for (int64_t col = static_cast<int64_t>(threadIdx.x) +
                     static_cast<int64_t>(blockDim.x) * blockIdx.y;
       col < channels;
       col += static_cast<int64_t>(blockDim.x) * gridDim.y) {
    dst[col] = src[col];
  }
}

template <typename TableType, typename LimitType>
__global__ void w5_paged_gather_rows_kernel(c10::BFloat16* __restrict__ output,
                                            const c10::BFloat16* __restrict__ cache,
                                            const TableType* __restrict__ table,
                                            const LimitType* __restrict__ visible,
                                            int64_t committed,
                                            int64_t block_size,
                                            int64_t cache_rows,
                                            int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t col_base = static_cast<int64_t>(threadIdx.x) +
                           static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t col_stride = static_cast<int64_t>(blockDim.x) * gridDim.y;
  c10::BFloat16* dst = output + row * channels;
  const int64_t limit = visible != nullptr ? static_cast<int64_t>(visible[0]) : committed;
  if (row >= limit) {
    for (int64_t col = col_base; col < channels; col += col_stride) {
      dst[col] = c10::BFloat16(0);
    }
    return;
  }
  const int64_t page_column = w5_floor_div_i64(row, block_size);
  const int64_t in_block = row - page_column * block_size;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  int64_t src_row = (page < 0 ? 0 : page) * block_size + in_block;
  if (src_row < 0) src_row = 0;
  if (src_row >= cache_rows) src_row = cache_rows - 1;
  const c10::BFloat16* src = cache + src_row * channels;
  for (int64_t col = col_base; col < channels; col += col_stride) {
    dst[col] = src[col];
  }
}

template <typename TableType>
__global__ void w5_paged_ring_rows_kernel(c10::BFloat16* __restrict__ output,
                                          const c10::BFloat16* __restrict__ cache,
                                          const TableType* __restrict__ table,
                                          int64_t previous,
                                          int64_t window,
                                          int64_t block_size,
                                          int64_t table_columns,
                                          int64_t cache_rows,
                                          int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t col_base = static_cast<int64_t>(threadIdx.x) +
                           static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t col_stride = static_cast<int64_t>(blockDim.x) * gridDim.y;
  c10::BFloat16* dst = output + row * channels;
  const int64_t position = previous - window + row;
  if (position < 0) {
    for (int64_t col = col_base; col < channels; col += col_stride) {
      dst[col] = c10::BFloat16(0);
    }
    return;
  }
  const int64_t page_index = w5_floor_div_i64(position, block_size);
  const int64_t page_column = page_index % table_columns;
  const int64_t in_block = position - page_index * block_size;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  int64_t src_row = (page < 0 ? 0 : page) * block_size + in_block;
  if (src_row < 0) src_row = 0;
  if (src_row >= cache_rows) src_row = cache_rows - 1;
  const c10::BFloat16* src = cache + src_row * channels;
  for (int64_t col = col_base; col < channels; col += col_stride) {
    dst[col] = src[col];
  }
}

// ViT Fused RMSNorm (BF16 input/output, FP32 weight, eps=1e-6). 1 CTA per row.
__global__ void w5_vit_rmsnorm_bf16_kernel(const c10::BFloat16* __restrict__ x,
                                           const float* __restrict__ w,
                                           c10::BFloat16* __restrict__ out,
                                           int64_t hidden,
                                           float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const c10::BFloat16* x_row = x + row * hidden;
  c10::BFloat16* o_row = out + row * hidden;
  __shared__ float smem[32];
  float sum_sq = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = w5l_to_f32(x_row[i]);
    sum_sq += v * v;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = w5l_to_f32(x_row[i]) * inv * w[i];
    o_row[i] = w5l_to_bf16(v);
  }
}

// MK-1B: Single-pass register-cached vec8 ViT RMSNorm (zero 2nd HBM read of x!)
// Requires hidden % 8 == 0 and blockDim.x == hidden / 8 (e.g. 128 threads for hidden=1024).
__global__ void mk_vit_rmsnorm_bf16_vec8_kernel(
    const c10::BFloat16* __restrict__ x,
    const float* __restrict__ w,
    c10::BFloat16* __restrict__ out,
    int64_t hidden,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int col8 = tid * 8;
  const uint4 x_raw =
      *reinterpret_cast<const uint4*>(x + row * hidden + col8);
  const c10::BFloat16* xv = reinterpret_cast<const c10::BFloat16*>(&x_raw);
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = w5l_to_f32(xv[i]);
    vals[i] = v;
    sum_sq += v * v;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const float4 w0 = *reinterpret_cast<const float4*>(w + col8);
  const float4 w1 = *reinterpret_cast<const float4*>(w + col8 + 4);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
  ov[0] = w5l_to_bf16(vals[0] * inv * w0.x);
  ov[1] = w5l_to_bf16(vals[1] * inv * w0.y);
  ov[2] = w5l_to_bf16(vals[2] * inv * w0.z);
  ov[3] = w5l_to_bf16(vals[3] * inv * w0.w);
  ov[4] = w5l_to_bf16(vals[4] * inv * w1.x);
  ov[5] = w5l_to_bf16(vals[5] * inv * w1.y);
  ov[6] = w5l_to_bf16(vals[6] * inv * w1.z);
  ov[7] = w5l_to_bf16(vals[7] * inv * w1.w);
  *reinterpret_cast<uint4*>(out + row * hidden + col8) = o_raw;
}

// MK-1B: Fused ViT x += bias (in-place BF16) + register-cached vec8 RMSNorm!
// Eliminates 32 kernel launches + 64 HBM passes across 32 ViT blocks.
__global__ void mk_vit_add_bias_rmsnorm_vec8_kernel(
    c10::BFloat16* __restrict__ x,
    const c10::BFloat16* __restrict__ bias,
    const float* __restrict__ w,
    c10::BFloat16* __restrict__ out,
    int64_t hidden,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int col8 = tid * 8;
  uint4 x_raw = *reinterpret_cast<const uint4*>(x + row * hidden + col8);
  const uint4 b_raw = *reinterpret_cast<const uint4*>(bias + col8);
  c10::BFloat16* xv = reinterpret_cast<c10::BFloat16*>(&x_raw);
  const c10::BFloat16* bv = reinterpret_cast<const c10::BFloat16*>(&b_raw);
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const c10::BFloat16 sum_bf16 = w5l_to_bf16(w5l_to_f32(xv[i]) + w5l_to_f32(bv[i]));
    xv[i] = sum_bf16;
    const float v = w5l_to_f32(sum_bf16);
    vals[i] = v;
    sum_sq += v * v;
  }
  *reinterpret_cast<uint4*>(x + row * hidden + col8) = x_raw;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const float4 w0 = *reinterpret_cast<const float4*>(w + col8);
  const float4 w1 = *reinterpret_cast<const float4*>(w + col8 + 4);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
  ov[0] = w5l_to_bf16(vals[0] * inv * w0.x);
  ov[1] = w5l_to_bf16(vals[1] * inv * w0.y);
  ov[2] = w5l_to_bf16(vals[2] * inv * w0.z);
  ov[3] = w5l_to_bf16(vals[3] * inv * w0.w);
  ov[4] = w5l_to_bf16(vals[4] * inv * w1.x);
  ov[5] = w5l_to_bf16(vals[5] * inv * w1.y);
  ov[6] = w5l_to_bf16(vals[6] * inv * w1.z);
  ov[7] = w5l_to_bf16(vals[7] * inv * w1.w);
  *reinterpret_cast<uint4*>(out + row * hidden + col8) = o_raw;
}

// Wave 11.3: Fused ViT x += add_bf16 (in-place BF16) + next-layer register-cached vec8 RMSNorm!
__global__ void mk_vit_add_res_rmsnorm_vec8_kernel(
    c10::BFloat16* __restrict__ x,
    const c10::BFloat16* __restrict__ add_in,
    const float* __restrict__ w,
    c10::BFloat16* __restrict__ out,
    int64_t hidden,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int col8 = tid * 8;
  uint4 x_raw = *reinterpret_cast<const uint4*>(x + row * hidden + col8);
  const uint4 a_raw = *reinterpret_cast<const uint4*>(add_in + row * hidden + col8);
  c10::BFloat16* xv = reinterpret_cast<c10::BFloat16*>(&x_raw);
  const c10::BFloat16* av = reinterpret_cast<const c10::BFloat16*>(&a_raw);
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const c10::BFloat16 sum_bf16 = w5l_to_bf16(w5l_to_f32(xv[i]) + w5l_to_f32(av[i]));
    xv[i] = sum_bf16;
    const float v = w5l_to_f32(sum_bf16);
    vals[i] = v;
    sum_sq += v * v;
  }
  *reinterpret_cast<uint4*>(x + row * hidden + col8) = x_raw;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const float4 w0 = *reinterpret_cast<const float4*>(w + col8);
  const float4 w1 = *reinterpret_cast<const float4*>(w + col8 + 4);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
  ov[0] = w5l_to_bf16(vals[0] * inv * w0.x);
  ov[1] = w5l_to_bf16(vals[1] * inv * w0.y);
  ov[2] = w5l_to_bf16(vals[2] * inv * w0.z);
  ov[3] = w5l_to_bf16(vals[3] * inv * w0.w);
  ov[4] = w5l_to_bf16(vals[4] * inv * w1.x);
  ov[5] = w5l_to_bf16(vals[5] * inv * w1.y);
  ov[6] = w5l_to_bf16(vals[6] * inv * w1.z);
  ov[7] = w5l_to_bf16(vals[7] * inv * w1.w);
  *reinterpret_cast<uint4*>(out + row * hidden + col8) = o_raw;
}

// Wave 11.3: 4-tokens/block ViT QKV split + 2D RoPE + BSHD->BHSD (4x higher occupancy, bit-exact!).
__global__ void __launch_bounds__(256) mk_vit_qkv_rope_split_vec8_4tok_kernel(
    const c10::BFloat16* __restrict__ qkv,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    c10::BFloat16* __restrict__ q_out,
    c10::BFloat16* __restrict__ k_out,
    c10::BFloat16* __restrict__ v_out,
    int64_t total_tokens,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
  const int64_t half = head_dim >> 1;
  const int64_t chunks_per_head = half >> 3;
  const int64_t total_chunks = heads * chunks_per_head;  // 64 for H=16, D=64
  const int64_t local_tok = static_cast<int64_t>(threadIdx.x) / total_chunks;
  const int64_t cid = static_cast<int64_t>(threadIdx.x) - local_tok * total_chunks;
  const int64_t token_idx = static_cast<int64_t>(blockIdx.x) * 4 + local_tok;
  if (token_idx >= total_tokens) return;
  const int64_t b = token_idx / seq_len;
  const int64_t s = token_idx - b * seq_len;
  const int64_t h = cid / chunks_per_head;
  const int64_t d = (cid - h * chunks_per_head) << 3;
  const int64_t qkv_base = token_idx * (3 * heads * head_dim);
  const int64_t k_off = heads * head_dim;
  const int64_t v_off = 2 * heads * head_dim;
  const int64_t in_hd = h * head_dim;
  const int64_t out_base = ((b * heads + h) * seq_len + s) * head_dim;

  const float4 c0 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d);
  const float4 c1 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d + 4);
  const float4 s0 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d);
  const float4 s1 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d + 4);
  const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  {
    const uint4 q0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d);
    const uint4 q1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d + half);
    const c10::BFloat16* q0p = reinterpret_cast<const c10::BFloat16*>(&q0_raw);
    const c10::BFloat16* q1p = reinterpret_cast<const c10::BFloat16*>(&q1_raw);
    uint4 o0_raw, o1_raw;
    c10::BFloat16* o0p = reinterpret_cast<c10::BFloat16*>(&o0_raw);
    c10::BFloat16* o1p = reinterpret_cast<c10::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(q0p[i]);
      const float bb = w5l_to_f32(q1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(q_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(q_out + out_base + d + half) = o1_raw;
  }
  {
    const uint4 k0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d);
    const uint4 k1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d + half);
    const c10::BFloat16* k0p = reinterpret_cast<const c10::BFloat16*>(&k0_raw);
    const c10::BFloat16* k1p = reinterpret_cast<const c10::BFloat16*>(&k1_raw);
    uint4 o0_raw, o1_raw;
    c10::BFloat16* o0p = reinterpret_cast<c10::BFloat16*>(&o0_raw);
    c10::BFloat16* o1p = reinterpret_cast<c10::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(k0p[i]);
      const float bb = w5l_to_f32(k1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(k_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(k_out + out_base + d + half) = o1_raw;
  }
  *reinterpret_cast<uint4*>(v_out + out_base + d) =
      *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d);
  *reinterpret_cast<uint4*>(v_out + out_base + d + half) =
      *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d + half);
}

// MK-1B: Vectorized vec8 ViT QKV split + 2D RoPE + BSHD->BHSD transpose.
__global__ void mk_vit_qkv_rope_split_vec8_kernel(
    const c10::BFloat16* __restrict__ qkv,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    c10::BFloat16* __restrict__ q_out,
    c10::BFloat16* __restrict__ k_out,
    c10::BFloat16* __restrict__ v_out,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
  const int64_t half = head_dim >> 1;
  const int64_t chunks_per_head = half >> 3;
  const int64_t token_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t b = token_idx / seq_len;
  const int64_t s = token_idx - b * seq_len;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t total_chunks = heads * chunks_per_head;
  if (tid >= total_chunks) return;
  const int64_t h = tid / chunks_per_head;
  const int64_t d = (tid - h * chunks_per_head) << 3;
  const int64_t qkv_base = token_idx * (3 * heads * head_dim);
  const int64_t k_off = heads * head_dim;
  const int64_t v_off = 2 * heads * head_dim;
  const int64_t in_hd = h * head_dim;
  const int64_t out_base = ((b * heads + h) * seq_len + s) * head_dim;

  const float4 c0 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d);
  const float4 c1 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d + 4);
  const float4 s0 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d);
  const float4 s1 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d + 4);
  const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  {
    const uint4 q0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d);
    const uint4 q1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d + half);
    const c10::BFloat16* q0p = reinterpret_cast<const c10::BFloat16*>(&q0_raw);
    const c10::BFloat16* q1p = reinterpret_cast<const c10::BFloat16*>(&q1_raw);
    uint4 o0_raw, o1_raw;
    c10::BFloat16* o0p = reinterpret_cast<c10::BFloat16*>(&o0_raw);
    c10::BFloat16* o1p = reinterpret_cast<c10::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(q0p[i]);
      const float bb = w5l_to_f32(q1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(q_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(q_out + out_base + d + half) = o1_raw;
  }
  {
    const uint4 k0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d);
    const uint4 k1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d + half);
    const c10::BFloat16* k0p = reinterpret_cast<const c10::BFloat16*>(&k0_raw);
    const c10::BFloat16* k1p = reinterpret_cast<const c10::BFloat16*>(&k1_raw);
    uint4 o0_raw, o1_raw;
    c10::BFloat16* o0p = reinterpret_cast<c10::BFloat16*>(&o0_raw);
    c10::BFloat16* o1p = reinterpret_cast<c10::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(k0p[i]);
      const float bb = w5l_to_f32(k1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(k_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(k_out + out_base + d + half) = o1_raw;
  }
  *reinterpret_cast<uint4*>(v_out + out_base + d) =
      *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d);
  *reinterpret_cast<uint4*>(v_out + out_base + d + half) =
      *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d + half);
}

// ViT Fused QKV split + 2D RoPE on Q,K + BSHD->BHSD transpose.
// qkv: [B * S, 3, H, D] BF16
// cos, sin: [S, D/2] FP32 (shared per image when all images have equal S)
// q_out, k_out, v_out: [B, H, S, D] BF16
__global__ void w5_vit_qkv_rope_split_kernel(const c10::BFloat16* __restrict__ qkv,
                                             const float* __restrict__ cos_ptr,
                                             const float* __restrict__ sin_ptr,
                                             c10::BFloat16* __restrict__ q_out,
                                             c10::BFloat16* __restrict__ k_out,
                                             c10::BFloat16* __restrict__ v_out,
                                             int64_t batch,
                                             int64_t seq_len,
                                             int64_t heads,
                                             int64_t head_dim) {
  const int64_t half = head_dim >> 1;
  const int64_t token_idx = static_cast<int64_t>(blockIdx.x);  // 0 .. B*S - 1
  const int64_t b = token_idx / seq_len;
  const int64_t s = token_idx - b * seq_len;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t total_pairs = heads * half;
  const int64_t qkv_base = token_idx * (3 * heads * head_dim);
  const int64_t k_off = heads * head_dim;
  const int64_t v_off = 2 * heads * head_dim;
  const float* cos_s = cos_ptr + s * half;
  const float* sin_s = sin_ptr + s * half;
  for (int64_t idx = tid; idx < total_pairs; idx += blockDim.x) {
    const int64_t h = idx / half;
    const int64_t d = idx - h * half;
    const float c = cos_s[d];
    const float sn = sin_s[d];
    const int64_t in_hd = h * head_dim;
    const int64_t out_base = ((b * heads + h) * seq_len + s) * head_dim;

    const float q0 = w5l_to_f32(qkv[qkv_base + in_hd + d]);
    const float q1 = w5l_to_f32(qkv[qkv_base + in_hd + d + half]);
    q_out[out_base + d] = w5l_to_bf16(q0 * c - q1 * sn);
    q_out[out_base + d + half] = w5l_to_bf16(q1 * c + q0 * sn);

    const float k0 = w5l_to_f32(qkv[qkv_base + k_off + in_hd + d]);
    const float k1 = w5l_to_f32(qkv[qkv_base + k_off + in_hd + d + half]);
    k_out[out_base + d] = w5l_to_bf16(k0 * c - k1 * sn);
    k_out[out_base + d + half] = w5l_to_bf16(k1 * c + k0 * sn);

    v_out[out_base + d] = qkv[qkv_base + v_off + in_hd + d];
    v_out[out_base + d + half] = qkv[qkv_base + v_off + in_hd + d + half];
  }
}

// ViT Fused SwiGLU: projected [N, 2*inter] BF16 -> out [N, inter] BF16
__global__ void w5_vit_swiglu_bf16_kernel(const c10::BFloat16* __restrict__ projected,
                                          c10::BFloat16* __restrict__ out,
                                          int64_t inter) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const c10::BFloat16* row_in = projected + row * (2 * inter);
  c10::BFloat16* row_out = out + row * inter;
  for (int64_t col = static_cast<int64_t>(threadIdx.x) * 8; col < inter;
       col += static_cast<int64_t>(blockDim.x) * 8) {
    const uint4 g_raw = *reinterpret_cast<const uint4*>(row_in + col);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(row_in + inter + col);
    const c10::BFloat16* gv = reinterpret_cast<const c10::BFloat16*>(&g_raw);
    const c10::BFloat16* uv = reinterpret_cast<const c10::BFloat16*>(&u_raw);
    uint4 o_raw;
    c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = w5l_to_f32(gv[i]);
      const float u = w5l_to_f32(uv[i]);
      ov[i] = w5l_to_bf16((g / (1.0f + expf(-g))) * u);
    }
    *reinterpret_cast<uint4*>(row_out + col) = o_raw;
  }
}

}  // namespace

void v13_paged_scatter_commit(const torch::Tensor& cache,
                              const torch::Tensor& table,
                              const torch::Tensor& values,
                              const torch::Tensor& rows,
                              int64_t rows_ratio) {
  if (values.size(0) == 0) return;
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor tc = table.contiguous();
  const torch::Tensor vc = values.contiguous();
  const torch::Tensor rc = rows.contiguous();
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(values.size(0)),
                  static_cast<uint32_t>((channels + kW5SlotThreads - 1) / kW5SlotThreads));
  const auto stream = current_musa_stream(cache.device());
  auto launch = [&](auto* pages, auto* row_ids) {
    w5_paged_scatter_rows_kernel<<<grid, kW5SlotThreads, 0, stream>>>(
        static_cast<c10::BFloat16*>(cache.data_ptr()),
        pages,
        static_cast<const c10::BFloat16*>(vc.data_ptr()),
        row_ids,
        rows_ratio,
        cache.size(1),
        tc.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("v13_paged_scatter_commit");
  };
  if (tc.scalar_type() == torch::kInt32) {
    if (rc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int32_t>(), rc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int32_t>(), rc.data_ptr<int64_t>());
  } else {
    if (rc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int64_t>(), rc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int64_t>(), rc.data_ptr<int64_t>());
  }
}

namespace {
template <typename TableType, typename LimitType>
__global__ void w5b_paged_gather_u8_kernel(uint8_t* __restrict__ output,
                                           const uint8_t* __restrict__ cache,
                                           const TableType* __restrict__ table,
                                           const LimitType* __restrict__ visible,
                                           int64_t committed,
                                           int64_t block_size,
                                           int64_t cache_rows,
                                           int64_t row_bytes);
}  // namespace

torch::Tensor v13_paged_gather(const torch::Tensor& cache,
                               const torch::Tensor& table,
                               int64_t committed,
                               const torch::Tensor& visible,
                               int64_t capacity) {
  torch::DeviceGuard guard(cache.device());
  torch::Tensor output = torch::empty({capacity, cache.size(2)}, cache.options());
  if (capacity == 0) return output;
  const torch::Tensor tc = table.contiguous();
  const torch::Tensor vc = visible.defined() ? visible.contiguous() : visible;
  if (cache.scalar_type() == torch::kUInt8) {
    const int64_t row_bytes = cache.size(2);
    const auto stream = current_musa_stream(cache.device());
    auto launch_u8 = [&](auto* pages, auto* lim) {
      w5b_paged_gather_u8_kernel<<<static_cast<uint32_t>(capacity), 128, 0, stream>>>(
          output.data_ptr<uint8_t>(), cache.data_ptr<uint8_t>(),
          pages, lim, committed, cache.size(1), cache.size(0) * cache.size(1), row_bytes);
      check_musa_kernel_launch("v13_paged_gather_u8");
    };
    if (!vc.defined()) {
      if (tc.scalar_type() == torch::kInt32) launch_u8(tc.data_ptr<int32_t>(), static_cast<const int64_t*>(nullptr));
      else launch_u8(tc.data_ptr<int64_t>(), static_cast<const int64_t*>(nullptr));
    } else if (tc.scalar_type() == torch::kInt32) {
      if (vc.scalar_type() == torch::kInt32) launch_u8(tc.data_ptr<int32_t>(), vc.data_ptr<int32_t>());
      else launch_u8(tc.data_ptr<int32_t>(), vc.data_ptr<int64_t>());
    } else {
      if (vc.scalar_type() == torch::kInt32) launch_u8(tc.data_ptr<int64_t>(), vc.data_ptr<int32_t>());
      else launch_u8(tc.data_ptr<int64_t>(), vc.data_ptr<int64_t>());
    }
    return output;
  }
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(capacity),
                  static_cast<uint32_t>((channels + kW5SlotThreads - 1) / kW5SlotThreads));
  const auto stream = current_musa_stream(cache.device());
  auto launch = [&](auto* pages, auto* lim) {
    w5_paged_gather_rows_kernel<<<grid, kW5SlotThreads, 0, stream>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        lim,
        committed,
        cache.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("v13_paged_gather");
  };
  if (!vc.defined()) {
    if (tc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int32_t>(), static_cast<const int64_t*>(nullptr));
    else
      launch(tc.data_ptr<int64_t>(), static_cast<const int64_t*>(nullptr));
  } else if (tc.scalar_type() == torch::kInt32) {
    if (vc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int32_t>(), vc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int32_t>(), vc.data_ptr<int64_t>());
  } else {
    if (vc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int64_t>(), vc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int64_t>(), vc.data_ptr<int64_t>());
  }
  return output;
}

void v13_paged_ring_read_into(const torch::Tensor& cache,
                              const torch::Tensor& table,
                              int64_t previous,
                              int64_t window,
                              torch::Tensor output) {
  if (window == 0) return;
  torch::DeviceGuard guard(cache.device());
  CHECK(output.defined() && output.is_contiguous() &&
        output.size(0) == window && output.size(1) == cache.size(2));
  const torch::Tensor tc = table.contiguous();
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(window),
                  static_cast<uint32_t>((channels + kW5SlotThreads - 1) / kW5SlotThreads));
  const auto stream = current_musa_stream(cache.device());
  auto launch = [&](auto* pages) {
    w5_paged_ring_rows_kernel<<<grid, kW5SlotThreads, 0, stream>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        previous,
        window,
        cache.size(1),
        tc.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("v13_paged_ring_read_into");
  };
  if (tc.scalar_type() == torch::kInt32)
    launch(tc.data_ptr<int32_t>());
  else
    launch(tc.data_ptr<int64_t>());
}

torch::Tensor v13_paged_ring_read(const torch::Tensor& cache,
                                  const torch::Tensor& table,
                                  int64_t previous,
                                  int64_t window) {
  torch::DeviceGuard guard(cache.device());
  torch::Tensor output = torch::empty({window, cache.size(2)}, cache.options());
  v13_paged_ring_read_into(cache, table, previous, window, output);
  return output;
}

torch::Tensor v13_vit_rmsnorm(const torch::Tensor& x,
                              const torch::Tensor& weight_fp32,
                              double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() && weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) return out;
  const auto stream = current_musa_stream(x.device());
  if ((hidden % 256) == 0 && hidden <= 2048 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(weight_fp32.data_ptr()) % 16) == 0) {
    const int threads = static_cast<int>(hidden / 8);
    mk_vit_rmsnorm_bf16_vec8_kernel<<<static_cast<uint32_t>(rows), threads, 0, stream>>>(
        x.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  } else {
    constexpr int kThreads = 256;
    w5_vit_rmsnorm_bf16_kernel<<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
        x.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  }
  check_musa_kernel_launch("v13_vit_rmsnorm");
  return out;
}

torch::Tensor v13_vit_add_bias_rmsnorm_inplace(torch::Tensor& x,
                                               const torch::Tensor& bias_bf16,
                                               const torch::Tensor& weight_fp32,
                                               double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(bias_bf16.is_contiguous() && bias_bf16.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() && weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  CHECK_EQ(bias_bf16.numel(), hidden);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) return out;
  if ((hidden % 256) == 0 && hidden <= 2048 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(bias_bf16.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(weight_fp32.data_ptr()) % 16) == 0) {
    const int threads = static_cast<int>(hidden / 8);
    mk_vit_add_bias_rmsnorm_vec8_kernel<<<static_cast<uint32_t>(rows), threads, 0,
                                          current_musa_stream(x.device())>>>(
        x.data_ptr<c10::BFloat16>(),
        bias_bf16.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
    check_musa_kernel_launch("v13_vit_add_bias_rmsnorm_inplace");
    return out;
  }
  x.add_(bias_bf16);
  return v13_vit_rmsnorm(x, weight_fp32, eps);
}

torch::Tensor v13_mk_vit_add_rmsnorm_inplace(torch::Tensor& x,
                                             const torch::Tensor& add_bf16,
                                             const torch::Tensor& weight_fp32,
                                             double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(add_bf16.is_contiguous() && add_bf16.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() && weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  CHECK_EQ(add_bf16.size(0), rows);
  CHECK_EQ(add_bf16.size(1), hidden);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) return out;
  if ((hidden % 256) == 0 && hidden <= 2048 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(add_bf16.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(weight_fp32.data_ptr()) % 16) == 0) {
    const int threads = static_cast<int>(hidden / 8);
    mk_vit_add_res_rmsnorm_vec8_kernel<<<static_cast<uint32_t>(rows), threads, 0,
                                         current_musa_stream(x.device())>>>(
        x.data_ptr<c10::BFloat16>(),
        add_bf16.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
    check_musa_kernel_launch("v13_mk_vit_add_rmsnorm_inplace");
    return out;
  }
  x = x + add_bf16;
  return v13_vit_rmsnorm(x, weight_fp32, eps);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_vit_qkv_rope_split(const torch::Tensor& qkv,
                       const torch::Tensor& cos_fp32,
                       const torch::Tensor& sin_fp32,
                       int64_t batch,
                       int64_t seq_len,
                       int64_t heads,
                       int64_t head_dim) {
  CHECK(qkv.is_contiguous() && qkv.scalar_type() == torch::kBFloat16);
  CHECK(cos_fp32.is_contiguous() && sin_fp32.is_contiguous());
  CHECK_EQ(qkv.numel(), batch * seq_len * 3 * heads * head_dim);
  torch::DeviceGuard guard(qkv.device());
  auto opts = qkv.options();
  torch::Tensor q_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  torch::Tensor k_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  torch::Tensor v_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  const int64_t total_tokens = batch * seq_len;
  const auto stream = current_musa_stream(qkv.device());
  const int64_t chunks_per_head = (head_dim / 2) / 8;
  const int64_t total_chunks = heads * chunks_per_head;
  if ((head_dim % 16) == 0 && total_chunks == 64 &&
      (reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(cos_fp32.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(sin_fp32.data_ptr()) % 16) == 0) {
    const uint32_t grid = static_cast<uint32_t>((total_tokens + 3) / 4);
    mk_vit_qkv_rope_split_vec8_4tok_kernel<<<grid, 256, 0, stream>>>(
        qkv.data_ptr<c10::BFloat16>(),
        cos_fp32.data_ptr<float>(),
        sin_fp32.data_ptr<float>(),
        q_out.data_ptr<c10::BFloat16>(),
        k_out.data_ptr<c10::BFloat16>(),
        v_out.data_ptr<c10::BFloat16>(),
        total_tokens,
        seq_len,
        heads,
        head_dim);
  } else if ((head_dim % 16) == 0 && total_chunks > 0 && total_chunks <= 512 &&
      (reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(cos_fp32.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(sin_fp32.data_ptr()) % 16) == 0) {
    const int threads = static_cast<int>(((total_chunks + 31) / 32) * 32);
    mk_vit_qkv_rope_split_vec8_kernel<<<static_cast<uint32_t>(total_tokens), threads, 0, stream>>>(
        qkv.data_ptr<c10::BFloat16>(),
        cos_fp32.data_ptr<float>(),
        sin_fp32.data_ptr<float>(),
        q_out.data_ptr<c10::BFloat16>(),
        k_out.data_ptr<c10::BFloat16>(),
        v_out.data_ptr<c10::BFloat16>(),
        seq_len,
        heads,
        head_dim);
  } else {
    const int64_t total_pairs = heads * (head_dim / 2);
    const int threads = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(64, ((total_pairs + 31) / 32) * 32)));
    w5_vit_qkv_rope_split_kernel<<<static_cast<uint32_t>(total_tokens), threads, 0, stream>>>(
        qkv.data_ptr<c10::BFloat16>(),
        cos_fp32.data_ptr<float>(),
        sin_fp32.data_ptr<float>(),
        q_out.data_ptr<c10::BFloat16>(),
        k_out.data_ptr<c10::BFloat16>(),
        v_out.data_ptr<c10::BFloat16>(),
        batch,
        seq_len,
        heads,
        head_dim);
  }
  check_musa_kernel_launch("v13_vit_qkv_rope_split");
  return {std::move(q_out), std::move(k_out), std::move(v_out)};
}

torch::Tensor v13_vit_swiglu(const torch::Tensor& projected) {
  CHECK(projected.is_contiguous() && projected.scalar_type() == torch::kBFloat16);
  CHECK_EQ(projected.dim(), 2);
  const int64_t rows = projected.size(0);
  const int64_t inter = projected.size(1) / 2;
  CHECK_EQ(inter % 8, 0);
  torch::DeviceGuard guard(projected.device());
  torch::Tensor out = torch::empty({rows, inter}, projected.options());
  if (rows == 0) return out;
  constexpr int kThreads = 256;
  w5_vit_swiglu_bf16_kernel<<<static_cast<uint32_t>(rows), kThreads, 0,
                              current_musa_stream(projected.device())>>>(
      projected.data_ptr<c10::BFloat16>(),
      out.data_ptr<c10::BFloat16>(),
      inter);
  check_musa_kernel_launch("v13_vit_swiglu");
  return out;
}

// ============================================================================
// Wave 5B: Ultra-Fast Decode Kernels (Gate, mHC+RMSNorm, FP8 Skinny GEMV, Markov)
// ============================================================================
namespace {

// UInt8 vectorized paged gather for FP4 key caches.
template <typename TableType, typename LimitType>
__global__ void w5b_paged_gather_u8_kernel(uint8_t* __restrict__ output,
                                           const uint8_t* __restrict__ cache,
                                           const TableType* __restrict__ table,
                                           const LimitType* __restrict__ visible,
                                           int64_t committed,
                                           int64_t block_size,
                                           int64_t cache_rows,
                                           int64_t row_bytes) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  uint8_t* dst = output + row * row_bytes;
  const int64_t limit = visible != nullptr ? static_cast<int64_t>(visible[0]) : committed;
  const int64_t vecs = row_bytes >> 4;
  if (row >= limit) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = z;
    }
    for (int64_t b = (vecs << 4) + threadIdx.x; b < row_bytes; b += blockDim.x) {
      dst[b] = 0;
    }
    return;
  }
  const int64_t page_column = w5_floor_div_i64(row, block_size);
  const int64_t in_block = row - page_column * block_size;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  int64_t src_row = (page < 0 ? 0 : page) * block_size + in_block;
  if (src_row < 0) src_row = 0;
  if (src_row >= cache_rows) src_row = cache_rows - 1;
  const uint8_t* src = cache + src_row * row_bytes;
  for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
    reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
  }
  for (int64_t b = (vecs << 4) + threadIdx.x; b < row_bytes; b += blockDim.x) {
    dst[b] = src[b];
  }
}

// ----------------------------------------------------------------------------
// 5B-1: Fused BF16->FP32 MoE Gate GEMV (reads weight ONCE per 6 tokens!)
// Grid: (ceil(E/4), ceil(M/6)), Block: 128 (4 warps = 4 experts/CTA).
// ----------------------------------------------------------------------------
// Wave 5K-4: 128-CTA (3 warps = 3 experts/CTA for 384 experts -> 1 full GPU wave!) SMEM-cached BF16->FP32 Gate GEMV
template <int kMaxTileM>
__global__ void w5b_gate_gemv_bf16_fp32_kernel(
    const c10::BFloat16* __restrict__ input,
    const c10::BFloat16* __restrict__ weight,
    float* __restrict__ output,
    int64_t tokens,
    int64_t experts,
    int64_t hidden) {
  __shared__ float sx[kMaxTileM][256];  // 6 * 256 * 4B = 6 KB
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t expert = static_cast<int64_t>(blockIdx.x) * 3 + warp;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kMaxTileM;
  const int32_t m_cnt = static_cast<int32_t>(
      (t0 + kMaxTileM <= tokens) ? kMaxTileM : (tokens - t0));
  if (m_cnt <= 0) return;

  const uint4* w_vec = (expert < experts)
      ? reinterpret_cast<const uint4*>(weight + expert * hidden)
      : nullptr;
  float acc[kMaxTileM];
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) acc[m] = 0.0f;

  // Tile K in chunks of 256 (32 uint4s = 1 uint4 per lane per iteration!)
  for (int64_t k_base = 0; k_base < hidden; k_base += 256) {
    const int64_t k_rem = (hidden - k_base) < 256 ? (hidden - k_base) : 256;
    const int64_t total_load = static_cast<int64_t>(m_cnt) * k_rem;
    for (int64_t i = threadIdx.x; i < total_load; i += blockDim.x) {
      const int32_t m = static_cast<int32_t>(i / k_rem);
      const int32_t k = static_cast<int32_t>(i - static_cast<int64_t>(m) * k_rem);
      sx[m][k] = w5l_to_f32(input[(t0 + m) * hidden + k_base + k]);
    }
    __syncthreads();
    const int64_t k_local = static_cast<int64_t>(lane) << 3;
    if (w_vec != nullptr && k_local < k_rem) {
      const uint4 wraw = w_vec[(k_base + k_local) >> 3];
      const c10::BFloat16* wv = reinterpret_cast<const c10::BFloat16*>(&wraw);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = w5l_to_f32(wv[i]);
#pragma unroll
      for (int m = 0; m < kMaxTileM; ++m) {
        if (m < m_cnt) {
          const float* xp = sx[m] + k_local;
          float s = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) s += xp[i] * wf[i];
          acc[m] += s;
        }
      }
    }
    __syncthreads();
  }
  if (expert >= experts) return;
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        output[(t0 + m) * experts + expert] = v;
      }
    }
  }
}

__device__ __forceinline__ float w5b_gate_score(float x) {
  if (x < -20.0f) return expf(x * 0.5f);
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ bool w5b_prefer_cand(float score, int32_t id,
                                                float best, int32_t best_id) {
  if (id == INT32_MAX) return false;
  if (best_id == INT32_MAX) return true;
  if (isnan(score) != isnan(best)) return isnan(score);
  return score > best || ((score == best || (isnan(score) && isnan(best))) && id < best_id);
}

template <int32_t kSlots, typename IdType>
__global__ void w5b_gate_topk_vbias_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ vision_bias,
    const IdType* __restrict__ input_ids,
    int64_t image_token_id,
    float* __restrict__ weights_out,
    int64_t* __restrict__ indices_out,
    int64_t tokens,
    int32_t experts,
    int32_t topk,
    bool normalize,
    float scale) {
  const int32_t lane = threadIdx.x;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (token >= tokens) return;
  const bool use_vis = (vision_bias != nullptr && input_ids != nullptr &&
                        static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float* row_logits = logits + token * experts;

  float scores[kSlots];
  float origs[kSlots];
  bool eligible[kSlots];
#pragma unroll
  for (int32_t i = 0; i < kSlots; ++i) {
    const int32_t id = i * 32 + lane;
    eligible[i] = id < experts;
    if (eligible[i]) {
      const float o = w5b_gate_score(row_logits[id]);
      origs[i] = o;
      scores[i] = o + row_bias[id];
    } else {
      origs[i] = 0.0f;
      scores[i] = -INFINITY;
    }
  }
  float total = 0.0f;
  for (int32_t sel = 0; sel < topk; ++sel) {
    int32_t best_id = INT32_MAX;
    float best = -INFINITY;
#pragma unroll
    for (int32_t i = 0; i < kSlots; ++i) {
      const int32_t id = eligible[i] ? (i * 32 + lane) : INT32_MAX;
      if (w5b_prefer_cand(scores[i], id, best, best_id)) {
        best = scores[i];
        best_id = id;
      }
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, best, off, 32);
      const int32_t other_id = __shfl_xor_sync(0xffffffffu, best_id, off, 32);
      if (w5b_prefer_cand(other, other_id, best, best_id)) {
        best = other;
        best_id = other_id;
      }
    }
    const int32_t owner_lane = best_id & 31;
    const int32_t owner_slot = best_id >> 5;
    float picked_orig = 0.0f;
    if (lane == owner_lane) {
#pragma unroll
      for (int32_t i = 0; i < kSlots; ++i) {
        if (i == owner_slot) {
          picked_orig = origs[i];
          eligible[i] = false;
        }
      }
    }
    picked_orig = __shfl_sync(0xffffffffu, picked_orig, owner_lane, 32);
    if (lane == 0) {
      weights_out[token * topk + sel] = picked_orig;
      indices_out[token * topk + sel] = static_cast<int64_t>(best_id);
      total += picked_orig;
    }
  }
  if (lane == 0) {
    const float mult = normalize ? (scale / (total + 1.0e-20f)) : scale;
    for (int32_t sel = 0; sel < topk; ++sel) {
      weights_out[token * topk + sel] *= mult;
    }
  }
}

// ----------------------------------------------------------------------------
// 5B-2: Fused Decode mHC + RMSNorm kernels (uint4 vectorized)
// ----------------------------------------------------------------------------
// Wave 5E-2: Clean alignas(16) Bf16Vec8 (ZERO uint4 strict-aliasing UB!) + exact 4-arg shfl + inv_hidden!
struct __align__(16) W5eBf16Vec8 {
  c10::BFloat16 elem[8];
};

__global__ void w5b_mhc_pre_combine_rmsnorm_kernel(
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ pre,               // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [H]
    c10::BFloat16* __restrict__ out,             // [M, H]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t vec_cols = hidden >> 3;
  const W5eBf16Vec8* r0 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);
  const float p0 = pre[t * 4 + 0];
  const float p1 = pre[t * 4 + 1];
  const float p2 = pre[t * 4 + 2];
  const float p3 = pre[t * 4 + 3];

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;

  float sq = 0.0f;
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 u0 = r0[c], u1 = r1[c], u2 = r2[c], u3 = r3[c];
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = w5l_to_f32(u0.elem[i]) * p0 +
                w5l_to_f32(u1.elem[i]) * p1 +
                w5l_to_f32(u2.elem[i]) * p2 +
                w5l_to_f32(u3.elem[i]) * p3;
      v = w5l_to_f32(w5l_to_bf16(v));
      s_comb[base + i] = v;
      sq += v * v;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off, 32);
    }
    if (lane == 0) {
      const float inv_h = 1.0f / w5l_to_f32(hidden);
      s_warp[0] = rsqrtf(s * inv_h + eps);
    }
  }
  __syncthreads();
  const float inv = s_warp[0];
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* ov = reinterpret_cast<W5eBf16Vec8*>(out + t * hidden);
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 wraw = wv[c];
    W5eBf16Vec8 oraw;
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] = w5l_to_bf16(
          s_comb[base + i] * inv * w5l_to_f32(wraw.elem[i]));
    }
    ov[c] = oraw;
  }
}

__global__ void w5b_mhc_post_fast_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, H]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ post,              // [M, 4]
    const float* __restrict__ comb,              // [M, 4, 4]
    c10::BFloat16* __restrict__ out,             // [M, 4, H]
    int64_t hidden) {
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t vec_cols = hidden >> 3;
  if (c >= vec_cols) return;

  const W5eBf16Vec8 vraw = reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden)[c];
  const W5eBf16Vec8 r0 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden)[c];
  const W5eBf16Vec8 r1 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden)[c];
  const W5eBf16Vec8 r2 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden)[c];
  const W5eBf16Vec8 r3 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden)[c];

  float vf[8], f0[8], f1[8], f2[8], f3[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vf[i] = w5l_to_f32(vraw.elem[i]);
    f0[i] = w5l_to_f32(r0.elem[i]);
    f1[i] = w5l_to_f32(r1.elem[i]);
    f2[i] = w5l_to_f32(r2.elem[i]);
    f3[i] = w5l_to_f32(r3.elem[i]);
  }
  const float* p = post + t * 4;
  const float* cm = comb + t * 16;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ps = p[s];
    const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
    W5eBf16Vec8 oraw;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] = w5l_to_bf16(
          c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
    }
    reinterpret_cast<W5eBf16Vec8*>(out + (t * 4 + s) * hidden)[c] = oraw;
  }
}


// Wave 7F-2a: Zero-SMEM, Zero-Spill Register-Only mHC Post + Pre + RMSNorm (hidden=5120)!
// Replaces 20.5KB dynamic smem + 48-float spills with 5 live floats + W5eBf16Vec8 pr[5].
__global__ void __launch_bounds__(128, 4)
w7f_mhc_post_and_pre_norm_reg_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, 5120]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, 5120]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [5120]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, 5120]
    c10::BFloat16* __restrict__ norm_out,        // [M, 5120]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* hp = attn_post + t * 4;
  const float* hc = attn_comb + t * 16;
  const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
  const float ap0 = attn_pre[t * 4 + 0];
  const float ap1 = attn_pre[t * 4 + 1];
  const float ap2 = attn_pre[t * 4 + 2];
  const float ap3 = attn_pre[t * 4 + 3];

  const W5eBf16Vec8* val_p = reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden);
  const W5eBf16Vec8* r0_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);
  W5eBf16Vec8* o0_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 0) * hidden);
  W5eBf16Vec8* o1_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 1) * hidden);
  W5eBf16Vec8* o2_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 2) * hidden);
  W5eBf16Vec8* o3_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 3) * hidden);

  W5eBf16Vec8 pr[5];
  float sq = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 vraw = val_p[c];
    const W5eBf16Vec8 r0 = r0_p[c];
    const W5eBf16Vec8 r1 = r1_p[c];
    const W5eBf16Vec8 r2 = r2_p[c];
    const W5eBf16Vec8 r3 = r3_p[c];
    W5eBf16Vec8 o0, o1, o2, o3, pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float vf = w5l_to_f32(vraw.elem[k]);
      const float f0 = w5l_to_f32(r0.elem[k]);
      const float f1 = w5l_to_f32(r1.elem[k]);
      const float f2 = w5l_to_f32(r2.elem[k]);
      const float f3 = w5l_to_f32(r3.elem[k]);
      const c10::BFloat16 b0 = w5l_to_bf16(
          hc[0] * f0 + hc[4] * f1 + hc[8] * f2 + hc[12] * f3 + hp0 * vf);
      const c10::BFloat16 b1 = w5l_to_bf16(
          hc[1] * f0 + hc[5] * f1 + hc[9] * f2 + hc[13] * f3 + hp1 * vf);
      const c10::BFloat16 b2 = w5l_to_bf16(
          hc[2] * f0 + hc[6] * f1 + hc[10] * f2 + hc[14] * f3 + hp2 * vf);
      const c10::BFloat16 b3 = w5l_to_bf16(
          hc[3] * f0 + hc[7] * f1 + hc[11] * f2 + hc[15] * f3 + hp3 * vf);
      o0.elem[k] = b0;
      o1.elem[k] = b1;
      o2.elem[k] = b2;
      o3.elem[k] = b3;
      const c10::BFloat16 bn = w5l_to_bf16(
          w5l_to_f32(b0) * ap0 + w5l_to_f32(b1) * ap1 +
          w5l_to_f32(b2) * ap2 + w5l_to_f32(b3) * ap3);
      pv.elem[k] = bn;
      const float fv = w5l_to_f32(bn);
      sq += fv * fv;
    }
    o0_p[c] = o0;
    o1_p[c] = o1;
    o2_p[c] = o2;
    o3_p[c] = o3;
    pr[chunk] = pv;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(tot * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* nov = reinterpret_cast<W5eBf16Vec8*>(norm_out + t * hidden);
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 wr = wv[c];
    const W5eBf16Vec8 pv = pr[chunk];
    W5eBf16Vec8 ov;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ov.elem[k] = w5l_to_bf16(w5l_to_f32(pv.elem[k]) * inv * w5l_to_f32(wr.elem[k]));
    }
    nov[c] = ov;
  }
}

// Wave 7F-2b: Zero-SMEM, Zero-Spill Register-Only mHC Pre-Combine + RMSNorm (hidden=5120)!
__global__ void __launch_bounds__(128, 4)
w7f_mhc_pre_combine_rmsnorm_reg_kernel(
    const c10::BFloat16* __restrict__ residual,  // [M, 4, 5120]
    const float* __restrict__ pre_w,             // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [5120]
    c10::BFloat16* __restrict__ out,             // [M, 5120]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float ap0 = pre_w[t * 4 + 0];
  const float ap1 = pre_w[t * 4 + 1];
  const float ap2 = pre_w[t * 4 + 2];
  const float ap3 = pre_w[t * 4 + 3];
  const W5eBf16Vec8* r0_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);

  W5eBf16Vec8 pr[5];
  float sq = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 r0 = r0_p[c];
    const W5eBf16Vec8 r1 = r1_p[c];
    const W5eBf16Vec8 r2 = r2_p[c];
    const W5eBf16Vec8 r3 = r3_p[c];
    W5eBf16Vec8 pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const c10::BFloat16 bn = w5l_to_bf16(
          w5l_to_f32(r0.elem[k]) * ap0 + w5l_to_f32(r1.elem[k]) * ap1 +
          w5l_to_f32(r2.elem[k]) * ap2 + w5l_to_f32(r3.elem[k]) * ap3);
      pv.elem[k] = bn;
      const float fv = w5l_to_f32(bn);
      sq += fv * fv;
    }
    pr[chunk] = pv;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(tot * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* ov = reinterpret_cast<W5eBf16Vec8*>(out + t * hidden);
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 wr = wv[c];
    const W5eBf16Vec8 pv = pr[chunk];
    W5eBf16Vec8 o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o.elem[k] = w5l_to_bf16(w5l_to_f32(pv.elem[k]) * inv * w5l_to_f32(wr.elem[k]));
    }
    ov[c] = o;
  }
}

__global__ void w5b_mhc_post_and_pre_norm_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, H]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [H]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, H]
    c10::BFloat16* __restrict__ norm_out,        // [M, H]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t vec_cols = hidden >> 3;
  const float* p = attn_post + t * 4;
  const float* cm = attn_comb + t * 16;
  const float ap[4] = {attn_pre[t * 4 + 0], attn_pre[t * 4 + 1],
                       attn_pre[t * 4 + 2], attn_pre[t * 4 + 3]};

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;

  float sq = 0.0f;
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 vraw = reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden)[c];
    const W5eBf16Vec8 r0 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden)[c];
    const W5eBf16Vec8 r1 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden)[c];
    const W5eBf16Vec8 r2 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden)[c];
    const W5eBf16Vec8 r3 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden)[c];

    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = w5l_to_f32(vraw.elem[i]);
      f0[i] = w5l_to_f32(r0.elem[i]);
      f1[i] = w5l_to_f32(r1.elem[i]);
      f2[i] = w5l_to_f32(r2.elem[i]);
      f3[i] = w5l_to_f32(r3.elem[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      W5eBf16Vec8 oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const c10::BFloat16 rv = w5l_to_bf16(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.elem[i] = rv;
        acc[i] += w5l_to_f32(rv) * aps;
      }
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + s) * hidden)[c] = oraw;
    }
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = w5l_to_f32(w5l_to_bf16(acc[i]));
      s_comb[base + i] = v;
      sq += v * v;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off, 32);
    }
    if (lane == 0) {
      const float inv_h = 1.0f / w5l_to_f32(hidden);
      s_warp[0] = rsqrtf(s * inv_h + eps);
    }
  }
  __syncthreads();
  const float inv = s_warp[0];
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* nv = reinterpret_cast<W5eBf16Vec8*>(norm_out + t * hidden);
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 wraw = wv[c];
    W5eBf16Vec8 oraw;
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] = w5l_to_bf16(
          s_comb[base + i] * inv * w5l_to_f32(wraw.elem[i]));
    }
    nv[c] = oraw;
  }
}

// Split-K BF16 dot + sq_sum for mHC (fn_bf16: [24, 20480], residual_flat: [M, 20480]).
// Grid: (kSplits=16, 6 (24/4 warps), ceil(M/6)), Block: 128 (4 warps).
template <int kMaxTileM>
__global__ void w5b_mhc_dot_bf16_splitk_kernel(
    const c10::BFloat16* __restrict__ residual_flat,
    const c10::BFloat16* __restrict__ fn_bf16,
    float* __restrict__ partial,     // [splits, M, 24]
    float* __restrict__ square_sum,  // [splits, M]
    int64_t rows,
    int64_t width,
    int64_t splits) {
  const int64_t sp = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t out_col = static_cast<int64_t>(blockIdx.y) * 4 + warp;
  const int64_t t0 = static_cast<int64_t>(blockIdx.z) * kMaxTileM;
  const int32_t m_cnt = static_cast<int32_t>(
      (t0 + kMaxTileM <= rows) ? kMaxTileM : (rows - t0));
  if (out_col >= 24 || m_cnt <= 0) return;

  const int64_t vec_width = width >> 3;  // 20480/8 = 2560
  const int64_t chunk = (vec_width + splits - 1) / splits;
  const int64_t c_start = sp * chunk;
  const int64_t c_end = (c_start + chunk < vec_width) ? (c_start + chunk) : vec_width;
  const uint4* w_vec = reinterpret_cast<const uint4*>(fn_bf16 + out_col * width);
  const bool do_sq = (out_col == 0);

  float acc[kMaxTileM];
  float sq[kMaxTileM];
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) { acc[m] = 0.0f; sq[m] = 0.0f; }

  for (int64_t c = c_start + lane; c < c_end; c += 32) {
    const uint4 wraw = w_vec[c];
    const c10::BFloat16* wb = reinterpret_cast<const c10::BFloat16*>(&wraw);
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = w5l_to_f32(wb[i]);
#pragma unroll
    for (int m = 0; m < kMaxTileM; ++m) {
      if (m < m_cnt) {
        const uint4 xraw = reinterpret_cast<const uint4*>(
            residual_flat + (t0 + m) * width)[c];
        const c10::BFloat16* xb = reinterpret_cast<const c10::BFloat16*>(&xraw);
        float d = 0.0f, s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float xf = w5l_to_f32(xb[i]);
          d += xf * wf[i];
          if (do_sq) s += xf * xf;
        }
        acc[m] += d;
        if (do_sq) sq[m] += s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) {
        partial[(sp * rows + (t0 + m)) * 24 + out_col] = v;
      }
      if (do_sq) {
        float sv = sq[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, off);
        if (lane == 0) {
          square_sum[sp * rows + (t0 + m)] = sv;
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 5B-4: Skinny M<=24 FP8-E4M3 block32 x BF16 GEMV (2x less HBM weight reads!)
// Grid: (ceil(N/4), ceil(M/6)), Block: 128 (4 warps = 4 output rows/CTA).
// Each thread loads uint4 = 16 FP8 weights from ONE block-32, 1 scale load/uint4.
// ----------------------------------------------------------------------------
// W5K_FP8_HW_CVT_V1: Hardware __musa_cvt_fp8x2_to_halfraw2 + SMEM-cached x[6][512], 8 warps = 8 N-rows/CTA!
template <int kMaxTileM>
__global__ void w5b_fp8_block32_gemm_bf16_kernel(
    const c10::BFloat16* __restrict__ input,  // [M, K]
    const uint8_t* __restrict__ weight_fp8,   // [N, K] E4M3fn
    const float* __restrict__ scale_fp32,     // [N/32, K/32]
    c10::BFloat16* __restrict__ output,       // [M, N]
    int64_t M,
    int64_t N,
    int64_t K) {
  __shared__ float sx[kMaxTileM][512];  // 6 * 512 * 4B = 12 KB
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kMaxTileM;
  const int32_t m_cnt = static_cast<int32_t>((m0 + kMaxTileM <= M) ? kMaxTileM : (M - m0));
  if (m_cnt <= 0) return;

  const int64_t k_blocks = K >> 5;
  const uint4* w_vec = (n < N)
      ? reinterpret_cast<const uint4*>(weight_fp8 + n * K)
      : nullptr;
  const float* s_row = (n < N) ? (scale_fp32 + (n >> 5) * k_blocks) : nullptr;

  float acc[kMaxTileM];
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) acc[m] = 0.0f;

  // Tile K in chunks of 512 (32 uint4s = exactly 1 uint4 = 16 FP8 weights per lane!)
  for (int64_t k_base = 0; k_base < K; k_base += 512) {
    const int64_t k_rem = (K - k_base) < 512 ? (K - k_base) : 512;
    const int64_t total_load = static_cast<int64_t>(m_cnt) * k_rem;
    for (int64_t i = threadIdx.x; i < total_load; i += blockDim.x) {
      const int32_t m = static_cast<int32_t>(i / k_rem);
      const int32_t k = static_cast<int32_t>(i - static_cast<int64_t>(m) * k_rem);
      sx[m][k] = w5l_to_f32(input[(m0 + m) * K + k_base + k]);
    }
    __syncthreads();

    const int64_t k_local = static_cast<int64_t>(lane) << 4;  // 16 cols/lane
    if (w_vec != nullptr && k_local < k_rem) {
      const int64_t c = (k_base + k_local) >> 4;
      const uint4 wraw = w_vec[c];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
      const float sc = s_row[c >> 1];
      float wf[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        union { __half2_raw raw; __half2 h2; } u;
        u.raw = __musa_cvt_fp8x2_to_halfraw2(wp[i], __MT_E4M3);
        const float2 f2 = __half22float2(u.h2);
        wf[i * 2] = f2.x * sc;
        wf[i * 2 + 1] = f2.y * sc;
      }
#pragma unroll
      for (int m = 0; m < kMaxTileM; ++m) {
        if (m < m_cnt) {
          const float* xp = sx[m] + k_local;
          float s = 0.0f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            s += xp[i] * wf[i];
          }
          acc[m] += s;
        }
      }
    }
    __syncthreads();
  }
  if (n >= N) return;
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) {
        output[(m0 + m) * N + n] = w5l_to_bf16(v);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 5B-6: TP8-sharded fused DSpark Markov greedy argmax (8x less HBM, 0 temp alloc!)
// Stage 1: Grid (kBlocks=64, B), Block 256 (8 warps = 8 vocab rows/iter).
// ----------------------------------------------------------------------------
template <typename LogitType>
__global__ void w5b_dspark_markov_local_stage1_kernel(
    const LogitType* __restrict__ base_logits,   // [B, V_full]
    const int64_t* __restrict__ prev_ids,        // [B]
    const c10::BFloat16* __restrict__ m_embed,   // [V_full, R]
    const c10::BFloat16* __restrict__ m_head,    // [V_local, R]
    float* __restrict__ part_vals,               // [B, kBlocks]
    int64_t* __restrict__ part_idxs,             // [B, kBlocks]
    int64_t v_full,
    int64_t v_local,
    int64_t vocab_offset,
    int64_t rank_dim,
    bool fp32_logits) {
  extern __shared__ float s_emb[];  // [rank_dim]
  __shared__ float s_val[8];
  __shared__ int64_t s_idx[8];

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t prev = prev_ids[b];
  const c10::BFloat16* emb_row = m_embed + prev * rank_dim;
  for (int64_t d = threadIdx.x; d < rank_dim; d += blockDim.x) {
    s_emb[d] = w5l_to_f32(emb_row[d]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const LogitType* bl_row = base_logits + b * v_full + vocab_offset;
  const int64_t vec_rank = rank_dim >> 3;  // 256/8 = 32 -> 1 uint4 per lane!

  float best_v = -INFINITY;
  int64_t best_i = 0;

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const uint4* h_vec = reinterpret_cast<const uint4*>(m_head + v * rank_dim);
    float dot = 0.0f;
    for (int64_t c = lane; c < vec_rank; c += 32) {
      const uint4 hraw = h_vec[c];
      const c10::BFloat16* hb = reinterpret_cast<const c10::BFloat16*>(&hraw);
      const int64_t base = c << 3;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot += s_emb[base + i] * w5l_to_f32(hb[i]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) {
      // Match markov_head.h exact BF16 rounding before optional FP32 promotion
      const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
      float total;
      if (fp32_logits) {
        total = w5l_to_f32(bl_row[v]) + bias_val;
      } else {
        total = w5l_to_f32(w5l_to_bf16(
            w5l_to_f32(bl_row[v]) + bias_val));
      }
      const int64_t gidx = vocab_offset + v;
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = s_val[0];
    int64_t bi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
        bv = s_val[w];
        bi = s_idx[w];
      }
    }
    part_vals[b * gridDim.x + blockIdx.x] = bv;
    part_idxs[b * gridDim.x + blockIdx.x] = bi;
  }
}

__global__ void w5b_dspark_argmax_reduce_kernel(
    const float* __restrict__ vals,   // [B, N]
    const int64_t* __restrict__ idxs, // [B, N]
    float* __restrict__ out_val,      // [B] (may be null)
    int64_t* __restrict__ out_idx,    // [B]
    int64_t N) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x == 0) {
    float bv = -INFINITY;
    int64_t bi = 0;
    const float* vr = vals + b * N;
    const int64_t* ir = idxs + b * N;
    for (int64_t i = 0; i < N; ++i) {
      if (vr[i] > bv || (vr[i] == bv && ir[i] < bi)) {
        bv = vr[i];
        bi = ir[i];
      }
    }
    if (out_val != nullptr) out_val[b] = bv;
    out_idx[b] = bi;
  }
}


// ==============================================================================
// Wave 5L-2: Ultra-Fast Deterministic Split-K BF16 GEMV Kernels (NO atomicAdd!)
// Measured on X10000 (w5l_mb2):
//   - gate_bf16 sk4 (384x5120):    11.42 us (vs MATE 56.5 us -> -1.33 ms/step!)
//   - shared_w13 sk4 (576x5120):   13.70 us (+ 2 us fused SwiGLU reduce)
//   - shared_w2  sk1 (5120x288):   13.39 us (total 29 us overlapped on side_ -> -2.24 ms/step!)
// ==============================================================================
struct W5lSplitKScratch {
  torch::Tensor gate_part;   // [4, 48, 512] float32 (max E=512, M<=48)
  torch::Tensor sh_part;     // [4, 48, 1024] float32 (max 2*N_half=1024, M<=48)
};

static W5lSplitKScratch& get_w5l_splitk_scratch(const torch::Device& dev) {
  static std::mutex mu;
  static std::unordered_map<int, W5lSplitKScratch> map;
  std::lock_guard<std::mutex> lk(mu);
  auto& s = map[dev.index()];
  if (!s.gate_part.defined()) {
    auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
    s.gate_part = torch::empty({4, 48, 512}, f32);
    s.sh_part = torch::empty({4, 48, 1024}, f32);
  }
  return s;
}

template <int TileM, int SplitK>
__global__ void __launch_bounds__(256) w5l_bf16_gemv_sk_partials_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ P,
    int64_t M,
    int64_t N,
    int64_t K) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (n >= N) return;
  const int64_t m0 = static_cast<int64_t>(blockIdx.z) * TileM;
  const int32_t m_cnt = static_cast<int32_t>((m0 + TileM <= M) ? TileM : (M - m0));
  if (m_cnt <= 0) return;

  const int64_t vec_k = K >> 3;
  const int64_t chunk = (vec_k + SplitK - 1) / SplitK;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * chunk;
  const int64_t c1 = (c0 + chunk < vec_k) ? (c0 + chunk) : vec_k;

  const uint4* wv = reinterpret_cast<const uint4*>(W + n * K);
  const uint4* xv[TileM];
#pragma unroll
  for (int m = 0; m < TileM; ++m) {
    xv[m] = (m < m_cnt) ? reinterpret_cast<const uint4*>(X + (m0 + m) * K) : nullptr;
  }

  float acc[TileM];
#pragma unroll
  for (int m = 0; m < TileM; ++m) acc[m] = 0.0f;

  for (int64_t c = c0 + lane; c < c1; c += 32) {
    const uint4 wr = wv[c];
    const uint32_t ww[4] = {wr.x, wr.y, wr.z, wr.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[j * 2]     = __uint_as_float((ww[j] & 0xffffu) << 16);
      wf[j * 2 + 1] = __uint_as_float(ww[j] & 0xffff0000u);
    }
#pragma unroll
    for (int m = 0; m < TileM; ++m) {
      if (m < m_cnt) {
        const uint4 xr = xv[m][c];
        const uint32_t xw[4] = {xr.x, xr.y, xr.z, xr.w};
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a = fmaf(__uint_as_float((xw[j] & 0xffffu) << 16), wf[j * 2], a);
          a = fmaf(__uint_as_float(xw[j] & 0xffff0000u), wf[j * 2 + 1], a);
        }
        acc[m] = a;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < TileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        if constexpr (SplitK == 1) {
          P[(m0 + m) * N + n] = v;
        } else {
          P[(static_cast<int64_t>(blockIdx.y) * M + (m0 + m)) * N + n] = v;
        }
      }
    }
  }
}

template <int SplitK>
__global__ void w5l_sk_reduce_f32_kernel(
    const float* __restrict__ P,
    float* __restrict__ out,
    int64_t M,
    int64_t N) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = M * N;
  if (idx >= total) return;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    sum += P[static_cast<int64_t>(s) * total + idx];
  }
  out[idx] = sum;
}

template <int SplitK>
__global__ void w5l_shared_w13_sk_reduce_swiglu_kernel(
    const float* __restrict__ P,
    c10::BFloat16* __restrict__ mid,
    int64_t M,
    int64_t N_half,
    float limit) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_out = M * N_half;
  if (idx >= total_out) return;
  const int64_t m = idx / N_half;
  const int64_t n = idx - m * N_half;
  const int64_t N2 = N_half * 2;
  const int64_t stride_s = M * N2;
  const int64_t g_off = m * N2 + n;
  const int64_t u_off = g_off + N_half;
  float g = 0.0f, u = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    g += P[static_cast<int64_t>(s) * stride_s + g_off];
    u += P[static_cast<int64_t>(s) * stride_s + u_off];
  }
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    else if (u < -limit) u = -limit;
  }
  const float val = (g / (1.0f + __expf(-g))) * u;
  mid[idx] = w5l_to_bf16(val);
}

template <int TileM>
__global__ void __launch_bounds__(256) w5l_shared_w2_bf16_fast_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    c10::BFloat16* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (n >= N) return;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * TileM;
  const int32_t m_cnt = static_cast<int32_t>((m0 + TileM <= M) ? TileM : (M - m0));
  if (m_cnt <= 0) return;

  const int64_t vec_k = K >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(W + n * K);
  const uint4* xv[TileM];
#pragma unroll
  for (int m = 0; m < TileM; ++m) {
    xv[m] = (m < m_cnt) ? reinterpret_cast<const uint4*>(X + (m0 + m) * K) : nullptr;
  }
  float acc[TileM];
#pragma unroll
  for (int m = 0; m < TileM; ++m) acc[m] = 0.0f;

  for (int64_t c = lane; c < vec_k; c += 32) {
    const uint4 wr = wv[c];
    const uint32_t ww[4] = {wr.x, wr.y, wr.z, wr.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[j * 2]     = __uint_as_float((ww[j] & 0xffffu) << 16);
      wf[j * 2 + 1] = __uint_as_float(ww[j] & 0xffff0000u);
    }
#pragma unroll
    for (int m = 0; m < TileM; ++m) {
      if (m < m_cnt) {
        const uint4 xr = xv[m][c];
        const uint32_t xw[4] = {xr.x, xr.y, xr.z, xr.w};
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a = fmaf(__uint_as_float((xw[j] & 0xffffu) << 16), wf[j * 2], a);
          a = fmaf(__uint_as_float(xw[j] & 0xffff0000u), wf[j * 2 + 1], a);
        }
        acc[m] = a;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < TileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        out[(m0 + m) * N + n] = w5l_to_bf16(v);
      }
    }
  }
}

}  // namespace

torch::Tensor v13_dsv41_gate_gemv_bf16_fp32(const torch::Tensor& input,
                                            const torch::Tensor& weight_bf16) {
  CHECK(input.scalar_type() == torch::kBFloat16 && weight_bf16.scalar_type() == torch::kBFloat16);
  const torch::Tensor x = input.contiguous();
  const torch::Tensor w = weight_bf16.contiguous();
  const int64_t tokens = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t experts = w.size(0);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty({tokens, experts}, x.options().dtype(torch::kFloat32));
  if (tokens == 0) return out;
  constexpr int kTileM = 6;
  const auto stream = current_musa_stream(x.device());
  if (hidden >= 1024 && tokens <= 48 && experts <= 512) {
    auto& sc = get_w5l_splitk_scratch(x.device());
    const dim3 grid(static_cast<uint32_t>((experts + 7) / 8), 4,
                    static_cast<uint32_t>((tokens + kTileM - 1) / kTileM));
    w5l_bf16_gemv_sk_partials_kernel<kTileM, 4><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const uint16_t*>(w.data_ptr<c10::BFloat16>()),
        sc.gate_part.data_ptr<float>(),
        tokens, experts, hidden);
    const uint32_t rblk = static_cast<uint32_t>((tokens * experts + 255) / 256);
    w5l_sk_reduce_f32_kernel<4><<<rblk, 256, 0, stream>>>(
        sc.gate_part.data_ptr<float>(), out.data_ptr<float>(), tokens, experts);
  } else {
    const dim3 grid(static_cast<uint32_t>((experts + 7) / 8), 1,
                    static_cast<uint32_t>((tokens + kTileM - 1) / kTileM));
    w5l_bf16_gemv_sk_partials_kernel<kTileM, 1><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const uint16_t*>(w.data_ptr<c10::BFloat16>()),
        out.data_ptr<float>(),
        tokens, experts, hidden);
  }
  check_musa_kernel_launch("v13_dsv41_gate_gemv_bf16_fp32");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_dsv41_gate_topk_vbias(
    const torch::Tensor& logits,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    int64_t topk,
    bool normalize,
    double scale) {
  const torch::Tensor lc = logits.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const torch::Tensor vbc = vision_bias.defined() ? vision_bias.contiguous() : vision_bias;
  const torch::Tensor idc = input_ids.defined() ? input_ids.contiguous() : input_ids;
  const int64_t tokens = lc.size(0);
  const int32_t experts = static_cast<int32_t>(lc.size(1));
  CHECK_LE(experts, 512);
  torch::DeviceGuard guard(lc.device());
  torch::Tensor w_out = torch::empty({tokens, topk}, lc.options().dtype(torch::kFloat32));
  torch::Tensor i_out = torch::empty({tokens, topk}, lc.options().dtype(torch::kInt64));
  if (tokens == 0) return {std::move(w_out), std::move(i_out)};
  const dim3 grid(static_cast<uint32_t>((tokens + 3) / 4));
  const dim3 block(32, 4);
  const auto stream = current_musa_stream(lc.device());
  const float* vb_ptr = vbc.defined() ? vbc.data_ptr<float>() : nullptr;
  auto launch = [&](auto* id_ptr) {
    using IdT = std::remove_const_t<std::remove_pointer_t<decltype(id_ptr)>>;
    if (experts <= 128) {
      w5b_gate_topk_vbias_kernel<4, IdT><<<grid, block, 0, stream>>>(
          lc.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr, id_ptr,
          image_token_id, w_out.data_ptr<float>(), i_out.data_ptr<int64_t>(),
          tokens, experts, static_cast<int32_t>(topk), normalize, w5l_to_f32(scale));
    } else if (experts <= 384) {
      w5b_gate_topk_vbias_kernel<12, IdT><<<grid, block, 0, stream>>>(
          lc.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr, id_ptr,
          image_token_id, w_out.data_ptr<float>(), i_out.data_ptr<int64_t>(),
          tokens, experts, static_cast<int32_t>(topk), normalize, w5l_to_f32(scale));
    } else {
      w5b_gate_topk_vbias_kernel<16, IdT><<<grid, block, 0, stream>>>(
          lc.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr, id_ptr,
          image_token_id, w_out.data_ptr<float>(), i_out.data_ptr<int64_t>(),
          tokens, experts, static_cast<int32_t>(topk), normalize, w5l_to_f32(scale));
    }
    check_musa_kernel_launch("v13_dsv41_gate_topk_vbias");
  };
  if (!idc.defined()) {
    launch(static_cast<const int64_t*>(nullptr));
  } else if (idc.scalar_type() == torch::kInt32) {
    launch(idc.data_ptr<int32_t>());
  } else {
    launch(idc.data_ptr<int64_t>());
  }
  return {std::move(w_out), std::move(i_out)};
}

torch::Tensor v13_mhc_pre_combine_rmsnorm(const torch::Tensor& residual,
                                          const torch::Tensor& carried_pre,
                                          const torch::Tensor& norm_weight,
                                          double eps) {
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = carried_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(rc.size(1), 4);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor out = torch::empty({rows, hidden}, rc.options());
  if (rows == 0) return out;
  static const bool w7f_pre_reg = []() {
    const char* e = std::getenv("XLLM_DSV41_W7F_MHC_POSTNORM_REG");
    return !(e && e[0] == '0');
  }();
  if (w7f_pre_reg && hidden == 5120) {
    w7f_mhc_pre_combine_rmsnorm_reg_kernel<<<static_cast<uint32_t>(rows), 128, 0,
                                             current_musa_stream(rc.device())>>>(
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  } else {
    const size_t smem = static_cast<size_t>((hidden + 8) * sizeof(float));
    w5b_mhc_pre_combine_rmsnorm_kernel<<<static_cast<uint32_t>(rows), 256, smem,
                                         current_musa_stream(rc.device())>>>(
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  }
  check_musa_kernel_launch("v13_mhc_pre_combine_rmsnorm");
  return out;
}

torch::Tensor v13_mhc_post_fast(const torch::Tensor& value,
                                const torch::Tensor& residual,
                                const torch::Tensor& post,
                                const torch::Tensor& comb) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = post.contiguous();
  const torch::Tensor cc = comb.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor out = torch::empty_like(rc);
  if (rows == 0) return out;
  const int64_t vec_cols = hidden >> 3;
  const dim3 grid(static_cast<uint32_t>((vec_cols + 63) / 64), static_cast<uint32_t>(rows));
  w5b_mhc_post_fast_kernel<<<grid, 64, 0, current_musa_stream(rc.device())>>>(
      vc.data_ptr<c10::BFloat16>(),
      rc.data_ptr<c10::BFloat16>(),
      pc.data_ptr<float>(),
      cc.data_ptr<float>(),
      out.data_ptr<c10::BFloat16>(),
      hidden);
  check_musa_kernel_launch("v13_mhc_post_fast");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_mhc_post_and_pre_norm(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = attn_post.contiguous();
  const torch::Tensor cc = attn_comb.contiguous();
  const torch::Tensor apc = attn_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor res1 = torch::empty_like(rc);
  torch::Tensor ffn_norm = torch::empty({rows, hidden}, rc.options());
  if (rows == 0) return {std::move(res1), std::move(ffn_norm)};
  static const bool w7f_post_reg = []() {
    const char* e = std::getenv("XLLM_DSV41_W7F_MHC_POSTNORM_REG");
    return !(e && e[0] == '0');
  }();
  if (w7f_post_reg && hidden == 5120) {
    w7f_mhc_post_and_pre_norm_reg_kernel<<<static_cast<uint32_t>(rows), 128, 0,
                                           current_musa_stream(rc.device())>>>(
        vc.data_ptr<c10::BFloat16>(),
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        cc.data_ptr<float>(),
        apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        res1.data_ptr<c10::BFloat16>(),
        ffn_norm.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  } else {
    const size_t smem = static_cast<size_t>((hidden + 8) * sizeof(float));
    w5b_mhc_post_and_pre_norm_kernel<<<static_cast<uint32_t>(rows), 256, smem,
                                       current_musa_stream(rc.device())>>>(
        vc.data_ptr<c10::BFloat16>(),
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        cc.data_ptr<float>(),
        apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        res1.data_ptr<c10::BFloat16>(),
        ffn_norm.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  }
  check_musa_kernel_launch("v13_mhc_post_and_pre_norm");
  return {std::move(res1), std::move(ffn_norm)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_dot_sinkhorn_decode(const torch::Tensor& residual_flat,
                            const torch::Tensor& fn_bf16,
                            const torch::Tensor& scale,
                            const torch::Tensor& base,
                            double norm_eps,
                            int64_t sinkhorn_iters,
                            double sinkhorn_eps) {
  const torch::Tensor rc = residual_flat.contiguous();
  const torch::Tensor fc = fn_bf16.contiguous();
  const torch::Tensor sc = scale.contiguous();
  const torch::Tensor bc = base.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t width = rc.size(1);
  CHECK_EQ(fc.size(0), 24);
  CHECK_EQ(fc.size(1), width);
  CHECK_EQ(width % 8, 0);
  torch::DeviceGuard guard(rc.device());
  const auto f32 = rc.options().dtype(torch::kFloat32);
  constexpr int64_t kSplits = 16;
  constexpr int kTileM = 6;
  torch::Tensor partial = torch::empty({kSplits, rows, 24}, f32);
  torch::Tensor sq_sum = torch::empty({kSplits, rows}, f32);
  torch::Tensor pre = torch::empty({rows, 4}, f32);
  torch::Tensor post = torch::empty({rows, 4}, f32);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32);
  if (rows == 0) return {std::move(pre), std::move(post), std::move(comb)};
  const auto stream = current_musa_stream(rc.device());
  const dim3 grid1(static_cast<uint32_t>(kSplits), 6u,
                   static_cast<uint32_t>((rows + kTileM - 1) / kTileM));
  w5b_mhc_dot_bf16_splitk_kernel<kTileM><<<grid1, 128, 0, stream>>>(
      rc.data_ptr<c10::BFloat16>(),
      fc.data_ptr<c10::BFloat16>(),
      partial.data_ptr<float>(),
      sq_sum.data_ptr<float>(),
      rows, width, kSplits);
  check_musa_kernel_launch("w5b_mhc_dot_bf16_splitk");
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      partial.data_ptr<float>(),
      sq_sum.data_ptr<float>(),
      sc.data_ptr<float>(),
      bc.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows, kSplits, w5l_to_f32(width),
      w5l_to_f32(norm_eps), sinkhorn_iters, w5l_to_f32(sinkhorn_eps));
  check_musa_kernel_launch("w5b_mhc_dot_sinkhorn_reduce");
  return {std::move(pre), std::move(post), std::move(comb)};
}

torch::Tensor v13_fp8_block32_gemm_bf16(const torch::Tensor& input_bf16,
                                        const torch::Tensor& weight_fp8,
                                        const torch::Tensor& scale_fp32) {
  const torch::Tensor x = input_bf16.contiguous();
  const torch::Tensor w = weight_fp8.contiguous();
  const torch::Tensor s = scale_fp32.contiguous();
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  CHECK_EQ(w.size(1), K);
  CHECK_EQ(K % 32, 0);
  CHECK_EQ(N % 32, 0);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty({M, N}, x.options());
  if (M == 0) return out;
  constexpr int kTileM = 6;
  const dim3 grid(static_cast<uint32_t>((N + 7) / 8),
                  static_cast<uint32_t>((M + kTileM - 1) / kTileM));
  w5b_fp8_block32_gemm_bf16_kernel<kTileM><<<grid, 256, 0, current_musa_stream(x.device())>>>(
      x.data_ptr<c10::BFloat16>(),
      static_cast<const uint8_t*>(w.data_ptr()),
      s.data_ptr<float>(),
      out.data_ptr<c10::BFloat16>(),
      M, N, K);
  check_musa_kernel_launch("v13_fp8_block32_gemm_bf16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_dspark_markov_local_argmax(
    const torch::Tensor& base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits) {
  const torch::Tensor bl = base_logits.contiguous();
  const torch::Tensor pv = prev_ids.to(torch::kInt64).contiguous();
  const torch::Tensor em = markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t v_full = bl.size(1);
  const int64_t v_local = hd.size(0);
  const int64_t rank_dim = hd.size(1);
  CHECK_EQ(rank_dim % 8, 0);
  torch::DeviceGuard guard(bl.device());
  constexpr int64_t kBlocks = 64;
  torch::Tensor p_vals = torch::empty({B, kBlocks}, bl.options().dtype(torch::kFloat32));
  torch::Tensor p_idxs = torch::empty({B, kBlocks}, bl.options().dtype(torch::kInt64));
  torch::Tensor out_val = torch::empty({B}, bl.options().dtype(torch::kFloat32));
  torch::Tensor out_idx = torch::empty({B}, bl.options().dtype(torch::kInt64));
  if (B == 0) return {std::move(out_val), std::move(out_idx)};
  const auto stream = current_musa_stream(bl.device());
  const dim3 grid1(static_cast<uint32_t>(kBlocks), static_cast<uint32_t>(B));
  const size_t smem = static_cast<size_t>(rank_dim * sizeof(float));
  if (bl.scalar_type() == torch::kBFloat16) {
    w5b_dspark_markov_local_stage1_kernel<c10::BFloat16><<<grid1, 256, smem, stream>>>(
        bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
        em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int64_t>(),
        v_full, v_local, vocab_offset, rank_dim, fp32_logits);
  } else {
    w5b_dspark_markov_local_stage1_kernel<float><<<grid1, 256, smem, stream>>>(
        bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
        em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int64_t>(),
        v_full, v_local, vocab_offset, rank_dim, fp32_logits);
  }
  check_musa_kernel_launch("w5b_dspark_markov_local_stage1");
  w5b_dspark_argmax_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      p_vals.data_ptr<float>(), p_idxs.data_ptr<int64_t>(),
      out_val.data_ptr<float>(), out_idx.data_ptr<int64_t>(), kBlocks);
  check_musa_kernel_launch("w5b_dspark_markov_local_reduce");
  return {std::move(out_val), std::move(out_idx)};
}

torch::Tensor v13_dspark_reduce_tp_argmax(const torch::Tensor& gathered_vals,
                                          const torch::Tensor& gathered_idxs) {
  // gathered_vals: [B, world] fp32, gathered_idxs: [B, world] int64
  const torch::Tensor vc = gathered_vals.contiguous();
  const torch::Tensor ic = gathered_idxs.contiguous();
  const int64_t B = vc.size(0);
  const int64_t W = vc.size(1);
  torch::DeviceGuard guard(vc.device());
  torch::Tensor out = torch::empty({B}, ic.options());
  if (B == 0) return out;
  w5b_dspark_argmax_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0,
                                    current_musa_stream(vc.device())>>>(
      vc.data_ptr<float>(), ic.data_ptr<int64_t>(),
      nullptr, out.data_ptr<int64_t>(), W);
  check_musa_kernel_launch("v13_dspark_reduce_tp_argmax");
  return out;
}

// Wave 5C-OPT6: Fused local-shard Markov argmax -> packed [B, 4] int32 & direct global reduce!
// Wave 5D-1: Use 32-bit int32_t for all __shfl_xor_sync ops on MUSA mp_31!
template <typename LogitType>
__global__ void w5c_dspark_markov_local_stage1_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const int64_t* __restrict__ prev_ids,             // [B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, R]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, R]
    float* __restrict__ part_vals,                    // [B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    int64_t rank_dim,
    bool fp32_logits) {
  extern __shared__ float s_emb[];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t prev = prev_ids[b];
  const c10::BFloat16* emb_row = m_embed + prev * rank_dim;
  for (int64_t d = threadIdx.x; d < rank_dim; d += blockDim.x) {
    s_emb[d] = w5l_to_f32(emb_row[d]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const int64_t vec_rank = rank_dim >> 3;

  float best_v = -INFINITY;
  int32_t best_i = 0;

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8* h_vec = reinterpret_cast<const W5eBf16Vec8*>(m_head + v * rank_dim);
    float dot = 0.0f;
    for (int64_t c = lane; c < vec_rank; c += 32) {
      const W5eBf16Vec8 hraw = h_vec[c];
      const int64_t base = c << 3;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot += s_emb[base + i] * w5l_to_f32(hraw.elem[i]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
    }
    if (lane == 0) {
      const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
      float total;
      if (fp32_logits) {
        total = w5l_to_f32(bl_row[v]) + bias_val;
      } else {
        total = w5l_to_f32(w5l_to_bf16(
            w5l_to_f32(bl_row[v]) + bias_val));
      }
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx = b * static_cast<int64_t>(gridDim.x) + static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}

// Wave 6P-4: Shared-weight multi-row Markov kernel for B=2,3,4 (rank_dim==256)!
// Streams 8.27 MB markov_head_shard_ ONCE across all B rows instead of B independent times (4x less HBM read at C=4!).
// 100% bit-exact with w5c_dspark_markov_local_stage1_kernel.
template <typename LogitType, int B>
__global__ void __launch_bounds__(256) w6p_dspark_markov_shared_b_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const int64_t* __restrict__ prev_ids,             // [B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    float* __restrict__ part_vals,                    // [B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_emb[B][256];
  __shared__ float s_val[B][8];
  __shared__ int32_t s_idx[B][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int64_t prev = prev_ids[b];
    s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[B];
  int32_t best_i[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        d += s_emb[b][base + i] * hv[i];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
        const float blv = w5l_to_f32(local_base_logits[b * v_local + v]);
        const float total = fp32_logits
            ? (blv + bias_val)
            : w5l_to_f32(w5l_to_bf16(blv + bias_val));
        if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
          best_v[b] = total;
          best_i[b] = gidx;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();

  if (warp < B) {
    const int b = warp;
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx = static_cast<int64_t>(b) * static_cast<int64_t>(gridDim.x) +
                              static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}


template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) w7a_dspark_markov_shared_b_chunk_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local]
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    float* __restrict__ part_vals,                    // [total_B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [total_B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t total_B,
    bool fp32_logits) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;
  __shared__ float s_emb[kB][256];
  __shared__ float s_val[kB][8];
  __shared__ int32_t s_idx[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[kB];
  int32_t best_i[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < b_rem) {
          const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
          const float blv = w5l_to_f32(local_base_logits[(b_base + b) * v_local + v]);
          const float total = fp32_logits
              ? (blv + bias_val)
              : w5l_to_f32(w5l_to_bf16(blv + bias_val));
          if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
            best_v[b] = total;
            best_i[b] = gidx;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();

  if (warp < b_rem) {
    const int b = warp;
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx = static_cast<int64_t>(b_base + b) * static_cast<int64_t>(gridDim.x) +
                              static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}

__global__ void w5c_dspark_pack_reduce_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ packed_out,  // [B, 4]: col0=float bits, col1=int32 idx, col2..3=0
    int64_t k_blocks) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = threadIdx.x;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int64_t i = lane; i < k_blocks; i += 32) {
    const float v = part_vals[b * k_blocks + i];
    const int32_t idx = part_idxs[b * k_blocks + i];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(best_v);
    dst[1] = best_i;
    dst[2] = 0;
    dst[3] = 0;
  }
}

__global__ void w5c_dspark_reduce_tp_packed_kernel(
    const int32_t* __restrict__ gathered_packed,  // [world, B, 4]
    int64_t* __restrict__ prev_out,               // [B]
    int64_t* __restrict__ tokens_out,             // [B, n_spec]
    int64_t B,
    int64_t world,
    int64_t n_spec,
    int64_t step_col) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = threadIdx.x;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  if (lane < world) {
    const int32_t* src = gathered_packed + (static_cast<int64_t>(lane) * B + b) * 4;
    best_v = __int_as_float(src[0]);
    best_i = src[1];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    const int64_t winner = static_cast<int64_t>(best_i);
    prev_out[b] = winner;
    tokens_out[b * n_spec + step_col] = winner;
  }
}


template <typename LogitType>
__global__ void w5g_dspark_add_argmax_pack_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const c10::BFloat16* __restrict__ bias_bf16,      // [B, V_local]
    int32_t* __restrict__ packed_out,                 // [B, 4]
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        const int32_t g1 = g0 + 1;
        if (t0 > best_v || (t0 == best_v && g0 < best_i)) { best_v = t0; best_i = g0; }
        if (t1 > best_v || (t1 == best_v && g1 < best_i)) { best_v = t1; best_i = g1; }
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) { best_v = total; best_i = gidx; }
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) { best_v = total; best_i = gidx; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      int32_t* dst = packed_out + b * 4;
      dst[0] = __float_as_int(wv);
      dst[1] = wi;
      dst[2] = 0;
      dst[3] = 0;
    }
  }
}

// Wave 8L-2: 60-block Split-V deterministic Add+Argmax for batched Markov (saturates all 60 MPs at B=1..16!)
template <typename LogitType>
__global__ void __launch_bounds__(256) w8l_dspark_add_argmax_split_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const c10::BFloat16* __restrict__ bias_bf16,      // [B, V_local]
    float* __restrict__ part_vals,                    // [B, 32]
    int32_t* __restrict__ part_idxs,                  // [B, 32]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t splits,
    bool fp32_logits) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t b = bid / splits;
  const int32_t sp = bid - b * splits;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + static_cast<int64_t>(b) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + static_cast<int64_t>(b) * v_local;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const int64_t v_per = (vec_v + splits - 1) / splits;
    const int64_t c_beg = static_cast<int64_t>(sp) * v_per;
    const int64_t c_end = (c_beg + v_per < vec_v) ? (c_beg + v_per) : vec_v;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c_beg + tid; c < c_end; c += 256) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        const int32_t g1 = g0 + 1;
        if (t0 > best_v || (t0 == best_v && g0 < best_i)) { best_v = t0; best_i = g0; }
        if (t1 > best_v || (t1 == best_v && g1 < best_i)) { best_v = t1; best_i = g1; }
      }
    }
    if (sp == splits - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += 256) {
        const float bv = w5l_to_f32(bs_row[v]);
        const float total = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                        : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
        const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
        if (total > best_v || (total == best_v && gidx < best_i)) { best_v = total; best_i = gidx; }
      }
    }
  } else {
    const int64_t v_per = (v_local + splits - 1) / splits;
    const int64_t v_beg = static_cast<int64_t>(sp) * v_per;
    const int64_t v_end = (v_beg + v_per < v_local) ? (v_beg + v_per) : v_local;
    for (int64_t v = v_beg + tid; v < v_end; v += 256) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) { best_v = total; best_i = gidx; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
      part_vals[b * 32 + sp] = wv;
      part_idxs[b * 32 + sp] = wi;
    }
  }
}

__global__ void __launch_bounds__(32) w8l_dspark_add_argmax_reduce_kernel(
    const float* __restrict__ part_vals,    // [B, 32]
    const int32_t* __restrict__ part_idxs,  // [B, 32]
    int32_t* __restrict__ packed_out,       // [B, 4]
    int32_t splits) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  float wv = (lane < splits) ? part_vals[b * 32 + lane] : -INFINITY;
  int32_t wi = (lane < splits) ? part_idxs[b * 32 + lane] : 0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
  }
  if (lane == 0) {
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(wv);
    dst[1] = wi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

// Wave 5R-3a: 60-block 1-wave single-kernel B=1 Markov + last-block L2 reduce (zero spin, -5 launches!)
template <typename LogitType>
__global__ void __launch_bounds__(256) w5r_dspark_markov_single_b1_kernel(
    const LogitType* __restrict__ local_base_logits,
    const int64_t* __restrict__ prev_ids,
    const c10::BFloat16* __restrict__ m_embed,
    const c10::BFloat16* __restrict__ m_head,
    uint32_t* __restrict__ part_vals_u32,
    int32_t* __restrict__ part_idxs,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ packed_out,
    int64_t v_local,
    int64_t vocab_offset,
    int64_t rank_dim,
    bool fp32_logits) {
  extern __shared__ float s_emb[];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ uint32_t s_is_last;

  const int64_t prev = prev_ids[0];
  const c10::BFloat16* emb_row = m_embed + prev * rank_dim;
  for (int64_t d = threadIdx.x; d < rank_dim; d += blockDim.x) {
    s_emb[d] = w5l_to_f32(emb_row[d]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const int64_t vec_rank = rank_dim >> 3;

  float best_v = -INFINITY;
  int32_t best_i = 0;

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const uint4* h_vec = reinterpret_cast<const uint4*>(m_head + v * rank_dim);
    float dot = 0.0f;
    for (int64_t c = lane; c < vec_rank; c += 32) {
      const uint4 hv = h_vec[c];
      const int64_t base = c << 3;
      dot = fmaf(s_emb[base + 0], __uint_as_float((hv.x & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 1], __uint_as_float(hv.x & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 2], __uint_as_float((hv.y & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 3], __uint_as_float(hv.y & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 4], __uint_as_float((hv.z & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 5], __uint_as_float(hv.z & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 6], __uint_as_float((hv.w & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 7], __uint_as_float(hv.w & 0xffff0000u), dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
    }
    if (lane == 0) {
      const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
      float total;
      if (fp32_logits) {
        total = w5l_to_f32(local_base_logits[v]) + bias_val;
      } else {
        total = w5l_to_f32(w5l_to_bf16(w5l_to_f32(local_base_logits[v]) + bias_val));
      }
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      *reinterpret_cast<volatile uint32_t*>(part_vals_u32 + blockIdx.x) = __float_as_uint(wv);
      *reinterpret_cast<volatile int32_t*>(part_idxs + blockIdx.x) = wi;
      __threadfence();
      const uint32_t ticket = atomicAdd(done_cnt, 1u) + 1u;
      s_is_last = ((ticket % gridDim.x) == 0u) ? 1u : 0u;
    }
  }
  __syncthreads();
  if (s_is_last && warp == 0) {
    __threadfence();
    float gv = -INFINITY;
    int32_t gi = 0;
    for (uint32_t i = lane; i < gridDim.x; i += 32u) {
      const float v = __uint_as_float(*reinterpret_cast<const volatile uint32_t*>(part_vals_u32 + i));
      const int32_t idx = *reinterpret_cast<const volatile int32_t*>(part_idxs + i);
      if (v > gv || (v == gv && idx < gi)) {
        gv = v;
        gi = idx;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off, 32);
      if (ov > gv || (ov == gv && oi < gi)) {
        gv = ov;
        gi = oi;
      }
    }
    if (lane == 0) {
      packed_out[0] = __float_as_int(gv);
      packed_out[1] = gi;
      packed_out[2] = 0;
      packed_out[3] = 0;
    }
  }
}


// Wave 8E-2: 60-CTA Single-Kernel Batched DSpark Markov + Argmax for B=1..16, rank_dim==256!
// Reads m_head [16160, 256] (8.27 MB) ONCE across ALL B rows simultaneously, 0 HBM intermediates!
template <typename LogitType>
__global__ void __launch_bounds__(256) w8_dspark_markov_single_batched_r256_kernel(
    const LogitType* __restrict__ local_base_logits,
    const int64_t* __restrict__ prev_ids,
    const c10::BFloat16* __restrict__ m_embed,
    const c10::BFloat16* __restrict__ m_head,
    uint32_t* __restrict__ part_vals_u32,  // [16, 60]
    int32_t* __restrict__ part_idxs,       // [16, 60]
    uint32_t* __restrict__ done_cnt,       // [1]
    int32_t* __restrict__ packed_out,      // [B, 4]
    int32_t B,
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_emb[16][256];
  __shared__ float s_val[16][8];
  __shared__ int32_t s_idx[16][8];
  __shared__ uint32_t s_is_last;

  for (int32_t b = 0; b < B; ++b) {
    const int64_t prev = prev_ids[b];
    const c10::BFloat16* emb_row = m_embed + prev * 256;
    s_emb[b][threadIdx.x] = w5l_to_f32(emb_row[threadIdx.x]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t base = lane << 3;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[16];
  int32_t best_i[16];
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const uint4 hv = __ldg(reinterpret_cast<const uint4*>(m_head + v * 256) + lane);
    const float h0 = __uint_as_float((hv.x & 0xffffu) << 16);
    const float h1 = __uint_as_float(hv.x & 0xffff0000u);
    const float h2 = __uint_as_float((hv.y & 0xffffu) << 16);
    const float h3 = __uint_as_float(hv.y & 0xffff0000u);
    const float h4 = __uint_as_float((hv.z & 0xffffu) << 16);
    const float h5 = __uint_as_float(hv.z & 0xffff0000u);
    const float h6 = __uint_as_float((hv.w & 0xffffu) << 16);
    const float h7 = __uint_as_float(hv.w & 0xffff0000u);
    const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
    for (int32_t b = 0; b < B; ++b) {
      const float* eb = &s_emb[b][base];
      float dot = fmaf(eb[0], h0, fmaf(eb[1], h1, fmaf(eb[2], h2, fmaf(eb[3], h3,
                  fmaf(eb[4], h4, fmaf(eb[5], h5, fmaf(eb[6], h6, eb[7] * h7)))))));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0) {
        const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
        const float base_l = w5l_to_f32(local_base_logits[b * v_local + v]);
        const float total = fp32_logits ? (base_l + bias_val)
                                        : w5l_to_f32(w5l_to_bf16(base_l + bias_val));
        if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
          best_v[b] = total;
          best_i[b] = gidx;
        }
      }
    }
  }
  if (lane == 0) {
    for (int32_t b = 0; b < B; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();
  // Reduce 8 warps per b across warps 0..7 in parallel!
  for (int32_t b = warp; b < B; b += 8) {
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
      *reinterpret_cast<volatile uint32_t*>(part_vals_u32 + b * 64 + blockIdx.x) = __float_as_uint(wv);
      *reinterpret_cast<volatile int32_t*>(part_idxs + b * 64 + blockIdx.x) = wi;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t ticket = atomicAdd(done_cnt, 1u) + 1u;
    s_is_last = ((ticket % gridDim.x) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (s_is_last) {
    __threadfence();
    for (int32_t b = warp; b < B; b += 8) {
      float gv = -INFINITY;
      int32_t gi = 0;
      for (uint32_t i = lane; i < gridDim.x; i += 32u) {
        const float v = __uint_as_float(*reinterpret_cast<const volatile uint32_t*>(part_vals_u32 + b * 64 + i));
        const int32_t idx = *reinterpret_cast<const volatile int32_t*>(part_idxs + b * 64 + i);
        if (v > gv || (v == gv && idx < gi)) { gv = v; gi = idx; }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off, 32);
        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
      }
      if (lane == 0) {
        packed_out[b * 4 + 0] = __float_as_int(gv);
        packed_out[b * 4 + 1] = gi;
        packed_out[b * 4 + 2] = 0;
        packed_out[b * 4 + 3] = 0;
      }
    }
  }
}


// =============================================================================
// Wave 5B-1: Single-Wave 60-Block INT8 Fused Draft Markov (argmax & top2)
// 2x lower HBM weight bandwidth (8.27MB -> 4.14MB), zero allocs, MUSA Graph safe!
// =============================================================================
namespace {

struct MkMarkovI8Entry {
  const void* bf16_ptr = nullptr;
  torch::Tensor w_i8;     // [V_local, 256] int8
  torch::Tensor w_scale;  // [V_local] float32
};

struct MkMarkovI8Scratch {
  std::mutex mu;
  MkMarkovI8Entry cache;
  torch::Tensor part_packed;  // [16 * 64 * 4] int32
};

static std::pair<const int8_t*, const float*> mk_get_markov_i8_cached(
    const torch::Tensor& hd_bf16,
    int32_t** out_part_ptr) {
  static std::mutex g_mu;
  static std::unordered_map<int32_t, std::unique_ptr<MkMarkovI8Scratch>> g_map;
  const int32_t dev = hd_bf16.device().index();
  MkMarkovI8Scratch* sc = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto& ptr = g_map[dev];
    if (!ptr) ptr = std::make_unique<MkMarkovI8Scratch>();
    sc = ptr.get();
  }
  std::lock_guard<std::mutex> lk(sc->mu);
  if (!sc->part_packed.defined()) {
    sc->part_packed = torch::empty(
        {16 * 64 * 4},
        torch::TensorOptions().dtype(torch::kInt32).device(hd_bf16.device()));
  }
  *out_part_ptr = sc->part_packed.data_ptr<int32_t>();
  const void* cur_ptr = hd_bf16.data_ptr();
  if (sc->cache.bf16_ptr == cur_ptr && sc->cache.w_i8.defined()) {
    return {sc->cache.w_i8.data_ptr<int8_t>(), sc->cache.w_scale.data_ptr<float>()};
  }
  torch::Tensor wf = hd_bf16.to(torch::kFloat32);
  torch::Tensor sn =
      (std::get<0>(wf.abs().max(/*dim=*/1)) / 127.0f).clamp_min(1.0e-12f).contiguous();
  torch::Tensor wi8 =
      torch::round(wf / sn.unsqueeze(1)).clamp(-127.0f, 127.0f).to(torch::kInt8).contiguous();
  sc->cache.bf16_ptr = cur_ptr;
  sc->cache.w_i8 = std::move(wi8);
  sc->cache.w_scale = std::move(sn);
  LOG_FIRST_N(INFO, 2) << "V41_MK_MARKOV_I8_WEIGHTS_READY dev=" << dev
                       << " V=" << hd_bf16.size(0) << " R=" << hd_bf16.size(1);
  return {sc->cache.w_i8.data_ptr<int8_t>(), sc->cache.w_scale.data_ptr<float>()};
}

template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) mk_dspark_markov_i8_argmax_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local] strided
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const int8_t* __restrict__ m_head_i8,             // [V_local, 256]
    const float* __restrict__ m_head_sc,              // [V_local]
    int32_t* __restrict__ part_packed,                // [total_B, gridX, 4]
    int64_t v_local,
    int64_t bl_stride,
    int64_t vocab_offset,
    int32_t total_B) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;

  __shared__ float s_emb[kB][256];
  __shared__ float s_v1[kB][8];
  __shared__ int32_t s_i1[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float v1[kB];
  int32_t i1[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    v1[b] = -INFINITY;
    i1[b] = 0x7fffffff;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    union { int2 i2; int8_t c[8]; } wu;
    wu.i2 = reinterpret_cast<const int2*>(m_head_i8 + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = static_cast<float>(wu.c[i]);
    const float sc = m_head_sc[v];

#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      if (lane == 0 && b < b_rem) {
        const float bl = w5l_to_f32(
            local_base_logits[static_cast<int64_t>(b_base + b) * bl_stride + v]);
        const float score = bl + d * sc;
        const int32_t gid = static_cast<int32_t>(vocab_offset + v);
        if (score > v1[b] || (score == v1[b] && gid < i1[b])) {
          v1[b] = score;
          i1[b] = gid;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_v1[b][warp] = v1[b];
      s_i1[b][warp] = i1[b];
    }
  }
  __syncthreads();

  if (tid < kB && tid < b_rem) {
    const int b = tid;
    float bv = s_v1[b][0];
    int32_t bi = s_i1[b][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float ov = s_v1[b][w];
      const int32_t oi = s_i1[b][w];
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int32_t* dst = part_packed + (static_cast<int64_t>(b_base + b) * gridDim.x + blockIdx.x) * 4;
    dst[0] = __float_as_int(bv);
    dst[1] = bi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

__global__ void __launch_bounds__(64) mk_dspark_markov_i8_argmax_reduce_kernel(
    const int32_t* __restrict__ part_packed,  // [B, gx, 4]
    int32_t* __restrict__ packed_out,         // [B, 4]
    int32_t gx) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float wv = -INFINITY;
  int32_t wi = 0x7fffffff;
  if (tid < gx) {
    const int32_t* src = part_packed + (static_cast<int64_t>(b) * gx + tid) * 4;
    wv = __int_as_float(src[0]);
    wi = src[1];
  }
  __shared__ float sv[2];
  __shared__ int32_t si[2];
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
  }
  if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
  __syncthreads();
  if (tid == 0) {
    float bv = sv[0];
    int32_t bi = si[0];
    if (sv[1] > bv || (sv[1] == bv && si[1] < bi)) { bv = sv[1]; bi = si[1]; }
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(bv);
    dst[1] = bi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) mk_dspark_markov_i8_top2_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local] strided
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const int8_t* __restrict__ m_head_i8,             // [V_local, 256]
    const float* __restrict__ m_head_sc,              // [V_local]
    int32_t* __restrict__ part_packed,                // [total_B, gridX, 4]
    int64_t v_local,
    int64_t bl_stride,
    int64_t vocab_offset,
    int32_t total_B) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;

  __shared__ float s_emb[kB][256];
  __shared__ float s_v1[kB][8], s_v2[kB][8];
  __shared__ int32_t s_i1[kB][8], s_i2[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float v1[kB], v2[kB];
  int32_t i1[kB], i2[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    v1[b] = -INFINITY; v2[b] = -INFINITY;
    i1[b] = 0x7fffffff; i2[b] = 0x7fffffff;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    union { int2 i2; int8_t c[8]; } wu;
    wu.i2 = reinterpret_cast<const int2*>(m_head_i8 + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = static_cast<float>(wu.c[i]);
    const float sc = m_head_sc[v];

#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      if (lane == 0 && b < b_rem) {
        const float bl = w5l_to_f32(
            local_base_logits[static_cast<int64_t>(b_base + b) * bl_stride + v]);
        const float score = bl + d * sc;
        const int32_t gid = static_cast<int32_t>(vocab_offset + v);
        if (score > v1[b] || (score == v1[b] && gid < i1[b])) {
          v2[b] = v1[b]; i2[b] = i1[b];
          v1[b] = score; i1[b] = gid;
        } else if (score > v2[b] || (score == v2[b] && gid < i2[b])) {
          v2[b] = score; i2[b] = gid;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_v1[b][warp] = v1[b]; s_i1[b][warp] = i1[b];
      s_v2[b][warp] = v2[b]; s_i2[b][warp] = i2[b];
    }
  }
  __syncthreads();

  if (tid < kB && tid < b_rem) {
    const int b = tid;
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
    auto push = [&](float v, int32_t idx) {
      if (v > bv1 || (v == bv1 && idx < bi1)) {
        bv2 = bv1; bi2 = bi1; bv1 = v; bi1 = idx;
      } else if (v > bv2 || (v == bv2 && idx < bi2)) {
        bv2 = v; bi2 = idx;
      }
    };
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      push(s_v1[b][w], s_i1[b][w]);
      push(s_v2[b][w], s_i2[b][w]);
    }
    int32_t* dst = part_packed + (static_cast<int64_t>(b_base + b) * gridDim.x + blockIdx.x) * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

}  // namespace

void v13_dspark_markov_local_pack_argmax(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  const torch::Tensor pv = prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em = markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous() ? markov_head_shard : markov_head_shard.contiguous();
  const int64_t B = local_base_logits.size(0);
  const int64_t v_local = hd.size(0);
  const int64_t rank_dim = hd.size(1);
  CHECK_EQ(local_base_logits.size(1), v_local);
  torch::DeviceGuard guard(local_base_logits.device());
  static const bool mk_fast_markov_i8 = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_FAST_MARKOV_I8");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (mk_fast_markov_i8 && B >= 1 && B <= 16 && v_local >= 1024 &&
      rank_dim == 256 && em.size(1) == 256 &&
      em.scalar_type() == torch::kBFloat16 && hd.scalar_type() == torch::kBFloat16 &&
      pv.scalar_type() == torch::kInt64) {
    // Wave 10.5a: Zero-copy strided access on local_base_logits (stride(1)==1), eliminating B>1 .contiguous() copies!
    const torch::Tensor bl_s =
        (local_base_logits.dim() == 2 && local_base_logits.stride(1) == 1)
            ? local_base_logits
            : local_base_logits.contiguous();
    const int64_t bl_stride = bl_s.stride(0);
    const auto stream_mk = current_musa_stream(bl_s.device());
    int32_t* part_ptr = nullptr;
    const auto mk_i8_pair = mk_get_markov_i8_cached(hd, &part_ptr);
    const int8_t* w_i8_ptr = mk_i8_pair.first;
    const float* w_sc_ptr = mk_i8_pair.second;
    const int32_t mps = v13_get_mp_count(bl_s.device());
    const int32_t gx = (B <= 8)
        ? std::max<int32_t>(1, std::min<int32_t>(64, mps))
        : std::max<int32_t>(1, std::min<int32_t>(64, mps / 2));
    auto launch_a1 = [&](auto tag) {
      using LT = decltype(tag);
      const LT* bl_p = bl_s.data_ptr<LT>();
      if (B == 1) {
        mk_dspark_markov_i8_argmax_kernel<LT, 1><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else if (B <= 2) {
        mk_dspark_markov_i8_argmax_kernel<LT, 2><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else if (B <= 4) {
        mk_dspark_markov_i8_argmax_kernel<LT, 4><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else {
        const uint32_t gy = static_cast<uint32_t>((B + 7) / 8);
        mk_dspark_markov_i8_argmax_kernel<LT, 8><<<dim3(gx, gy), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      }
    };
    if (bl_s.scalar_type() == torch::kBFloat16) launch_a1(c10::BFloat16{});
    else launch_a1(float{});
    mk_dspark_markov_i8_argmax_reduce_kernel<<<static_cast<uint32_t>(B), 64, 0, stream_mk>>>(
        part_ptr, packed_out.data_ptr<int32_t>(), gx);
    check_musa_kernel_launch("mk_dspark_markov_i8_argmax");
    LOG_FIRST_N(INFO, 4) << "V41_MK_FAST_MARKOV_I8_ARGMAX_ACTIVE B=" << B
                         << " gx=" << gx << " stride=" << bl_stride;
    return;
  }
  const torch::Tensor bl = local_base_logits.contiguous();
  static const bool tcu_batched_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_DRAFT_MARKOV_TCU_BATCHED");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  static const int64_t w7h_markov_tcu_min_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W7H_MARKOV_TCU_MIN_B");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  static const bool w5r_fast_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_W5R_FAST_DRAFT_MARKOV");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w8_fast_markov_batched = []() {
    const char* e = std::getenv("XLLM_DSV41_W8_FAST_MARKOV_BATCHED");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if (w8_fast_markov_batched && B >= 1 && B <= 16 && rank_dim == 256) {
    struct W8MarkovScratch {
      torch::Tensor vals;
      torch::Tensor idxs;
      torch::Tensor done;
    };
    static std::mutex w8_mk_mu;
    static std::unordered_map<int32_t, W8MarkovScratch> w8_mk_map;
    W8MarkovScratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(w8_mk_mu);
      auto& sc = w8_mk_map[bl.device().index()];
      if (!sc.vals.defined()) {
        sc.vals = torch::zeros({16 * 64}, bl.options().dtype(torch::kInt32));
        sc.idxs = torch::zeros({16 * 64}, bl.options().dtype(torch::kInt32));
        sc.done = torch::zeros({1}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    const auto stream_w8 = current_musa_stream(bl.device());
    const uint32_t w8_blocks = static_cast<uint32_t>(
        std::max<int32_t>(1, std::min<int32_t>(64, v13_get_mp_count(bl.device()))));
    uint32_t* vptr = reinterpret_cast<uint32_t*>(sc_ptr->vals.data_ptr<int32_t>());
    int32_t* iptr = sc_ptr->idxs.data_ptr<int32_t>();
    uint32_t* dptr = reinterpret_cast<uint32_t*>(sc_ptr->done.data_ptr<int32_t>());
    if (bl.scalar_type() == torch::kBFloat16) {
      w8_dspark_markov_single_batched_r256_kernel<c10::BFloat16><<<w8_blocks, 256, 0, stream_w8>>>(
          bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          vptr, iptr, dptr, packed_out.data_ptr<int32_t>(),
          static_cast<int32_t>(B), v_local, vocab_offset, fp32_logits);
    } else {
      w8_dspark_markov_single_batched_r256_kernel<float><<<w8_blocks, 256, 0, stream_w8>>>(
          bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          vptr, iptr, dptr, packed_out.data_ptr<int32_t>(),
          static_cast<int32_t>(B), v_local, vocab_offset, fp32_logits);
    }
    check_musa_kernel_launch("w8_dspark_markov_single_batched_r256");
    return;
  }
  static const bool w8l_fast_markov_split = []() {
    const char* e = std::getenv("XLLM_DSV41_W8L_FAST_MARKOV_SPLIT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if ((tcu_batched_markov && B >= 2) ||
      (w8l_fast_markov_split && B >= 1) ||
      (w7h_markov_tcu_min_b > 0 && B >= w7h_markov_tcu_min_b)) {
    const torch::Tensor emb = torch::embedding(em, pv);
    static const bool w9m_markov_pad16 = []() {
      const char* e = std::getenv("XLLM_DSV41_W9M_MARKOV_PAD16");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    torch::Tensor bias_raw;
    if (w9m_markov_pad16 && B > 0 && B < 16) {
      torch::Tensor emb_pad = torch::zeros({16, emb.size(1)}, emb.options());
      emb_pad.narrow(0, 0, B).copy_(emb);
      bias_raw = torch::linear(emb_pad, hd).narrow(0, 0, B);
    } else {
      bias_raw = torch::linear(emb, hd);
    }
    const torch::Tensor bias = bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
    const auto stream = current_musa_stream(bl.device());
    if (w8l_fast_markov_split && B >= 1 && B <= 16) {
      struct W8lMarkovScratch {
        torch::Tensor vals;
        torch::Tensor idxs;
      };
      static std::mutex w8l_mk_mu;
      static std::unordered_map<int32_t, W8lMarkovScratch> w8l_mk_map;
      W8lMarkovScratch* sc_ptr = nullptr;
      {
        std::lock_guard<std::mutex> lk(w8l_mk_mu);
        auto& sc = w8l_mk_map[bl.device().index()];
        if (!sc.vals.defined()) {
          sc.vals = torch::empty({16 * 32}, bl.options().dtype(torch::kFloat32));
          sc.idxs = torch::empty({16 * 32}, bl.options().dtype(torch::kInt32));
        }
        sc_ptr = &sc;
      }
      const int32_t mps = v13_get_mp_count(bl.device());
      const int32_t splits = std::min<int32_t>(30, std::max<int32_t>(1, mps / static_cast<int32_t>(B)));
      const uint32_t grid = static_cast<uint32_t>(B * splits);
      if (bl.scalar_type() == torch::kBFloat16) {
        w8l_dspark_add_argmax_split_kernel<c10::BFloat16><<<grid, 256, 0, stream>>>(
            bl.data_ptr<c10::BFloat16>(), bias.data_ptr<c10::BFloat16>(),
            sc_ptr->vals.data_ptr<float>(), sc_ptr->idxs.data_ptr<int32_t>(),
            v_local, vocab_offset, splits, fp32_logits);
      } else {
        w8l_dspark_add_argmax_split_kernel<float><<<grid, 256, 0, stream>>>(
            bl.data_ptr<float>(), bias.data_ptr<c10::BFloat16>(),
            sc_ptr->vals.data_ptr<float>(), sc_ptr->idxs.data_ptr<int32_t>(),
            v_local, vocab_offset, splits, fp32_logits);
      }
      w8l_dspark_add_argmax_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
          sc_ptr->vals.data_ptr<float>(), sc_ptr->idxs.data_ptr<int32_t>(),
          packed_out.data_ptr<int32_t>(), splits);
      check_musa_kernel_launch("w8l_dspark_add_argmax_split");
      return;
    }
    if (bl.scalar_type() == torch::kBFloat16) {
      w5g_dspark_add_argmax_pack_kernel<c10::BFloat16><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
          bl.data_ptr<c10::BFloat16>(), bias.data_ptr<c10::BFloat16>(),
          packed_out.data_ptr<int32_t>(), v_local, vocab_offset, fp32_logits);
    } else {
      w5g_dspark_add_argmax_pack_kernel<float><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
          bl.data_ptr<float>(), bias.data_ptr<c10::BFloat16>(),
          packed_out.data_ptr<int32_t>(), v_local, vocab_offset, fp32_logits);
    }
    check_musa_kernel_launch("w5g_dspark_add_argmax_pack");
    return;
  }
  const int32_t mk_mps = v13_get_mp_count(bl.device());
  const int32_t w5r_blocks = std::max<int32_t>(1, std::min<int32_t>(64, mk_mps));
  const int64_t kBlocks = (w5r_fast_markov && B == 1) ? static_cast<int64_t>(w5r_blocks) : 128;
  const auto stream = current_musa_stream(bl.device());
  const size_t smem = static_cast<size_t>(rank_dim * sizeof(float));
  if (w5r_fast_markov && B == 1) {
    // Persistent scratch for 1-wave single-kernel last-block-reduces Markov (zero alloc, -5 launches!)
    struct W5rMarkovScratch {
      torch::Tensor vals;
      torch::Tensor idxs;
      torch::Tensor done;
    };
    static std::mutex mk_mu;
    static std::unordered_map<int32_t, W5rMarkovScratch> mk_map;
    W5rMarkovScratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(mk_mu);
      auto& sc = mk_map[bl.device().index()];
      if (!sc.vals.defined()) {
        sc.vals = torch::zeros({64}, bl.options().dtype(torch::kInt32));
        sc.idxs = torch::zeros({64}, bl.options().dtype(torch::kInt32));
        sc.done = torch::zeros({1}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    uint32_t* vptr = reinterpret_cast<uint32_t*>(sc_ptr->vals.data_ptr<int32_t>());
    int32_t* iptr = sc_ptr->idxs.data_ptr<int32_t>();
    uint32_t* dptr = reinterpret_cast<uint32_t*>(sc_ptr->done.data_ptr<int32_t>());
    if (bl.scalar_type() == torch::kBFloat16) {
      w5r_dspark_markov_single_b1_kernel<c10::BFloat16><<<static_cast<uint32_t>(w5r_blocks), 256, smem, stream>>>(
          bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          vptr, iptr, dptr, packed_out.data_ptr<int32_t>(),
          v_local, vocab_offset, rank_dim, fp32_logits);
    } else {
      w5r_dspark_markov_single_b1_kernel<float><<<static_cast<uint32_t>(w5r_blocks), 256, smem, stream>>>(
          bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          vptr, iptr, dptr, packed_out.data_ptr<int32_t>(),
          v_local, vocab_offset, rank_dim, fp32_logits);
    }
    check_musa_kernel_launch("w5r_dspark_markov_single_b1");
    return;
  }
  static const bool w6p_shared_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_W6P_SHARED_MARKOV_B4");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w6p_shared_markov && rank_dim == 256 && (B == 2 || B == 3 || B == 4)) {
    const int64_t kSharedBlocks = static_cast<int64_t>(std::max<int32_t>(1, mk_mps)) * 2;
    torch::Tensor p_vals = torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kFloat32));
    torch::Tensor p_idxs = torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kInt32));
    auto launch_shared = [&](auto b_tag) {
      constexpr int kB = decltype(b_tag)::value;
      if (bl.scalar_type() == torch::kBFloat16) {
        w6p_dspark_markov_shared_b_kernel<c10::BFloat16, kB><<<kSharedBlocks, 256, 0, stream>>>(
            bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
            em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
            v_local, vocab_offset, fp32_logits);
      } else {
        w6p_dspark_markov_shared_b_kernel<float, kB><<<kSharedBlocks, 256, 0, stream>>>(
            bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
            em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
            v_local, vocab_offset, fp32_logits);
      }
    };
    if (B == 2) launch_shared(std::integral_constant<int, 2>{});
    else if (B == 3) launch_shared(std::integral_constant<int, 3>{});
    else launch_shared(std::integral_constant<int, 4>{});
    check_musa_kernel_launch("w6p_dspark_markov_shared_b");
    w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
        packed_out.data_ptr<int32_t>(), kSharedBlocks);
    check_musa_kernel_launch("w5c_dspark_pack_reduce");
    return;
  }
  static const bool w7a_unlock_m96_mk = []() {
    const char* e = std::getenv("XLLM_DSV41_W7A_UNLOCK_M96");
    return e != nullptr && e[0] == '1';
  }();
  if (w7a_unlock_m96_mk && w6p_shared_markov && rank_dim == 256 && B >= 5 && B <= 16) {
    const int64_t kSharedBlocks = static_cast<int64_t>(std::max<int32_t>(1, mk_mps)) * 2;
    torch::Tensor p_vals = torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kFloat32));
    torch::Tensor p_idxs = torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kInt32));
    const dim3 g(static_cast<uint32_t>(kSharedBlocks), static_cast<uint32_t>((B + 7) / 8));
    if (bl.scalar_type() == torch::kBFloat16) {
      w7a_dspark_markov_shared_b_chunk_kernel<c10::BFloat16, 8><<<g, 256, 0, stream>>>(
          bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
          v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    } else {
      w7a_dspark_markov_shared_b_chunk_kernel<float, 8><<<g, 256, 0, stream>>>(
          bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
          em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
          v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    }
    check_musa_kernel_launch("w7a_dspark_markov_shared_b_chunk");
    w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
        packed_out.data_ptr<int32_t>(), kSharedBlocks);
    check_musa_kernel_launch("w5c_dspark_pack_reduce");
    return;
  }
  torch::Tensor p_vals = torch::empty({B, kBlocks}, bl.options().dtype(torch::kFloat32));
  torch::Tensor p_idxs = torch::empty({B, kBlocks}, bl.options().dtype(torch::kInt32));
  const dim3 grid1(static_cast<uint32_t>(kBlocks), static_cast<uint32_t>(B));
  if (bl.scalar_type() == torch::kBFloat16) {
    w5c_dspark_markov_local_stage1_kernel<c10::BFloat16><<<grid1, 256, smem, stream>>>(
        bl.data_ptr<c10::BFloat16>(), pv.data_ptr<int64_t>(),
        em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
        v_local, vocab_offset, rank_dim, fp32_logits);
  } else {
    w5c_dspark_markov_local_stage1_kernel<float><<<grid1, 256, smem, stream>>>(
        bl.data_ptr<float>(), pv.data_ptr<int64_t>(),
        em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
        p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
        v_local, vocab_offset, rank_dim, fp32_logits);
  }
  check_musa_kernel_launch("w5c_dspark_markov_local_stage1");
  w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      p_vals.data_ptr<float>(), p_idxs.data_ptr<int32_t>(),
      packed_out.data_ptr<int32_t>(), kBlocks);
  check_musa_kernel_launch("w5c_dspark_pack_reduce");
}


// Wave 5I: 1-block-per-row vectorized BF16 local vocab argmax -> packed [M, 4] int32
__global__ void w5i_local_argmax_pack_bf16_kernel(
    const c10::BFloat16* __restrict__ local_logits,  // [M, V_local]
    int32_t* __restrict__ packed_out,                // [M, 4]
    int64_t v_local,
    int64_t vocab_offset,
    const int32_t* __restrict__ skip_flag) {
  if (skip_flag != nullptr && *skip_flag != 0) return;
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const c10::BFloat16* row = local_logits + m * v_local;
  const int64_t vec_cols = v_local >> 3;
  const W5eBf16Vec8* row_vec = reinterpret_cast<const W5eBf16Vec8*>(row);

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 vraw = row_vec[c];
    const int32_t base_idx = static_cast<int32_t>(vocab_offset + (c << 3));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val = w5l_to_f32(vraw.elem[i]);
      const int32_t gidx = base_idx + i;
      if (val > best_v || (val == best_v && gidx < best_i)) {
        best_v = val;
        best_i = gidx;
      }
    }
  }
  for (int64_t c = (vec_cols << 3) + tid; c < v_local; c += blockDim.x) {
    const float val = w5l_to_f32(row[c]);
    const int32_t gidx = static_cast<int32_t>(vocab_offset + c);
    if (val > best_v || (val == best_v && gidx < best_i)) {
      best_v = val;
      best_i = gidx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      int32_t* dst = packed_out + m * 4;
      dst[0] = __float_as_int(wv);
      dst[1] = wi;
      dst[2] = 0;
      dst[3] = 0;
    }
  }
}

torch::Tensor v13_local_argmax_pack_bf16(const torch::Tensor& local_logits,
                                         int64_t vocab_offset,
                                         const torch::Tensor& skip_flag) {
  const torch::Tensor ll = local_logits.contiguous();
  CHECK_EQ(ll.dim(), 2);
  CHECK_EQ(ll.scalar_type(), torch::kBFloat16);
  const int64_t M = ll.size(0);
  const int64_t v_local = ll.size(1);
  torch::DeviceGuard guard(ll.device());
  torch::Tensor packed = torch::empty(
      {M, 4}, ll.options().dtype(torch::kInt32));
  if (M == 0) return packed;
  const int32_t* skip_ptr =
      (skip_flag.defined() && skip_flag.numel() > 0 &&
       skip_flag.scalar_type() == torch::kInt32 &&
       skip_flag.device() == ll.device())
          ? skip_flag.data_ptr<int32_t>()
          : nullptr;
  w5i_local_argmax_pack_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0,
                                      current_musa_stream(ll.device())>>>(
      ll.data_ptr<c10::BFloat16>(),
      packed.data_ptr<int32_t>(),
      v_local,
      vocab_offset,
      skip_ptr);
  check_musa_kernel_launch("w5i_local_argmax_pack_bf16");
  return packed;
}

void v13_dspark_reduce_tp_argmax_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    int64_t step_col) {
  const int64_t world = gathered_packed.size(0);
  const int64_t B = gathered_packed.size(1);
  const int64_t n_spec = tokens_out.size(1);
  torch::DeviceGuard guard(gathered_packed.device());
  w5c_dspark_reduce_tp_packed_kernel<<<static_cast<uint32_t>(B), 32, 0,
                                       current_musa_stream(gathered_packed.device())>>>(
      gathered_packed.data_ptr<int32_t>(),
      prev_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      B, world, n_spec, step_col);
  check_musa_kernel_launch("w5c_dspark_reduce_tp_packed");
}

namespace {

// ==============================================================================
// Wave 5F-3: Fused RMSNorm(qr, key) + RoPE(key) AND 1-warp/head in-place tail RoPE
// ==============================================================================
template <typename PosT>
__global__ void w5f_rmsnorm_split2_rope_key_kernel(
    const c10::BFloat16* __restrict__ qkv_a,
    const c10::BFloat16* __restrict__ w_q,
    const c10::BFloat16* __restrict__ w_kv,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    c10::BFloat16* __restrict__ out_q,
    c10::BFloat16* __restrict__ out_kv,
    int64_t q_dim,
    int64_t kv_dim,
    int64_t rotary,
    int64_t table_rows,
    float eps) {
  __shared__ float warp_sums[8];
  __shared__ float kv_rot[128];  // holds rotated tail dims (rotary <= 128)
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t branch = static_cast<int32_t>(blockIdx.y);
  const int64_t total_dim = q_dim + kv_dim;
  const int64_t dim = (branch == 0) ? q_dim : kv_dim;
  const c10::BFloat16* src = qkv_a + row * total_dim + ((branch == 0) ? 0 : q_dim);
  const c10::BFloat16* w = (branch == 0) ? w_q : w_kv;
  c10::BFloat16* dst = (branch == 0) ? (out_q + row * q_dim) : (out_kv + row * kv_dim);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  float sq = 0.0f;
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const float v = w5l_to_f32(src[c]);
    sq += v * v;
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta, 32);
  }
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = 4; delta > 0; delta >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, delta, 32);
    }
    if (lane == 0) warp_sums[0] = rsqrtf(s / w5l_to_f32(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];

  if (branch == 0) {
    for (int64_t c = tid; c < dim; c += blockDim.x) {
      const float v = w5l_to_f32(src[c]);
      dst[c] = w5l_to_bf16(v * inv * w5l_to_f32(w[c]));
    }
    return;
  }

  // branch == 1 (key): write non-rotary dims directly, stage rotary tail in smem (preserves BF16 rounding!)
  const int64_t start = dim - rotary;
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const c10::BFloat16 norm_bf =
        w5l_to_bf16(w5l_to_f32(src[c]) * inv * w5l_to_f32(w[c]));
    if (c < start) {
      dst[c] = norm_bf;
    } else {
      kv_rot[c - start] = w5l_to_f32(norm_bf);
    }
  }
  __syncthreads();
  const int64_t half_r = rotary >> 1;
  if (tid < half_r) {
    const int64_t pos = static_cast<int64_t>(positions[row]);
    const int64_t clamped_pos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
    const float* vals = table + clamped_pos * rotary;
    const float x = kv_rot[tid * 2];
    const float y = kv_rot[tid * 2 + 1];
    const float cs = vals[tid];
    const float sn = vals[half_r + tid];
    dst[start + tid * 2] = w5l_to_bf16(x * cs - y * sn);
    dst[start + tid * 2 + 1] = w5l_to_bf16(y * cs + x * sn);
  }
}

template <typename PosT>
__global__ void w5f_rope_tail64_inplace_kernel(
    c10::BFloat16* __restrict__ data,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    int64_t rows,
    int64_t heads,
    int64_t hidden,
    int64_t rotary,
    int64_t table_rows,
    bool inverse) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= rows) return;
  const int64_t half_r = rotary >> 1;
  if (lane >= half_r) return;
  const int64_t token = row / heads;
  const int64_t pos = static_cast<int64_t>(positions[token]);
  const int64_t clamped_pos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
  const float* vals = table + clamped_pos * rotary;
  c10::BFloat16* ptr = data + row * hidden + (hidden - rotary) + lane * 2;
  const float x = w5l_to_f32(ptr[0]);
  const float y = w5l_to_f32(ptr[1]);
  const float cs = vals[lane];
  const float sn = inverse ? -vals[half_r + lane] : vals[half_r + lane];
  ptr[0] = w5l_to_bf16(x * cs - y * sn);
  ptr[1] = w5l_to_bf16(y * cs + x * sn);
}

// ==============================================================================
// Wave 5F-4: Fused Shared-Expert BF16 GEMV + SwiGLU and W2 GEMV + Add-Inplace
// ==============================================================================
template <int TileM>
__global__ void w5f_shared_w13_swiglu_bf16_kernel(
    const c10::BFloat16* __restrict__ act,    // [M, K]
    const c10::BFloat16* __restrict__ w13,    // [2*N_half, K]
    c10::BFloat16* __restrict__ mid,          // [M, N_half]
    int64_t M,
    int64_t N_half,
    int64_t K,
    float swiglu_limit) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * TileM;
  if (n >= N_half || m0 >= M) return;
  const int32_t valid_m = static_cast<int32_t>((M - m0) < TileM ? (M - m0) : TileM);
  const int64_t vec_k = K >> 3;
  const W5eBf16Vec8* w1_ptr = reinterpret_cast<const W5eBf16Vec8*>(w13 + n * K);
  const W5eBf16Vec8* w3_ptr = reinterpret_cast<const W5eBf16Vec8*>(w13 + (N_half + n) * K);

  float g_acc[TileM];
  float u_acc[TileM];
#pragma unroll
  for (int r = 0; r < TileM; ++r) {
    g_acc[r] = 0.0f;
    u_acc[r] = 0.0f;
  }

  for (int64_t c = threadIdx.x; c < vec_k; c += blockDim.x) {
    const W5eBf16Vec8 w1v = w1_ptr[c];
    const W5eBf16Vec8 w3v = w3_ptr[c];
    float w1f[8], w3f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w1f[i] = w5l_to_f32(w1v.elem[i]);
      w3f[i] = w5l_to_f32(w3v.elem[i]);
    }
#pragma unroll
    for (int r = 0; r < TileM; ++r) {
      if (r < valid_m) {
        const W5eBf16Vec8 av =
            reinterpret_cast<const W5eBf16Vec8*>(act + (m0 + r) * K)[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float af = w5l_to_f32(av.elem[i]);
          g_acc[r] += af * w1f[i];
          u_acc[r] += af * w3f[i];
        }
      }
    }
  }

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  __shared__ float s_g[8][TileM];
  __shared__ float s_u[8][TileM];
#pragma unroll
  for (int r = 0; r < TileM; ++r) {
    float gv = g_acc[r];
    float uv = u_acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      gv += __shfl_xor_sync(0xffffffffu, gv, off, 32);
      uv += __shfl_xor_sync(0xffffffffu, uv, off, 32);
    }
    if (lane == 0) {
      s_g[warp][r] = gv;
      s_u[warp][r] = uv;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < valid_m) {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      g += s_g[w][lane];
      u += s_u[w][lane];
    }
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    mid[(m0 + lane) * N_half + n] =
        w5l_to_bf16(g / (1.0f + expf(-g)) * u);
  }
}

template <int TileM>
__global__ void w5f_shared_w2_add_inplace_bf16_kernel(
    const c10::BFloat16* __restrict__ mid,    // [M, K] (K = 384)
    const c10::BFloat16* __restrict__ w2,     // [N, K] (N = 5120)
    c10::BFloat16* __restrict__ routed_inout, // [M, N]
    int64_t M,
    int64_t N,
    int64_t K) {
  extern __shared__ float s_mid[];  // [TileM * K]
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * TileM;
  if (m0 >= M) return;
  const int32_t valid_m = static_cast<int32_t>((M - m0) < TileM ? (M - m0) : TileM);
  const int64_t total_mid = static_cast<int64_t>(valid_m) * K;
  for (int64_t i = threadIdx.x; i < total_mid; i += blockDim.x) {
    const int64_t r = i / K;
    const int64_t k = i - r * K;
    s_mid[r * K + k] = w5l_to_f32(mid[(m0 + r) * K + k]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (n >= N) return;

  const int64_t vec_k = K >> 3;
  const W5eBf16Vec8* w2_ptr = reinterpret_cast<const W5eBf16Vec8*>(w2 + n * K);
  float acc[TileM];
#pragma unroll
  for (int r = 0; r < TileM; ++r) acc[r] = 0.0f;

  for (int64_t c = lane; c < vec_k; c += 32) {
    const W5eBf16Vec8 wv = w2_ptr[c];
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = w5l_to_f32(wv.elem[i]);
    const int64_t base_k = c << 3;
#pragma unroll
    for (int r = 0; r < TileM; ++r) {
      if (r < valid_m) {
        const float* mp = s_mid + r * K + base_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[r] += mp[i] * wf[i];
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < TileM; ++r) {
    float v = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    if (lane == 0 && r < valid_m) {
      const int64_t oidx = (m0 + r) * N + n;
      routed_inout[oidx] =
          w5l_to_bf16(w5l_to_f32(routed_inout[oidx]) + v);
    }
  }
}

// Wave 5K-1: Non-inplace pure-MUSA shared W2 BF16 GEMV (for zero-muBLAS side-stream overlap behind W4A8!)
template <int TileM>
__global__ void w5k_shared_w2_bf16_kernel(
    const c10::BFloat16* __restrict__ mid,
    const c10::BFloat16* __restrict__ w2,
    c10::BFloat16* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K) {
  extern __shared__ float s_mid[];
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * TileM;
  if (m0 >= M) return;
  const int32_t valid_m = static_cast<int32_t>((M - m0) < TileM ? (M - m0) : TileM);
  const int64_t total_mid = static_cast<int64_t>(valid_m) * K;
  for (int64_t i = threadIdx.x; i < total_mid; i += blockDim.x) {
    const int64_t r = i / K;
    const int64_t k = i - r * K;
    s_mid[r * K + k] = w5l_to_f32(mid[(m0 + r) * K + k]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (n >= N) return;

  const int64_t vec_k = K >> 3;
  const W5eBf16Vec8* w2_ptr = reinterpret_cast<const W5eBf16Vec8*>(w2 + n * K);
  float acc[TileM];
#pragma unroll
  for (int r = 0; r < TileM; ++r) acc[r] = 0.0f;

  for (int64_t c = lane; c < vec_k; c += 32) {
    const W5eBf16Vec8 wv = w2_ptr[c];
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = w5l_to_f32(wv.elem[i]);
    const int64_t base_k = c << 3;
#pragma unroll
    for (int r = 0; r < TileM; ++r) {
      if (r < valid_m) {
        const float* mp = s_mid + r * K + base_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[r] += mp[i] * wf[i];
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < TileM; ++r) {
    float v = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    if (lane == 0 && r < valid_m) {
      out[(m0 + r) * N + n] = w5l_to_bf16(v);
    }
  }
}

// ==============================================================================
// Wave 5F-v2: 120-Block (kSplits=20 x rows) 1-Warp/Block Deterministic Split-K Fused mHC!
// Replaces 3 sequential kernels (post_and_pre_norm + mhc_m32 + reduce_meta) with 1 single
// full-GPU-occupancy kernel! Strictly deterministic sp=0..kSplits-1 reduction + volatile L2 reads!
struct W5f2MhcScratch {
  torch::Tensor partial_meta;  // [max_rows, max_splits, 26] float32
  torch::Tensor done_cnt;      // [max_rows] int32 (always 0 between kernel calls)
  torch::Tensor pre_tmp;       // [max_rows, max_hidden] bf16
  int64_t max_rows = 0;
  int64_t max_splits = 0;
  int64_t max_hidden = 0;
};

static W5f2MhcScratch& get_w5f2_mhc_scratch(const torch::Device& dev,
                                            int64_t rows,
                                            int64_t splits,
                                            int64_t hidden) {
  static std::mutex mu;
  static std::unordered_map<int, W5f2MhcScratch> map;
  std::lock_guard<std::mutex> lk(mu);
  auto& sc = map[dev.index()];
  if (sc.max_rows < rows || sc.max_splits < splits || sc.max_hidden < hidden) {
    sc.max_rows = std::max<int64_t>(rows, 128);
    sc.max_splits = std::max<int64_t>(splits, 24);
    sc.max_hidden = std::max<int64_t>(hidden, 5120);
    auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
    auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    auto bf16 = torch::TensorOptions().device(dev).dtype(torch::kBFloat16);
    sc.partial_meta = torch::empty({sc.max_rows, sc.max_splits, 26}, f32);
    sc.done_cnt = torch::zeros({sc.max_rows}, i32);
    sc.pre_tmp = torch::empty({sc.max_rows, sc.max_hidden}, bf16);
  }
  return sc;
}

template <bool UseFp32Fn>
__global__ void w5f2_mhc_post_norm_and_meta_splitk_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, H]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [H]
    const c10::BFloat16* __restrict__ fn_bf16,   // [24, 4*H]
    const float* __restrict__ fn_fp32,           // [24, 4*H]
    const float* __restrict__ scale,             // [3]
    const float* __restrict__ base_b,            // [24]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, H]
    c10::BFloat16* __restrict__ norm_out,        // [M, H]
    float* __restrict__ next_pre,                // [M, 4]
    float* __restrict__ next_post,               // [M, 4]
    float* __restrict__ next_comb,               // [M, 4, 4]
    float* __restrict__ partial_meta,            // [max_rows, max_splits, 26]
    int32_t* __restrict__ done_cnt,              // [max_rows]
    c10::BFloat16* __restrict__ pre_tmp,         // [max_rows, max_hidden]
    int64_t hidden,
    int64_t max_splits,
    int64_t max_hidden,
    int32_t num_splits,
    float rms_eps,
    float norm_eps,
    int64_t sinkhorn_iters,
    float sinkhorn_eps) {
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int64_t vec_cols = hidden >> 3;
  const int64_t width = hidden * 4;
  const int64_t width_vecs = vec_cols * 4;

  const float* p = attn_post + t * 4;
  const float* cm = attn_comb + t * 16;
  const float ap[4] = {attn_pre[t * 4 + 0], attn_pre[t * 4 + 1],
                       attn_pre[t * 4 + 2], attn_pre[t * 4 + 3]};

  float sq_norm = 0.0f;
  float sq_res = 0.0f;
  float dot[24];
#pragma unroll
  for (int j = 0; j < 24; ++j) dot[j] = 0.0f;

  // Each block sp owns 32 contiguous vec8 columns (exact 1 vec8/lane when H=5120, num_splits=20!)
  const int64_t c = static_cast<int64_t>(sp) * 32 + lane;
  if (c < vec_cols) {
    const W5eBf16Vec8 vraw = reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden)[c];
    const W5eBf16Vec8 r0 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden)[c];
    const W5eBf16Vec8 r1 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden)[c];
    const W5eBf16Vec8 r2 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden)[c];
    const W5eBf16Vec8 r3 = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden)[c];

    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = w5l_to_f32(vraw.elem[i]);
      f0[i] = w5l_to_f32(r0.elem[i]);
      f1[i] = w5l_to_f32(r1.elem[i]);
      f2[i] = w5l_to_f32(r2.elem[i]);
      f3[i] = w5l_to_f32(r3.elem[i]);
      acc[i] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      W5eBf16Vec8 oraw;
      float rf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const c10::BFloat16 rv = w5l_to_bf16(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.elem[i] = rv;
        const float rfv = w5l_to_f32(rv);
        rf[i] = rfv;
        acc[i] += rfv * aps;
        sq_res += rfv * rfv;
      }
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + s) * hidden)[c] = oraw;

      const int64_t flat_vc = s * vec_cols + c;
      if constexpr (UseFp32Fn) {
        const int64_t flat_col = flat_vc << 3;
        for (int j = 0; j < 24; ++j) {
          const float4 fa = reinterpret_cast<const float4*>(fn_fp32 + j * width + flat_col)[0];
          const float4 fb = reinterpret_cast<const float4*>(fn_fp32 + j * width + flat_col)[1];
          dot[j] += rf[0] * fa.x + rf[1] * fa.y + rf[2] * fa.z + rf[3] * fa.w +
                    rf[4] * fb.x + rf[5] * fb.y + rf[6] * fb.z + rf[7] * fb.w;
        }
      } else {
        const W5eBf16Vec8* fn_v = reinterpret_cast<const W5eBf16Vec8*>(fn_bf16);
        for (int j = 0; j < 24; ++j) {
          const W5eBf16Vec8 fw = fn_v[j * width_vecs + flat_vc];
          float d = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            d += rf[i] * w5l_to_f32(fw.elem[i]);
          }
          dot[j] += d;
        }
      }
    }

    W5eBf16Vec8 ptmp;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const c10::BFloat16 vb = w5l_to_bf16(acc[i]);
      ptmp.elem[i] = vb;
      const float vf_n = w5l_to_f32(vb);
      sq_norm += vf_n * vf_n;
    }
    reinterpret_cast<W5eBf16Vec8*>(pre_tmp + t * max_hidden)[c] = ptmp;
  }

  // Warp-reduce all 26 values (zero __syncthreads needed - 1 warp/block!)
  float* my_slot = partial_meta + (t * max_splits + sp) * 26;
#pragma unroll
  for (int j = 0; j < 24; ++j) {
    float dv = dot[j];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dv += __shfl_xor_sync(0xffffffffu, dv, off, 32);
    }
    if (lane == 0) my_slot[j] = dv;
  }
  {
    float sr = sq_res;
    float sn = sq_norm;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sr += __shfl_xor_sync(0xffffffffu, sr, off, 32);
      sn += __shfl_xor_sync(0xffffffffu, sn, off, 32);
    }
    if (lane == 0) {
      my_slot[24] = sr;
      my_slot[25] = sn;
    }
  }

  // Ensure res1_out, pre_tmp, and my_slot are globally visible in L2 before ticket increment!
  __threadfence();

  int32_t is_last = 0;
  if (lane == 0) {
    const int32_t prev = atomicAdd(&done_cnt[t], 1);
    if (prev == num_splits - 1) {
      done_cnt[t] = 0;  // Safe: all other blocks for row t already arrived!
      is_last = 1;
    }
  }
  is_last = __shfl_sync(0xffffffffu, is_last, 0, 32);
  if (!is_last) return;

  // Deterministic L2-coherent reduction across sp = 0..num_splits-1 (volatile bypasses stale L1!)
  const volatile float* row_partials = partial_meta + (t * max_splits) * 26;
  float total = 0.0f;
  if (lane < 26) {
    for (int32_t s = 0; s < num_splits; ++s) {
      total += row_partials[s * 26 + lane];
    }
  }
  const float res_sq = __shfl_sync(0xffffffffu, total, 24, 32);
  const float norm_sq = __shfl_sync(0xffffffffu, total, 25, 32);
  const float inv_norm = rsqrtf(norm_sq / w5l_to_f32(hidden) + rms_eps);
  const float inv_res = rsqrtf(res_sq / w5l_to_f32(width) + norm_eps);

  __shared__ float smix[24];
  if (lane < 24) {
    smix[lane] = total * inv_res;
  }
  __syncwarp();

  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_v = smix[lane] * scale[0] + base_b[lane];
    const float post_v = smix[4 + lane] * scale[1] + base_b[4 + lane];
    next_pre[t * 4 + lane] = 1.0f / (1.0f + expf(-pre_v)) + sinkhorn_eps;
    next_post[t * 4 + lane] = 2.0f / (1.0f + expf(-post_v));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum = fmaxf(maximum, smix[offset + col] * scale[2] + base_b[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = expf(smix[offset + col] * scale[2] + base_b[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + sinkhorn_eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + sinkhorn_eps);
  }
  for (int64_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) sum += row[col];
    const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) row[col] *= reciprocal;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float col_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        col_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (col_sum + sinkhorn_eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      next_comb[t * 16 + lane * 4 + col] = row[col];
    }
  }

  // Final RMSNorm write: volatile uint32_t reads from L2-hot pre_tmp (10KB) -> norm_out!
  const volatile uint32_t* pt_u32 =
      reinterpret_cast<const volatile uint32_t*>(pre_tmp + t * max_hidden);
  c10::BFloat16* out_row = norm_out + t * hidden;
  for (int64_t vc = lane; vc < vec_cols; vc += 32) {
    const W5eBf16Vec8 wraw = reinterpret_cast<const W5eBf16Vec8*>(norm_w)[vc];
    W5eBf16Vec8 oraw;
#pragma unroll
    for (int p_i = 0; p_i < 4; ++p_i) {
      const uint32_t pair_bits = pt_u32[vc * 4 + p_i];
      const uint16_t lo = static_cast<uint16_t>(pair_bits & 0xffffu);
      const uint16_t hi = static_cast<uint16_t>(pair_bits >> 16);
      c10::BFloat16 b0, b1;
      b0.x = lo;
      b1.x = hi;
      oraw.elem[p_i * 2] = w5l_to_bf16(
          w5l_to_f32(b0) * inv_norm * w5l_to_f32(wraw.elem[p_i * 2]));
      oraw.elem[p_i * 2 + 1] = w5l_to_bf16(
          w5l_to_f32(b1) * inv_norm * w5l_to_f32(wraw.elem[p_i * 2 + 1]));
    }
    reinterpret_cast<W5eBf16Vec8*>(out_row)[vc] = oraw;
  }
}

}  // namespace

// Wave 5F-3 host launchers
std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2_rope_key(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = qkv_a.contiguous();
  const torch::Tensor wqc = w_q.contiguous();
  const torch::Tensor wkvc = w_kv.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t rows = xc.size(0);
  const int64_t kv_dim = xc.size(1) - q_dim;
  const int64_t rotary = tblc.size(1);
  CHECK_LE(rotary, 128);
  CHECK_EQ(rotary % 2, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out_q = torch::empty({rows, q_dim}, xc.options());
  torch::Tensor out_kv = torch::empty({rows, kv_dim}, xc.options());
  if (rows == 0) return {std::move(out_q), std::move(out_kv)};
  const dim3 grid(static_cast<uint32_t>(rows), 2u);
  const auto stream = current_musa_stream(xc.device());
  if (posc.scalar_type() == torch::kInt64) {
    w5f_rmsnorm_split2_rope_key_kernel<int64_t><<<grid, 256, 0, stream>>>(
        xc.data_ptr<c10::BFloat16>(), wqc.data_ptr<c10::BFloat16>(),
        wkvc.data_ptr<c10::BFloat16>(), posc.data_ptr<int64_t>(),
        tblc.data_ptr<float>(), out_q.data_ptr<c10::BFloat16>(),
        out_kv.data_ptr<c10::BFloat16>(), q_dim, kv_dim, rotary,
        tblc.size(0), w5l_to_f32(eps));
  } else {
    w5f_rmsnorm_split2_rope_key_kernel<int32_t><<<grid, 256, 0, stream>>>(
        xc.data_ptr<c10::BFloat16>(), wqc.data_ptr<c10::BFloat16>(),
        wkvc.data_ptr<c10::BFloat16>(), posc.data_ptr<int32_t>(),
        tblc.data_ptr<float>(), out_q.data_ptr<c10::BFloat16>(),
        out_kv.data_ptr<c10::BFloat16>(), q_dim, kv_dim, rotary,
        tblc.size(0), w5l_to_f32(eps));
  }
  check_musa_kernel_launch("v13_rmsnorm_split2_rope_key");
  return {std::move(out_q), std::move(out_kv)};
}

void v13_rope_tail64_inplace(torch::Tensor& data,
                             const torch::Tensor& positions,
                             const torch::Tensor& rope_table,
                             bool inverse) {
  CHECK(data.is_contiguous() && data.scalar_type() == torch::kBFloat16);
  const int64_t tokens = data.size(0);
  if (tokens == 0) return;
  const int64_t heads = data.dim() == 3 ? data.size(1) : 1;
  const int64_t hidden = data.size(-1);
  const int64_t rows = tokens * heads;
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t rotary = tblc.size(1);
  CHECK_LE(rotary, 64);
  CHECK_EQ(rotary % 2, 0);
  torch::DeviceGuard guard(data.device());
  const uint32_t blocks = static_cast<uint32_t>((rows + 3) / 4);
  const auto stream = current_musa_stream(data.device());
  if (posc.scalar_type() == torch::kInt64) {
    w5f_rope_tail64_inplace_kernel<int64_t><<<blocks, 128, 0, stream>>>(
        data.data_ptr<c10::BFloat16>(), posc.data_ptr<int64_t>(),
        tblc.data_ptr<float>(), rows, heads, hidden, rotary,
        tblc.size(0), inverse);
  } else {
    w5f_rope_tail64_inplace_kernel<int32_t><<<blocks, 128, 0, stream>>>(
        data.data_ptr<c10::BFloat16>(), posc.data_ptr<int32_t>(),
        tblc.data_ptr<float>(), rows, heads, hidden, rotary,
        tblc.size(0), inverse);
  }
  check_musa_kernel_launch("v13_rope_tail64_inplace");
}

// Wave 5F-4 host launchers
torch::Tensor v13_shared_w13_swiglu_bf16(const torch::Tensor& input,
                                         const torch::Tensor& w13_bf16,
                                         double swiglu_limit) {
  const torch::Tensor xc = input.contiguous();
  const torch::Tensor wc = w13_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N_half = wc.size(0) / 2;
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor mid = torch::empty({M, N_half}, xc.options());
  if (M == 0) return mid;
  constexpr int kTileM = 6;
  const auto stream = current_musa_stream(xc.device());
  const int64_t N2 = N_half * 2;
  static const bool sh_use_splitk = []() {
    const char* e = std::getenv("XLLM_DSV41_SHARED_W13_SPLITK");
    return (e != nullptr && e[0] == '1');
  }();
  if (sh_use_splitk && K >= 1024 && M <= 48 && N2 <= 1024) {
    auto& sc = get_w5l_splitk_scratch(xc.device());
    const dim3 grid(static_cast<uint32_t>((N2 + 7) / 8), 4,
                    static_cast<uint32_t>((M + kTileM - 1) / kTileM));
    w5l_bf16_gemv_sk_partials_kernel<kTileM, 4><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>()),
        sc.sh_part.data_ptr<float>(),
        M, N2, K);
    const uint32_t rblk = static_cast<uint32_t>((M * N_half + 255) / 256);
    w5l_shared_w13_sk_reduce_swiglu_kernel<4><<<rblk, 256, 0, stream>>>(
        sc.sh_part.data_ptr<float>(), mid.data_ptr<c10::BFloat16>(),
        M, N_half, static_cast<float>(swiglu_limit));
  } else {
    const dim3 grid(static_cast<uint32_t>(N_half),
                    static_cast<uint32_t>((M + kTileM - 1) / kTileM));
    w5f_shared_w13_swiglu_bf16_kernel<kTileM>
        <<<grid, 256, 0, stream>>>(
            xc.data_ptr<c10::BFloat16>(), wc.data_ptr<c10::BFloat16>(),
            mid.data_ptr<c10::BFloat16>(), M, N_half, K,
            static_cast<float>(swiglu_limit));
  }
  check_musa_kernel_launch("v13_shared_w13_swiglu_bf16");
  return mid;
}

void v13_shared_w2_add_inplace_bf16(const torch::Tensor& mid,
                                    const torch::Tensor& w2_bf16,
                                    torch::Tensor& routed_inout) {
  const torch::Tensor mc = mid.contiguous();
  const torch::Tensor wc = w2_bf16.contiguous();
  CHECK(routed_inout.is_contiguous());
  const int64_t M = mc.size(0);
  const int64_t K = mc.size(1);
  const int64_t N = wc.size(0);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  if (M == 0) return;
  torch::DeviceGuard guard(mc.device());
  constexpr int kTileM = 6;
  const dim3 grid(static_cast<uint32_t>((N + 3) / 4),
                  static_cast<uint32_t>((M + kTileM - 1) / kTileM));
  const size_t smem = static_cast<size_t>(kTileM * K * sizeof(float));
  w5f_shared_w2_add_inplace_bf16_kernel<kTileM>
      <<<grid, 128, smem, current_musa_stream(mc.device())>>>(
          mc.data_ptr<c10::BFloat16>(), wc.data_ptr<c10::BFloat16>(),
          routed_inout.data_ptr<c10::BFloat16>(), M, N, K);
  check_musa_kernel_launch("v13_shared_w2_add_inplace_bf16");
}

torch::Tensor v13_shared_w2_bf16(const torch::Tensor& mid,
                                 const torch::Tensor& w2_bf16) {
  const torch::Tensor mc = mid.contiguous();
  const torch::Tensor wc = w2_bf16.contiguous();
  const int64_t M = mc.size(0);
  const int64_t K = mc.size(1);
  const int64_t N = wc.size(0);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(mc.device());
  torch::Tensor out = torch::empty({M, N}, mc.options());
  if (M == 0) return out;
  constexpr int kTileM = 6;
  const dim3 grid(static_cast<uint32_t>((N + 7) / 8),
                  static_cast<uint32_t>((M + kTileM - 1) / kTileM));
  w5l_shared_w2_bf16_fast_kernel<kTileM>
      <<<grid, 256, 0, current_musa_stream(mc.device())>>>(
          reinterpret_cast<const uint16_t*>(mc.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>()),
          out.data_ptr<c10::BFloat16>(), M, N, K);
  check_musa_kernel_launch("v13_shared_w2_bf16");
  return out;
}

// Wave 5F-5 host launcher
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_post_norm_and_meta(const torch::Tensor& value,
                           const torch::Tensor& residual,
                           const torch::Tensor& attn_post,
                           const torch::Tensor& attn_comb,
                           const torch::Tensor& attn_pre,
                           const torch::Tensor& norm_weight,
                           double eps,
                           const torch::Tensor& next_fn_bf16,
                           const torch::Tensor& next_fn_fp32,
                           const torch::Tensor& next_scale,
                           const torch::Tensor& next_base,
                           double next_norm_eps,
                           int64_t sinkhorn_iters,
                           double sinkhorn_eps,
                           bool use_fp32_fn) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = attn_post.contiguous();
  const torch::Tensor cc = attn_comb.contiguous();
  const torch::Tensor apc = attn_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const torch::Tensor fbc = next_fn_bf16.contiguous();
  const torch::Tensor ffc = next_fn_fp32.contiguous();
  const torch::Tensor sc = next_scale.contiguous();
  const torch::Tensor bc = next_base.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(rc.size(1), 4);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  const auto f32 = rc.options().dtype(torch::kFloat32);
  torch::Tensor res1 = torch::empty_like(rc);
  torch::Tensor norm_out = torch::empty({rows, hidden}, rc.options());
  torch::Tensor n_pre = torch::empty({rows, 4}, f32);
  torch::Tensor n_post = torch::empty({rows, 4}, f32);
  torch::Tensor n_comb = torch::empty({rows, 4, 4}, f32);
  if (rows == 0) {
    return {std::move(res1), std::move(norm_out), std::move(n_pre),
            std::move(n_post), std::move(n_comb)};
  }
  const int64_t vec_cols = hidden >> 3;
  const int32_t num_splits = static_cast<int32_t>((vec_cols + 31) / 32);
  auto& scratch = get_w5f2_mhc_scratch(rc.device(), rows, num_splits, hidden);
  const dim3 grid(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(rows));
  const auto stream = current_musa_stream(rc.device());
  if (use_fp32_fn) {
    w5f2_mhc_post_norm_and_meta_splitk_kernel<true><<<grid, 32, 0, stream>>>(
        vc.data_ptr<c10::BFloat16>(), rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(), cc.data_ptr<float>(), apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(), fbc.data_ptr<c10::BFloat16>(),
        ffc.data_ptr<float>(), sc.data_ptr<float>(), bc.data_ptr<float>(),
        res1.data_ptr<c10::BFloat16>(), norm_out.data_ptr<c10::BFloat16>(),
        n_pre.data_ptr<float>(), n_post.data_ptr<float>(), n_comb.data_ptr<float>(),
        scratch.partial_meta.data_ptr<float>(), scratch.done_cnt.data_ptr<int32_t>(),
        scratch.pre_tmp.data_ptr<c10::BFloat16>(), hidden, scratch.max_splits,
        scratch.max_hidden, num_splits, w5l_to_f32(eps),
        w5l_to_f32(next_norm_eps), sinkhorn_iters, w5l_to_f32(sinkhorn_eps));
  } else {
    w5f2_mhc_post_norm_and_meta_splitk_kernel<false><<<grid, 32, 0, stream>>>(
        vc.data_ptr<c10::BFloat16>(), rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(), cc.data_ptr<float>(), apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(), fbc.data_ptr<c10::BFloat16>(),
        ffc.data_ptr<float>(), sc.data_ptr<float>(), bc.data_ptr<float>(),
        res1.data_ptr<c10::BFloat16>(), norm_out.data_ptr<c10::BFloat16>(),
        n_pre.data_ptr<float>(), n_post.data_ptr<float>(), n_comb.data_ptr<float>(),
        scratch.partial_meta.data_ptr<float>(), scratch.done_cnt.data_ptr<int32_t>(),
        scratch.pre_tmp.data_ptr<c10::BFloat16>(), hidden, scratch.max_splits,
        scratch.max_hidden, num_splits, w5l_to_f32(eps),
        w5l_to_f32(next_norm_eps), sinkhorn_iters, w5l_to_f32(sinkhorn_eps));
  }
  check_musa_kernel_launch("v13_mhc_post_norm_and_meta");
  return {std::move(res1), std::move(norm_out), std::move(n_pre),
          std::move(n_post), std::move(n_comb)};
}

namespace {
__global__ void w5n_engram_unpack_2layers_kernel(
    const uint4* __restrict__ src,  // [world, 2 * q_rows, vec_cols]
    uint4* __restrict__ dst0,       // [q_rows, world, vec_cols]
    uint4* __restrict__ dst1,       // [q_rows, world, vec_cols]
    int64_t world,
    int64_t q_rows,
    int64_t vec_cols) {
  const int64_t r = static_cast<int64_t>(blockIdx.y);
  const int64_t row2 = static_cast<int64_t>(blockIdx.x);  // 0 .. 2*q_rows-1
  const int64_t c = static_cast<int64_t>(threadIdx.x);
  if (r >= world || row2 >= 2 * q_rows) return;
  const uint4* s_ptr = src + (r * (2 * q_rows) + row2) * vec_cols;
  const bool is_l1 = (row2 >= q_rows);
  const int64_t q = is_l1 ? (row2 - q_rows) : row2;
  uint4* d_ptr = (is_l1 ? dst1 : dst0) + (q * world + r) * vec_cols;
  for (int64_t i = c; i < vec_cols; i += blockDim.x) {
    d_ptr[i] = s_ptr[i];
  }
}
}  // namespace

std::pair<torch::Tensor, torch::Tensor> v13_engram_unpack_2layers(
    const torch::Tensor& gathered,
    int64_t world,
    int64_t q_rows,
    int64_t local_cols) {
  CHECK_EQ(local_cols % 8, 0);
  const torch::Tensor g = gathered.contiguous();
  torch::DeviceGuard guard(g.device());
  const int64_t full_cols = world * local_cols;
  torch::Tensor out0 = torch::empty({q_rows, full_cols}, g.options());
  torch::Tensor out1 = torch::empty({q_rows, full_cols}, g.options());
  if (q_rows == 0) return {out0, out1};
  const int64_t vec_cols = local_cols >> 3;
  const uint32_t threads = static_cast<uint32_t>(std::min<int64_t>(256, vec_cols));
  const dim3 grid(static_cast<uint32_t>(2 * q_rows), static_cast<uint32_t>(world));
  w5n_engram_unpack_2layers_kernel<<<grid, threads, 0, current_musa_stream(g.device())>>>(
      reinterpret_cast<const uint4*>(g.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(out0.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(out1.data_ptr<c10::BFloat16>()),
      world, q_rows, vec_cols);
  check_musa_kernel_launch("w5n_engram_unpack_2layers");
  return {std::move(out0), std::move(out1)};
}

namespace {

// Wave 5O-4: Direct paged-index BF16 scorer for q=1 (H=32, D=128)
// 8 warps/CTA = 8 keys/CTA; loads q[32,128] + hw[32] into SMEM once per CTA.
// Exact BF16 rounding per indexer.h:195-198: bf16(dot) -> relu -> bf16(*hw) -> sum -> bf16 -> fp32!
template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w5o_indexer_score_paged_q1_kernel(
    const uint16_t* __restrict__ q_bf16,       // [32, 128]
    const uint16_t* __restrict__ cache_bf16,   // [num_pages, page_size, 128]
    const TableT* __restrict__ table,          // [max_pages]
    const uint16_t* __restrict__ hw_bf16,      // [32]
    const PosT* __restrict__ pos_ptr,          // [1]
    float* __restrict__ out_scores,            // [committed]
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  __shared__ uint16_t sq[32 * 128];
  __shared__ float shw[32];

  const int64_t q_idx = static_cast<int64_t>(blockIdx.y);
  q_bf16 += q_idx * 32 * 128;
  hw_bf16 += q_idx * 32;
  pos_ptr += q_idx;
  out_scores += q_idx * committed;
  // Cooperative load q[32,128] via uint4 (512 uint4s / 256 threads = 2 iters!)
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
  uint4* q_dst = reinterpret_cast<uint4*>(sq);
  for (int32_t i = threadIdx.x; i < 512; i += 256) {
    q_dst[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] = __uint_as_float(static_cast<uint32_t>(hw_bf16[threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t pos_val = static_cast<int64_t>(pos_ptr[0]);
  int64_t vis = (pos_val + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t t = static_cast<int64_t>(blockIdx.x) * 8 + warp; t < committed; t += stride) {
    if (t >= vis) {
      if (lane == 0) out_scores[t] = -INFINITY;
      continue;
    }
    const int64_t pg_idx = t / page_size;
    const int64_t pg_off = t - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane == 0) out_scores[t] = -INFINITY;
      continue;
    }
    const uint2* k_row = reinterpret_cast<const uint2*>(
        cache_bf16 + (blk * page_size + pg_off) * 128);
    const uint2 kv = __ldg(k_row + lane);
    const float k0 = __uint_as_float((kv.x & 0xffffu) << 16);
    const float k1 = __uint_as_float(kv.x & 0xffff0000u);
    const float k2 = __uint_as_float((kv.y & 0xffffu) << 16);
    const float k3 = __uint_as_float(kv.y & 0xffff0000u);

    float total_score = 0.0f;
#pragma unroll 4
    for (int32_t h = 0; h < 32; ++h) {
      const uint2 qv = reinterpret_cast<const uint2*>(sq + h * 128)[lane];
      float dot = fmaf(__uint_as_float((qv.x & 0xffffu) << 16), k0, 0.0f);
      dot = fmaf(__uint_as_float(qv.x & 0xffff0000u), k1, dot);
      dot = fmaf(__uint_as_float((qv.y & 0xffffu) << 16), k2, dot);
      dot = fmaf(__uint_as_float(qv.y & 0xffff0000u), k3, dot);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0 && dot > 0.0f) {
        const float dot_bf16 = w5l_to_f32(w5l_to_bf16(dot));
        const float prod_bf16 = w5l_to_f32(w5l_to_bf16(dot_bf16 * shw[h]));
        total_score += prod_bf16;
      }
    }
    if (lane == 0) {
      out_scores[t] = w5l_to_f32(w5l_to_bf16(total_score));
    }
  }
}

// Wave 5O-5: Fused compressor BF16 -> {FP32 values, FP32 scores} for M<=6
// 1 CTA per output channel n (512 CTAs), 256 threads (8 warps), reads BF16 input once!
template <int MaxM>
__global__ void __launch_bounds__(256) w5o_compressor_kv_gate_fp32_kernel(
    const uint16_t* __restrict__ X,        // [M, K] BF16
    const float* __restrict__ W_kv,        // [N, K] FP32
    const float* __restrict__ W_gate,      // [N, K] FP32
    float* __restrict__ out_val,           // [M, N] FP32
    float* __restrict__ out_sc,            // [M, N] FP32
    int64_t M,
    int64_t N,
    int64_t K) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  if (n >= N) return;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * MaxM;
  if (m0 >= M) return;
  const int64_t m_rem = min(static_cast<int64_t>(MaxM), M - m0);
  X += m0 * K;
  out_val += m0 * N;
  out_sc += m0 * N;
  M = m_rem;
  const int64_t vec_k = K >> 2;  // float4 = 4 floats = 4 BF16s (uint2)
  const float4* wk = reinterpret_cast<const float4*>(W_kv + n * K);
  const float4* wg = reinterpret_cast<const float4*>(W_gate + n * K);

  float kv_acc[MaxM];
  float gt_acc[MaxM];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
    kv_acc[m] = 0.0f;
    gt_acc[m] = 0.0f;
  }

  for (int64_t c = threadIdx.x; c < vec_k; c += 256) {
    const float4 kv_w = wk[c];
    const float4 gt_w = wg[c];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (m < M) {
        const uint2 xv = reinterpret_cast<const uint2*>(X + m * K)[c];
        const float x0 = __uint_as_float((xv.x & 0xffffu) << 16);
        const float x1 = __uint_as_float(xv.x & 0xffff0000u);
        const float x2 = __uint_as_float((xv.y & 0xffffu) << 16);
        const float x3 = __uint_as_float(xv.y & 0xffff0000u);
        kv_acc[m] = fmaf(x0, kv_w.x, fmaf(x1, kv_w.y, fmaf(x2, kv_w.z, fmaf(x3, kv_w.w, kv_acc[m]))));
        gt_acc[m] = fmaf(x0, gt_w.x, fmaf(x1, gt_w.y, fmaf(x2, gt_w.z, fmaf(x3, gt_w.w, gt_acc[m]))));
      }
    }
  }

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  __shared__ float s_kv[8][MaxM];
  __shared__ float s_gt[8][MaxM];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
    if (m < M) {
      float vk = kv_acc[m];
      float vg = gt_acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vk += __shfl_xor_sync(0xffffffffu, vk, off, 32);
        vg += __shfl_xor_sync(0xffffffffu, vg, off, 32);
      }
      if (lane == 0) {
        s_kv[warp][m] = vk;
        s_gt[warp][m] = vg;
      }
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float vk = 0.0f, vg = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      vk += s_kv[w][lane];
      vg += s_gt[w][lane];
    }
    out_val[lane * N + n] = vk;
    out_sc[lane * N + n] = vg;
  }
}

}  // namespace

// w5v_indexer_score_paged_q1_wmma_fwd_decl
namespace {
template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w5v_indexer_score_paged_q1_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio);

template <int NumQ, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6j_indexer_score_paged_qN_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio);
}  // namespace

torch::Tensor v13_indexer_score_paged_q1_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio) {
  const int64_t num_q = query.size(0);
  CHECK_GE(num_q, 1);
  CHECK_LE(num_q, 16);  // W8X2_Q16_V13IDX
  CHECK_EQ(query.size(1), 32);
  CHECK_EQ(query.size(2), 128);
  CHECK_EQ(index_cache.size(2), 128);
  torch::DeviceGuard guard(query.device());
  const torch::Tensor qc = query.contiguous();
  const torch::Tensor hc = head_weights.contiguous();
  const torch::Tensor tc = index_table.contiguous();
  const torch::Tensor pc = position.contiguous();
  torch::Tensor out = torch::empty({num_q, committed}, qc.options().dtype(torch::kFloat32));
  if (committed == 0) return out;
  static const bool w5r_pers_q1 = []() {
    const char* e = std::getenv("XLLM_DSV41_W5R_PERSISTENT_PAGED_Q1");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w5v_wmma_idx = []() {
    const char* e = std::getenv("XLLM_DSV41_W5V_WMMA_INDEXER_Q1");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  static const bool w5v_is_mp31 = [&]() {
    musaDeviceProp prop;
    if (musaGetDeviceProperties(&prop, qc.device().index()) != musaSuccess) return false;
    return prop.major == 3 && prop.minor == 1;
  }();
  const bool use_wmma_idx =
      w5v_wmma_idx && w5v_is_mp31 && (index_cache.size(1) % 8) == 0 &&
      (reinterpret_cast<uintptr_t>(qc.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(index_cache.data_ptr()) % 16) == 0;
  const uint32_t raw_grid = static_cast<uint32_t>((committed + 7) / 8);
  const uint32_t grid = (w5r_pers_q1 && raw_grid > 60u) ? 60u : raw_grid;
  static const uint32_t w5z_wmma_max_grid = []() -> uint32_t {
    const char* e = std::getenv("XLLM_DSV41_W5Z_WMMA_IDX_MAX_GRID");
    return (e != nullptr && e[0] != '\0') ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 0u;
  }();
  const uint32_t raw_wmma_grid = static_cast<uint32_t>((committed + 63) / 64);
  const uint32_t wmma_grid = (w5z_wmma_max_grid > 0u && raw_wmma_grid > w5z_wmma_max_grid)
      ? w5z_wmma_max_grid : raw_wmma_grid;
  const auto stream = current_musa_stream(qc.device());
  static const bool w6j_multi_q_wmma = []() {
    const char* e = std::getenv("XLLM_DSV41_W6J_MULTI_Q_WMMA_IDX");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  auto launch = [&](auto* tbl_ptr, auto* pos_ptr) {
    if (use_wmma_idx) {
      const uint32_t mq_grid = (raw_wmma_grid > 120u) ? 120u : raw_wmma_grid;
      if (w6j_multi_q_wmma && num_q == 3) {
        w6j_indexer_score_paged_qN_wmma_kernel<3><<<dim3(mq_grid, 1, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr,
            reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr,
            out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
      } else if (w6j_multi_q_wmma && num_q == 2) {
        w6j_indexer_score_paged_qN_wmma_kernel<2><<<dim3(mq_grid, 1, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr,
            reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr,
            out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
      } else {
        const dim3 w_grid(wmma_grid, static_cast<uint32_t>(num_q), 1);
        w5v_indexer_score_paged_q1_wmma_kernel<<<w_grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr,
            reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr,
            out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
      }
    } else {
      const dim3 f_grid(grid, static_cast<uint32_t>(num_q), 1);
      w5o_indexer_score_paged_q1_kernel<<<f_grid, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
          tbl_ptr,
          reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
          pos_ptr,
          out.data_ptr<float>(),
          committed, index_cache.size(1), tc.size(1), ratio);
    }
  };
  if (tc.scalar_type() == torch::kInt32) {
    if (pc.scalar_type() == torch::kInt32) launch(tc.data_ptr<int32_t>(), pc.data_ptr<int32_t>());
    else launch(tc.data_ptr<int32_t>(), pc.data_ptr<int64_t>());
  } else {
    if (pc.scalar_type() == torch::kInt32) launch(tc.data_ptr<int64_t>(), pc.data_ptr<int32_t>());
    else launch(tc.data_ptr<int64_t>(), pc.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("w5o_indexer_score_paged_q1");
  return out;
}

std::pair<torch::Tensor, torch::Tensor> v13_compressor_kv_gate_fp32(
    const torch::Tensor& input_bf16,
    const torch::Tensor& kv_w_fp32,
    const torch::Tensor& gate_w_fp32) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wkc = kv_w_fp32.contiguous();
  const torch::Tensor wgc = gate_w_fp32.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wkc.size(0);
  CHECK_LE(M, 32);
  CHECK_EQ(K % 4, 0);
  torch::DeviceGuard guard(xc.device());
  auto opts = xc.options().dtype(torch::kFloat32);
  torch::Tensor out_val = torch::empty({M, N}, opts);
  torch::Tensor out_sc = torch::empty({M, N}, opts);
  if (M == 0) return {out_val, out_sc};
  const auto c_stream = current_musa_stream(xc.device());
  const auto* x_u16 = reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>());
  if (M <= 6) {
    w5o_compressor_kv_gate_fp32_kernel<6><<<static_cast<uint32_t>(N), 256, 0, c_stream>>>(
        x_u16, wkc.data_ptr<float>(), wgc.data_ptr<float>(),
        out_val.data_ptr<float>(), out_sc.data_ptr<float>(), M, N, K);
  } else if (M <= 12) {
    w5o_compressor_kv_gate_fp32_kernel<12><<<static_cast<uint32_t>(N), 256, 0, c_stream>>>(
        x_u16, wkc.data_ptr<float>(), wgc.data_ptr<float>(),
        out_val.data_ptr<float>(), out_sc.data_ptr<float>(), M, N, K);
  } else if (M <= 24) {
    w5o_compressor_kv_gate_fp32_kernel<24><<<static_cast<uint32_t>(N), 256, 0, c_stream>>>(
        x_u16, wkc.data_ptr<float>(), wgc.data_ptr<float>(),
        out_val.data_ptr<float>(), out_sc.data_ptr<float>(), M, N, K);
  } else {
    const dim3 c_grid(static_cast<uint32_t>(N), static_cast<uint32_t>((M + 11) / 12), 1);
    w5o_compressor_kv_gate_fp32_kernel<12><<<c_grid, 256, 0, c_stream>>>(
        x_u16, wkc.data_ptr<float>(), wgc.data_ptr<float>(),
        out_val.data_ptr<float>(), out_sc.data_ptr<float>(), M, N, K);
  }
  check_musa_kernel_launch("w5o_compressor_kv_gate_fp32");
  return {std::move(out_val), std::move(out_sc)};
}

namespace {

__device__ __forceinline__ uint16_t w5p_f32_to_bf16_raw(float f) {
  __mt_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t raw;
  memcpy(&raw, &b, 2);
  return raw;
}

// Wave 5P-1: Exact-FP32 register-tiled BF16 GEMV (OutBF16=true -> uint16_t BF16, false -> float)
// Supports compile-time M_CONST (1, 5, 6) or dynamic M_CONST=-6 (up to 6 rows with runtime M).
template <int M_SPEC, int N_PER_WARP, int W_PER_GRP, int GRPS_PER_CTA, bool OutBF16>
__global__ void __launch_bounds__(W_PER_GRP * GRPS_PER_CTA * 32) w5p_bf16_gemv_f32_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ Y_void,
    int M_rt,
    int N,
    int K) {
  constexpr int kCapM = (M_SPEC > 0) ? M_SPEC : 6;
  const int m0 = static_cast<int>(blockIdx.y) * kCapM;
  if (m0 >= M_rt) return;
  X += static_cast<int64_t>(m0) * K;
  if constexpr (OutBF16) {
    Y_void = reinterpret_cast<uint16_t*>(Y_void) + static_cast<int64_t>(m0) * N;
  } else {
    Y_void = reinterpret_cast<float*>(Y_void) + static_cast<int64_t>(m0) * N;
  }
  const int M_rem = M_rt - m0;
  const int M_eff = (M_SPEC > 0) ? M_SPEC : min(kCapM, M_rem);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = warp / W_PER_GRP;
  const int w_in_grp = warp % W_PER_GRP;
  const int n0 = (blockIdx.x * GRPS_PER_CTA + grp) * N_PER_WARP;
  const int vec_k = K >> 3;

  float acc[N_PER_WARP][kCapM];
#pragma unroll
  for (int r = 0; r < N_PER_WARP; ++r)
#pragma unroll
    for (int m = 0; m < kCapM; ++m) acc[r][m] = 0.0f;

  const uint4* xp = reinterpret_cast<const uint4*>(X);
  const int tid_k = w_in_grp * 32 + lane;
  const int stride_k = W_PER_GRP * 32;

  for (int c = tid_k; c < vec_k; c += stride_k) {
    float xf[kCapM][8];
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        const uint4 xv = __ldg(xp + m * vec_k + c);
        xf[m][0] = __uint_as_float((xv.x & 0xffffu) << 16);
        xf[m][1] = __uint_as_float(xv.x & 0xffff0000u);
        xf[m][2] = __uint_as_float((xv.y & 0xffffu) << 16);
        xf[m][3] = __uint_as_float(xv.y & 0xffff0000u);
        xf[m][4] = __uint_as_float((xv.z & 0xffffu) << 16);
        xf[m][5] = __uint_as_float(xv.z & 0xffff0000u);
        xf[m][6] = __uint_as_float((xv.w & 0xffffu) << 16);
        xf[m][7] = __uint_as_float(xv.w & 0xffff0000u);
      }
    }
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
      const int n = n0 + r;
      if (n < N) {
        const uint4 wv = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K)[c];
        const float w0 = __uint_as_float((wv.x & 0xffffu) << 16);
        const float w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float((wv.y & 0xffffu) << 16);
        const float w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4 = __uint_as_float((wv.z & 0xffffu) << 16);
        const float w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float((wv.w & 0xffffu) << 16);
        const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (M_SPEC > 0 || m < M_eff) {
            float a = acc[r][m];
            a = fmaf(xf[m][0], w0, a);
            a = fmaf(xf[m][1], w1, a);
            a = fmaf(xf[m][2], w2, a);
            a = fmaf(xf[m][3], w3, a);
            a = fmaf(xf[m][4], w4, a);
            a = fmaf(xf[m][5], w5, a);
            a = fmaf(xf[m][6], w6, a);
            a = fmaf(xf[m][7], w7, a);
            acc[r][m] = a;
          }
        }
      }
    }
  }

  auto store_val = [&](int m, int n, float val) {
    if constexpr (OutBF16) {
      reinterpret_cast<uint16_t*>(Y_void)[m * N + n] = w5p_f32_to_bf16_raw(val);
    } else {
      reinterpret_cast<float*>(Y_void)[m * N + n] = val;
    }
  };

  if constexpr (W_PER_GRP == 1) {
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
      const int n = n0 + r;
      if (n < N) {
#pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (M_SPEC > 0 || m < M_eff) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              v += __shfl_xor_sync(0xffffffffu, v, off, 32);
            }
            if (lane == 0) store_val(m, n, v);
          }
        }
      }
    }
  } else {
    __shared__ float sm[GRPS_PER_CTA][W_PER_GRP][N_PER_WARP][kCapM];
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
#pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (M_SPEC > 0 || m < M_eff) {
          float v = acc[r][m];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off, 32);
          }
          if (lane == 0) sm[grp][w_in_grp][r][m] = v;
        }
      }
    }
    __syncthreads();
    if (w_in_grp == 0 && lane < N_PER_WARP * kCapM) {
      const int r = lane / kCapM;
      const int m = lane - r * kCapM;
      const int n = n0 + r;
      if (n < N && (M_SPEC > 0 || m < M_eff)) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < W_PER_GRP; ++w) sum += sm[grp][w][r][m];
        store_val(m, n, sum);
      }
    }
  }
}

// Wave 5P-1c: Fused 1-kernel shared W13 + SwiGLU (12.85us on S5000 for N_half=288, K=5120!)
template <int M_SPEC>
__global__ void __launch_bounds__(256) w5p_shared_w13_swiglu_f32_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W13,
    uint16_t* __restrict__ MID,
    int M_rt,
    int N_half,
    int K,
    float limit) {
  constexpr int kCapM = (M_SPEC > 0) ? M_SPEC : 6;
  const int M_eff = (M_SPEC > 0) ? M_SPEC : M_rt;
  const int n = blockIdx.x;
  if (n >= N_half) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int vec_k = K >> 3;
  const uint4* wg = reinterpret_cast<const uint4*>(W13 + static_cast<int64_t>(n) * K);
  const uint4* wu = reinterpret_cast<const uint4*>(W13 + static_cast<int64_t>(n + N_half) * K);
  const uint4* xp = reinterpret_cast<const uint4*>(X);

  float ag[kCapM], au[kCapM];
#pragma unroll
  for (int m = 0; m < kCapM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

  for (int c = threadIdx.x; c < vec_k; c += 256) {
    float xf[kCapM][8];
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        const uint4 xv = __ldg(xp + m * vec_k + c);
        xf[m][0] = __uint_as_float((xv.x & 0xffffu) << 16);
        xf[m][1] = __uint_as_float(xv.x & 0xffff0000u);
        xf[m][2] = __uint_as_float((xv.y & 0xffffu) << 16);
        xf[m][3] = __uint_as_float(xv.y & 0xffff0000u);
        xf[m][4] = __uint_as_float((xv.z & 0xffffu) << 16);
        xf[m][5] = __uint_as_float(xv.z & 0xffff0000u);
        xf[m][6] = __uint_as_float((xv.w & 0xffffu) << 16);
        xf[m][7] = __uint_as_float(xv.w & 0xffff0000u);
      }
    }
    const uint4 wgv = wg[c];
    const float g0 = __uint_as_float((wgv.x & 0xffffu) << 16), g1 = __uint_as_float(wgv.x & 0xffff0000u);
    const float g2 = __uint_as_float((wgv.y & 0xffffu) << 16), g3 = __uint_as_float(wgv.y & 0xffff0000u);
    const float g4 = __uint_as_float((wgv.z & 0xffffu) << 16), g5 = __uint_as_float(wgv.z & 0xffff0000u);
    const float g6 = __uint_as_float((wgv.w & 0xffffu) << 16), g7 = __uint_as_float(wgv.w & 0xffff0000u);
    const uint4 wuv = wu[c];
    const float u0 = __uint_as_float((wuv.x & 0xffffu) << 16), u1 = __uint_as_float(wuv.x & 0xffff0000u);
    const float u2 = __uint_as_float((wuv.y & 0xffffu) << 16), u3 = __uint_as_float(wuv.y & 0xffff0000u);
    const float u4 = __uint_as_float((wuv.z & 0xffffu) << 16), u5 = __uint_as_float(wuv.z & 0xffff0000u);
    const float u6 = __uint_as_float((wuv.w & 0xffffu) << 16), u7 = __uint_as_float(wuv.w & 0xffff0000u);
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        ag[m] = fmaf(xf[m][0], g0, fmaf(xf[m][1], g1, fmaf(xf[m][2], g2, fmaf(xf[m][3], g3,
                fmaf(xf[m][4], g4, fmaf(xf[m][5], g5, fmaf(xf[m][6], g6, fmaf(xf[m][7], g7, ag[m]))))))));
        au[m] = fmaf(xf[m][0], u0, fmaf(xf[m][1], u1, fmaf(xf[m][2], u2, fmaf(xf[m][3], u3,
                fmaf(xf[m][4], u4, fmaf(xf[m][5], u5, fmaf(xf[m][6], u6, fmaf(xf[m][7], u7, au[m]))))))));
      }
    }
  }
  __shared__ float sg[8][kCapM], su[8][kCapM];
#pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    if (M_SPEC > 0 || m < M_eff) {
      float vg = ag[m], vu = au[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vg += __shfl_xor_sync(0xffffffffu, vg, off, 32);
        vu += __shfl_xor_sync(0xffffffffu, vu, off, 32);
      }
      if (lane == 0) { sg[warp][m] = vg; su[warp][m] = vu; }
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M_eff) {
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { g += sg[w][lane]; u += su[w][lane]; }
    // Exact BF16 rounding parity with deepseek_v4_shared_swiglu
    g = __uint_as_float(static_cast<uint32_t>(w5p_f32_to_bf16_raw(g)) << 16);
    u = __uint_as_float(static_cast<uint32_t>(w5p_f32_to_bf16_raw(u)) << 16);
    if (limit > 0.0f) {
      g = fminf(g, limit);
      u = fmaxf(fminf(u, limit), -limit);
    }
    const float sw = (g / (1.0f + expf(-g))) * u;
    MID[lane * N_half + n] = w5p_f32_to_bf16_raw(sw);
  }
}

// Wave 5P-1d: Subwarp-8 exact-FP32 shared W2 GEMV (11.34us on S5000 for N=5120, K=288!)
template <int M_SPEC>
__global__ void __launch_bounds__(256) w5p_shared_w2_subwarp8_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ Y,
    int M_rt,
    int N,
    int K) {
  constexpr int kCapM = (M_SPEC > 0) ? M_SPEC : 6;
  const int M_eff = (M_SPEC > 0) ? M_SPEC : M_rt;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_row = lane >> 3;   // 4 rows per warp
  const int sub_lane = lane & 7;   // 8 lanes per row
  const int n = (blockIdx.x * 8 + warp) * 4 + sub_row;
  if (n >= N) return;
  const int vec_k = K >> 3;
  const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
  const uint4* xp = reinterpret_cast<const uint4*>(X);

  float acc[kCapM];
#pragma unroll
  for (int m = 0; m < kCapM; ++m) acc[m] = 0.0f;

  for (int c = sub_lane; c < vec_k; c += 8) {
    const uint4 wv = wp[c];
    const float w0 = __uint_as_float((wv.x & 0xffffu) << 16);
    const float w1 = __uint_as_float(wv.x & 0xffff0000u);
    const float w2 = __uint_as_float((wv.y & 0xffffu) << 16);
    const float w3 = __uint_as_float(wv.y & 0xffff0000u);
    const float w4 = __uint_as_float((wv.z & 0xffffu) << 16);
    const float w5 = __uint_as_float(wv.z & 0xffff0000u);
    const float w6 = __uint_as_float((wv.w & 0xffffu) << 16);
    const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        const uint4 xv = __ldg(xp + m * vec_k + c);
        float a = acc[m];
        a = fmaf(__uint_as_float((xv.x & 0xffffu) << 16), w0, a);
        a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
        a = fmaf(__uint_as_float((xv.y & 0xffffu) << 16), w2, a);
        a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
        a = fmaf(__uint_as_float((xv.z & 0xffffu) << 16), w4, a);
        a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
        a = fmaf(__uint_as_float((xv.w & 0xffffu) << 16), w6, a);
        a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
        acc[m] = a;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    if (M_SPEC > 0 || m < M_eff) {
      float v = acc[m];
      v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
      if (sub_lane == 0) Y[m * N + n] = w5p_f32_to_bf16_raw(v);
    }
  }
}

template <bool OutBF16>
void launch_w5p_bf16_gemv_dispatch(
    const uint16_t* X, const uint16_t* W, void* Y,
    int M, int N, int K, musaStream_t stream) {
  auto launch_m = [&](auto m_tag) {
    constexpr int kM = decltype(m_tag)::value;
    constexpr int kTile = (kM > 0) ? kM : 6;
    const uint32_t gy = static_cast<uint32_t>((M + kTile - 1) / kTile);
    if (N <= 512 && K >= 1024) {
      // gate [384, 5120] -> 12.1us (M=6), ~22us (M=24), exact FP32!
      w5p_bf16_gemv_f32_kernel<kM, 1, 8, 1, OutBF16>
          <<<dim3(static_cast<uint32_t>(N), gy, 1), 256, 0, stream>>>(X, W, Y, M, N, K);
    } else if (N <= 1024 && K >= 2048) {
      w5p_bf16_gemv_f32_kernel<kM, 2, 4, 1, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 1) / 2), gy, 1), 128, 0, stream>>>(X, W, Y, M, N, K);
    } else if (K <= 1024) {
      w5p_bf16_gemv_f32_kernel<kM, 4, 1, 2, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 7) / 8), gy, 1), 64, 0, stream>>>(X, W, Y, M, N, K);
    } else if (K <= 2048) {
      w5p_bf16_gemv_f32_kernel<kM, 2, 1, 4, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 7) / 8), gy, 1), 128, 0, stream>>>(X, W, Y, M, N, K);
    } else {
      w5p_bf16_gemv_f32_kernel<kM, 2, 2, 2, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 3) / 4), gy, 1), 128, 0, stream>>>(X, W, Y, M, N, K);
    }
  };
  if (M % 6 == 0) launch_m(std::integral_constant<int, 6>{});
  else if (M % 5 == 0) launch_m(std::integral_constant<int, 5>{});
  else if (M == 1) launch_m(std::integral_constant<int, 1>{});
  else launch_m(std::integral_constant<int, -6>{});
}


// Wave 5Q-1: Cold-HBM 60-block BF16 split-K mHC dot + square_sum (14.3us on MTT S5000!)
// 8 warps x 3 FN rows = 24 rows/block; warp 0 also computes sqsum!
template <int M_SPEC>
__global__ void __launch_bounds__(256) w5q_mhc_dot_splitk_bf16_kernel(
    const uint16_t* __restrict__ X,      // [M, K] BF16 (K=20480)
    const uint16_t* __restrict__ FN,     // [24, K] BF16
    float* __restrict__ PART,            // [splits, M, 24] FP32
    float* __restrict__ SQ,              // [splits, M] FP32
    int M_rt,
    int K) {
  constexpr int kCapM = (M_SPEC > 0) ? M_SPEC : 8;
  const int M_eff = (M_SPEC > 0) ? M_SPEC : M_rt;
  const int b = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int vec_k = K >> 3;
  const int per_blk = (vec_k + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
  const int c0 = b * per_blk;
  const int c1 = min(vec_k, c0 + per_blk);

  const uint4* xp = reinterpret_cast<const uint4*>(X);
  float acc[3][kCapM];
  float sq[kCapM];
#pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    sq[m] = 0.0f;
    acc[0][m] = 0.0f;
    acc[1][m] = 0.0f;
    acc[2][m] = 0.0f;
  }
  const int r0 = warp * 3;
  const uint4* fn0 = reinterpret_cast<const uint4*>(FN + static_cast<int64_t>(r0 + 0) * K);
  const uint4* fn1 = reinterpret_cast<const uint4*>(FN + static_cast<int64_t>(r0 + 1) * K);
  const uint4* fn2 = reinterpret_cast<const uint4*>(FN + static_cast<int64_t>(r0 + 2) * K);

  for (int c = c0 + lane; c < c1; c += 32) {
    float xf[kCapM][8];
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        const uint4 xv = __ldg(xp + m * vec_k + c);
        xf[m][0] = __uint_as_float((xv.x & 0xffffu) << 16);
        xf[m][1] = __uint_as_float(xv.x & 0xffff0000u);
        xf[m][2] = __uint_as_float((xv.y & 0xffffu) << 16);
        xf[m][3] = __uint_as_float(xv.y & 0xffff0000u);
        xf[m][4] = __uint_as_float((xv.z & 0xffffu) << 16);
        xf[m][5] = __uint_as_float(xv.z & 0xffff0000u);
        xf[m][6] = __uint_as_float((xv.w & 0xffffu) << 16);
        xf[m][7] = __uint_as_float(xv.w & 0xffff0000u);
        if (warp == 0) {
          float s = sq[m];
          s = fmaf(xf[m][0], xf[m][0], s); s = fmaf(xf[m][1], xf[m][1], s);
          s = fmaf(xf[m][2], xf[m][2], s); s = fmaf(xf[m][3], xf[m][3], s);
          s = fmaf(xf[m][4], xf[m][4], s); s = fmaf(xf[m][5], xf[m][5], s);
          s = fmaf(xf[m][6], xf[m][6], s); s = fmaf(xf[m][7], xf[m][7], s);
          sq[m] = s;
        }
      }
    }
    const uint4 fv[3] = {fn0[c], fn1[c], fn2[c]};
#pragma unroll
    for (int ri = 0; ri < 3; ++ri) {
      const float f0 = __uint_as_float((fv[ri].x & 0xffffu) << 16);
      const float f1 = __uint_as_float(fv[ri].x & 0xffff0000u);
      const float f2 = __uint_as_float((fv[ri].y & 0xffffu) << 16);
      const float f3 = __uint_as_float(fv[ri].y & 0xffff0000u);
      const float f4 = __uint_as_float((fv[ri].z & 0xffffu) << 16);
      const float f5 = __uint_as_float(fv[ri].z & 0xffff0000u);
      const float f6 = __uint_as_float((fv[ri].w & 0xffffu) << 16);
      const float f7 = __uint_as_float(fv[ri].w & 0xffff0000u);
#pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (M_SPEC > 0 || m < M_eff) {
          float a = acc[ri][m];
          a = fmaf(xf[m][0], f0, a); a = fmaf(xf[m][1], f1, a);
          a = fmaf(xf[m][2], f2, a); a = fmaf(xf[m][3], f3, a);
          a = fmaf(xf[m][4], f4, a); a = fmaf(xf[m][5], f5, a);
          a = fmaf(xf[m][6], f6, a); a = fmaf(xf[m][7], f7, a);
          acc[ri][m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    if (M_SPEC > 0 || m < M_eff) {
#pragma unroll
      for (int ri = 0; ri < 3; ++ri) {
        float v = acc[ri][m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          v += __shfl_xor_sync(0xffffffffu, v, off, 32);
        }
        if (lane == 0) PART[(b * M_eff + m) * 24 + (r0 + ri)] = v;
      }
      if (warp == 0) {
        float s = sq[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        }
        if (lane == 0) SQ[b * M_eff + m] = s;
      }
    }
  }
}

}  // namespace

torch::Tensor v13_w5p_bf16_gemv_f32(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  CHECK_LE(M, 8);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  if (M == 0 || N == 0) return out;
  launch_w5p_bf16_gemv_dispatch<true>(
      reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>()),
      out.data_ptr<c10::BFloat16>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      current_musa_stream(xc.device()));
  check_musa_kernel_launch("v13_w5p_bf16_gemv_f32");
  return out;
}

torch::Tensor v13_w5p_bf16_gemv_f32_out(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  CHECK_LE(M, 32);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options().dtype(torch::kFloat32));
  if (M == 0 || N == 0) return out;
  launch_w5p_bf16_gemv_dispatch<false>(
      reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>()),
      out.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      current_musa_stream(xc.device()));
  check_musa_kernel_launch("v13_w5p_bf16_gemv_f32_out");
  return out;
}

torch::Tensor v13_w5p_shared_w13_swiglu_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& w13_bf16,
    double swiglu_limit) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = w13_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N_half = wc.size(0) / 2;
  CHECK_LE(M, 8);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor mid = torch::empty({M, N_half}, xc.options());
  if (M == 0 || N_half == 0) return mid;
  const auto stream = current_musa_stream(xc.device());
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>());
  const uint16_t* wp = reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>());
  uint16_t* mp = reinterpret_cast<uint16_t*>(mid.data_ptr<c10::BFloat16>());
  const float lim = static_cast<float>(swiglu_limit);
  if (M == 6) {
    w5p_shared_w13_swiglu_f32_kernel<6><<<static_cast<uint32_t>(N_half), 256, 0, stream>>>(xp, wp, mp, 6, static_cast<int>(N_half), static_cast<int>(K), lim);
  } else if (M == 5) {
    w5p_shared_w13_swiglu_f32_kernel<5><<<static_cast<uint32_t>(N_half), 256, 0, stream>>>(xp, wp, mp, 5, static_cast<int>(N_half), static_cast<int>(K), lim);
  } else if (M == 1) {
    w5p_shared_w13_swiglu_f32_kernel<1><<<static_cast<uint32_t>(N_half), 256, 0, stream>>>(xp, wp, mp, 1, static_cast<int>(N_half), static_cast<int>(K), lim);
  } else {
    w5p_shared_w13_swiglu_f32_kernel<-6><<<static_cast<uint32_t>(N_half), 256, 0, stream>>>(xp, wp, mp, static_cast<int>(M), static_cast<int>(N_half), static_cast<int>(K), lim);
  }
  check_musa_kernel_launch("v13_w5p_shared_w13_swiglu_bf16");
  return mid;
}

torch::Tensor v13_w5p_shared_w2_bf16(
    const torch::Tensor& mid_bf16,
    const torch::Tensor& w2_bf16) {
  const torch::Tensor xc = mid_bf16.contiguous();
  const torch::Tensor wc = w2_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  CHECK_LE(M, 8);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  if (M == 0 || N == 0) return out;
  const auto stream = current_musa_stream(xc.device());
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>());
  const uint16_t* wp = reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>());
  uint16_t* yp = reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>());
  const uint32_t grid = static_cast<uint32_t>((N + 31) / 32);
  if (M == 6) {
    w5p_shared_w2_subwarp8_kernel<6><<<grid, 256, 0, stream>>>(xp, wp, yp, 6, static_cast<int>(N), static_cast<int>(K));
  } else if (M == 5) {
    w5p_shared_w2_subwarp8_kernel<5><<<grid, 256, 0, stream>>>(xp, wp, yp, 5, static_cast<int>(N), static_cast<int>(K));
  } else if (M == 1) {
    w5p_shared_w2_subwarp8_kernel<1><<<grid, 256, 0, stream>>>(xp, wp, yp, 1, static_cast<int>(N), static_cast<int>(K));
  } else {
    w5p_shared_w2_subwarp8_kernel<-6><<<grid, 256, 0, stream>>>(xp, wp, yp, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
  }
  check_musa_kernel_launch("v13_w5p_shared_w2_bf16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_w5q_mhc_prenorm_meta_bf16(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    int64_t splits) {
  const torch::Tensor xc = residual_flat.contiguous();
  const torch::Tensor fc = fn_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_GT(M, 0);
  CHECK_LE(M, 8);
  CHECK_EQ(fc.size(0), 24);
  CHECK_EQ(fc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  const auto stream = current_musa_stream(xc.device());
  const int64_t max_splits = static_cast<int64_t>(std::max<int32_t>(1, v13_get_mp_count(xc.device())));
  const int64_t eff_splits = (splits > 0) ? splits : max_splits;
  const int64_t kSplits = std::max<int64_t>(1, std::min<int64_t>(max_splits, eff_splits));
  const auto f32_opts = xc.options().dtype(torch::kFloat32);
  torch::Tensor partial = torch::empty({kSplits, M, 24}, f32_opts);
  torch::Tensor sq = torch::empty({kSplits, M}, f32_opts);
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>());
  const uint16_t* fp = reinterpret_cast<const uint16_t*>(fc.data_ptr<c10::BFloat16>());
  if (M == 6) {
    w5q_mhc_dot_splitk_bf16_kernel<6><<<static_cast<uint32_t>(kSplits), 256, 0, stream>>>(
        xp, fp, partial.data_ptr<float>(), sq.data_ptr<float>(), 6, static_cast<int>(K));
  } else if (M == 5) {
    w5q_mhc_dot_splitk_bf16_kernel<5><<<static_cast<uint32_t>(kSplits), 256, 0, stream>>>(
        xp, fp, partial.data_ptr<float>(), sq.data_ptr<float>(), 5, static_cast<int>(K));
  } else {
    w5q_mhc_dot_splitk_bf16_kernel<-8><<<static_cast<uint32_t>(kSplits), 256, 0, stream>>>(
        xp, fp, partial.data_ptr<float>(), sq.data_ptr<float>(), static_cast<int>(M), static_cast<int>(K));
  }
  torch::Tensor pre = torch::empty({M, 4}, f32_opts);
  torch::Tensor post = torch::empty({M, 4}, f32_opts);
  torch::Tensor comb = torch::empty({M, 4, 4}, f32_opts);
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      partial.data_ptr<float>(),
      sq.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      M,
      kSplits,
      static_cast<float>(K),
      static_cast<float>(norm_eps),
      sinkhorn_iters,
      static_cast<float>(sinkhorn_eps));
  check_musa_kernel_launch("v13_w5q_mhc_prenorm_meta_bf16");
  return {std::move(pre), std::move(post), std::move(comb)};
}


namespace {
__global__ void __launch_bounds__(256) w5r_draft_init_mhc_kernel(
    const uint4* __restrict__ src,      // [M, H/8]
    uint4* __restrict__ dst_hidden,     // [M, 4, H/8]
    float* __restrict__ dst_pre,        // [M, 4]
    int64_t M,
    int64_t vec_h) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;
  const uint4* srow = src + m * vec_h;
  uint4* d0 = dst_hidden + (m * 4 + 0) * vec_h;
  uint4* d1 = dst_hidden + (m * 4 + 1) * vec_h;
  uint4* d2 = dst_hidden + (m * 4 + 2) * vec_h;
  uint4* d3 = dst_hidden + (m * 4 + 3) * vec_h;
  for (int64_t c = threadIdx.x; c < vec_h; c += 256) {
    const uint4 v = srow[c];
    d0[c] = v;
    d1[c] = v;
    d2[c] = v;
    d3[c] = v;
  }
  if (threadIdx.x < 4) {
    dst_pre[m * 4 + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
  }
}

// Wave 5R-7b: Single-block 1-kernel fused decode engram hash (zero to(kInt64) casts!)
template <typename IdT, typename PosT, typename TblT>
__global__ void __launch_bounds__(288) w5r_engram_hash_small_kernel(
    const IdT* __restrict__ ids,
    const PosT* __restrict__ positions,
    const TblT* __restrict__ table,
    int32_t* __restrict__ history,
    const int64_t* __restrict__ token_map,
    const int64_t* __restrict__ multipliers,  // [2, 4]
    const int64_t* __restrict__ primes,       // [2, 3, 8]
    const int64_t* __restrict__ offsets,      // [2, 24]
    int32_t* __restrict__ output,             // [N, 2, 24]
    bool* __restrict__ active,                // [N]
    int64_t n,
    int64_t map_size,
    int64_t history_size,
    int64_t table_cols,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const int32_t* __restrict__ lookback_ids,
    int64_t lookback_depth,
    int32_t is_tree_2l = 0) {
  __shared__ int64_t s_mapped[kW5rEngramHashSmallMaxTokens];
  __shared__ int64_t s_roll0[kW5rEngramHashSmallMaxTokens * 3];
  __shared__ int64_t s_roll1[kW5rEngramHashSmallMaxTokens * 3];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t tok = static_cast<int64_t>(ids[i]);
    const bool dead = (tok == 129264LL);
    active[i] = !dead;
    if (dead) {
      s_mapped[i] = -1LL;
    } else {
      const int64_t clamped = tok < 0 ? 0 : (tok >= map_size ? map_size - 1 : tok);
      s_mapped[i] = token_map[clamped];
    }
  }
  __syncthreads();
  // W5Z2-1: Phase 2 computes rolling XOR hashes (zero divisions!)
  // Wave 10A/10E + Wave 3.5: Unified 2-branch, Tree-2L, and Pair-Aligned Wide Tree (Q=12/16)!
  const int64_t b_slot = n - 2;
  const int64_t pb_e = (n == 6 || n == 8 || n == 10 || n == 12 || n == 16) ? static_cast<int64_t>(positions[b_slot]) : int64_t{-1};
  const bool is_wide_eh = ((n == 12 || n == 16) && pb_e == start + 2);
  const int64_t branch_depth = is_wide_eh ? ((n == 12) ? 4 : 5) : ((pb_e == start + 1) ? 0 : ((pb_e == start + 2) ? 1 : -1));
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t pos = static_cast<int64_t>(positions[i]);
    int64_t rolling0 = 0, rolling1 = 0;
    bool blocked = false;
    for (int64_t shift = 0; shift < 4; ++shift) {
      const int64_t prev = pos - shift;
      int64_t src = -1;
      if (prev >= start) {
        int64_t idx = i - shift;
        if ((branch_depth == 4 || branch_depth == 5) && i >= 6) {
          const int64_t bs = i & ~int64_t{1};
          const int64_t bd = (branch_depth == 4) ? ((i >= 10) ? 1 : 0) : ((i >= 12) ? 1 : 0);
          const int64_t off = prev - start;
          idx = (off <= bd) ? off : (bs + (off - bd - 1));
        } else if (branch_depth == 2 && i >= 6) {
          const int64_t bs = (i < 8) ? 6 : 8;
          const int64_t bd = (i < 8) ? 0 : 1;
          const int64_t off = prev - start;
          idx = (off <= bd) ? off : (bs + (off - bd - 1));
        } else if (is_tree_2l != 0 && branch_depth == 0 && i == b_slot + 1) {
          // Tree-2L Leaf 1 (b1_d1): parent is a0 (idx=1), grandparent is root (idx=0)!
          const int64_t off = prev - start;
          idx = (off <= 1) ? off : (b_slot + 1);
        } else if (branch_depth >= 0 && branch_depth < 2 && i >= b_slot) {
          const int64_t off = prev - start;
          idx = (off <= branch_depth) ? off : (b_slot + (off - branch_depth - 1));
        }
        if (idx < 0) idx = 0;
        if (idx >= n) idx = n - 1;
        src = s_mapped[idx];
      } else {
        if (prev >= 0) {
          const int64_t blk_col = (prev / block_size) % table_cols;
          const int64_t blk_off = prev % block_size;
          const int64_t blk = static_cast<int64_t>(table[blk_col]);
          if (blk >= 0) {
            const int64_t slot = blk * block_size + blk_off;
            if (slot >= 0) {
              const int64_t hs = slot < history_size ? slot : history_size - 1;
              src = static_cast<int64_t>(history[hs]);
            }
          }
        }
        if (lookback_ids != nullptr && lookback_depth > 0) {
          const int64_t col = start - 1 - prev;
          if (col >= 0 && col < lookback_depth) {
            const int64_t lb_tok = static_cast<int64_t>(lookback_ids[col]);
            if (lb_tok >= 0) {
              src = (lb_tok == 129264LL)
                        ? -1LL
                        : token_map[lb_tok >= map_size ? map_size - 1 : lb_tok];
            }
          }
        }
      }
      if (prev < 0 || src == -1) blocked = true;
      const int64_t val = blocked ? pad_id : src;
      rolling0 ^= val * multipliers[0 * 4 + shift];
      rolling1 ^= val * multipliers[1 * 4 + shift];
      if (shift > 0) {
        s_roll0[i * 3 + (shift - 1)] = rolling0;
        s_roll1[i * 3 + (shift - 1)] = rolling1;
      }
    }
  }
  __syncthreads();
  // W5Z2-1: Phase 3 runs all n*48 64-bit modulos in parallel (1 mod/thread for n=6!)
  const int32_t total_work = static_cast<int32_t>(n) * 48;
  for (int32_t w = tid; w < total_work; w += 288) {
    const int32_t i = w / 48;
    const int32_t rem = w - i * 48;
    const int32_t layer = (rem >= 24) ? 1 : 0;
    const int32_t col24 = rem - layer * 24;
    const int32_t s1 = col24 >> 3;
    const int64_t roll = (layer == 0) ? s_roll0[i * 3 + s1] : s_roll1[i * 3 + s1];
    const int64_t p = primes[layer * 24 + col24];
    int64_t r = roll % p;
    if (r < 0) r += p;
    output[(i * 2 + layer) * 24 + col24] = static_cast<int32_t>(r + offsets[layer * 24 + col24]);
  }
  __syncthreads();
  // Commit mapped tokens to history_ (matches engram_hash.h circular % table_cols!)
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t pos = (branch_depth >= 0) ? (start + i) : static_cast<int64_t>(positions[i]);
    if (pos >= 0) {
      const int64_t blk_col = (pos / block_size) % table_cols;
      const int64_t blk_off = pos % block_size;
      const int64_t blk = static_cast<int64_t>(table[blk_col]);
      if (blk >= 0) {
        const int64_t slot = blk * block_size + blk_off;
        if (slot >= 0 && slot < history_size) {
          history[slot] = static_cast<int32_t>(s_mapped[i]);
        }
      }
    }
  }
}

struct W6rStarts8 {
  int64_t s[16];
};

template <typename IdT, typename PosT, typename TblT>
__global__ void __launch_bounds__(288) w6r_engram_hash_batched_local_i32_kernel(
    const IdT* __restrict__ ids_all,          // [R * Q]
    const PosT* __restrict__ pos_all,         // [R * Q]
    const TblT* __restrict__ table_all,       // [R, table_cols]
    int32_t* __restrict__ history,            // [history_size]
    const int64_t* __restrict__ token_map,    // [map_size]
    const int64_t* __restrict__ multipliers,  // [2, 4]
    const int64_t* __restrict__ primes,       // [2, 24]
    const int64_t* __restrict__ offsets,      // [2, 24]
    int32_t* __restrict__ output_all,         // [R * Q, 2, l_heads]
    bool* __restrict__ active_all,            // [R * Q]
    int64_t per_req_q,
    int64_t map_size,
    int64_t history_size,
    int64_t table_cols,
    int64_t pad_id,
    int64_t block_size,
    W6rStarts8 starts,
    int64_t h_start,
    int64_t l_heads,
    const int32_t* __restrict__ lookback_all,  // nullptr OR [R, lookback_depth]
    int64_t lookback_depth,
    int32_t is_tree_2l = 0) {
  const int32_t req = static_cast<int32_t>(blockIdx.x);
  const int64_t n = per_req_q;
  const int64_t tok_off = static_cast<int64_t>(req) * n;
  const IdT* ids = ids_all + tok_off;
  const PosT* positions = pos_all + tok_off;
  const TblT* table = table_all + static_cast<int64_t>(req) * table_cols;
  const int32_t* lookback_ids =
      (lookback_all != nullptr && lookback_depth > 0)
          ? (lookback_all + static_cast<int64_t>(req) * lookback_depth)
          : nullptr;
  const int64_t start = starts.s[req];
  int32_t* output = output_all + tok_off * 2 * l_heads;
  bool* active = active_all + tok_off;

  __shared__ int64_t s_mapped[32];
  __shared__ int64_t s_roll0[32 * 3];
  __shared__ int64_t s_roll1[32 * 3];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t tok = static_cast<int64_t>(ids[i]);
    const bool dead = (tok == 129264LL);
    active[i] = !dead;
    if (dead) {
      s_mapped[i] = -1LL;
    } else {
      const int64_t clamped = tok < 0 ? 0 : (tok >= map_size ? map_size - 1 : tok);
      s_mapped[i] = token_map[clamped];
    }
  }
  __syncthreads();
  // Wave 10A/10E + Wave 3.5: Unified 2-branch, Tree-2L, and Pair-Aligned Wide Tree (Q=12/16)!
  const int64_t b_slot = n - 2;
  const int64_t pb_e = (n == 6 || n == 8 || n == 10 || n == 12 || n == 16) ? static_cast<int64_t>(positions[b_slot]) : int64_t{-1};
  const bool is_wide_eh = ((n == 12 || n == 16) && pb_e == start + 2);
  const int64_t branch_depth = is_wide_eh ? ((n == 12) ? 4 : 5) : ((pb_e == start + 1) ? 0 : ((pb_e == start + 2) ? 1 : -1));
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t pos = static_cast<int64_t>(positions[i]);
    int64_t rolling0 = 0, rolling1 = 0;
    bool blocked = false;
    for (int64_t shift = 0; shift < 4; ++shift) {
      const int64_t prev = pos - shift;
      int64_t src = -1;
      if (prev >= start) {
        int64_t idx = i - shift;
        if ((branch_depth == 4 || branch_depth == 5) && i >= 6) {
          const int64_t bs = i & ~int64_t{1};
          const int64_t bd = (branch_depth == 4) ? ((i >= 10) ? 1 : 0) : ((i >= 12) ? 1 : 0);
          const int64_t off = prev - start;
          idx = (off <= bd) ? off : (bs + (off - bd - 1));
        } else if (branch_depth == 2 && i >= 6) {
          const int64_t bs = (i < 8) ? 6 : 8;
          const int64_t bd = (i < 8) ? 0 : 1;
          const int64_t off = prev - start;
          idx = (off <= bd) ? off : (bs + (off - bd - 1));
        } else if (is_tree_2l != 0 && branch_depth == 0 && i == b_slot + 1) {
          // Tree-2L Leaf 1 (b1_d1): parent is a0 (idx=1), grandparent is root (idx=0)!
          const int64_t off = prev - start;
          idx = (off <= 1) ? off : (b_slot + 1);
        } else if (branch_depth >= 0 && branch_depth < 2 && i >= b_slot) {
          const int64_t off = prev - start;
          idx = (off <= branch_depth) ? off : (b_slot + (off - branch_depth - 1));
        }
        if (idx < 0) idx = 0;
        if (idx >= n) idx = n - 1;
        src = s_mapped[idx];
      } else {
        if (prev >= 0) {
          const int64_t blk_col = (prev / block_size) % table_cols;
          const int64_t blk_off = prev % block_size;
          const int64_t blk = static_cast<int64_t>(table[blk_col]);
          if (blk >= 0) {
            const int64_t slot = blk * block_size + blk_off;
            if (slot >= 0) {
              const int64_t hs = slot < history_size ? slot : history_size - 1;
              src = static_cast<int64_t>(history[hs]);
            }
          }
        }
        if (lookback_ids != nullptr && lookback_depth > 0) {
          const int64_t col = start - 1 - prev;
          if (col >= 0 && col < lookback_depth) {
            const int64_t lb_tok = static_cast<int64_t>(lookback_ids[col]);
            if (lb_tok >= 0) {
              src = (lb_tok == 129264LL)
                        ? -1LL
                        : token_map[lb_tok >= map_size ? map_size - 1 : lb_tok];
            }
          }
        }
      }
      if (prev < 0 || src == -1) blocked = true;
      const int64_t val = blocked ? pad_id : src;
      rolling0 ^= val * multipliers[0 * 4 + shift];
      rolling1 ^= val * multipliers[1 * 4 + shift];
      if (shift > 0) {
        s_roll0[i * 3 + (shift - 1)] = rolling0;
        s_roll1[i * 3 + (shift - 1)] = rolling1;
      }
    }
  }
  __syncthreads();
  // Only compute this rank's local heads (3 heads * 2 layers * 6 tokens = 36 mods/CTA!)
  const int32_t lh = static_cast<int32_t>(l_heads);
  const int32_t per_tok = 2 * lh;
  const int32_t total_work = static_cast<int32_t>(n) * per_tok;
  for (int32_t w = tid; w < total_work; w += 288) {
    const int32_t i = w / per_tok;
    const int32_t rem = w - i * per_tok;
    const int32_t layer = (rem >= lh) ? 1 : 0;
    const int32_t h_loc = rem - layer * lh;
    const int32_t col24 = static_cast<int32_t>(h_start) + h_loc;
    const int32_t s1 = col24 >> 3;
    const int64_t roll = (layer == 0) ? s_roll0[i * 3 + s1] : s_roll1[i * 3 + s1];
    const int64_t p = primes[layer * 24 + col24];
    int64_t r = roll % p;
    if (r < 0) r += p;
    output[(i * 2 + layer) * lh + h_loc] = static_cast<int32_t>(r + offsets[layer * 24 + col24]);
  }
  __syncthreads();
  for (int64_t i = tid; i < n; i += 288) {
    const int64_t pos = (branch_depth >= 0) ? (start + i) : static_cast<int64_t>(positions[i]);
    if (pos >= 0) {
      const int64_t blk_col = (pos / block_size) % table_cols;
      const int64_t blk_off = pos % block_size;
      const int64_t blk = static_cast<int64_t>(table[blk_col]);
      if (blk >= 0) {
        const int64_t slot = blk * block_size + blk_off;
        if (slot >= 0 && slot < history_size) {
          history[slot] = static_cast<int32_t>(s_mapped[i]);
        }
      }
    }
  }
}

__global__ void w5y_engram_restore_history_i32_kernel(
    const int32_t* __restrict__ pairs,
    const int64_t* __restrict__ token_map,
    int32_t* __restrict__ history,
    int64_t n_pairs,
    int64_t map_size,
    int64_t history_size) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int64_t i = 0; i < n_pairs; ++i) {
    const int64_t slot = static_cast<int64_t>(pairs[i * 2]);
    if (slot >= 0 && slot < history_size) {
      const int64_t tok = static_cast<int64_t>(pairs[i * 2 + 1]);
      int32_t val = -1;
      if (tok != 129264LL) {
        const int64_t clamped = tok < 0 ? 0 : (tok >= map_size ? map_size - 1 : tok);
        val = static_cast<int32_t>(token_map[clamped]);
      }
      history[slot] = val;
    }
  }
}
}  // namespace

std::pair<torch::Tensor, torch::Tensor> v13_draft_init_mhc_hidden_pre(
    const torch::Tensor& hidden_2d) {
  const torch::Tensor xc = hidden_2d.contiguous();
  const int64_t M = xc.size(0);
  const int64_t H = xc.size(1);
  CHECK_EQ(H % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor h4 = torch::empty({M, 4, H}, xc.options());
  torch::Tensor pre = torch::empty({M, 4}, xc.options().dtype(torch::kFloat32));
  if (M > 0) {
    w5r_draft_init_mhc_kernel<<<static_cast<uint32_t>(M), 256, 0, current_musa_stream(xc.device())>>>(
        reinterpret_cast<const uint4*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<uint4*>(h4.data_ptr<c10::BFloat16>()),
        pre.data_ptr<float>(), M, H >> 3);
    check_musa_kernel_launch("w5r_draft_init_mhc");
  }
  return {std::move(h4), std::move(pre)};
}

std::pair<torch::Tensor, torch::Tensor> v13_w5r_engram_hash_small_i32(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback_ids,
    int64_t batch_reqs) {
  const int64_t n = ids.numel();
  CHECK_LE(n, kW5rEngramHashSmallMaxTokens);
  torch::DeviceGuard guard(ids.device());
  torch::Tensor output = torch::empty({n, 2, 24}, ids.options().dtype(torch::kInt32));
  torch::Tensor active = torch::empty({n}, ids.options().dtype(torch::kBool));
  if (n == 0) return {std::move(output), std::move(active)};
  const torch::Tensor id_c = ids.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const torch::Tensor tbl_c = table.select(0, 0).contiguous();
  torch::Tensor lb_c;
  const int32_t* lb_ptr = nullptr;
  int64_t lb_depth = 0;
  if (lookback_ids.has_value() && lookback_ids->defined() && lookback_ids->numel() > 0) {
    lb_c = lookback_ids->select(0, 0);
    if (lb_c.scalar_type() != torch::kInt32) lb_c = lb_c.to(torch::kInt32);
    lb_c = lb_c.contiguous();
    lb_ptr = lb_c.data_ptr<int32_t>();
    lb_depth = lb_c.numel();
  }
  const auto stream = current_musa_stream(ids.device());
  auto launch = [&](auto* idp, auto* posp, auto* tblp) {
    w5r_engram_hash_small_kernel<<<1, 288, 0, stream>>>(
        idp, posp, tblp,
        history.data_ptr<int32_t>(),
        token_map.data_ptr<int64_t>(),
        multipliers.data_ptr<int64_t>(),
        primes.data_ptr<int64_t>(),
        offsets.data_ptr<int64_t>(),
        output.data_ptr<int32_t>(),
        active.data_ptr<bool>(),
        n, token_map.numel(), history.numel(), tbl_c.numel(),
        pad_id, block_size, start, lb_ptr, lb_depth,
        w10e_tree_2l_active_for_batch(batch_reqs, n));
  };
  const bool id32 = id_c.scalar_type() == torch::kInt32;
  const bool pos32 = pos_c.scalar_type() == torch::kInt32;
  const bool tbl32 = tbl_c.scalar_type() == torch::kInt32;
  if (id32 && pos32 && tbl32) launch(id_c.data_ptr<int32_t>(), pos_c.data_ptr<int32_t>(), tbl_c.data_ptr<int32_t>());
  else if (!id32 && !pos32 && !tbl32) launch(id_c.data_ptr<int64_t>(), pos_c.data_ptr<int64_t>(), tbl_c.data_ptr<int64_t>());
  else if (id32 && pos32 && !tbl32) launch(id_c.data_ptr<int32_t>(), pos_c.data_ptr<int32_t>(), tbl_c.data_ptr<int64_t>());
  else if (id32 && !pos32 && tbl32) launch(id_c.data_ptr<int32_t>(), pos_c.data_ptr<int64_t>(), tbl_c.data_ptr<int32_t>());
  else if (!id32 && pos32 && tbl32) launch(id_c.data_ptr<int64_t>(), pos_c.data_ptr<int32_t>(), tbl_c.data_ptr<int32_t>());
  else if (!id32 && !pos32 && tbl32) launch(id_c.data_ptr<int64_t>(), pos_c.data_ptr<int64_t>(), tbl_c.data_ptr<int32_t>());
  else if (!id32 && pos32 && !tbl32) launch(id_c.data_ptr<int64_t>(), pos_c.data_ptr<int32_t>(), tbl_c.data_ptr<int64_t>());
  else launch(id_c.data_ptr<int32_t>(), pos_c.data_ptr<int64_t>(), tbl_c.data_ptr<int64_t>());
  check_musa_kernel_launch("w5r_engram_hash_small_i32");
  return {std::move(output), std::move(active)};
}

std::pair<torch::Tensor, torch::Tensor> v13_w6r_engram_hash_batched_local_i32(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q,
    const int64_t* starts,
    int64_t h_start,
    int64_t l_heads,
    const std::optional<torch::Tensor>& lookback_ids) {
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, 16);
  CHECK_GT(per_req_q, 0);
  CHECK_LE(per_req_q, 32);
  const int64_t total_n = num_reqs * per_req_q;
  CHECK_EQ(ids.numel(), total_n);
  CHECK_EQ(positions.numel(), total_n);
  CHECK_EQ(table.dim(), 2);
  CHECK_GE(table.size(0), num_reqs);
  torch::DeviceGuard guard(ids.device());
  torch::Tensor output =
      torch::empty({total_n, 2, l_heads}, ids.options().dtype(torch::kInt32));
  torch::Tensor active =
      torch::empty({total_n}, ids.options().dtype(torch::kBool));
  const torch::Tensor id_c = ids.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const torch::Tensor tbl_c = table.narrow(0, 0, num_reqs).contiguous();
  torch::Tensor lb_c;
  const int32_t* lb_ptr = nullptr;
  int64_t lb_depth = 0;
  if (lookback_ids.has_value() && lookback_ids->defined() && lookback_ids->numel() > 0) {
    lb_c = lookback_ids.value();
    if (lb_c.scalar_type() != torch::kInt32) lb_c = lb_c.to(torch::kInt32);
    lb_c = lb_c.contiguous();
    lb_ptr = lb_c.data_ptr<int32_t>();
    lb_depth = lb_c.size(1);
  }
  W6rStarts8 st8{};
  for (int64_t r = 0; r < num_reqs; ++r) st8.s[r] = starts[r];
  const auto stream = current_musa_stream(ids.device());
  const int64_t map_size = token_map.numel();
  const int64_t hist_size = history.numel();
  const int64_t tbl_cols = tbl_c.size(1);
  auto launch = [&](auto id_tag, auto pos_tag, auto tbl_tag) {
    using IdT = decltype(id_tag);
    using PosT = decltype(pos_tag);
    using TblT = decltype(tbl_tag);
    w6r_engram_hash_batched_local_i32_kernel<IdT, PosT, TblT>
        <<<static_cast<uint32_t>(num_reqs), 288, 0, stream>>>(
            id_c.data_ptr<IdT>(), pos_c.data_ptr<PosT>(), tbl_c.data_ptr<TblT>(),
            history.data_ptr<int32_t>(), token_map.data_ptr<int64_t>(),
            multipliers.data_ptr<int64_t>(), primes.data_ptr<int64_t>(),
            offsets.data_ptr<int64_t>(), output.data_ptr<int32_t>(),
            active.data_ptr<bool>(), per_req_q, map_size, hist_size, tbl_cols,
            pad_id, block_size, st8, h_start, l_heads, lb_ptr, lb_depth,
            w10e_tree_2l_active_for_batch(num_reqs, per_req_q));
  };
  const bool id32 = (id_c.scalar_type() == torch::kInt32);
  const bool pos32 = (pos_c.scalar_type() == torch::kInt32);
  const bool tbl32 = (tbl_c.scalar_type() == torch::kInt32);
  if (id32 && pos32 && tbl32) launch(int32_t{}, int32_t{}, int32_t{});
  else if (!id32 && pos32 && tbl32) launch(int64_t{}, int32_t{}, int32_t{});
  else if (id32 && !pos32 && tbl32) launch(int32_t{}, int64_t{}, int32_t{});
  else if (!id32 && !pos32 && tbl32) launch(int64_t{}, int64_t{}, int32_t{});
  else if (id32 && pos32 && !tbl32) launch(int32_t{}, int32_t{}, int64_t{});
  else if (!id32 && pos32 && !tbl32) launch(int64_t{}, int32_t{}, int64_t{});
  else if (id32 && !pos32 && !tbl32) launch(int32_t{}, int64_t{}, int64_t{});
  else launch(int64_t{}, int64_t{}, int64_t{});
  check_musa_kernel_launch("v13_w6r_engram_hash_batched_local_i32");
  return {std::move(output), std::move(active)};
}

void v13_w5y_engram_restore_history_i32(
    const torch::Tensor& pairs_i32,
    const torch::Tensor& token_map,
    torch::Tensor& history) {
  const int64_t n_pairs = pairs_i32.size(0);
  if (n_pairs <= 0) return;
  torch::DeviceGuard guard(history.device());
  const torch::Tensor pc = pairs_i32.contiguous();
  const auto stream = current_musa_stream(history.device());
  w5y_engram_restore_history_i32_kernel<<<1, 1, 0, stream>>>(
      pc.data_ptr<int32_t>(),
      token_map.data_ptr<int64_t>(),
      history.data_ptr<int32_t>(),
      n_pairs, token_map.numel(), history.numel());
  check_musa_kernel_launch("w5y_engram_restore_history_i32");
}

// ============================================================================
// Wave 5U: Zero-muBLAS MP31 Hardware BF16 WMMA (m8n16k16) Skinny GEMM Suite
// ============================================================================
namespace {

constexpr int32_t kW5uMmaLayoutKMajor = 1;
constexpr int32_t kW5uMmaTypeBf16 = 3;  // wmma_bfmma

__device__ __forceinline__ void w5u_mma_bf16_m8n16k16(int32_t* acc,
                                                      const int32_t* a,
                                                      const int32_t* b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  __musa_wmma_m8n16k16_mma(
      acc, a, b, acc, 0, 0, 0, 0, 0, kW5uMmaLayoutKMajor, kW5uMmaTypeBf16);
#endif
}

template <int Warps, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
w5u_wmma_bf16_direct_kernel(const __mt_bfloat16* __restrict__ A,
                            const __mt_bfloat16* __restrict__ W,
                            __mt_bfloat16* __restrict__ out,
                            int32_t M,
                            int32_t N,
                            int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][4][32];
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint4* w0_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = warp; ks < k_steps; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) partials[warp][tm][i][lane] = __int_as_float(acc[tm][i]);
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = partials[0][tm][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partials[w][tm][i][lane];
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        out[static_cast<int64_t>(row) * N + col] = __float2bfloat16_rn(sum);
      }
    }
  }
}

template <int Warps, int SplitK, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
w5u_wmma_bf16_sk_kernel(const __mt_bfloat16* __restrict__ A,
                        const __mt_bfloat16* __restrict__ W,
                        float* __restrict__ P,
                        int32_t M,
                        int32_t N,
                        int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][4][32];
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t chunk = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * chunk;
  const int32_t ks1 = (ks0 + chunk < k_steps) ? (ks0 + chunk) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint4* w0_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) partials[warp][tm][i][lane] = __int_as_float(acc[tm][i]);
  }
  __syncthreads();
  if (warp != 0) return;
  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = partials[0][tm][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partials[w][tm][i][lane];
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        dst[static_cast<int64_t>(row) * N + col] = sum;
      }
    }
  }
}

template <int Warps, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
w5u_wmma_bf16_smallk_kernel(const __mt_bfloat16* __restrict__ A,
                            const __mt_bfloat16* __restrict__ W,
                            __mt_bfloat16* __restrict__ out,
                            int32_t M,
                            int32_t N,
                            int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = (static_cast<int32_t>(blockIdx.x) * Warps + warp) * 16;
  if (col_base >= N) return;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint4* w0_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr =
      reinterpret_cast<const uint4*>(W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = 0; ks < k_steps; ++ks) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        out[static_cast<int64_t>(row) * N + col] = __float2bfloat16_rn(__int_as_float(acc[tm][i]));
      }
    }
  }
}

template <int SplitK, bool OutFP32>
__global__ void w5u_sk_reduce_kernel(const float* __restrict__ P,
                                     void* __restrict__ out,
                                     int64_t total) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) sum += P[static_cast<int64_t>(s) * total + idx];
  if constexpr (OutFP32) {
    reinterpret_cast<float*>(out)[idx] = sum;
  } else {
    reinterpret_cast<__mt_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
  }
}

template <int SplitK>
__global__ void w5u_sk_reduce_swiglu_kernel(const float* __restrict__ P,
                                            __mt_bfloat16* __restrict__ mid,
                                            int64_t M,
                                            int64_t N_half,
                                            float limit) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_out = M * N_half;
  if (idx >= total_out) return;
  const int64_t m = idx / N_half;
  const int64_t n = idx - m * N_half;
  const int64_t N2 = N_half * 2;
  const int64_t stride_s = M * N2;
  const int64_t g_off = m * N2 + n;
  const int64_t u_off = g_off + N_half;
  float g = 0.0f, u = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    g += P[static_cast<int64_t>(s) * stride_s + g_off];
    u += P[static_cast<int64_t>(s) * stride_s + u_off];
  }
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    else if (u < -limit) u = -limit;
  }
  const float val = (g / (1.0f + __expf(-g))) * u;
  mid[idx] = __float2bfloat16_rn(val);
}

bool w5u_is_mp31_device(const torch::Device& dev) {
  static const bool mp31 = [&]() {
    musaDeviceProp prop;
    if (musaGetDeviceProperties(&prop, dev.index()) != musaSuccess) return false;
    return prop.major == 3 && prop.minor == 1;
  }();
  return mp31;
}

// ============================================================================
// Wave 6K-2: 120-CTA TileN=32 SplitK=10 WMMA Gate + Fused Reduce/TopK6/Vbias
// Microbenched 10.37us + 8.12us = 18.5us at M=24, K=5120, N=384!
// Bit-exact v41_score (sqrt(softplus(x))) + route_key + 1-barrier bitonic merge!
// ============================================================================
template <int Warps, int SplitK, int TileM, int nN>
__global__ void __launch_bounds__(Warps * 32)
w6k_wmma_gate_sk_n32_kernel(const __mt_bfloat16* __restrict__ A,
                            const __mt_bfloat16* __restrict__ W,
                            float* __restrict__ P,
                            int32_t M,
                            int32_t N,
                            int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][nN][4][32];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * (16 * nN);
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t slice = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * slice;
  const int32_t ks1 = (ks0 + slice < k_steps) ? (ks0 + slice) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint4* w0_ptr[nN];
  const uint4* w1_ptr[nN];
#pragma unroll
  for (int tn = 0; tn < nN; ++tn) {
    const int32_t cb = col_base + tn * 16;
    w0_ptr[tn] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(cb + frag_row) * K);
    w1_ptr[tn] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(cb + frag_row + 8) * K);
  }

  int32_t acc[nM][nN][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[tm][tn][i] = 0;
    }
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    int32_t a0[nM][2], a1[nM][2];
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      a0[tm][0] = static_cast<int32_t>(va.x);
      a0[tm][1] = static_cast<int32_t>(va.y);
      a1[tm][0] = static_cast<int32_t>(va.z);
      a1[tm][1] = static_cast<int32_t>(va.w);
    }
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const uint4 vb0 = __ldg(w0_ptr[tn] + off);
      const uint4 vb1 = __ldg(w1_ptr[tn] + off);
      const int32_t b0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
      const int32_t b1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
      for (int tm = 0; tm < nM; ++tm) {
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a0[tm], b0);
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a1[tm], b1);
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        partials[warp][tm][tn][i][lane] = __int_as_float(acc[tm][tn][i]);
      }
    }
  }
  __syncthreads();
  if (warp != 0) return;

  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const int32_t cb = col_base + tn * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float sum = partials[0][tm][tn][i][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += partials[w][tm][tn][i][lane];
        const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
        const int32_t col = cb + (lane & 7) + ((i & 1) ? 8 : 0);
        if (row < M) {
          dst[static_cast<int64_t>(row) * N + col] = sum;
        }
      }
    }
  }
}

// Wave 6R-2: Parallel-warp epilogue + lower smem (18KB vs 24KB) WMMA gate kernel!
template <int Warps, int SplitK, int TileM, int nN>
__global__ void __launch_bounds__(Warps * 32)
w6r_wmma_gate_sk_n32_par_kernel(const __mt_bfloat16* __restrict__ A,
                                const __mt_bfloat16* __restrict__ W,
                                float* __restrict__ P,
                                int32_t M,
                                int32_t N,
                                int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  constexpr int nTiles = nM * nN;
  static_assert(Warps >= nTiles);
  __shared__ float partials[Warps][nM][nN][4][32];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * (16 * nN);
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t slice = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * slice;
  const int32_t ks1 = (ks0 + slice < k_steps) ? (ks0 + slice) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint4* w0_ptr[nN];
  const uint4* w1_ptr[nN];
#pragma unroll
  for (int tn = 0; tn < nN; ++tn) {
    const int32_t cb = col_base + tn * 16;
    w0_ptr[tn] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(cb + frag_row) * K);
    w1_ptr[tn] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(cb + frag_row + 8) * K);
  }

  int32_t acc[nM][nN][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[tm][tn][i] = 0;
    }
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    int32_t a0[nM][2], a1[nM][2];
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      a0[tm][0] = static_cast<int32_t>(va.x);
      a0[tm][1] = static_cast<int32_t>(va.y);
      a1[tm][0] = static_cast<int32_t>(va.z);
      a1[tm][1] = static_cast<int32_t>(va.w);
    }
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const uint4 vb0 = __ldg(w0_ptr[tn] + off);
      const uint4 vb1 = __ldg(w1_ptr[tn] + off);
      const int32_t b0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
      const int32_t b1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
      for (int tm = 0; tm < nM; ++tm) {
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a0[tm], b0);
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a1[tm], b1);
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        partials[warp][tm][tn][i][lane] = __int_as_float(acc[tm][tn][i]);
      }
    }
  }
  __syncthreads();
  if (warp >= nTiles) return;

  const int tm = warp / nN;
  const int tn = warp % nN;
  const int32_t cb = col_base + tn * 16;
  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sum = partials[0][tm][tn][i][lane];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partials[w][tm][tn][i][lane];
    const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
    const int32_t col = cb + (lane & 7) + ((i & 1) ? 8 : 0);
    if (row < M) {
      dst[static_cast<int64_t>(row) * N + col] = sum;
    }
  }
}

__device__ __forceinline__ float w6k_v41_score(float x) {
  if (x < -20.0f) {
    return expf(x * 0.5f);
  }
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ uint64_t w6k_route_key(float score, int32_t expert) {
  constexpr uint32_t kSign = 0x80000000u;
  constexpr uint32_t kMaxExpert = 511u;
  uint32_t encoded;
  if (isnan(score)) {
    encoded = UINT32_MAX;
  } else {
    const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
    encoded = (bits & kSign) ? ~bits : (bits ^ kSign);
  }
  return (static_cast<uint64_t>(encoded) << 9) | (kMaxExpert - expert);
}

__device__ __forceinline__ uint64_t w6k_route_shuffle_xor(uint64_t value, int32_t offset) {
  const uint32_t lo =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(value), offset, 32);
  const uint32_t hi =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(value >> 32), offset, 32);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

template <int SplitK, typename IdType>
__global__ void __launch_bounds__(384)
w6k_sk_reduce_gate_topk6_vbias_kernel(const float* __restrict__ P,
                                      const float* __restrict__ bias,
                                      const float* __restrict__ vision_bias,
                                      const IdType* __restrict__ input_ids,
                                      int64_t image_token_id,
                                      float* __restrict__ weights,
                                      int64_t* __restrict__ indices,
                                      int32_t M,
                                      bool normalize,
                                      float scale) {
  constexpr int32_t kExperts = 384;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 6;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert & 31;
  const int32_t warp = expert >> 5;
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t stride_s = static_cast<int64_t>(M) * kExperts;
  const int64_t base_off = static_cast<int64_t>(token) * kExperts + expert;

  float logit = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    logit += P[static_cast<int64_t>(s) * stride_s + base_off];
  }

  const bool use_vis = (vision_bias != nullptr && input_ids != nullptr &&
                        static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float original = w6k_v41_score(logit);
  uint64_t key = w6k_route_key(original + row_bias[expert], expert);

  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;

#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) return;

  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[static_cast<int64_t>(token) * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[static_cast<int64_t>(token) * kRoutes + rank] = weight * scale;
    }
  }
}

template <int SplitK, typename IdType>
__global__ void __launch_bounds__(128)
w6l_sk_reduce_gate_topk3_vbias_kernel(const float* __restrict__ P,
                                      const float* __restrict__ bias,
                                      const float* __restrict__ vision_bias,
                                      const IdType* __restrict__ input_ids,
                                      int64_t image_token_id,
                                      float* __restrict__ weights,
                                      int64_t* __restrict__ indices,
                                      int32_t M,
                                      bool normalize,
                                      float scale) {
  constexpr int32_t kExperts = 128;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 3;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert & 31;
  const int32_t warp = expert >> 5;
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t stride_s = static_cast<int64_t>(M) * kExperts;
  const int64_t base_off = static_cast<int64_t>(token) * kExperts + expert;

  float logit = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    logit += P[static_cast<int64_t>(s) * stride_s + base_off];
  }

  const bool use_vis = (vision_bias != nullptr && input_ids != nullptr &&
                        static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float original = w6k_v41_score(logit);
  uint64_t key = w6k_route_key(original + row_bias[expert], expert);

  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;

#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) return;

  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[static_cast<int64_t>(token) * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[static_cast<int64_t>(token) * kRoutes + rank] = weight * scale;
    }
  }
}

}  // namespace



torch::Tensor v13_w5u_wmma_bf16_gemm(const torch::Tensor& input_bf16,
                                     const torch::Tensor& weight_bf16,
                                     int64_t split_k) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  if (M == 0) return torch::empty({0, N}, xc.options());
  if (!w5u_is_mp31_device(xc.device()) ||
      xc.scalar_type() != torch::kBFloat16 || wc.scalar_type() != torch::kBFloat16 ||
      (N % 16) != 0 || (K % 32) != 0 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(wc.data_ptr()) % 16) != 0) {
    return torch::linear(xc, wc);
  }
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (split_k == 4 && K >= 1024) {
    torch::Tensor part = torch::empty({4, M, N}, xc.options().dtype(torch::kFloat32));
    if (M <= 8) {
      w5u_wmma_bf16_sk_kernel<4, 4, 8><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else if (M <= 16) {
      w5u_wmma_bf16_sk_kernel<4, 4, 16><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else if (M <= 24) {
      w5u_wmma_bf16_sk_kernel<4, 4, 24><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else {
      w5u_wmma_bf16_sk_kernel<4, 4, 16><<<dim3(N / 16, 4, (M + 15) / 16), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    }
    const uint32_t rblk = static_cast<uint32_t>((M * N + 255) / 256);
    w5u_sk_reduce_kernel<4, false><<<rblk, 256, 0, stream>>>(
        part.data_ptr<float>(), o_ptr, M * N);
  } else {
    if (M <= 8) {
      w5u_wmma_bf16_direct_kernel<8, 8><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, o_ptr, M, N, K);
    } else if (M <= 16) {
      w5u_wmma_bf16_direct_kernel<8, 16><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, o_ptr, M, N, K);
    } else if (M <= 24) {
      w5u_wmma_bf16_direct_kernel<8, 24><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, o_ptr, M, N, K);
    } else {
      w5u_wmma_bf16_direct_kernel<8, 16><<<dim3(N / 16, (M + 15) / 16), 256, 0, stream>>>(
          a_ptr, w_ptr, o_ptr, M, N, K);
    }
  }
  check_musa_kernel_launch("v13_w5u_wmma_bf16_gemm");
  return out;
}

torch::Tensor v13_w5u_wmma_gate_bf16_f32(const torch::Tensor& input_bf16,
                                         const torch::Tensor& weight_bf16) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  auto f32_opts = xc.options().dtype(torch::kFloat32);
  if (M == 0) return torch::empty({0, N}, f32_opts);
  if (!w5u_is_mp31_device(xc.device()) ||
      xc.scalar_type() != torch::kBFloat16 || wc.scalar_type() != torch::kBFloat16 ||
      (N % 16) != 0 || (K % 32) != 0 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(wc.data_ptr()) % 16) != 0) {
    return torch::linear(xc.to(torch::kFloat32), wc.to(torch::kFloat32));
  }
  torch::Tensor out = torch::empty({M, N}, f32_opts);
  torch::Tensor part = torch::empty({8, M, N}, f32_opts);
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  if (M <= 8) {
    w5u_wmma_bf16_sk_kernel<4, 8, 8><<<dim3(N / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
  } else if (M <= 16) {
    w5u_wmma_bf16_sk_kernel<4, 8, 16><<<dim3(N / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
  } else if (M <= 24) {
    w5u_wmma_bf16_sk_kernel<4, 8, 24><<<dim3(N / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
  } else {
    w5u_wmma_bf16_sk_kernel<4, 8, 16><<<dim3(N / 16, 8, (M + 15) / 16), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
  }
  const uint32_t rblk = static_cast<uint32_t>((M * N + 255) / 256);
  w5u_sk_reduce_kernel<8, true><<<rblk, 256, 0, stream>>>(
      part.data_ptr<float>(), out.data_ptr<float>(), M * N);
  check_musa_kernel_launch("v13_w5u_wmma_gate_bf16_f32");
  return out;
}


// ============================================================================
// Wave 9Q: Prebuilt MP31 BF16 TME+SQMMA Gate (SplitK=10/20 + 1-Bar TopK) & q_b+RoPE
// ============================================================================
namespace {
using W9qGateSkFn = int (*)(
    const void*, const void*, float*,
    const float*, const float*,
    const void*, int, int64_t,
    float*, int64_t*,
    int, int, int, int, int, float, void*);

using W9qQbRopeFn = int (*)(
    const void*, const void*, const void*, int,
    const float*, void*, int, int, int, int, int, void*);

W9qGateSkFn get_w9q_gate_fn() {
  static W9qGateSkFn fn = []() -> W9qGateSkFn {
    const char* en = std::getenv("XLLM_DSV41_W9Q_SQMMA_GATE");
    if (!en || en[0] != '1' || en[1] != '\0') return nullptr;
    const char* path = std::getenv("XLLM_DSV41_W9Q_SQMMA_GATE_SO");
    if (!path || !path[0]) {
      path = "/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/assets/w9q_sqmma/w9q_gate_bf16_sk10.so";
    }
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      LOG(WARNING) << "W9Q_SQMMA_GATE dlopen failed: " << path << " err=" << dlerror();
      return nullptr;
    }
    auto* sym = reinterpret_cast<W9qGateSkFn>(dlsym(h, "w9q_gate_bf16_sk10_run"));
    if (!sym) {
      LOG(WARNING) << "W9Q_SQMMA_GATE dlsym failed: " << dlerror();
      return nullptr;
    }
    LOG(INFO) << "V41_W9Q_SQMMA_GATE_LOADED so=" << path;
    return sym;
  }();
  return fn;
}

W9qQbRopeFn get_w9q_qb_rope_fn() {
  static W9qQbRopeFn fn = []() -> W9qQbRopeFn {
    const char* path = std::getenv("XLLM_DSV41_W9Q_SQMMA_QB_ROPE_SO");
    if (!path || !path[0]) {
      path = "/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/assets/w9q_sqmma/w9q_qb_rope_m16.so";
    }
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      LOG(WARNING) << "W9Q_SQMMA_QB_ROPE dlopen failed: " << path << " err=" << dlerror();
      return nullptr;
    }
    auto* sym = reinterpret_cast<W9qQbRopeFn>(dlsym(h, "w9q_qb_rope_m16_run"));
    if (!sym) {
      LOG(WARNING) << "W9Q_SQMMA_QB_ROPE dlsym failed: " << dlerror();
      return nullptr;
    }
    LOG(INFO) << "V41_W9Q_SQMMA_QB_ROPE_LOADED so=" << path;
    return sym;
  }();
  return fn;
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_w6k_wmma_gate_topk6_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  auto f32_opts = xc.options().dtype(torch::kFloat32);
  auto i64_opts = xc.options().dtype(torch::kInt64);
  if (M == 0) {
    return {torch::empty({0, 6}, f32_opts), torch::empty({0, 6}, i64_opts)};
  }
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());

  static const int w6r_gate_sk = []() {
    const char* e = std::getenv("XLLM_DSV41_W6R_GATE_PAR_SPLITK");
    return (e && e[0]) ? std::atoi(e) : 0;
  }();
  torch::Tensor weights = torch::empty({M, 6}, f32_opts);
  torch::Tensor indices = torch::empty({M, 6}, i64_opts);
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc = has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  const float fscale = static_cast<float>(scale);

  static const int64_t w9q_gate_max_m = []() {
    const char* e = std::getenv("XLLM_DSV41_W9Q_SQMMA_GATE_MAX_M");
    return (e && e[0]) ? std::stoll(e) : int64_t{128};
  }();
  if (auto* w9q_fn = get_w9q_gate_fn(); w9q_fn != nullptr && M <= w9q_gate_max_m && K == 5120 && N == 384 &&
      w5u_is_mp31_device(xc.device())) {
    torch::Tensor part = torch::empty({10, M, N}, f32_opts);
    const int id_is_i32 = (has_vis && idc.scalar_type() == torch::kInt32) ? 1 : 0;
    const void* id_ptr = has_vis ? idc.data_ptr() : nullptr;
    const int rc = w9q_fn(
        xc.data_ptr(), wc.data_ptr(), part.data_ptr<float>(),
        bc.data_ptr<float>(), vb_ptr, id_ptr, id_is_i32, image_token_id,
        weights.data_ptr<float>(), indices.data_ptr<int64_t>(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 6,
        normalize ? 1 : 0, fscale, reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 2) << "V41_W9Q_SQMMA_GATE_TOPK6_ACTIVE M=" << M;
      return {weights, indices};
    }
  }

  auto launch_reduce = [&](auto sk_tag, const torch::Tensor& part) {
    constexpr int kSK = decltype(sk_tag)::value;
    if (has_vis && idc.scalar_type() == torch::kInt32) {
      w6k_sk_reduce_gate_topk6_vbias_kernel<kSK, int32_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr,
              idc.data_ptr<int32_t>(), image_token_id,
              weights.data_ptr<float>(), indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M), normalize, fscale);
    } else {
      const int64_t* id64 = (has_vis && idc.scalar_type() == torch::kInt64)
                                ? idc.data_ptr<int64_t>()
                                : nullptr;
      w6k_sk_reduce_gate_topk6_vbias_kernel<kSK, int64_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr,
              id64, image_token_id,
              weights.data_ptr<float>(), indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M), normalize, fscale);
    }
  };

  auto launch_w6r_par = [&](auto sk_tag) {
    constexpr int kSplitK = decltype(sk_tag)::value;
    torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
    const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
    const dim3 grid(static_cast<uint32_t>(N / 32), kSplitK, gz);
    if (M <= 8) {
      w6r_wmma_gate_sk_n32_par_kernel<8, kSplitK, 8, 2><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else if (M <= 16) {
      w6r_wmma_gate_sk_n32_par_kernel<8, kSplitK, 16, 2><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else {
      w6r_wmma_gate_sk_n32_par_kernel<6, kSplitK, 24, 2><<<grid, 192, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    }
    launch_reduce(sk_tag, part);
  };

  int eff_gate_sk = w6r_gate_sk;
  if (eff_gate_sk < 0) {
    const int32_t mps = v13_get_mp_count(xc.device());
    if (mps < 60) {
      eff_gate_sk = (eff_gate_sk == -2) ? 9 : 4;
    } else {
      eff_gate_sk = 10;
    }
  }

  if (eff_gate_sk == 4) {
    // 56-MP 1-wave (12*4=48<=56), 2-wave (96<=112), 4-wave (192<=224)
    launch_w6r_par(std::integral_constant<int, 4>{});
  } else if (eff_gate_sk == 5) {
    launch_w6r_par(std::integral_constant<int, 5>{});
  } else if (eff_gate_sk == 8) {
    // 56-MP 2-wave (12*8=96<=112), exact divisor of K/32=160
    launch_w6r_par(std::integral_constant<int, 8>{});
  } else if (eff_gate_sk == 9) {
    // 56-MP 2-wave (12*9=108<=112), 4-wave (216<=224), 8-wave (432<=448)
    launch_w6r_par(std::integral_constant<int, 9>{});
  } else if (eff_gate_sk == 10) {
    launch_w6r_par(std::integral_constant<int, 10>{});
  } else {
    constexpr int kSplitK = 10;
    torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
    const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
    const dim3 grid(static_cast<uint32_t>(N / 32), kSplitK, gz);
    if (M <= 8) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 8, 2><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else if (M <= 16) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 16, 2><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 24, 2><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    }
    launch_reduce(std::integral_constant<int, kSplitK>{}, part);
  }
  check_musa_kernel_launch("v13_w6k_wmma_gate_topk6_vbias_bf16");
  return {weights, indices};
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6l_wmma_gate_topk3_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  auto f32_opts = xc.options().dtype(torch::kFloat32);
  auto i64_opts = xc.options().dtype(torch::kInt64);
  if (M == 0) {
    return {torch::empty({0, 3}, f32_opts), torch::empty({0, 3}, i64_opts)};
  }
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());

  if (auto* w9q_fn = get_w9q_gate_fn(); w9q_fn != nullptr && M <= 128 && K == 5120 && N == 128 &&
      w5u_is_mp31_device(xc.device())) {
    torch::Tensor weights_q = torch::empty({M, 3}, f32_opts);
    torch::Tensor indices_q = torch::empty({M, 3}, i64_opts);
    torch::Tensor part_q = torch::empty({20, M, N}, f32_opts);
    const bool has_vis_q = vision_bias.defined() && input_ids.defined();
    const torch::Tensor vbc_q = has_vis_q ? vision_bias.contiguous() : torch::Tensor{};
    const torch::Tensor idc_q = has_vis_q ? input_ids.contiguous() : torch::Tensor{};
    const int id_is_i32 = (has_vis_q && idc_q.scalar_type() == torch::kInt32) ? 1 : 0;
    const int rc = w9q_fn(
        xc.data_ptr(), wc.data_ptr(), part_q.data_ptr<float>(),
        bc.data_ptr<float>(), has_vis_q ? vbc_q.data_ptr<float>() : nullptr,
        has_vis_q ? idc_q.data_ptr() : nullptr, id_is_i32, image_token_id,
        weights_q.data_ptr<float>(), indices_q.data_ptr<int64_t>(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 3,
        normalize ? 1 : 0, static_cast<float>(scale), reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 2) << "V41_W9Q_SQMMA_GATE_TOPK3_ACTIVE M=" << M;
      return {weights_q, indices_q};
    }
  }

  static const int w6l_topk3_sk_env = []() {
    const char* e = std::getenv("XLLM_DSV41_W6L_GATE_TOPK3_SPLITK");
    return (e && e[0]) ? std::atoi(e) : 0;
  }();
  const int32_t topk3_mps = v13_get_mp_count(xc.device());
  const int eff_topk3_sk =
      (w6l_topk3_sk_env > 0) ? w6l_topk3_sk_env : ((topk3_mps < 60 && N == 128) ? 7 : 10);

  torch::Tensor weights = torch::empty({M, 3}, f32_opts);
  torch::Tensor indices = torch::empty({M, 3}, i64_opts);
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc = has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  const float fscale = static_cast<float>(scale);

  auto launch_topk3 = [&](auto sk_tag) {
    constexpr int kSplitK = decltype(sk_tag)::value;
    torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
    const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
    const dim3 grid(static_cast<uint32_t>(N / 16), kSplitK, gz);
    if (M <= 8) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 8, 1><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else if (M <= 16) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 16, 1><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 24, 1><<<grid, 256, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), static_cast<int32_t>(M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    }
    if (has_vis && idc.scalar_type() == torch::kInt32) {
      w6l_sk_reduce_gate_topk3_vbias_kernel<kSplitK, int32_t>
          <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              part.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr,
              idc.data_ptr<int32_t>(), image_token_id,
              weights.data_ptr<float>(), indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M), normalize, fscale);
    } else {
      const int64_t* id64 = (has_vis && idc.scalar_type() == torch::kInt64)
                                ? idc.data_ptr<int64_t>()
                                : nullptr;
      w6l_sk_reduce_gate_topk3_vbias_kernel<kSplitK, int64_t>
          <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              part.data_ptr<float>(), bc.data_ptr<float>(), vb_ptr,
              id64, image_token_id,
              weights.data_ptr<float>(), indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M), normalize, fscale);
    }
  };
  if (eff_topk3_sk == 7) {
    // 56-MP exact 1-wave (8*7=56), 2-wave (112), 4-wave (224) for N=128 draft gate
    launch_topk3(std::integral_constant<int, 7>{});
  } else {
    launch_topk3(std::integral_constant<int, 10>{});
  }
  check_musa_kernel_launch("v13_w6l_wmma_gate_topk3_vbias_bf16");
  return {weights, indices};
}

torch::Tensor v13_w9q_sqmma_qb_rope_m16(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_bf16,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_bf16.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t K = qrc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  if (auto* fn = get_w9q_qb_rope_fn(); fn != nullptr && M > 0 && M <= 128 &&
      N == 4096 && (K % 64) == 0 && tblc.scalar_type() == torch::kFloat32 &&
      tblc.size(1) <= 64 && (tblc.size(1) % 2) == 0 && w5u_is_mp31_device(qrc.device())) {
    torch::Tensor out = torch::empty({M, N}, qrc.options());
    const int pos_is_i32 = (posc.scalar_type() == torch::kInt32) ? 1 : 0;
    const auto stream = current_musa_stream(qrc.device());
    const int rc = fn(
        qrc.data_ptr(), wc.data_ptr(), posc.data_ptr(), pos_is_i32,
        tblc.data_ptr<float>(), out.data_ptr(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(tblc.size(1)), static_cast<int>(tblc.size(0)),
        reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W9Q_SQMMA_QB_ROPE_M16_ACTIVE M=" << M;
      return out.view({M, 8, 512});
    }
  }
  torch::Tensor q = torch::linear(qrc, wc).view({M, 8, N / 8});
  v13_rope_tail64_inplace(q, posc, tblc, /*inverse=*/false);
  return q;
}

torch::Tensor v13_w9s_sqmma_idx_qb_bf16(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_bf16) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_bf16.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t K = qrc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  if (auto* fn = get_w9q_qb_rope_fn(); fn != nullptr && M > 0 && M <= 16 &&
      (N % 64) == 0 && (K % 64) == 0 && w5u_is_mp31_device(qrc.device())) {
    torch::Tensor out = torch::empty({M, N}, qrc.options());
    const auto stream = current_musa_stream(qrc.device());
    const int rc = fn(
        qrc.data_ptr(), wc.data_ptr(), nullptr, 1,
        nullptr, out.data_ptr(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        0, 0, reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 2) << "V41_W9S_SQMMA_IDX_QB_ACTIVE M=" << M;
      return out;
    }
  }
  return torch::linear(qrc, wc);
}




// =============================================================================
// Wave 9T: Exact-BF16 TME+SQMMA Dense Suite (qkv_a+norm+rope, wo_a, o_b, sh_w13+swiglu)
// =============================================================================
namespace {
struct W9tDenseFns {
  using WoaFn = int (*)(const void*, const void*, void*, void*, int, int, int, void*);
  using ObFn = int (*)(const void*, const void*, void*, int, int, int, void*);
  using QkvaFn = int (*)(const void*, const void*, const void*, const void*,
                         const void*, int, const float*, void*, void*, void*,
                         int, int, int, int, int, int, float, void*);
  using Sh13Fn = int (*)(const void*, const void*, void*, void*, int, int, int, float, void*);
  WoaFn woa = nullptr;
  ObFn ob = nullptr;
  QkvaFn qkva = nullptr;
  Sh13Fn sh13 = nullptr;
  bool loaded = false;
};

const W9tDenseFns& get_w9t_dense_fns() {
  static const W9tDenseFns fns = []() {
    W9tDenseFns out;
    const char* p = std::getenv("XLLM_DSV41_W9T_DENSE_BF16_SO");
    if (!p || !p[0]) return out;
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      LOG(WARNING) << "V41_W9T_DENSE dlopen failed: " << dlerror();
      return out;
    }
    out.woa = reinterpret_cast<W9tDenseFns::WoaFn>(dlsym(h, "w9t_woa_bf16_run"));
    out.ob = reinterpret_cast<W9tDenseFns::ObFn>(dlsym(h, "w9t_ob_bf16_run"));
    out.qkva = reinterpret_cast<W9tDenseFns::QkvaFn>(dlsym(h, "w9t_qkva_norm_rope_bf16_run"));
    out.sh13 = reinterpret_cast<W9tDenseFns::Sh13Fn>(dlsym(h, "w9t_shared_w13_swiglu_bf16_run"));
    out.loaded = (out.woa && out.ob && out.qkva && out.sh13);
    if (out.loaded) {
      LOG(INFO) << "V41_W9T_DENSE_BF16_LOADED so=" << p;
    }
    return out;
  }();
  return fns;
}

// Wave 9U: Graph-safe local per-call part tensors (no static pool aliasing!)
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_w9t_sqmma_qkva_norm_rope_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_qkva_bf16,
    const torch::Tensor& w_q_norm,
    const torch::Tensor& w_kv_norm,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = w_qkva_bf16.contiguous();
  const torch::Tensor wqc = w_q_norm.contiguous();
  const torch::Tensor wkvc = w_kv_norm.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  const int64_t kv_dim = N - q_dim;
  torch::DeviceGuard guard(xc.device());
  const auto& fns = get_w9t_dense_fns();
  if (fns.loaded && M > 0 && M <= 128 && q_dim <= 1280 && kv_dim <= 1280 &&
      (N % 64) == 0 && (K % 64) == 0 && tblc.scalar_type() == torch::kFloat32 &&
      tblc.size(1) <= 64 && (tblc.size(1) % 2) == 0 && w5u_is_mp31_device(xc.device())) {
    torch::Tensor out_q = torch::empty({M, q_dim}, xc.options());
    torch::Tensor out_kv = torch::empty({M, kv_dim}, xc.options());
    const int64_t sk = (M <= 64) ? 2 : 1;
    torch::Tensor part = torch::empty({sk, M, N}, xc.options().dtype(torch::kFloat32));
    const int pos_is_i32 = (posc.scalar_type() == torch::kInt32) ? 1 : 0;
    const auto stream = current_musa_stream(xc.device());
    const int rc = fns.qkva(
        xc.data_ptr(), wc.data_ptr(), wqc.data_ptr(), wkvc.data_ptr(),
        posc.data_ptr(), pos_is_i32, tblc.data_ptr<float>(),
        out_q.data_ptr(), out_kv.data_ptr(), part.data_ptr(),
        static_cast<int>(M), static_cast<int>(q_dim), static_cast<int>(kv_dim),
        static_cast<int>(K), static_cast<int>(tblc.size(1)), static_cast<int>(tblc.size(0)),
        static_cast<float>(eps), reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_QKVA_NORM_ROPE_ACTIVE M=" << M;
      return {std::move(out_q), std::move(out_kv)};
    }
  }
  torch::Tensor qkv = torch::linear(xc, wc);
  return v13_rmsnorm_split2_rope_key(qkv, wqc, wkvc, posc, tblc, q_dim, eps);
}

torch::Tensor v13_w9t_sqmma_woa_bf16(
    const torch::Tensor& val_bf16,
    const torch::Tensor& w_woa_bf16) {
  const torch::Tensor vc = val_bf16.contiguous();
  const torch::Tensor wc = w_woa_bf16.contiguous();
  const int64_t M = vc.size(0);
  const int64_t K = vc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(vc.device());
  const auto& fns = get_w9t_dense_fns();
  if (fns.loaded && M > 0 && M <= 128 && (N % 64) == 0 && (K % 64) == 0 &&
      w5u_is_mp31_device(vc.device())) {
    torch::Tensor out = torch::empty({M, N}, vc.options());
    const int64_t sk = (M <= 32) ? 4 : ((M <= 96) ? 2 : 1);
    torch::Tensor part = (sk > 1)
        ? torch::empty({sk, M, N}, vc.options().dtype(torch::kFloat32))
        : torch::Tensor{};
    const auto stream = current_musa_stream(vc.device());
    const int rc = fns.woa(
        vc.data_ptr(), wc.data_ptr(), out.data_ptr(), (sk > 1) ? part.data_ptr() : nullptr,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_WOA_ACTIVE M=" << M;
      return out;
    }
  }
  return torch::linear(vc, wc);
}

torch::Tensor v13_w9t_sqmma_ob_bf16(
    const torch::Tensor& low_bf16,
    const torch::Tensor& w_ob_bf16) {
  const torch::Tensor lc = low_bf16.contiguous();
  const torch::Tensor wc = w_ob_bf16.contiguous();
  const int64_t M = lc.size(0);
  const int64_t K = lc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(lc.device());
  const auto& fns = get_w9t_dense_fns();
  if (fns.loaded && M > 0 && M <= 128 && (N % 128) == 0 && (K % 64) == 0 &&
      w5u_is_mp31_device(lc.device())) {
    torch::Tensor out = torch::empty({M, N}, lc.options());
    const auto stream = current_musa_stream(lc.device());
    const int rc = fns.ob(
        lc.data_ptr(), wc.data_ptr(), out.data_ptr(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_OB_ACTIVE M=" << M;
      return out;
    }
  }
  return torch::linear(lc, wc);
}


// =============================================================================
// Wave 9V: MP31 Hardware W8A16 (BF16 x per-row INT8, F32BF16S8_SS) TME+SQMMA Suite
// 100% MUSA-Graph safe (all split-K partial buffers are local per-call tensors!).
// =============================================================================
namespace {
struct W9vW8A16Fns {
  using QkvaFn = int (*)(const void*, const void*, const float*, const void*, const void*,
                         const void*, int, const float*, void*, void*, void*,
                         int, int, int, int, int, int, float, void*);
  using QbRopeFn = int (*)(const void*, const void*, const float*,
                           const void*, int, const float*, void*,
                           int, int, int, int, int, void*);
  using IdxQbFn = int (*)(const void*, const void*, const float*, void*, int, int, int, void*);
  using WoaFn = int (*)(const void*, const void*, const float*, void*, void*, int, int, int, void*);
  using ObFn = int (*)(const void*, const void*, const float*, void*, int, int, int, void*);
  using Sh13Fn = int (*)(const void*, const void*, const float*, void*, void*, int, int, int, float, void*);
  using Sh2Fn = int (*)(const void*, const void*, const float*, void*, int, int, int, void*);
  QkvaFn qkva = nullptr;
  QbRopeFn qb_rope = nullptr;
  IdxQbFn idx_qb = nullptr;
  WoaFn woa = nullptr;
  ObFn ob = nullptr;
  Sh13Fn sh13 = nullptr;
  Sh2Fn sh2 = nullptr;
  bool loaded = false;
};

const W9vW8A16Fns& get_w9v_w8a16_fns() {
  static const W9vW8A16Fns fns = []() {
    W9vW8A16Fns out;
    const char* p = std::getenv("XLLM_DSV41_W9V_DENSE_W8A16_SO");
    if (!p || !p[0]) return out;
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      LOG(WARNING) << "V41_W9V_W8A16 dlopen failed: " << dlerror();
      return out;
    }
    out.qkva = reinterpret_cast<W9vW8A16Fns::QkvaFn>(dlsym(h, "w9v_qkva_norm_rope_w8a16_run"));
    out.qb_rope = reinterpret_cast<W9vW8A16Fns::QbRopeFn>(dlsym(h, "w9v_qb_rope_w8a16_run"));
    out.idx_qb = reinterpret_cast<W9vW8A16Fns::IdxQbFn>(dlsym(h, "w9v_idx_qb_w8a16_run"));
    out.woa = reinterpret_cast<W9vW8A16Fns::WoaFn>(dlsym(h, "w9v_woa_w8a16_run"));
    out.ob = reinterpret_cast<W9vW8A16Fns::ObFn>(dlsym(h, "w9v_ob_w8a16_run"));
    out.sh13 = reinterpret_cast<W9vW8A16Fns::Sh13Fn>(dlsym(h, "w9v_shared_w13_swiglu_w8a16_run"));
    out.sh2 = reinterpret_cast<W9vW8A16Fns::Sh2Fn>(dlsym(h, "w9v_shared_w2_w8a16_run"));
    out.loaded = (out.qkva && out.qb_rope && out.idx_qb && out.woa && out.ob && out.sh13 && out.sh2);
    if (out.loaded) {
      LOG(INFO) << "V41_W9V_W8A16_LOADED so=" << p;
    }
    return out;
  }();
  return fns;
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_w9v_w8a16_qkva_norm_rope(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_qkva_i8,
    const torch::Tensor& s_qkva_f32,
    const torch::Tensor& w_q_norm,
    const torch::Tensor& w_kv_norm,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = w_qkva_i8.contiguous();
  const torch::Tensor sc = s_qkva_f32.contiguous();
  const torch::Tensor wqc = w_q_norm.contiguous();
  const torch::Tensor wkvc = w_kv_norm.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  const int64_t kv_dim = N - q_dim;
  torch::DeviceGuard guard(xc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out_q = torch::empty({M, q_dim}, xc.options());
  torch::Tensor out_kv = torch::empty({M, kv_dim}, xc.options());
  const int64_t sk = (M <= 64) ? 4 : 1;
  torch::Tensor part = torch::empty({sk, M, N}, xc.options().dtype(torch::kFloat32));
  const int pos_is_i32 = (posc.scalar_type() == torch::kInt32) ? 1 : 0;
  const auto stream = current_musa_stream(xc.device());
  const int rc = fns.qkva(
      xc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), wqc.data_ptr(), wkvc.data_ptr(),
      posc.data_ptr(), pos_is_i32, tblc.data_ptr<float>(),
      out_q.data_ptr(), out_kv.data_ptr(), part.data_ptr(),
      static_cast<int>(M), static_cast<int>(q_dim), static_cast<int>(kv_dim),
      static_cast<int>(K), static_cast<int>(tblc.size(1)), static_cast<int>(tblc.size(0)),
      static_cast<float>(eps), reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_qkva_norm_rope_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_QKVA_ACTIVE M=" << M;
  return {std::move(out_q), std::move(out_kv)};
}

torch::Tensor v13_w9v_w8a16_qb_rope(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_i8,
    const torch::Tensor& s_qb_f32,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_i8.contiguous();
  const torch::Tensor sc = s_qb_f32.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t K = qrc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N / 512, 512}, qrc.options());
  const int pos_is_i32 = (posc.scalar_type() == torch::kInt32) ? 1 : 0;
  const auto stream = current_musa_stream(qrc.device());
  const int rc = fns.qb_rope(
      qrc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(),
      posc.data_ptr(), pos_is_i32, tblc.data_ptr<float>(), out.data_ptr(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      static_cast<int>(tblc.size(1)), static_cast<int>(tblc.size(0)),
      reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_qb_rope_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_QBROPE_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w9v_w8a16_idx_qb(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_i8,
    const torch::Tensor& s_qb_f32) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_i8.contiguous();
  const torch::Tensor sc = s_qb_f32.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t K = qrc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N}, qrc.options());
  const auto stream = current_musa_stream(qrc.device());
  const int rc = fns.idx_qb(
      qrc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), out.data_ptr(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_idx_qb_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_IDX_QB_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w9v_w8a16_woa(
    const torch::Tensor& val_bf16,
    const torch::Tensor& w_woa_i8,
    const torch::Tensor& s_woa_f32) {
  const torch::Tensor vc = val_bf16.contiguous();
  const torch::Tensor wc = w_woa_i8.contiguous();
  const torch::Tensor sc = s_woa_f32.contiguous();
  const int64_t M = vc.size(0);
  const int64_t K = vc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(vc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N}, vc.options());
  const int64_t sk = (M <= 64) ? 4 : 2;
  torch::Tensor part = torch::empty({sk, M, N}, vc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(vc.device());
  const int rc = fns.woa(
      vc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), out.data_ptr(), part.data_ptr(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_woa_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_WOA_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w9v_w8a16_ob(
    const torch::Tensor& low_bf16,
    const torch::Tensor& w_ob_i8,
    const torch::Tensor& s_ob_f32) {
  const torch::Tensor lc = low_bf16.contiguous();
  const torch::Tensor wc = w_ob_i8.contiguous();
  const torch::Tensor sc = s_ob_f32.contiguous();
  const int64_t M = lc.size(0);
  const int64_t K = lc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(lc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N}, lc.options());
  const auto stream = current_musa_stream(lc.device());
  const int rc = fns.ob(
      lc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), out.data_ptr(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_ob_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_OB_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w9v_w8a16_shared_w13_swiglu(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w13_i8,
    const torch::Tensor& s13_f32,
    double swiglu_limit) {
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = w13_i8.contiguous();
  const torch::Tensor sc = s13_f32.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N2 = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N2 / 2}, xc.options());
  const int64_t sk = (M <= 64) ? 4 : 2;
  torch::Tensor part = torch::empty({sk, M, N2}, xc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(xc.device());
  const int rc = fns.sh13(
      xc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), out.data_ptr(), part.data_ptr(),
      static_cast<int>(M), static_cast<int>(N2), static_cast<int>(K),
      static_cast<float>(swiglu_limit), reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_shared_w13_swiglu_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_SH13_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w9v_w8a16_shared_w2(
    const torch::Tensor& mid_bf16,
    const torch::Tensor& w2_i8,
    const torch::Tensor& s2_f32) {
  const torch::Tensor mc = mid_bf16.contiguous();
  const torch::Tensor wc = w2_i8.contiguous();
  const torch::Tensor sc = s2_f32.contiguous();
  const int64_t M = mc.size(0);
  const int64_t K = mc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(mc.device());
  const auto& fns = get_w9v_w8a16_fns();
  CHECK(fns.loaded) << "W9V W8A16 .so not loaded";
  torch::Tensor out = torch::empty({M, N}, mc.options());
  const auto stream = current_musa_stream(mc.device());
  const int rc = fns.sh2(
      mc.data_ptr(), wc.data_ptr(), sc.data_ptr<float>(), out.data_ptr(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
      reinterpret_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "w9v_shared_w2_w8a16_run failed M=" << M;
  LOG_FIRST_N(INFO, 4) << "V41_W9V_W8A16_SH2_ACTIVE M=" << M;
  return out;
}

torch::Tensor v13_w5u_wmma_shared_w13_swiglu_bf16(const torch::Tensor&, const torch::Tensor&, double);

torch::Tensor v13_w9t_sqmma_shared_w13_swiglu_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w13_bf16,
    double swiglu_limit) {
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = w13_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N2 = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  const auto& fns = get_w9t_dense_fns();
  if (fns.loaded && M > 0 && M <= 128 && (N2 % 64) == 0 && (K % 64) == 0 &&
      w5u_is_mp31_device(xc.device())) {
    torch::Tensor out = torch::empty({M, N2 / 2}, xc.options());
    const int64_t sk = (M <= 64) ? 4 : 8;
    torch::Tensor part = torch::empty({sk, M, N2}, xc.options().dtype(torch::kFloat32));
    const auto stream = current_musa_stream(xc.device());
    const int rc = fns.sh13(
        xc.data_ptr(), wc.data_ptr(), out.data_ptr(), part.data_ptr(),
        static_cast<int>(M), static_cast<int>(N2), static_cast<int>(K),
        static_cast<float>(swiglu_limit), reinterpret_cast<void*>(stream));
    if (rc == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_SH13_SWIGLU_ACTIVE M=" << M;
      return out;
    }
  }
  return v13_w5u_wmma_shared_w13_swiglu_bf16(xc, wc, swiglu_limit);
}

torch::Tensor v13_w5u_wmma_shared_w13_swiglu_bf16(const torch::Tensor& input_bf16,
                                                  const torch::Tensor& w13_bf16,
                                                  double swiglu_limit) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = w13_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N2 = wc.size(0);
  const int64_t N_half = N2 / 2;
  torch::DeviceGuard guard(xc.device());
  torch::Tensor mid = torch::empty({M, N_half}, xc.options());
  if (M == 0) return mid;
  CHECK(w5u_is_mp31_device(xc.device()));
  CHECK_EQ(N2 % 16, 0);
  CHECK_EQ(K % 32, 0);
  torch::Tensor part = torch::empty({8, M, N2}, xc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  if (M <= 8) {
    w5u_wmma_bf16_sk_kernel<4, 8, 8><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else if (M <= 16) {
    w5u_wmma_bf16_sk_kernel<4, 8, 16><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else if (M <= 24) {
    w5u_wmma_bf16_sk_kernel<4, 8, 24><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else {
    w5u_wmma_bf16_sk_kernel<4, 8, 16><<<dim3(N2 / 16, 8, (M + 15) / 16), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  }
  const uint32_t rblk = static_cast<uint32_t>((M * N_half + 255) / 256);
  w5u_sk_reduce_swiglu_kernel<8><<<rblk, 256, 0, stream>>>(
      part.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(mid.data_ptr<c10::BFloat16>()),
      M, N_half, static_cast<float>(swiglu_limit));
  check_musa_kernel_launch("v13_w5u_wmma_shared_w13_swiglu_bf16");
  return mid;
}

torch::Tensor v13_w5u_wmma_shared_w2_bf16(const torch::Tensor& mid_bf16,
                                          const torch::Tensor& w2_bf16) {
  const torch::Tensor mc = mid_bf16.contiguous();
  const torch::Tensor wc = w2_bf16.contiguous();
  const int64_t M = mc.size(0);
  const int64_t K = mc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(mc.device());
  torch::Tensor out = torch::empty({M, N}, mc.options());
  if (M == 0) return out;
  CHECK(w5u_is_mp31_device(mc.device()));
  CHECK_EQ(N % 16, 0);
  CHECK_EQ(K % 32, 0);
  const auto stream = current_musa_stream(mc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(mc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (M <= 8) {
    w5u_wmma_bf16_smallk_kernel<4, 8><<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, o_ptr, M, N, K);
  } else if (M <= 16) {
    w5u_wmma_bf16_smallk_kernel<4, 16><<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, o_ptr, M, N, K);
  } else if (M <= 24) {
    w5u_wmma_bf16_smallk_kernel<4, 24><<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, o_ptr, M, N, K);
  } else {
    w5u_wmma_bf16_smallk_kernel<4, 16><<<dim3((N + 63) / 64, (M + 15) / 16), 128, 0, stream>>>(
        a_ptr, w_ptr, o_ptr, M, N, K);
  }
  check_musa_kernel_launch("v13_w5u_wmma_shared_w2_bf16");
  return out;
}


// ============================================================================
// Wave 6I-1: MP31 WMMA FP8-E4M3 Block32-Scaled Weight -> BF16 GEMM (0.5x HBM!)
// Exact pure-register E4M3->BF16 conversion (normal + subnormal exact!) +
// uniform block32 scale applied directly to FP32 MMA tile output!
// ============================================================================
namespace {

__device__ __forceinline__ uint16_t w6i_e4m3_to_bf16_u16(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 8;
  const uint32_t am = b & 0x7fu;
  if (am >= 8u) {
    return static_cast<uint16_t>(s | ((am << 4) + 0x3c00u));
  }
  if (am == 0u) return static_cast<uint16_t>(s);
  const int lz = __clz(am) - 29;  // 0 for 4..7, 1 for 2..3, 2 for 1
  const uint32_t mant = (am << (lz + 1)) & 7u;
  const uint32_t exp = 120u - static_cast<uint32_t>(lz);
  return static_cast<uint16_t>(s | (exp << 7) | (mant << 4));
}

__device__ __forceinline__ int32_t w6i_e4m3x2_to_bf16x2_i32(uint32_t pair) {
  const uint32_t lo = w6i_e4m3_to_bf16_u16(pair & 0xffu);
  const uint32_t hi = w6i_e4m3_to_bf16_u16((pair >> 8) & 0xffu);
  return static_cast<int32_t>(lo | (hi << 16));
}

template <int Warps, int TileM>
__global__ void __launch_bounds__(Warps * 32)
w6i_wmma_fp8_b32_direct_kernel(const __mt_bfloat16* __restrict__ A,
                               const uint8_t* __restrict__ W_fp8,
                               const float* __restrict__ S_f32,
                               __mt_bfloat16* __restrict__ out,
                               int32_t M,
                               int32_t N,
                               int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][4][32];
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t scale_row = col_base >> 5;
  const float* s_row_ptr = S_f32 + static_cast<int64_t>(scale_row) * k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] = a_valid[tm]
        ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
        : nullptr;
  }
  const uint2* w0_ptr =
      reinterpret_cast<const uint2*>(W_fp8 + static_cast<int64_t>(col_base + frag_row) * K);
  const uint2* w1_ptr =
      reinterpret_cast<const uint2*>(W_fp8 + static_cast<int64_t>(col_base + frag_row + 8) * K);

  float acc_f[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc_f[tm][i] = 0.0f;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = warp; ks < k_steps; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const float sc = __ldg(s_row_ptr + ks);
    const uint2 rw0 = __ldg(w0_ptr + off);
    const uint2 rw1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {
        w6i_e4m3x2_to_bf16x2_i32(rw0.x),
        w6i_e4m3x2_to_bf16x2_i32(rw0.x >> 16),
        w6i_e4m3x2_to_bf16x2_i32(rw1.x),
        w6i_e4m3x2_to_bf16x2_i32(rw1.x >> 16),
    };
    const int32_t b1[4] = {
        w6i_e4m3x2_to_bf16x2_i32(rw0.y),
        w6i_e4m3x2_to_bf16x2_i32(rw0.y >> 16),
        w6i_e4m3x2_to_bf16x2_i32(rw1.y),
        w6i_e4m3x2_to_bf16x2_i32(rw1.y >> 16),
    };
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      int32_t tmp[4] = {0, 0, 0, 0};
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(tmp, a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(tmp, a1, b1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc_f[tm][i] = fmaf(__int_as_float(tmp[i]), sc, acc_f[tm][i]);
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) partials[warp][tm][i][lane] = acc_f[tm][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = partials[0][tm][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partials[w][tm][i][lane];
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        out[static_cast<int64_t>(row) * N + col] = __float2bfloat16_rn(sum);
      }
    }
  }
}

}  // namespace

torch::Tensor v13_w6i_wmma_fp8_b32_gemm(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_fp8,
    const torch::Tensor& weight_scale_f32) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_fp8.contiguous();
  const torch::Tensor sc = weight_scale_f32.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  if (M == 0) return out;
  CHECK(w5u_is_mp31_device(xc.device()));
  CHECK_EQ(xc.scalar_type(), torch::kBFloat16);
  CHECK_EQ(wc.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(sc.scalar_type(), torch::kFloat32);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  CHECK_EQ(sc.size(0), N / 32);
  CHECK_EQ(sc.size(1), K / 32);
  const auto stream = current_musa_stream(xc.device());
  const auto* a_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  const auto* s_ptr = sc.data_ptr<float>();
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  const bool use_8w = (K >= 2048 && N <= 2048);
  if (use_8w) {
    if (M <= 8) {
      w6i_wmma_fp8_b32_direct_kernel<8, 8><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else if (M <= 16) {
      w6i_wmma_fp8_b32_direct_kernel<8, 16><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else if (M <= 24) {
      w6i_wmma_fp8_b32_direct_kernel<8, 24><<<dim3(N / 16, 1), 256, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else {
      w6i_wmma_fp8_b32_direct_kernel<8, 16><<<dim3(N / 16, (M + 15) / 16), 256, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    }
  } else {
    if (M <= 8) {
      w6i_wmma_fp8_b32_direct_kernel<4, 8><<<dim3(N / 16, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else if (M <= 16) {
      w6i_wmma_fp8_b32_direct_kernel<4, 16><<<dim3(N / 16, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else if (M <= 24) {
      w6i_wmma_fp8_b32_direct_kernel<4, 24><<<dim3(N / 16, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    } else {
      w6i_wmma_fp8_b32_direct_kernel<4, 16><<<dim3(N / 16, (M + 15) / 16), 128, 0, stream>>>(
          a_ptr, w_ptr, s_ptr, o_ptr, M, N, K);
    }
  }
  check_musa_kernel_launch("v13_w6i_wmma_fp8_b32_gemm");
  return out;
}

// ============================================================================
// Wave 5V-2 (WMMA mHC Prenorm Meta) + Wave 5V-5 (10.3x WMMA Paged Indexer Q1)
// ============================================================================
namespace {

__device__ __forceinline__ float w5v_bf16_round_f32(float x) {
  __mt_bfloat16 b = __float2bfloat16_rn(x);
  return __bfloat162float(b);
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
w5v_wmma_mhc_prenorm_kernel(const __mt_bfloat16* __restrict__ X,
                            const __mt_bfloat16* __restrict__ W32,
                            float* __restrict__ partial,
                            float* __restrict__ sq_out,
                            int32_t M,
                            int32_t K,
                            int32_t split_k) {
  __shared__ float s_part0[Warps][4][32];
  __shared__ float s_part1[Warps][4][32];
  __shared__ float s_sq[Warps][8];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t chunk = (k_steps + split_k - 1) / split_k;
  const int32_t ks0 = sk * chunk;
  const int32_t ks1 = (ks0 + chunk < k_steps) ? (ks0 + chunk) : k_steps;

  const int32_t a_row_idx = m_base + frag_row;
  const bool a_valid = (a_row_idx < M);
  const int32_t a_safe_row = a_valid ? a_row_idx : 0;
  const uint4* a_ptr = reinterpret_cast<const uint4*>(
      X + static_cast<int64_t>(a_safe_row) * K);
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 0) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 8) * K);
  const uint4* w2_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 16) * K);
  const uint4* w3_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 24) * K);

  int32_t acc0[4] = {0, 0, 0, 0};
  int32_t acc1[4] = {0, 0, 0, 0};
  float sq_lane = 0.0f;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 va = a_valid ? __ldg(a_ptr + off) : zero4;
    if (a_valid) {
      const uint32_t aw[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float((aw[j] & 0xffffu) << 16);
        const float f1 = __uint_as_float(aw[j] & 0xffff0000u);
        sq_lane = fmaf(f0, f0, sq_lane);
        sq_lane = fmaf(f1, f1, sq_lane);
      }
    }
    const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
    const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};

    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
    const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
    w5u_mma_bf16_m8n16k16(acc0, a0, b0_0);
    w5u_mma_bf16_m8n16k16(acc0, a1, b0_1);

    const uint4 vb2 = __ldg(w2_ptr + off);
    const uint4 vb3 = __ldg(w3_ptr + off);
    const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                             static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
    const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                             static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
    w5u_mma_bf16_m8n16k16(acc1, a0, b1_0);
    w5u_mma_bf16_m8n16k16(acc1, a1, b1_1);
  }

  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 1);
  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 2);
  if (quad == 0) s_sq[warp][frag_row] = sq_lane;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_part0[warp][i][lane] = __int_as_float(acc0[i]);
    s_part1[warp][i][lane] = __int_as_float(acc1[i]);
  }
  __syncthreads();
  if (warp != 0) return;

  float* p_dst = partial + static_cast<int64_t>(sk) * M * 24;
  const int32_t col8 = lane & 7;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t row = m_base + acc_row + (i >= 2 ? 4 : 0);
    if (row < M) {
      float sum0 = s_part0[0][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum0 += s_part0[w][i][lane];
      const int32_t col0 = col8 + ((i & 1) ? 8 : 0);
      p_dst[static_cast<int64_t>(row) * 24 + col0] = sum0;
      if ((i & 1) == 0) {
        float sum1 = s_part1[0][i][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum1 += s_part1[w][i][lane];
        p_dst[static_cast<int64_t>(row) * 24 + 16 + col8] = sum1;
      }
    }
  }
  if (lane < 8 && (m_base + lane) < M) {
    float sq_tot = s_sq[0][lane];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sq_tot += s_sq[w][lane];
    sq_out[static_cast<int64_t>(sk) * M + m_base + lane] = sq_tot;
  }
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w5v_indexer_score_paged_q1_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int64_t q_idx = static_cast<int64_t>(blockIdx.y);
  q_bf16 += q_idx * 32 * 128;
  hw_bf16 += q_idx * 32;
  pos_ptr += q_idx;
  out_scores += q_idx * committed;
  __shared__ uint4 sq_v[32 * 16];
  __shared__ float shw[32];

  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
  for (int32_t i = threadIdx.x; i < 512; i += 256) {
    sq_v[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] = __uint_as_float(static_cast<uint32_t>(hw_bf16[threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  const int64_t pos_val = static_cast<int64_t>(pos_ptr[0]);
  int64_t vis = (pos_val + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;

  const float hw0 = shw[col8];
  const float hw1 = shw[col8 + 8];
  const float hw2 = shw[col8 + 16];
  const float hw3 = shw[col8 + 24];

  const uint4* q0_ptr = sq_v + (frag_row + 0) * 16;
  const uint4* q1_ptr = sq_v + (frag_row + 8) * 16;
  const uint4* q2_ptr = sq_v + (frag_row + 16) * 16;
  const uint4* q3_ptr = sq_v + (frag_row + 24) * 16;

  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups; g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= vis) {
      if (lane < 8 && (t_base + lane) < committed) {
        out_scores[t_base + lane] = -INFINITY;
      }
      continue;
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
        out_scores[t_base + lane] = -INFINITY;
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0};

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};

      const uint4 vb0 = q0_ptr[off];
      const uint4 vb1 = q1_ptr[off];
      const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                               static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
      const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                               static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
      w5u_mma_bf16_m8n16k16(acc0, a0, b0_0);
      w5u_mma_bf16_m8n16k16(acc0, a1, b0_1);

      const uint4 vb2 = q2_ptr[off];
      const uint4 vb3 = q3_ptr[off];
      const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                               static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
      const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                               static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
      w5u_mma_bf16_m8n16k16(acc1, a0, b1_0);
      w5u_mma_bf16_m8n16k16(acc1, a1, b1_1);
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

    float s_lo = contrib(acc0[0], hw0) + contrib(acc0[1], hw1) +
                 contrib(acc1[0], hw2) + contrib(acc1[1], hw3);
    float s_hi = contrib(acc0[2], hw0) + contrib(acc0[3], hw1) +
                 contrib(acc1[2], hw2) + contrib(acc1[3], hw3);

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
    }
    if (col8 == 0) {
      const int64_t t0 = t_base + acc_row;
      const int64_t t4 = t_base + acc_row + 4;
      if (t0 < committed) out_scores[t0] = (t0 < vis) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
      if (t4 < committed) out_scores[t4] = (t4 < vis) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
    }
  }
}

template <int NumQ, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6j_indexer_score_paged_qN_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  __shared__ uint4 sq_v[NumQ][512];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = threadIdx.x; i < 512; i += 256) {
      sq_v[q][i] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] =
          __uint_as_float(static_cast<uint32_t>(hw_bf16[q * 32 + threadIdx.x]) << 16);
    }
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups; g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= max_vis) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_scores[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_scores[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < max_vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[NumQ][4];
    int32_t acc1[NumQ][4];
#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      acc0[q][0] = acc0[q][1] = acc0[q][2] = acc0[q][3] = 0;
      acc1[q][0] = acc1[q][1] = acc1[q][2] = acc1[q][3] = 0;
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][(frag_row + 0) * 16 + off];
        const uint4 vb1 = sq_v[q][(frag_row + 8) * 16 + off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
        w5u_mma_bf16_m8n16k16(acc0[q], a0, b0_0);
        w5u_mma_bf16_m8n16k16(acc0[q], a1, b0_1);

        const uint4 vb2 = sq_v[q][(frag_row + 16) * 16 + off];
        const uint4 vb3 = sq_v[q][(frag_row + 24) * 16 + off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
        w5u_mma_bf16_m8n16k16(acc1[q], a0, b1_0);
        w5u_mma_bf16_m8n16k16(acc1[q], a1, b1_1);
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
      float s_lo = contrib(acc0[q][0], hw0) + contrib(acc0[q][1], hw1) +
                   contrib(acc1[q][0], hw2) + contrib(acc1[q][1], hw3);
      float s_hi = contrib(acc0[q][2], hw0) + contrib(acc0[q][3], hw1) +
                   contrib(acc1[q][2], hw2) + contrib(acc1[q][3], hw3);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
      }
      if (col8 == 0) {
        const int64_t t0 = t_base + acc_row;
        const int64_t t4 = t_base + acc_row + 4;
        if (t0 < committed) {
          out_scores[q * committed + t0] = (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
        }
        if (t4 < committed) {
          out_scores[q * committed + t4] = (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
        }
      }
    }
  }
}

}  // namespace

namespace {

// W5X_WMMA_MHC_1KERNEL: Fused 1-launch WMMA mHC prenorm + atomic last-block Sinkhorn reduce!
template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
w5x_wmma_mhc_meta_1kernel(const __mt_bfloat16* __restrict__ X,
                          const __mt_bfloat16* __restrict__ W32,
                          float* __restrict__ partial,
                          float* __restrict__ sq_out,
                          int32_t* __restrict__ done_cnt,
                          const float* __restrict__ scale,
                          const float* __restrict__ base,
                          float* __restrict__ pre,
                          float* __restrict__ post,
                          float* __restrict__ comb,
                          int32_t M,
                          int32_t K,
                          int32_t split_k,
                          float norm_eps,
                          int32_t sinkhorn_iters,
                          float sinkhorn_eps) {
  __shared__ float s_part0[Warps][4][32];
  __shared__ float s_part1[Warps][4][32];
  __shared__ float s_sq[Warps][8];
  __shared__ int32_t s_last;
  __shared__ float s_mix_all[8][24];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_y = static_cast<int32_t>(blockIdx.y);
  const int32_t m0 = tile_y * 8;
  if (m0 >= M) return;
  const int32_t M_tile = min(8, M - m0);
  X += static_cast<int64_t>(m0) * K;
  pre += static_cast<int64_t>(m0) * 4;
  post += static_cast<int64_t>(m0) * 4;
  comb += static_cast<int64_t>(m0) * 16;
  partial += static_cast<int64_t>(tile_y) * 64 * 8 * 24;
  sq_out += static_cast<int64_t>(tile_y) * 64 * 8;
  done_cnt += tile_y;
  M = M_tile;

  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t chunk = (k_steps + split_k - 1) / split_k;
  const int32_t ks0 = sk * chunk;
  const int32_t ks1 = (ks0 + chunk < k_steps) ? (ks0 + chunk) : k_steps;

  const bool a_valid = (frag_row < M);
  const int32_t a_safe_row = a_valid ? frag_row : 0;
  const uint4* a_ptr = reinterpret_cast<const uint4*>(
      X + static_cast<int64_t>(a_safe_row) * K);
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 0) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 8) * K);
  const uint4* w2_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 16) * K);
  const uint4* w3_ptr = reinterpret_cast<const uint4*>(W32 + static_cast<int64_t>(frag_row + 24) * K);

  int32_t acc0[4] = {0, 0, 0, 0};
  int32_t acc1[4] = {0, 0, 0, 0};
  float sq_lane = 0.0f;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 va = a_valid ? __ldg(a_ptr + off) : zero4;
    if (a_valid) {
      const uint32_t aw[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float((aw[j] & 0xffffu) << 16);
        const float f1 = __uint_as_float(aw[j] & 0xffff0000u);
        sq_lane = fmaf(f0, f0, sq_lane);
        sq_lane = fmaf(f1, f1, sq_lane);
      }
    }
    const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
    const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};

    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
    const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
    w5u_mma_bf16_m8n16k16(acc0, a0, b0_0);
    w5u_mma_bf16_m8n16k16(acc0, a1, b0_1);

    const uint4 vb2 = __ldg(w2_ptr + off);
    const uint4 vb3 = __ldg(w3_ptr + off);
    const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                             static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
    const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                             static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
    w5u_mma_bf16_m8n16k16(acc1, a0, b1_0);
    w5u_mma_bf16_m8n16k16(acc1, a1, b1_1);
  }

  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 1);
  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 2);
  if (quad == 0) s_sq[warp][frag_row] = sq_lane;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_part0[warp][i][lane] = __int_as_float(acc0[i]);
    s_part1[warp][i][lane] = __int_as_float(acc1[i]);
  }
  __syncthreads();

  if (warp == 0) {
    float* p_dst = partial + static_cast<int64_t>(sk) * M * 24;
    const int32_t col8 = lane & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t row = acc_row + (i >= 2 ? 4 : 0);
      if (row < M) {
        float sum0 = s_part0[0][i][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum0 += s_part0[w][i][lane];
        const int32_t col0 = col8 + ((i & 1) ? 8 : 0);
        p_dst[static_cast<int64_t>(row) * 24 + col0] = sum0;
        if ((i & 1) == 0) {
          float sum1 = s_part1[0][i][lane];
#pragma unroll
          for (int w = 1; w < Warps; ++w) sum1 += s_part1[w][i][lane];
          p_dst[static_cast<int64_t>(row) * 24 + 16 + col8] = sum1;
        }
      }
    }
    if (lane < M) {
      float sq_tot = s_sq[0][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sq_tot += s_sq[w][lane];
      sq_out[static_cast<int64_t>(sk) * M + lane] = sq_tot;
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      const int32_t done = atomicAdd(done_cnt, 1) + 1;
      s_last = (done == split_k) ? 1 : 0;
    }
  }
  __syncthreads();
  if (s_last == 0) return;

  // Last block reduces all split_k partials for up to 8 tokens in parallel (1 warp/token)!
  if (warp < M) {
    const int32_t token = warp;
    float total = 0.0f;
    if (lane < 24) {
      for (int32_t sp = 0; sp < split_k; ++sp) {
        total += __ldcv(&partial[(static_cast<int64_t>(sp) * M + token) * 24 + lane]);
      }
    } else if (lane == 24) {
      for (int32_t sp = 0; sp < split_k; ++sp) {
        total += __ldcv(&sq_out[static_cast<int64_t>(sp) * M + token]);
      }
    }
    const float sq = __shfl_sync(0xffffffffu, total, 24, 32);
    const float inv = rsqrtf(sq / static_cast<float>(K) + norm_eps);
    if (lane < 24) {
      s_mix_all[warp][lane] = total * inv;
    }
    __syncwarp();

    float row_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < 4) {
      const float pre_value = s_mix_all[warp][lane] * scale[0] + base[lane];
      const float post_value = s_mix_all[warp][4 + lane] * scale[1] + base[4 + lane];
      pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + sinkhorn_eps;
      post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
      const int32_t offset = 8 + lane * 4;
      float maximum = -INFINITY;
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) {
        maximum = fmaxf(maximum, s_mix_all[warp][offset + col] * scale[2] + base[offset + col]);
      }
      float sum = 0.0f;
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) {
        row_v[col] = expf(s_mix_all[warp][offset + col] * scale[2] + base[offset + col] - maximum);
        sum += row_v[col];
      }
      const float reciprocal = 1.0f / sum;
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) {
        row_v[col] = row_v[col] * reciprocal + sinkhorn_eps;
      }
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        sum += __shfl_sync(0xffffffffu, row_v[col], source, 32);
      }
      row_v[col] *= 1.0f / (sum + sinkhorn_eps);
    }
    for (int32_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) sum += row_v[col];
      const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) row_v[col] *= reciprocal;
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) {
        float column_sum = 0.0f;
#pragma unroll
        for (int32_t source = 0; source < 4; ++source) {
          column_sum += __shfl_sync(0xffffffffu, row_v[col], source, 32);
        }
        row_v[col] *= 1.0f / (column_sum + sinkhorn_eps);
      }
    }
    if (lane < 4) {
#pragma unroll
      for (int32_t col = 0; col < 4; ++col) {
        comb[token * 16 + lane * 4 + col] = row_v[col];
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *done_cnt = 0;
    __threadfence();
  }
}

struct W5xMhc1kSlot {
  torch::Tensor partial;
  torch::Tensor sq;
  torch::Tensor done_cnt;
};

struct W5xMhc1kRing {
  W5xMhc1kSlot slots[4];
  uint32_t seq = 0;
};

W5xMhc1kSlot& get_w5x_mhc_1k_slot(const torch::Device& dev) {
  static std::mutex mu;
  static std::unordered_map<int32_t, W5xMhc1kRing> rings;
  std::lock_guard<std::mutex> lk(mu);
  auto& ring = rings[dev.index()];
  const uint32_t idx = (ring.seq++) & 3u;
  auto& s = ring.slots[idx];
  if (!s.partial.defined()) {
    const auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
    const auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    s.partial = torch::empty({16 * 64 * 8 * 24}, f32);
    s.sq = torch::empty({16 * 64 * 8}, f32);
    s.done_cnt = torch::zeros({16}, i32);
  }
  return s;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_w5v_wmma_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn_bf16_pad32,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    int64_t splits) {
  const torch::Tensor xc = residual_flat.contiguous();
  const torch::Tensor wc = fn_bf16_pad32.contiguous();
  const int64_t rows = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_EQ(wc.size(0), 32);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 32, 0);
  const int64_t eff_splits = std::max<int64_t>(1, std::min<int64_t>(splits, 64));
  torch::DeviceGuard guard(xc.device());
  const auto f32_opts = xc.options().dtype(torch::kFloat32);
  const auto stream = current_musa_stream(xc.device());
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  static const bool w5x_1k = []() {
    const char* e = std::getenv("XLLM_DSV41_W5X_WMMA_MHC_1KERNEL");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if (w5x_1k && rows <= 128) {
    auto& slot = get_w5x_mhc_1k_slot(xc.device());
    const dim3 g1k(static_cast<uint32_t>(eff_splits),
                   static_cast<uint32_t>((rows + 7) / 8), 1);
    w5x_wmma_mhc_meta_1kernel<8><<<g1k, 256, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>()),
        slot.partial.data_ptr<float>(),
        slot.sq.data_ptr<float>(),
        slot.done_cnt.data_ptr<int32_t>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        static_cast<int32_t>(rows),
        static_cast<int32_t>(K),
        static_cast<int32_t>(eff_splits),
        w5l_to_f32(norm_eps),
        static_cast<int32_t>(sinkhorn_iters),
        w5l_to_f32(sinkhorn_eps));
    check_musa_kernel_launch("w5x_wmma_mhc_meta_1kernel");
    return {std::move(pre), std::move(post), std::move(comb)};
  }
  torch::Tensor partial = torch::empty({eff_splits, rows, 24}, f32_opts);
  torch::Tensor square_sum = torch::empty({eff_splits, rows}, f32_opts);
  const dim3 grid(static_cast<uint32_t>(eff_splits),
                  static_cast<uint32_t>((rows + 7) / 8));
  w5v_wmma_mhc_prenorm_kernel<8><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>()),
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(K),
      static_cast<int32_t>(eff_splits));
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows,
      eff_splits,
      w5l_to_f32(K),
      w5l_to_f32(norm_eps),
      sinkhorn_iters,
      w5l_to_f32(sinkhorn_eps));
  check_musa_kernel_launch("v13_w5v_wmma_mhc_prenorm_meta");
  return {std::move(pre), std::move(post), std::move(comb)};
}


// ============================================================================
// Wave 5W-1: Fast Vectorized OCP FP8-E4M3FN Block-32 -> BF16 Dequantization
// ============================================================================
namespace {

__device__ __forceinline__ float w5w_e4m3fn_to_f32(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0fu;
  const uint32_t mant = b & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(mant) * 0.001953125f;
    return sign ? -v : v;
  }
  const uint32_t fbits = sign | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(fbits);
}

__device__ __forceinline__ uint32_t w5w_pack_bf16x2(float a, float b) {
  union { __mt_bfloat16 h; uint16_t u; } ua, ub;
  ua.h = __float2bfloat16_rn(a);
  ub.h = __float2bfloat16_rn(b);
  return static_cast<uint32_t>(ua.u) | (static_cast<uint32_t>(ub.u) << 16);
}

__global__ void __launch_bounds__(256)
w5w_dequant_fp8_b32_to_bf16_kernel(const uint4* __restrict__ w_fp8_v16,
                                   const float* __restrict__ w_scale,
                                   uint4* __restrict__ out_bf16_v8,
                                   int64_t total_v16,
                                   int32_t k_v16,
                                   int32_t k_blk32) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_v16;
       idx += stride) {
    const int32_t n = static_cast<int32_t>(idx / k_v16);
    const int32_t kv = static_cast<int32_t>(idx - static_cast<int64_t>(n) * k_v16);
    const float s = __ldg(w_scale + static_cast<int64_t>(n >> 5) * k_blk32 + (kv >> 1));
    const uint4 w = __ldg(w_fp8_v16 + idx);
    uint4 o0, o1;
    {
      const uint32_t x = w.x;
      o0.x = w5w_pack_bf16x2(w5w_e4m3fn_to_f32(x & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 8) & 0xffu) * s);
      o0.y = w5w_pack_bf16x2(w5w_e4m3fn_to_f32((x >> 16) & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 24) & 0xffu) * s);
    }
    {
      const uint32_t x = w.y;
      o0.z = w5w_pack_bf16x2(w5w_e4m3fn_to_f32(x & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 8) & 0xffu) * s);
      o0.w = w5w_pack_bf16x2(w5w_e4m3fn_to_f32((x >> 16) & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 24) & 0xffu) * s);
    }
    {
      const uint32_t x = w.z;
      o1.x = w5w_pack_bf16x2(w5w_e4m3fn_to_f32(x & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 8) & 0xffu) * s);
      o1.y = w5w_pack_bf16x2(w5w_e4m3fn_to_f32((x >> 16) & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 24) & 0xffu) * s);
    }
    {
      const uint32_t x = w.w;
      o1.z = w5w_pack_bf16x2(w5w_e4m3fn_to_f32(x & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 8) & 0xffu) * s);
      o1.w = w5w_pack_bf16x2(w5w_e4m3fn_to_f32((x >> 16) & 0xffu) * s,
                             w5w_e4m3fn_to_f32((x >> 24) & 0xffu) * s);
    }
    out_bf16_v8[idx * 2] = o0;
    out_bf16_v8[idx * 2 + 1] = o1;
  }
}

}  // namespace

torch::Tensor v13_w5w_dequant_fp8_b32_to_bf16(
    const torch::Tensor& weight_fp8,
    const torch::Tensor& weight_scale_f32) {
  const int64_t N = weight_fp8.size(0);
  const int64_t K = weight_fp8.size(1);
  torch::Tensor out = torch::empty(
      {N, K}, weight_fp8.options().dtype(torch::kBFloat16));
  const int32_t k_v16 = static_cast<int32_t>(K >> 4);
  const int32_t k_blk32 = static_cast<int32_t>(K >> 5);
  const int64_t total_v16 = N * k_v16;
  int64_t blocks = (total_v16 + 255) / 256;
  if (blocks > 4096) blocks = 4096;
  const auto stream = current_musa_stream(weight_fp8.device());
  w5w_dequant_fp8_b32_to_bf16_kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(weight_fp8.data_ptr()),
      weight_scale_f32.data_ptr<float>(),
      reinterpret_cast<uint4*>(out.data_ptr()),
      total_v16,
      k_v16,
      k_blk32);
  check_musa_kernel_launch("v13_w5w_dequant_fp8_b32_to_bf16");
  return out;
}


namespace {

template <typename TableT>
__global__ void __launch_bounds__(256) w6j_batched_paged_scatter_2caches_kernel(
    c10::BFloat16* __restrict__ cache_a,
    const TableT* __restrict__ table_a,
    const c10::BFloat16* __restrict__ vals_a,
    int64_t bs_a,
    int64_t tc_a,
    int64_t crows_a,
    int64_t ch_a,
    c10::BFloat16* __restrict__ cache_b,
    const TableT* __restrict__ table_b,
    const c10::BFloat16* __restrict__ vals_b,
    int64_t bs_b,
    int64_t tc_b,
    int64_t crows_b,
    int64_t ch_b,
    const int64_t* __restrict__ rows,
    int64_t rows_ratio,
    int64_t rows_per_req) {
  const int64_t r_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t req = r_idx / rows_per_req;
  const int64_t logical = w5_floor_div_i64(rows[r_idx], rows_ratio);

  // Cache A (index)
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_a);
    const int64_t in_blk = logical - pg * bs_a;
    if (pg >= 0 && pg < tc_a) {
      const int64_t page = static_cast<int64_t>(table_a[req * tc_a + pg]);
      const int64_t target = page * bs_a + in_blk;
      if (target >= 0 && target < crows_a) {
        const c10::BFloat16* src = vals_a + r_idx * ch_a;
        c10::BFloat16* dst = cache_a + target * ch_a;
        if ((ch_a & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
          const int64_t vec_n = ch_a >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = threadIdx.x; v < vec_n; v += blockDim.x) dv[v] = sv[v];
        } else {
          for (int64_t c = threadIdx.x; c < ch_a; c += blockDim.x) dst[c] = src[c];
        }
      }
    }
  }

  // Cache B (key)
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_b);
    const int64_t in_blk = logical - pg * bs_b;
    if (pg >= 0 && pg < tc_b) {
      const int64_t page = static_cast<int64_t>(table_b[req * tc_b + pg]);
      const int64_t target = page * bs_b + in_blk;
      if (target >= 0 && target < crows_b) {
        const c10::BFloat16* src = vals_b + r_idx * ch_b;
        c10::BFloat16* dst = cache_b + target * ch_b;
        if ((ch_b & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
          const int64_t vec_n = ch_b >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = threadIdx.x; v < vec_n; v += blockDim.x) dv[v] = sv[v];
        } else {
          for (int64_t c = threadIdx.x; c < ch_b; c += blockDim.x) dst[c] = src[c];
        }
      }
    }
  }
}

}  // namespace

void v13_w6j_batched_paged_scatter_2caches(
    torch::Tensor& cache_a,
    const torch::Tensor& table_a,
    const torch::Tensor& vals_a,
    torch::Tensor& cache_b,
    const torch::Tensor& table_b,
    const torch::Tensor& vals_b,
    const torch::Tensor& rows,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t rows_per_req) {
  const int64_t total_rows = num_reqs * rows_per_req;
  if (total_rows == 0) return;
  CHECK_EQ(table_a.scalar_type(), table_b.scalar_type());
  CHECK_EQ(rows.scalar_type(), torch::kInt64);
  torch::DeviceGuard guard(cache_a.device());
  const torch::Tensor ta = table_a.contiguous();
  const torch::Tensor tb = table_b.contiguous();
  const torch::Tensor va = vals_a.contiguous();
  const torch::Tensor vb = vals_b.contiguous();
  const torch::Tensor rc = rows.contiguous();
  const auto stream = current_musa_stream(cache_a.device());
  auto launch = [&](auto* pa, auto* pb) {
    w6j_batched_paged_scatter_2caches_kernel<<<
        static_cast<uint32_t>(total_rows), 256, 0, stream>>>(
        cache_a.data_ptr<c10::BFloat16>(),
        pa,
        va.data_ptr<c10::BFloat16>(),
        cache_a.size(1),
        ta.size(1),
        cache_a.size(0) * cache_a.size(1),
        cache_a.size(2),
        cache_b.data_ptr<c10::BFloat16>(),
        pb,
        vb.data_ptr<c10::BFloat16>(),
        cache_b.size(1),
        tb.size(1),
        cache_b.size(0) * cache_b.size(1),
        cache_b.size(2),
        rc.data_ptr<int64_t>(),
        rows_ratio,
        rows_per_req);
  };
  if (ta.scalar_type() == torch::kInt32) {
    launch(ta.data_ptr<int32_t>(), tb.data_ptr<int32_t>());
  } else {
    launch(ta.data_ptr<int64_t>(), tb.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("v13_w6j_batched_paged_scatter_2caches");
}


// ============================================================================
// Wave 6M-3, 6M-4, 6M-5: MP31 HW FP8 m16n16k32 WMMA, 3-Grid Cand Indexer, Fast ViT
// ============================================================================
namespace {

__device__ __forceinline__ float w6m_q32_pow2_scale(float amax) {
  const float raw_scale = fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  return ldexpf(1.0f, exponent);
}

__device__ __forceinline__ uint8_t w6m_f32_to_e4m3_u8(float val, float scale) {
  const c10::Float8_e4m3fn q =
      scaled_fp8_conversion<false, c10::Float8_e4m3fn>(val, scale);
  uint8_t out;
  memcpy(&out, &q, 1);
  return out;
}

__device__ __forceinline__ void w6m_ld_16x32_e4m3(int32_t out[4],
                                                  const uint8_t* ptr,
                                                  int32_t K) {
#if defined(__MUSA_ARCH__)
  const unsigned lane = static_cast<unsigned>(threadIdx.x & 31);
  const unsigned ldm_i32 = static_cast<unsigned>(K) >> 2;
  const unsigned offset = (lane >> 2) * ldm_i32 + (lane & 3u);
  const unsigned stride = ldm_i32 * 8u;
  __musa_imma_m16n16k32_ld_a_32_x4(out, 0, reinterpret_cast<const int*>(ptr),
                                   offset, 4u, stride);
#else
  (void)ptr; (void)K;
  out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

__device__ __forceinline__ void w6m_mma_e4m3_m16n16k32(int32_t d[8],
                                                       const int32_t a[4],
                                                       const int32_t b[4],
                                                       const int32_t c[8]) {
#if defined(__MUSA_ARCH__)
  // Shape=1 (row A x col B = A @ W^T), WMMAType=5 (wmma_e4m3)
  __musa_wmma_m16n16k32_mma(d, a, b, c, 0, 0, 0, 0, 0, 1, 5);
#else
  (void)a; (void)b; (void)c;
  for (int i = 0; i < 8; ++i) d[i] = 0;
#endif
}

// W9G-1: Fast 1-warp-per-128-col BF16 -> float8_e4m3fn + [M, K/128] FP32 scale (for mudnn FP8 GEMM!)
__global__ void __launch_bounds__(256) w9g_bf16_to_fp8_b128_kernel(
    const c10::BFloat16* __restrict__ x,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int32_t M,
    int32_t K) {
  const int32_t k_blks = K >> 7;
  const int32_t blk_id = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (blk_id >= M * k_blks) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t vec_idx = static_cast<int64_t>(blk_id) * 32 + lane;
  const uint2 v = reinterpret_cast<const uint2*>(x)[vec_idx];
  const float f0 = __uint_as_float((v.x & 0xffffu) << 16);
  const float f1 = __uint_as_float(v.x & 0xffff0000u);
  const float f2 = __uint_as_float((v.y & 0xffffu) << 16);
  const float f3 = __uint_as_float(v.y & 0xffff0000u);
  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = fmaxf(amax * (1.0f / 448.0f), 1.0e-12f);
  if (lane == 0) out_sc[blk_id] = sc;
  c10::Float8_e4m3fn q[4];
  q[0] = scaled_fp8_conversion<false, c10::Float8_e4m3fn>(f0, sc);
  q[1] = scaled_fp8_conversion<false, c10::Float8_e4m3fn>(f1, sc);
  q[2] = scaled_fp8_conversion<false, c10::Float8_e4m3fn>(f2, sc);
  q[3] = scaled_fp8_conversion<false, c10::Float8_e4m3fn>(f3, sc);
  uint32_t packed;
  memcpy(&packed, q, 4);
  reinterpret_cast<uint32_t*>(out_fp8)[vec_idx] = packed;
}

// W6N-1: Fast 1-warp-per-32-col BF16 -> padded block32 FP8 + pow2 scale (for qkv_a)
__global__ void __launch_bounds__(256) w6n_bf16_to_fp8_b32_kernel(
    const c10::BFloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int32_t M,
    int32_t pad_M,
    int32_t K) {
  const int32_t k_blks = K >> 5;
  const int32_t blk_id = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (blk_id >= pad_M * k_blks) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = blk_id / k_blks;
  if (r >= M) {
    out_fp8[static_cast<int64_t>(blk_id) * 32 + lane] = 0;
    if (lane == 0) out_sc[blk_id] = 0.0f;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blk_id) * 32 + lane;
  const float fv = w5l_to_f32(x[idx]);
  float amax = fabsf(fv);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = w6m_q32_pow2_scale(amax);
  if (lane == 0) out_sc[blk_id] = sc;
  out_fp8[idx] = w6m_f32_to_e4m3_u8(fv, sc);
}

// W6M-3a: Fused RMSNorm(qr, key) + RoPE(key) + zero-cost block32 FP8 quant(qr)!
template <typename PosT>
__global__ void __launch_bounds__(256) w6m_rmsnorm_split2_rope_key_qfp8_kernel(
    const c10::BFloat16* __restrict__ qkv_a,
    const c10::BFloat16* __restrict__ w_q,
    const c10::BFloat16* __restrict__ w_kv,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    c10::BFloat16* __restrict__ out_q,
    c10::BFloat16* __restrict__ out_kv,
    uint8_t* __restrict__ out_q_fp8,
    float* __restrict__ out_q_sc,
    int64_t M,
    int64_t q_dim,
    int64_t kv_dim,
    int64_t rotary,
    int64_t table_rows,
    float eps) {
  __shared__ float warp_sums[8];
  __shared__ float kv_rot[128];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t branch = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (row >= M) {
    if (branch == 0) {
      // Zero-pad extra rows M..pad_M-1 so m16n16k32 never reads uninitialized memory!
      uint8_t* qf_row = out_q_fp8 + row * q_dim;
      float* qs_row = out_q_sc + row * (q_dim >> 5);
      for (int64_t c = tid; c < q_dim; c += 256) qf_row[c] = 0;
      for (int64_t b = tid; b < (q_dim >> 5); b += 256) qs_row[b] = 0.0f;
    }
    return;
  }

  const int64_t total_dim = q_dim + kv_dim;
  const int64_t dim = (branch == 0) ? q_dim : kv_dim;
  const c10::BFloat16* src = qkv_a + row * total_dim + ((branch == 0) ? 0 : q_dim);
  const c10::BFloat16* w = (branch == 0) ? w_q : w_kv;
  c10::BFloat16* dst = (branch == 0) ? (out_q + row * q_dim) : (out_kv + row * kv_dim);

  float sq = 0.0f;
  for (int64_t c = tid; c < dim; c += 256) {
    const float v = w5l_to_f32(src[c]);
    sq += v * v;
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta, 32);
  }
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = 4; delta > 0; delta >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, delta, 32);
    }
    if (lane == 0) warp_sums[0] = rsqrtf(s / w5l_to_f32(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];

  if (branch == 0) {
    // 1 warp per 32-col block -> writes BOTH BF16 out_q AND block32 FP8 + pow2 scale!
    const int64_t n_blks = q_dim >> 5;
    uint8_t* qf_row = out_q_fp8 + row * q_dim;
    float* qs_row = out_q_sc + row * n_blks;
    for (int64_t blk = warp; blk < n_blks; blk += 8) {
      const int64_t c = blk * 32 + lane;
      const c10::BFloat16 bf = w5l_to_bf16(w5l_to_f32(src[c]) * inv * w5l_to_f32(w[c]));
      dst[c] = bf;
      const float fv = w5l_to_f32(bf);
      float amax = fabsf(fv);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const float sc = w6m_q32_pow2_scale(amax);
      if (lane == 0) qs_row[blk] = sc;
      qf_row[c] = w6m_f32_to_e4m3_u8(fv, sc);
    }
    return;
  }

  // branch == 1 (key): identical to w5f_rmsnorm_split2_rope_key_kernel
  const int64_t start = dim - rotary;
  for (int64_t c = tid; c < dim; c += 256) {
    const c10::BFloat16 norm_bf =
        w5l_to_bf16(w5l_to_f32(src[c]) * inv * w5l_to_f32(w[c]));
    if (c < start) {
      dst[c] = norm_bf;
    } else {
      kv_rot[c - start] = w5l_to_f32(norm_bf);
    }
  }
  __syncthreads();
  const int64_t half_r = rotary >> 1;
  if (tid < half_r) {
    const int64_t pos = static_cast<int64_t>(positions[row]);
    const int64_t clamped_pos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
    const float* vals = table + clamped_pos * rotary;
    const float cs = vals[tid];
    const float sn = vals[half_r + tid];
    const float x = kv_rot[tid * 2];
    const float y = kv_rot[tid * 2 + 1];
    dst[start + tid * 2] = w5l_to_bf16(x * cs - y * sn);
    dst[start + tid * 2 + 1] = w5l_to_bf16(y * cs + x * sn);
  }
}

// W6M-3b: MP31 HW FP8 m16n16k32 WMMA q_b + FUSED forward rope_tail64 epilogue!
// Eliminates v13_rope_tail64_inplace launch completely!
template <int Warps, int NumM16, typename PosT, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32) w6m_hw_fp8_qb_rope_n32_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    const PosT* __restrict__ positions,
    const float* __restrict__ rope_tbl,
    c10::BFloat16* __restrict__ O,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t head_dim,
    int32_t rotary,
    int32_t table_rows) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8];
  float acc1[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw = __ldg(w_sc_row + ks);
    int32_t fb0[4], fb1[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float s0 = sw * __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float s1 = sw * __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float s2 = sw * __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float s3 = sw * __ldg(A_sc + (mr + 12) * k_blks + ks);

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s0; acc0[m][1] += __int_as_float(td[1]) * s0;
      acc0[m][2] += __int_as_float(td[2]) * s1; acc0[m][3] += __int_as_float(td[3]) * s1;
      acc0[m][4] += __int_as_float(td[4]) * s2; acc0[m][5] += __int_as_float(td[5]) * s2;
      acc0[m][6] += __int_as_float(td[6]) * s3; acc0[m][7] += __int_as_float(td[7]) * s3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s0; acc1[m][1] += __int_as_float(td[1]) * s0;
      acc1[m][2] += __int_as_float(td[2]) * s1; acc1[m][3] += __int_as_float(td[3]) * s1;
      acc1[m][4] += __int_as_float(td[4]) * s2; acc1[m][5] += __int_as_float(td[5]) * s2;
      acc1[m][6] += __int_as_float(td[6]) * s3; acc1[m][7] += __int_as_float(td[7]) * s3;
    }
  }

  __shared__ float s_out[Warps][TileM][32];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();

  const int32_t col_in_head = n_base % head_dim;
  const int32_t rot_start = head_dim - rotary;
  if (rotary > 0 && col_in_head >= rot_start) {
    const int32_t pair_base = (col_in_head - rot_start) >> 1;
    const int32_t half_r = rotary >> 1;
    for (int32_t idx = tid; idx < m_rem * 16; idx += Warps * 32) {
      const int32_t r = idx >> 4;
      const int32_t p = idx & 15;
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) {
        s0 += s_out[w][r][p * 2];
        s1 += s_out[w][r][p * 2 + 1];
      }
      const float x = w5l_to_f32(w5l_to_bf16(s0));
      const float y = w5l_to_f32(w5l_to_bf16(s1));
      const int64_t pos = static_cast<int64_t>(positions[m_base + r]);
      const int64_t cpos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
      const float* tbl = rope_tbl + cpos * rotary;
      const float cs = tbl[pair_base + p];
      const float sn = tbl[half_r + pair_base + p];
      O[static_cast<int64_t>(m_base + r) * N + n_base + p * 2]     = w5l_to_bf16(x * cs - y * sn);
      O[static_cast<int64_t>(m_base + r) * N + n_base + p * 2 + 1] = w5l_to_bf16(y * cs + x * sn);
    }
  } else {
    for (int32_t idx = tid; idx < m_rem * 32; idx += Warps * 32) {
      const int32_t r = idx >> 5;
      const int32_t c = idx & 31;
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
      O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
    }
  }
}

// W6M-3c: Fused inverse RoPE tail-64 + block-32 FP8 quant on attention [M, 8, 512] -> [pad_M, 4096] FP8 + [pad_M, 128] scale!
template <typename PosT>
__global__ void __launch_bounds__(256) w6m_inv_rope_tail64_to_fp8_b32_kernel(
    const c10::BFloat16* __restrict__ attn,
    const PosT* __restrict__ positions,
    const float* __restrict__ rope_tbl,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int32_t M,
    int32_t pad_M,
    int32_t heads,
    int32_t head_dim,
    int32_t rotary,
    int32_t table_rows) {
  // 1 warp per 32-element block; 8 warps per CTA!
  const int32_t K = heads * head_dim;
  const int32_t k_blks = K >> 5;
  const int32_t blk_id = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (blk_id >= pad_M * k_blks) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = blk_id / k_blks;
  const int32_t kb = blk_id - r * k_blks;
  if (r >= M) {
    out_fp8[static_cast<int64_t>(blk_id) * 32 + lane] = 0;
    if (lane == 0) out_sc[blk_id] = 0.0f;
    return;
  }
  const int32_t col = kb * 32 + lane;
  const int32_t col_in_head = col % head_dim;
  const int32_t rot_start = head_dim - rotary;
  float fv = w5l_to_f32(attn[static_cast<int64_t>(r) * K + col]);
  if (rotary > 0 && col_in_head >= rot_start) {
    const float partner = __shfl_xor_sync(0xffffffffu, fv, 1);
    const int32_t pair_idx = (col_in_head - rot_start) >> 1;
    const int32_t half_r = rotary >> 1;
    const int64_t pos = static_cast<int64_t>(positions[r]);
    const int64_t cpos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
    const float* tbl = rope_tbl + cpos * rotary;
    const float cs = tbl[pair_idx];
    const float sn = -tbl[half_r + pair_idx];  // inverse = true!
    const bool is_odd = (lane & 1) != 0;
    const float x = is_odd ? partner : fv;
    const float y = is_odd ? fv : partner;
    const float rot_val = is_odd ? (y * cs + x * sn) : (x * cs - y * sn);
    fv = w5l_to_f32(w5l_to_bf16(rot_val));
  }
  float amax = fabsf(fv);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = w6m_q32_pow2_scale(amax);
  if (lane == 0) out_sc[blk_id] = sc;
  out_fp8[static_cast<int64_t>(blk_id) * 32 + lane] = w6m_f32_to_e4m3_u8(fv, sc);
}

// W6O-2: Single-kernel wo_a HW FP8 m16n16k32 WMMA with fused block32 low_fp8 epilogue!
// Eliminates SplitK part buffer (393 KB FP32 write+read) and 43 kernel launches per verify step!
template <int Warps, int NumM16>
__global__ void __launch_bounds__(Warps * 32) w6o_hw_fp8_woa_1k_to_fp8_b32_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int32_t M,
    int32_t pad_M,
    int32_t N,
    int32_t K) {
  const int32_t n_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = n_blk * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const int32_t n_blks = N >> 5;
  const float* w_sc_row = W_sc + static_cast<int64_t>(n_blk) * k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8];
  float acc1[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw = __ldg(w_sc_row + ks);
    int32_t fb0[4], fb1[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m * 16) * K + ks * 32, K);
      const int32_t mr = m * 16 + r_in16;
      const float s0 = sw * __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float s1 = sw * __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float s2 = sw * __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float s3 = sw * __ldg(A_sc + (mr + 12) * k_blks + ks);

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s0; acc0[m][1] += __int_as_float(td[1]) * s0;
      acc0[m][2] += __int_as_float(td[2]) * s1; acc0[m][3] += __int_as_float(td[3]) * s1;
      acc0[m][4] += __int_as_float(td[4]) * s2; acc0[m][5] += __int_as_float(td[5]) * s2;
      acc0[m][6] += __int_as_float(td[6]) * s3; acc0[m][7] += __int_as_float(td[7]) * s3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s0; acc1[m][1] += __int_as_float(td[1]) * s0;
      acc1[m][2] += __int_as_float(td[2]) * s1; acc1[m][3] += __int_as_float(td[3]) * s1;
      acc1[m][4] += __int_as_float(td[4]) * s2; acc1[m][5] += __int_as_float(td[5]) * s2;
      acc1[m][6] += __int_as_float(td[6]) * s3; acc1[m][7] += __int_as_float(td[7]) * s3;
    }
  }

  constexpr int TileM = NumM16 * 16;
  __shared__ float s_out[Warps][TileM][32];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < M) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();

  // 1 warp per row: reduce across Warps, round via BF16, compute block32 pow2 scale, write low_fp8 + low_sc!
  for (int32_t r = warp; r < pad_M; r += Warps) {
    const int64_t sc_idx = static_cast<int64_t>(r) * n_blks + n_blk;
    const int64_t fp_idx = static_cast<int64_t>(r) * N + n_base + lane;
    if (r >= M) {
      out_fp8[fp_idx] = 0;
      if (lane == 0) out_sc[sc_idx] = 0.0f;
      continue;
    }
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][lane];
    const float fv = w5l_to_f32(w5l_to_bf16(s));
    float amax = fabsf(fv);
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc = w6m_q32_pow2_scale(amax);
    if (lane == 0) out_sc[sc_idx] = sc;
    out_fp8[fp_idx] = w6m_f32_to_e4m3_u8(fv, sc);
  }
}

// W6M-3d: SplitK=4 MP31 HW FP8 m16n16k32 WMMA (for wo_a [M, 4096] x [1024, 4096])
template <int Warps, int SplitK, int NumM16, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32) w6m_hw_fp8_n32_sk_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    float* __restrict__ part,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const int32_t kb_per = (k_blks + SplitK - 1) / SplitK;
  const int32_t kb0 = sk * kb_per;
  const int32_t kb1 = min(k_blks, kb0 + kb_per);
  const float* w_sc_row = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8];
  float acc1[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = kb0 + warp; ks < kb1; ks += Warps) {
    const float sw = __ldg(w_sc_row + ks);
    int32_t fb0[4], fb1[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float s0 = sw * __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float s1 = sw * __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float s2 = sw * __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float s3 = sw * __ldg(A_sc + (mr + 12) * k_blks + ks);

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s0; acc0[m][1] += __int_as_float(td[1]) * s0;
      acc0[m][2] += __int_as_float(td[2]) * s1; acc0[m][3] += __int_as_float(td[3]) * s1;
      acc0[m][4] += __int_as_float(td[4]) * s2; acc0[m][5] += __int_as_float(td[5]) * s2;
      acc0[m][6] += __int_as_float(td[6]) * s3; acc0[m][7] += __int_as_float(td[7]) * s3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s0; acc1[m][1] += __int_as_float(td[1]) * s0;
      acc1[m][2] += __int_as_float(td[2]) * s1; acc1[m][3] += __int_as_float(td[3]) * s1;
      acc1[m][4] += __int_as_float(td[4]) * s2; acc1[m][5] += __int_as_float(td[5]) * s2;
      acc1[m][6] += __int_as_float(td[6]) * s3; acc1[m][7] += __int_as_float(td[7]) * s3;
    }
  }

  __shared__ float s_out[Warps][TileM][32];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();
  float* dst = part + static_cast<int64_t>(sk) * M * N;
  for (int32_t idx = tid; idx < m_rem * 32; idx += Warps * 32) {
    const int32_t r = idx >> 5;
    const int32_t c = idx & 31;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
    dst[static_cast<int64_t>(m_base + r) * N + n_base + c] = s;
  }
}

template <int SplitK>
__global__ void __launch_bounds__(256) w6m_sk_red_to_fp8_b32_kernel(
    const float* __restrict__ part,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int32_t M,
    int32_t pad_M,
    int32_t N) {
  const int32_t n_blks = N >> 5;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (blk >= pad_M * n_blks) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = blk / n_blks;
  if (r >= M) {
    out_fp8[static_cast<int64_t>(blk) * 32 + lane] = 0;
    if (lane == 0) out_sc[blk] = 0.0f;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blk) * 32 + lane;
  const int64_t total = static_cast<int64_t>(M) * N;
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < SplitK; ++k) s += part[static_cast<int64_t>(k) * total + idx];
  const float fv = w5l_to_f32(w5l_to_bf16(s));
  float amax = fabsf(fv);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = w6m_q32_pow2_scale(amax);
  if (lane == 0) out_sc[blk] = sc;
  out_fp8[idx] = w6m_f32_to_e4m3_u8(fv, sc);
}

// Wave 9J: 100% BIT-EXACT Block-32 FP8 TileN=64, Warps=4!
// Halves block count (q_b: 128->64 = 1 wave, o_b: 160->80 = 1.3 waves),
// halves A_fp8 loads, and halves smem reduction (4 warps vs 8)!
template <int Warps, int NumM16, typename PosT, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32) w9j_hw_fp8_qb_rope_n64_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    const PosT* __restrict__ positions,
    const float* __restrict__ rope_tbl,
    c10::BFloat16* __restrict__ O,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t head_dim,
    int32_t rotary,
    int32_t table_rows) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row0 = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const float* w_sc_row1 = w_sc_row0 + k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8], acc1[NumM16][8], acc2[NumM16][8], acc3[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f; acc1[m][i] = 0.0f; acc2[m][i] = 0.0f; acc3[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw0 = __ldg(w_sc_row0 + ks);
    const float sw1 = __ldg(w_sc_row1 + ks);
    int32_t fb0[4], fb1[4], fb2[4], fb3[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base + 0) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb2, W_fp8 + static_cast<int64_t>(n_base + 32) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb3, W_fp8 + static_cast<int64_t>(n_base + 48) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float a0 = __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float a1 = __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float a2 = __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float a3 = __ldg(A_sc + (mr + 12) * k_blks + ks);
      const float s00 = sw0 * a0, s01 = sw0 * a1, s02 = sw0 * a2, s03 = sw0 * a3;
      const float s10 = sw1 * a0, s11 = sw1 * a1, s12 = sw1 * a2, s13 = sw1 * a3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s00; acc0[m][1] += __int_as_float(td[1]) * s00;
      acc0[m][2] += __int_as_float(td[2]) * s01; acc0[m][3] += __int_as_float(td[3]) * s01;
      acc0[m][4] += __int_as_float(td[4]) * s02; acc0[m][5] += __int_as_float(td[5]) * s02;
      acc0[m][6] += __int_as_float(td[6]) * s03; acc0[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s00; acc1[m][1] += __int_as_float(td[1]) * s00;
      acc1[m][2] += __int_as_float(td[2]) * s01; acc1[m][3] += __int_as_float(td[3]) * s01;
      acc1[m][4] += __int_as_float(td[4]) * s02; acc1[m][5] += __int_as_float(td[5]) * s02;
      acc1[m][6] += __int_as_float(td[6]) * s03; acc1[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb2, zero_c);
      acc2[m][0] += __int_as_float(td[0]) * s10; acc2[m][1] += __int_as_float(td[1]) * s10;
      acc2[m][2] += __int_as_float(td[2]) * s11; acc2[m][3] += __int_as_float(td[3]) * s11;
      acc2[m][4] += __int_as_float(td[4]) * s12; acc2[m][5] += __int_as_float(td[5]) * s12;
      acc2[m][6] += __int_as_float(td[6]) * s13; acc2[m][7] += __int_as_float(td[7]) * s13;

      w6m_mma_e4m3_m16n16k32(td, fa, fb3, zero_c);
      acc3[m][0] += __int_as_float(td[0]) * s10; acc3[m][1] += __int_as_float(td[1]) * s10;
      acc3[m][2] += __int_as_float(td[2]) * s11; acc3[m][3] += __int_as_float(td[3]) * s11;
      acc3[m][4] += __int_as_float(td[4]) * s12; acc3[m][5] += __int_as_float(td[5]) * s12;
      acc3[m][6] += __int_as_float(td[6]) * s13; acc3[m][7] += __int_as_float(td[7]) * s13;
    }
  }

  __shared__ float s_out[Warps][TileM][64];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
        s_out[warp][r][col8 + 32] = acc2[m][p * 2];
        s_out[warp][r][col8 + 40] = acc2[m][p * 2 + 1];
        s_out[warp][r][col8 + 48] = acc3[m][p * 2];
        s_out[warp][r][col8 + 56] = acc3[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();

  const int32_t col_in_head = n_base % head_dim;
  const int32_t rot_start = head_dim - rotary;
  if (rotary > 0 && col_in_head >= rot_start) {
    const int32_t pair_base = (col_in_head - rot_start) >> 1;
    const int32_t half_r = rotary >> 1;
    for (int32_t idx = tid; idx < m_rem * 32; idx += Warps * 32) {
      const int32_t r = idx >> 5;
      const int32_t p = idx & 31;
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) {
        s0 += s_out[w][r][p * 2];
        s1 += s_out[w][r][p * 2 + 1];
      }
      const float x = w5l_to_f32(w5l_to_bf16(s0));
      const float y = w5l_to_f32(w5l_to_bf16(s1));
      const int64_t pos = static_cast<int64_t>(positions[m_base + r]);
      const int64_t cpos = pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
      const float* tbl = rope_tbl + cpos * rotary;
      const float cs = tbl[pair_base + p];
      const float sn = tbl[half_r + pair_base + p];
      O[static_cast<int64_t>(m_base + r) * N + n_base + p * 2]     = w5l_to_bf16(x * cs - y * sn);
      O[static_cast<int64_t>(m_base + r) * N + n_base + p * 2 + 1] = w5l_to_bf16(y * cs + x * sn);
    }
  } else {
    for (int32_t idx = tid; idx < m_rem * 64; idx += Warps * 32) {
      const int32_t r = idx >> 6;
      const int32_t c = idx & 63;
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
      O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
    }
  }
}

template <int Warps, int NumM16, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32) w9j_hw_fp8_n64_bf16_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    c10::BFloat16* __restrict__ O,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row0 = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const float* w_sc_row1 = w_sc_row0 + k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8], acc1[NumM16][8], acc2[NumM16][8], acc3[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f; acc1[m][i] = 0.0f; acc2[m][i] = 0.0f; acc3[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw0 = __ldg(w_sc_row0 + ks);
    const float sw1 = __ldg(w_sc_row1 + ks);
    int32_t fb0[4], fb1[4], fb2[4], fb3[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base + 0) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb2, W_fp8 + static_cast<int64_t>(n_base + 32) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb3, W_fp8 + static_cast<int64_t>(n_base + 48) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float a0 = __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float a1 = __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float a2 = __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float a3 = __ldg(A_sc + (mr + 12) * k_blks + ks);
      const float s00 = sw0 * a0, s01 = sw0 * a1, s02 = sw0 * a2, s03 = sw0 * a3;
      const float s10 = sw1 * a0, s11 = sw1 * a1, s12 = sw1 * a2, s13 = sw1 * a3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s00; acc0[m][1] += __int_as_float(td[1]) * s00;
      acc0[m][2] += __int_as_float(td[2]) * s01; acc0[m][3] += __int_as_float(td[3]) * s01;
      acc0[m][4] += __int_as_float(td[4]) * s02; acc0[m][5] += __int_as_float(td[5]) * s02;
      acc0[m][6] += __int_as_float(td[6]) * s03; acc0[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s00; acc1[m][1] += __int_as_float(td[1]) * s00;
      acc1[m][2] += __int_as_float(td[2]) * s01; acc1[m][3] += __int_as_float(td[3]) * s01;
      acc1[m][4] += __int_as_float(td[4]) * s02; acc1[m][5] += __int_as_float(td[5]) * s02;
      acc1[m][6] += __int_as_float(td[6]) * s03; acc1[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb2, zero_c);
      acc2[m][0] += __int_as_float(td[0]) * s10; acc2[m][1] += __int_as_float(td[1]) * s10;
      acc2[m][2] += __int_as_float(td[2]) * s11; acc2[m][3] += __int_as_float(td[3]) * s11;
      acc2[m][4] += __int_as_float(td[4]) * s12; acc2[m][5] += __int_as_float(td[5]) * s12;
      acc2[m][6] += __int_as_float(td[6]) * s13; acc2[m][7] += __int_as_float(td[7]) * s13;

      w6m_mma_e4m3_m16n16k32(td, fa, fb3, zero_c);
      acc3[m][0] += __int_as_float(td[0]) * s10; acc3[m][1] += __int_as_float(td[1]) * s10;
      acc3[m][2] += __int_as_float(td[2]) * s11; acc3[m][3] += __int_as_float(td[3]) * s11;
      acc3[m][4] += __int_as_float(td[4]) * s12; acc3[m][5] += __int_as_float(td[5]) * s12;
      acc3[m][6] += __int_as_float(td[6]) * s13; acc3[m][7] += __int_as_float(td[7]) * s13;
    }
  }

  __shared__ float s_out[Warps][TileM][64];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
        s_out[warp][r][col8 + 32] = acc2[m][p * 2];
        s_out[warp][r][col8 + 40] = acc2[m][p * 2 + 1];
        s_out[warp][r][col8 + 48] = acc3[m][p * 2];
        s_out[warp][r][col8 + 56] = acc3[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < m_rem * 64; idx += Warps * 32) {
    const int32_t r = idx >> 6;
    const int32_t c = idx & 63;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
    O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
  }
}

// W6M-3e: Direct MP31 HW FP8 m16n16k32 WMMA -> BF16 (for o_b [M, 1024] x [5120, 1024])
template <int Warps, int NumM16, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32) w6m_hw_fp8_n32_bf16_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    c10::BFloat16* __restrict__ O,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8];
  float acc1[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw = __ldg(w_sc_row + ks);
    int32_t fb0[4], fb1[4];
    w6m_ld_16x32_e4m3(fb0, W_fp8 + static_cast<int64_t>(n_base) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float s0 = sw * __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float s1 = sw * __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float s2 = sw * __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float s3 = sw * __ldg(A_sc + (mr + 12) * k_blks + ks);

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s0; acc0[m][1] += __int_as_float(td[1]) * s0;
      acc0[m][2] += __int_as_float(td[2]) * s1; acc0[m][3] += __int_as_float(td[3]) * s1;
      acc0[m][4] += __int_as_float(td[4]) * s2; acc0[m][5] += __int_as_float(td[5]) * s2;
      acc0[m][6] += __int_as_float(td[6]) * s3; acc0[m][7] += __int_as_float(td[7]) * s3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s0; acc1[m][1] += __int_as_float(td[1]) * s0;
      acc1[m][2] += __int_as_float(td[2]) * s1; acc1[m][3] += __int_as_float(td[3]) * s1;
      acc1[m][4] += __int_as_float(td[4]) * s2; acc1[m][5] += __int_as_float(td[5]) * s2;
      acc1[m][6] += __int_as_float(td[6]) * s3; acc1[m][7] += __int_as_float(td[7]) * s3;
    }
  }

  __shared__ float s_out[Warps][TileM][32];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8]      = acc0[m][p * 2];
        s_out[warp][r][col8 + 8]  = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < m_rem * 32; idx += Warps * 32) {
    const int32_t r = idx >> 5;
    const int32_t c = idx & 31;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
    O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
  }
}

// W6M-4: High-occupancy 8KB-smem 3-grid paged indexer scorer + cand_mask skip!
template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6m_indexer_score_paged_q1_3grid_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    const bool* __restrict__ cand_mask,  // nullptr OR [num_q, committed] (block8 aligned!)
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  __shared__ uint4 sq_v[512];  // ONLY 8 KB smem -> 3x occupancy!
  __shared__ float shw[32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16) + static_cast<int64_t>(q) * 512;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
    sq_v[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] =
        __uint_as_float(static_cast<uint32_t>(hw_bf16[q * 32 + threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis = (static_cast<int64_t>(pos_ptr[q]) + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;

  float* out_q = out_scores + static_cast<int64_t>(q) * committed;
  const bool* cand_q = (cand_mask != nullptr) ? (cand_mask + static_cast<int64_t>(q) * committed) : nullptr;
  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups; g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= vis) {
      if (lane < 8 && (t_base + lane) < committed) out_q[t_base + lane] = -INFINITY;
      continue;
    }
    if (cand_q != nullptr) {
      // Check if ANY of the 8 tokens in this group is a candidate!
      const bool my_c = (lane < 8 && (t_base + lane) < vis) ? cand_q[t_base + lane] : false;
      if (__all_sync(0xffffffffu, !my_c)) {
        if (lane < 8 && (t_base + lane) < committed) out_q[t_base + lane] = -INFINITY;
        continue;
      }
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) out_q[t_base + lane] = -INFINITY;
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0};
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
      const uint4 vb0 = sq_v[(frag_row + 0) * 16 + off];
      const uint4 vb1 = sq_v[(frag_row + 8) * 16 + off];
      const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                               static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
      const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                               static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
      w5u_mma_bf16_m8n16k16(acc0, a0, b0_0);
      w5u_mma_bf16_m8n16k16(acc0, a1, b0_1);

      const uint4 vb2 = sq_v[(frag_row + 16) * 16 + off];
      const uint4 vb3 = sq_v[(frag_row + 24) * 16 + off];
      const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                               static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
      const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                               static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
      w5u_mma_bf16_m8n16k16(acc1, a0, b1_0);
      w5u_mma_bf16_m8n16k16(acc1, a1, b1_1);
    }
    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      return (d > 0.0f) ? w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw) : 0.0f;
    };
    float s_lo = contrib(acc0[0], shw[col8]) + contrib(acc0[1], shw[col8 + 8]) +
                 contrib(acc1[0], shw[col8 + 16]) + contrib(acc1[1], shw[col8 + 24]);
    float s_hi = contrib(acc0[2], shw[col8]) + contrib(acc0[3], shw[col8 + 8]) +
                 contrib(acc1[2], shw[col8 + 16]) + contrib(acc1[3], shw[col8 + 24]);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
    }
    if (col8 == 0) {
      const int64_t t0 = t_base + acc_row;
      const int64_t t4 = t_base + acc_row + 4;
      if (t0 < committed) out_q[t0] = (t0 < vis) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
      if (t4 < committed) out_q[t4] = (t4 < vis) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
    }
  }
}

// W6M-5: Fast coalesced uint4 [B, H, S, D] -> [B*S, H*D] transpose (D%8==0)!
__global__ void __launch_bounds__(256) w6m_vit_bhsd_to_shd_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int32_t B,
    int32_t H,
    int32_t S,
    int32_t vec_D) {
  const int32_t total_vec = H * vec_D;
  if (total_vec == 128) {
    // 2 tokens/block, 128 threads/token -> 256 active threads (0% idle!)
    const int32_t local_r = static_cast<int32_t>(threadIdx.x) >> 7;
    const int32_t c = static_cast<int32_t>(threadIdx.x) & 127;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * 2 + local_r;
    if (row >= B * S) return;
    const int32_t b = row / S;
    const int32_t s = row - b * S;
    const int32_t h = c / vec_D;
    const int32_t d = c - h * vec_D;
    const int64_t src_idx = ((static_cast<int64_t>(b) * H + h) * S + s) * vec_D + d;
    dst[static_cast<int64_t>(row) * 128 + c] = __ldg(src + src_idx);
    return;
  }
  const int32_t row = static_cast<int32_t>(blockIdx.x);  // 0 .. B*S - 1
  if (row >= B * S) return;
  const int32_t b = row / S;
  const int32_t s = row - b * S;
  uint4* dst_row = dst + static_cast<int64_t>(row) * total_vec;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < total_vec; c += 256) {
    const int32_t h = c / vec_D;
    const int32_t d = c - h * vec_D;
    const int64_t src_idx = ((static_cast<int64_t>(b) * H + h) * S + s) * vec_D + d;
    dst_row[c] = __ldg(src + src_idx);
  }
}

__global__ void __launch_bounds__(256) mk_vit_bhsd_to_shd_pad_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int32_t B,
    int32_t H,
    int32_t S,
    int32_t vec_D,
    int32_t padded_rows) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= padded_rows) return;
  const int32_t total_vec = H * vec_D;
  uint4* dst_row = dst + static_cast<int64_t>(row) * total_vec;
  if (row >= B * S) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < total_vec; c += 256) {
      dst_row[c] = z;
    }
    return;
  }
  const int32_t b = row / S;
  const int32_t s = row - b * S;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < total_vec; c += 256) {
    const int32_t h = c / vec_D;
    const int32_t d = c - h * vec_D;
    const int64_t src_idx = ((static_cast<int64_t>(b) * H + h) * S + s) * vec_D + d;
    dst_row[c] = __ldg(src + src_idx);
  }
}

__global__ void __launch_bounds__(256) mk_u8_to_bf16_norm_lut_kernel(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ lut,
    int64_t n_elems) {
  __shared__ uint16_t s_lut[256];
  s_lut[threadIdx.x] = lut[threadIdx.x];
  __syncthreads();
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int64_t n_vec = n_elems >> 4;
  const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
  uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst);
  for (int64_t i = gid; i < n_vec; i += stride) {
    const uint4 in = __ldg(src_v + i);
    const uint32_t w0 = in.x, w1 = in.y, w2 = in.z, w3 = in.w;
    uint4 o0, o1;
    o0.x = static_cast<uint32_t>(s_lut[w0 & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w0 >> 8) & 0xFFu]) << 16);
    o0.y = static_cast<uint32_t>(s_lut[(w0 >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w0 >> 24) & 0xFFu]) << 16);
    o0.z = static_cast<uint32_t>(s_lut[w1 & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w1 >> 8) & 0xFFu]) << 16);
    o0.w = static_cast<uint32_t>(s_lut[(w1 >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w1 >> 24) & 0xFFu]) << 16);
    o1.x = static_cast<uint32_t>(s_lut[w2 & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w2 >> 8) & 0xFFu]) << 16);
    o1.y = static_cast<uint32_t>(s_lut[(w2 >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w2 >> 24) & 0xFFu]) << 16);
    o1.z = static_cast<uint32_t>(s_lut[w3 & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w3 >> 8) & 0xFFu]) << 16);
    o1.w = static_cast<uint32_t>(s_lut[(w3 >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_lut[(w3 >> 24) & 0xFFu]) << 16);
    dst_v[i * 2] = o0;
    dst_v[i * 2 + 1] = o1;
  }
  const int64_t tail_base = n_vec << 4;
  for (int64_t idx = tail_base + gid; idx < n_elems; idx += stride) {
    dst[idx] = s_lut[src[idx]];
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_w9g_bf16_to_fp8_b128(
    const torch::Tensor& x) {
  const torch::Tensor xc = x.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_EQ(K % 128, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out_fp8 = torch::empty({M, K}, xc.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor out_sc = torch::empty({M, K / 128}, xc.options().dtype(torch::kFloat32));
  if (M == 0) return {std::move(out_fp8), std::move(out_sc)};
  const uint32_t grid = static_cast<uint32_t>((M * (K / 128) + 7) / 8);
  const auto stream = current_musa_stream(xc.device());
  w9g_bf16_to_fp8_b128_kernel<<<grid, 256, 0, stream>>>(
      xc.data_ptr<c10::BFloat16>(), out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_sc.data_ptr<float>(), static_cast<int32_t>(M), static_cast<int32_t>(K));
  check_musa_kernel_launch("v13_w9g_bf16_to_fp8_b128");
  return {std::move(out_fp8), std::move(out_sc)};
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6n_bf16_to_fp8_b32(
    const torch::Tensor& x) {
  const torch::Tensor xc = x.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t pad_M = (M > 24) ? (((M + 31) / 32) * 32) : (((M + 15) / 16) * 16);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out_fp8 = torch::empty({pad_M, K}, xc.options().dtype(torch::kUInt8));
  torch::Tensor out_sc = torch::empty({pad_M, K / 32}, xc.options().dtype(torch::kFloat32));
  if (M == 0) return {std::move(out_fp8), std::move(out_sc)};
  const uint32_t grid = static_cast<uint32_t>((pad_M * (K / 32) + 7) / 8);
  const auto stream = current_musa_stream(xc.device());
  w6n_bf16_to_fp8_b32_kernel<<<grid, 256, 0, stream>>>(
      xc.data_ptr<c10::BFloat16>(), out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
      static_cast<int32_t>(M), static_cast<int32_t>(pad_M), static_cast<int32_t>(K));
  check_musa_kernel_launch("v13_w6n_bf16_to_fp8_b32");
  return {std::move(out_fp8), std::move(out_sc)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
v13_w6m_rmsnorm_split2_rope_key_qfp8(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = qkv_a.contiguous();
  const torch::Tensor wqc = w_q.contiguous();
  const torch::Tensor wkvc = w_kv.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t rows = xc.size(0);
  const int64_t pad_rows = (rows > 24) ? (((rows + 31) / 32) * 32) : (((rows + 15) / 16) * 16);
  const int64_t kv_dim = xc.size(1) - q_dim;
  const int64_t rotary = tblc.size(1);
  CHECK_EQ(q_dim % 32, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out_q = torch::empty({rows, q_dim}, xc.options());
  torch::Tensor out_kv = torch::empty({rows, kv_dim}, xc.options());
  torch::Tensor out_q_fp8 = torch::empty({pad_rows, q_dim}, xc.options().dtype(torch::kUInt8));
  torch::Tensor out_q_sc = torch::empty({pad_rows, q_dim / 32}, xc.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_kv), std::move(out_q_fp8), std::move(out_q_sc)};
  }
  const dim3 grid(static_cast<uint32_t>(pad_rows), 2u);
  const auto stream = current_musa_stream(xc.device());
  if (posc.scalar_type() == torch::kInt64) {
    w6m_rmsnorm_split2_rope_key_qfp8_kernel<int64_t><<<grid, 256, 0, stream>>>(
        xc.data_ptr<c10::BFloat16>(), wqc.data_ptr<c10::BFloat16>(),
        wkvc.data_ptr<c10::BFloat16>(), posc.data_ptr<int64_t>(),
        tblc.data_ptr<float>(), out_q.data_ptr<c10::BFloat16>(),
        out_kv.data_ptr<c10::BFloat16>(), out_q_fp8.data_ptr<uint8_t>(),
        out_q_sc.data_ptr<float>(), rows, q_dim, kv_dim, rotary,
        tblc.size(0), w5l_to_f32(eps));
  } else {
    w6m_rmsnorm_split2_rope_key_qfp8_kernel<int32_t><<<grid, 256, 0, stream>>>(
        xc.data_ptr<c10::BFloat16>(), wqc.data_ptr<c10::BFloat16>(),
        wkvc.data_ptr<c10::BFloat16>(), posc.data_ptr<int32_t>(),
        tblc.data_ptr<float>(), out_q.data_ptr<c10::BFloat16>(),
        out_kv.data_ptr<c10::BFloat16>(), out_q_fp8.data_ptr<uint8_t>(),
        out_q_sc.data_ptr<float>(), rows, q_dim, kv_dim, rotary,
        tblc.size(0), w5l_to_f32(eps));
  }
  check_musa_kernel_launch("v13_w6m_rmsnorm_split2_rope_key_qfp8");
  return {std::move(out_q), std::move(out_kv), std::move(out_q_fp8), std::move(out_q_sc)};
}

torch::Tensor v13_w6m_hw_fp8_qb_rope_bf16(
    const torch::Tensor& qr_fp8,
    const torch::Tensor& qr_sc,
    const torch::Tensor& qb_fp8,
    const torch::Tensor& qb_sc,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t M,
    int64_t head_dim) {
  const int64_t N = qb_fp8.size(0);
  const int64_t K = qb_fp8.size(1);
  CHECK_GT(M, 0);
  CHECK_LE(M, 384);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  torch::DeviceGuard guard(qr_fp8.device());
  torch::Tensor out = torch::empty({M, N}, qr_fp8.options().dtype(torch::kBFloat16));
  const auto stream = current_musa_stream(qr_fp8.device());
  const auto* a_ptr = qr_fp8.data_ptr<uint8_t>();
  const auto* as_ptr = qr_sc.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(qb_fp8.data_ptr());
  const auto* ws_ptr = qb_sc.data_ptr<float>();
  auto* o_ptr = out.data_ptr<c10::BFloat16>();
  const int32_t rotary = static_cast<int32_t>(tblc.size(1));
  const int32_t trows = static_cast<int32_t>(tblc.size(0));
  auto launch = [&](auto* p_ptr) {
    using PT = std::remove_const_t<std::remove_pointer_t<decltype(p_ptr)>>;
    static const bool w9j_n64 = []() {
      const char* e = std::getenv("XLLM_DSV41_W9J_FP8_N64");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    if (w9j_n64 && (N % 64) == 0 && (head_dim % 64) == 0 && (rotary % 64) == 0) {
      if (M <= 16) {
        w9j_hw_fp8_qb_rope_n64_kernel<4, 1, PT, 16><<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
            a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
            static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
            static_cast<int32_t>(head_dim), rotary, trows);
      } else if (M <= 24) {
        w9j_hw_fp8_qb_rope_n64_kernel<4, 2, PT, 24><<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
            a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
            static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
            static_cast<int32_t>(head_dim), rotary, trows);
      } else {
        const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
        w9j_hw_fp8_qb_rope_n64_kernel<4, 2, PT, 32><<<dim3(static_cast<uint32_t>(N / 64), 1u, gz), 128, 0, stream>>>(
            a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
            static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
            static_cast<int32_t>(head_dim), rotary, trows);
      }
    } else if (M <= 16) {
      w6m_hw_fp8_qb_rope_n32_kernel<8, 1, PT, 16><<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
          static_cast<int32_t>(head_dim), rotary, trows);
    } else if (M <= 24) {
      w6m_hw_fp8_qb_rope_n32_kernel<8, 2, PT, 24><<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
          static_cast<int32_t>(head_dim), rotary, trows);
    } else {
      const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
      w6m_hw_fp8_qb_rope_n32_kernel<8, 2, PT, 32><<<dim3(static_cast<uint32_t>(N / 32), 1u, gz), 256, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, tblc.data_ptr<float>(), o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
          static_cast<int32_t>(head_dim), rotary, trows);
    }
  };
  if (posc.scalar_type() == torch::kInt64) launch(posc.data_ptr<int64_t>());
  else launch(posc.data_ptr<int32_t>());
  check_musa_kernel_launch("v13_w6m_hw_fp8_qb_rope_bf16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6m_inv_rope_tail64_to_fp8_b32(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table) {
  const torch::Tensor ac = attention.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = ac.size(0);
  const int64_t heads = ac.size(1);
  const int64_t head_dim = ac.size(2);
  const int64_t K = heads * head_dim;
  const int64_t pad_M = (M > 24) ? (((M + 31) / 32) * 32) : (((M + 15) / 16) * 16);
  CHECK_EQ(head_dim % 32, 0);
  torch::DeviceGuard guard(ac.device());
  torch::Tensor out_fp8 = torch::empty({pad_M, K}, ac.options().dtype(torch::kUInt8));
  torch::Tensor out_sc = torch::empty({pad_M, K / 32}, ac.options().dtype(torch::kFloat32));
  if (M == 0) return {std::move(out_fp8), std::move(out_sc)};
  const uint32_t grid = static_cast<uint32_t>((pad_M * (K / 32) + 7) / 8);
  const auto stream = current_musa_stream(ac.device());
  if (posc.scalar_type() == torch::kInt64) {
    w6m_inv_rope_tail64_to_fp8_b32_kernel<int64_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), posc.data_ptr<int64_t>(), tblc.data_ptr<float>(),
        out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(pad_M),
        static_cast<int32_t>(heads), static_cast<int32_t>(head_dim),
        static_cast<int32_t>(tblc.size(1)), static_cast<int32_t>(tblc.size(0)));
  } else {
    w6m_inv_rope_tail64_to_fp8_b32_kernel<int32_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), posc.data_ptr<int32_t>(), tblc.data_ptr<float>(),
        out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(pad_M),
        static_cast<int32_t>(heads), static_cast<int32_t>(head_dim),
        static_cast<int32_t>(tblc.size(1)), static_cast<int32_t>(tblc.size(0)));
  }
  check_musa_kernel_launch("v13_w6m_inv_rope_tail64_to_fp8_b32");
  return {std::move(out_fp8), std::move(out_sc)};
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6m_hw_fp8_woa_to_fp8_b32(
    const torch::Tensor& val_fp8,
    const torch::Tensor& val_sc,
    const torch::Tensor& woa_fp8,
    const torch::Tensor& woa_sc,
    int64_t M) {
  const int64_t N = woa_fp8.size(0);
  const int64_t K = woa_fp8.size(1);
  const int64_t pad_M = (M > 24) ? (((M + 31) / 32) * 32) : (((M + 15) / 16) * 16);
  CHECK_GT(M, 0);
  CHECK_LE(M, 384);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(val_fp8.device());
  torch::Tensor out_fp8 = torch::empty({pad_M, N}, val_fp8.options().dtype(torch::kUInt8));
  torch::Tensor out_sc = torch::empty({pad_M, N / 32}, val_fp8.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(val_fp8.device());
  const auto* a_ptr = val_fp8.data_ptr<uint8_t>();
  const auto* as_ptr = val_sc.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(woa_fp8.data_ptr());
  const auto* ws_ptr = woa_sc.data_ptr<float>();
  static const bool w6o_woa_1k = []() {
    const char* e = std::getenv("XLLM_DSV41_W6O_WOA_1KERNEL");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w6o_woa_1k) {
    if (M <= 16) {
      w6o_hw_fp8_woa_1k_to_fp8_b32_kernel<8, 1><<<static_cast<uint32_t>(N / 32), 256, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
          static_cast<int32_t>(M), static_cast<int32_t>(pad_M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else {
      w6o_hw_fp8_woa_1k_to_fp8_b32_kernel<8, 2><<<static_cast<uint32_t>(N / 32), 256, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
          static_cast<int32_t>(M), static_cast<int32_t>(pad_M),
          static_cast<int32_t>(N), static_cast<int32_t>(K));
    }
    check_musa_kernel_launch("v13_w6o_hw_fp8_woa_1k_to_fp8_b32");
    return {std::move(out_fp8), std::move(out_sc)};
  }
  torch::Tensor part = torch::empty({4, M, N}, val_fp8.options().dtype(torch::kFloat32));
  if (M <= 16) {
    w6m_hw_fp8_n32_sk_kernel<8, 4, 1, 16><<<dim3(static_cast<uint32_t>(N / 32), 4u, 1u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, part.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else if (M <= 24) {
    w6m_hw_fp8_n32_sk_kernel<8, 4, 2, 24><<<dim3(static_cast<uint32_t>(N / 32), 4u, 1u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, part.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else {
    const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
    w6m_hw_fp8_n32_sk_kernel<8, 4, 2, 32><<<dim3(static_cast<uint32_t>(N / 32), 4u, gz), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, part.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  }
  const uint32_t rgrid = static_cast<uint32_t>((pad_M * (N / 32) + 7) / 8);
  w6m_sk_red_to_fp8_b32_kernel<4><<<rgrid, 256, 0, stream>>>(
      part.data_ptr<float>(), out_fp8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
      static_cast<int32_t>(M), static_cast<int32_t>(pad_M), static_cast<int32_t>(N));
  check_musa_kernel_launch("v13_w6m_hw_fp8_woa_to_fp8_b32");
  return {std::move(out_fp8), std::move(out_sc)};
}

torch::Tensor v13_w6m_hw_fp8_gemm_bf16(
    const torch::Tensor& a_fp8,
    const torch::Tensor& a_sc,
    const torch::Tensor& w_fp8,
    const torch::Tensor& w_sc,
    int64_t M) {
  const int64_t N = w_fp8.size(0);
  const int64_t K = w_fp8.size(1);
  CHECK_GT(M, 0);
  CHECK_LE(M, 384);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(a_fp8.device());
  torch::Tensor out = torch::empty({M, N}, a_fp8.options().dtype(torch::kBFloat16));
  const auto stream = current_musa_stream(a_fp8.device());
  const auto* a_ptr = a_fp8.data_ptr<uint8_t>();
  const auto* as_ptr = a_sc.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
  const auto* ws_ptr = w_sc.data_ptr<float>();
  auto* o_ptr = out.data_ptr<c10::BFloat16>();
  static const bool w9j_n64_ob = []() {
    const char* e = std::getenv("XLLM_DSV41_W9J_FP8_N64");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w9j_n64_ob && (N % 64) == 0) {
    if (M <= 16) {
      w9j_hw_fp8_n64_bf16_kernel<4, 1, 16><<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else if (M <= 24) {
      w9j_hw_fp8_n64_bf16_kernel<4, 2, 24><<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
    } else {
      const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
      w9j_hw_fp8_n64_bf16_kernel<4, 2, 32><<<dim3(static_cast<uint32_t>(N / 64), 1u, gz), 128, 0, stream>>>(
          a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
          static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
    }
  } else if (M <= 16) {
    w6m_hw_fp8_n32_bf16_kernel<8, 1, 16><<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else if (M <= 24) {
    w6m_hw_fp8_n32_bf16_kernel<8, 2, 24><<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else {
    const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
    w6m_hw_fp8_n32_bf16_kernel<8, 2, 32><<<dim3(static_cast<uint32_t>(N / 32), 1u, gz), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, o_ptr,
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  }
  check_musa_kernel_launch("v13_w6m_hw_fp8_gemm_bf16");
  return out;
}

__global__ void __launch_bounds__(256) w6r_sk2_reduce_bf16_kernel(
    const float* __restrict__ part,
    c10::BFloat16* __restrict__ out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < numel) {
    out[idx] = w5l_to_bf16(part[idx] + part[numel + idx]);
  }
}

torch::Tensor v13_w6r_hw_fp8_gemm_sk2_bf16(
    const torch::Tensor& a_fp8,
    const torch::Tensor& a_sc,
    const torch::Tensor& w_fp8,
    const torch::Tensor& w_sc,
    int64_t M) {
  const int64_t N = w_fp8.size(0);
  const int64_t K = w_fp8.size(1);
  CHECK_GT(M, 0);
  CHECK_LE(M, 24);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(a_fp8.device());
  torch::Tensor part = torch::empty({2, M, N}, a_fp8.options().dtype(torch::kFloat32));
  torch::Tensor out = torch::empty({M, N}, a_fp8.options().dtype(torch::kBFloat16));
  const auto stream = current_musa_stream(a_fp8.device());
  const auto* a_ptr = a_fp8.data_ptr<uint8_t>();
  const auto* as_ptr = a_sc.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
  const auto* ws_ptr = w_sc.data_ptr<float>();
  if (M <= 16) {
    w6m_hw_fp8_n32_sk_kernel<8, 2, 1><<<dim3(static_cast<uint32_t>(N / 32), 2u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, part.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else {
    w6m_hw_fp8_n32_sk_kernel<8, 2, 2><<<dim3(static_cast<uint32_t>(N / 32), 2u), 256, 0, stream>>>(
        a_ptr, as_ptr, w_ptr, ws_ptr, part.data_ptr<float>(),
        static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  }
  const int64_t numel = M * N;
  w6r_sk2_reduce_bf16_kernel<<<static_cast<uint32_t>((numel + 255) / 256), 256, 0, stream>>>(
      part.data_ptr<float>(), out.data_ptr<c10::BFloat16>(), numel);
  check_musa_kernel_launch("v13_w6r_hw_fp8_gemm_sk2_bf16");
  return out;
}


// Wave 8D-3a: Multi-Q (NumQ = 2, 3, 4) Paged WMMA Indexer with Cand-Skip + blockIdx.y chunking!
// Reads index_cache ONCE for NumQ queries (2x-4x less HBM BW on all 8 indexer layers!)
// AND skips any 8-token group where all NumQ queries have cand_mask==false!
template <int NumQ, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w8_indexer_score_paged_qN_cand_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    const bool* __restrict__ cand_mask,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * NumQ;
  __shared__ uint4 sq_v[NumQ][512];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16) + static_cast<int64_t>(q_base) * 512;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
      sq_v[q][i] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] = __uint_as_float(
          static_cast<uint32_t>(hw_bf16[(q_base + q) * 32 + threadIdx.x]) << 16);
    }
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q_base + q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  float* out_base = out_scores + static_cast<int64_t>(q_base) * committed;
  const bool* cand_base =
      (cand_mask != nullptr) ? (cand_mask + static_cast<int64_t>(q_base) * committed) : nullptr;
  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups; g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= max_vis) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_base[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    if (cand_base != nullptr) {
      bool any_c = false;
      if (lane < 8 && (t_base + lane) < max_vis) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          if ((t_base + lane) < vis[q] && cand_base[q * committed + t_base + lane]) {
            any_c = true;
          }
        }
      }
      if (__all_sync(0xffffffffu, !any_c)) {
        if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + t_base + lane] = -INFINITY;
          }
        }
        continue;
      }
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_base[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < max_vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[NumQ][4];
    int32_t acc1[NumQ][4];
#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      acc0[q][0] = acc0[q][1] = acc0[q][2] = acc0[q][3] = 0;
      acc1[q][0] = acc1[q][1] = acc1[q][2] = acc1[q][3] = 0;
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][(frag_row + 0) * 16 + off];
        const uint4 vb1 = sq_v[q][(frag_row + 8) * 16 + off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
        w5u_mma_bf16_m8n16k16(acc0[q], a0, b0_0);
        w5u_mma_bf16_m8n16k16(acc0[q], a1, b0_1);

        const uint4 vb2 = sq_v[q][(frag_row + 16) * 16 + off];
        const uint4 vb3 = sq_v[q][(frag_row + 24) * 16 + off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
        w5u_mma_bf16_m8n16k16(acc1[q], a0, b1_0);
        w5u_mma_bf16_m8n16k16(acc1[q], a1, b1_1);
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
      float s_lo = contrib(acc0[q][0], hw0) + contrib(acc0[q][1], hw1) +
                   contrib(acc1[q][0], hw2) + contrib(acc1[q][1], hw3);
      float s_hi = contrib(acc0[q][2], hw0) + contrib(acc0[q][3], hw1) +
                   contrib(acc1[q][2], hw2) + contrib(acc1[q][3], hw3);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
      }
      if (col8 == 0) {
        const int64_t t0 = t_base + acc_row;
        const int64_t t4 = t_base + acc_row + 4;
        if (t0 < committed) {
          out_base[q * committed + t0] = (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
        }
        if (t4 < committed) {
          out_base[q * committed + t4] = (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
        }
      }
    }
  }
}


// Wave 8I: Bank-conflict-free padded SMEM + Multi-KV-Group (TileG x 8 tokens) Paged Indexer Scorer!
// 100% bit-exact BF16 MMA + BF16 rounding; cuts Q SMEM loads by TileG (2x-4x) and eliminates 8-way SMEM bank conflicts!
template <int NumQ, int TileG, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w8i_indexer_score_paged_qN_tG_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    const bool* __restrict__ cand_mask,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * NumQ;
  // Stride 17 uint4s per head (272 B) eliminates 8-way SMEM bank conflicts on MP31!
  __shared__ uint4 sq_v[NumQ][32][17];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16) + static_cast<int64_t>(q_base) * 512;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
      sq_v[q][i >> 4][i & 15] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] = __uint_as_float(
          static_cast<uint32_t>(hw_bf16[(q_base + q) * 32 + threadIdx.x]) << 16);
    }
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;  // 0..7
  const int32_t acc_row = lane >> 3;   // 0..3
  const int32_t col8 = lane & 7;       // 0..7

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q_base + q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  float* out_base = out_scores + static_cast<int64_t>(q_base) * committed;
  const bool* cand_base =
      (cand_mask != nullptr) ? (cand_mask + static_cast<int64_t>(q_base) * committed) : nullptr;
  constexpr int64_t kTileToks = TileG * 8;
  const int64_t num_tiles = (committed + kTileToks - 1) / kTileToks;
  const int64_t t_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * 8 + warp; tile < num_tiles; tile += t_stride) {
    const int64_t t_base0 = tile * kTileToks;
    if (t_base0 >= max_vis) {
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + tb + lane] = -INFINITY;
          }
        }
      }
      continue;
    }

    // Check candidate mask across all TileG groups (skip whole tile if all false!)
    if (cand_base != nullptr) {
      bool any_c = false;
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < max_vis) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            if ((tb + lane) < vis[q] && cand_base[q * committed + tb + lane]) {
              any_c = true;
            }
          }
        }
      }
      if (__all_sync(0xffffffffu, !any_c)) {
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          const int64_t tb = t_base0 + tg * 8;
          if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
            for (int q = 0; q < NumQ; ++q) {
              out_base[q * committed + tb + lane] = -INFINITY;
            }
          }
        }
        continue;
      }
    }

    // Single page-table lookup since page_size (128) is a multiple of kTileToks (16 or 32)
    const int64_t pg_idx = t_base0 / page_size;
    const int64_t pg_off = t_base0 - pg_idx * page_size;
    const int64_t blk = (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + tb + lane] = -INFINITY;
          }
        }
      }
      continue;
    }

    const uint4* k_ptrs[TileG];
    bool tok_valid[TileG];
#pragma unroll
    for (int tg = 0; tg < TileG; ++tg) {
      const int64_t tok = t_base0 + tg * 8 + frag_row;
      tok_valid[tg] = (tok < max_vis);
      const int64_t safe_off = tok_valid[tg] ? (pg_off + tg * 8 + frag_row) : pg_off;
      k_ptrs[tg] = reinterpret_cast<const uint4*>(cache_bf16 + (blk * page_size + safe_off) * 128);
    }

    int32_t acc0[TileG][NumQ][4];
    int32_t acc1[TileG][NumQ][4];
#pragma unroll
    for (int tg = 0; tg < TileG; ++tg) {
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        acc0[tg][q][0] = acc0[tg][q][1] = acc0[tg][q][2] = acc0[tg][q][3] = 0;
        acc1[tg][q][0] = acc1[tg][q][1] = acc1[tg][q][2] = acc1[tg][q][3] = 0;
      }
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      int32_t a0[TileG][2];
      int32_t a1[TileG][2];
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const uint4 va = tok_valid[tg] ? __ldg(k_ptrs[tg] + off) : zero4;
        a0[tg][0] = static_cast<int32_t>(va.x);
        a0[tg][1] = static_cast<int32_t>(va.y);
        a1[tg][0] = static_cast<int32_t>(va.z);
        a1[tg][1] = static_cast<int32_t>(va.w);
      }
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][frag_row + 0][off];
        const uint4 vb1 = sq_v[q][frag_row + 8][off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x), static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x), static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z), static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z), static_cast<int32_t>(vb1.w)};
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          w5u_mma_bf16_m8n16k16(acc0[tg][q], a0[tg], b0_0);
          w5u_mma_bf16_m8n16k16(acc0[tg][q], a1[tg], b0_1);
        }
        const uint4 vb2 = sq_v[q][frag_row + 16][off];
        const uint4 vb3 = sq_v[q][frag_row + 24][off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x), static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x), static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z), static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z), static_cast<int32_t>(vb3.w)};
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          w5u_mma_bf16_m8n16k16(acc1[tg][q], a0[tg], b1_0);
          w5u_mma_bf16_m8n16k16(acc1[tg][q], a1[tg], b1_1);
        }
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        float s_lo = contrib(acc0[tg][q][0], hw0) + contrib(acc0[tg][q][1], hw1) +
                     contrib(acc1[tg][q][0], hw2) + contrib(acc1[tg][q][1], hw3);
        float s_hi = contrib(acc0[tg][q][2], hw0) + contrib(acc0[tg][q][3], hw1) +
                     contrib(acc1[tg][q][2], hw2) + contrib(acc1[tg][q][3], hw3);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
          s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
        }
        if (col8 == 0) {
          const int64_t tb = t_base0 + tg * 8;
          const int64_t t0 = tb + acc_row;
          const int64_t t4 = tb + acc_row + 4;
          if (t0 < committed) {
            out_base[q * committed + t0] = (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
          }
          if (t4 < committed) {
            out_base[q * committed + t4] = (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
          }
        }
      }
    }
  }
}

torch::Tensor v13_w6m_indexer_score_paged_cand_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    const torch::Tensor& out_opt) {
  static const bool w6m_idx_3g = []() {
    const char* e = std::getenv("XLLM_DSV41_W6M_IDX_3GRID_CAND");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (!w6m_idx_3g || !w5u_is_mp31_device(query.device()) ||
      (index_cache.size(1) % 8) != 0 || query.size(1) != 32 || query.size(2) != 128) {
    torch::Tensor fb = v13_indexer_score_paged_q1_bf16(
        query, index_cache, index_table, head_weights, position, committed, ratio);
    if (out_opt.defined() && out_opt.sizes() == fb.sizes()) {
      out_opt.copy_(fb);
      return out_opt;
    }
    return fb;
  }
  const int64_t num_q = query.size(0);
  torch::DeviceGuard guard(query.device());
  const torch::Tensor qc = query.contiguous();
  const torch::Tensor hc = head_weights.contiguous();
  const torch::Tensor tc = index_table.contiguous();
  const torch::Tensor pc = position.contiguous();
  const torch::Tensor cc = cand_mask.defined() ? cand_mask.contiguous() : torch::Tensor{};
  // W7H_4C_ZERO_COPY_OUT: Write directly into preallocated slice when provided.
  torch::Tensor out =
      (out_opt.defined() && out_opt.is_contiguous() &&
       out_opt.scalar_type() == torch::kFloat32 &&
       out_opt.size(0) == num_q && out_opt.size(1) == committed)
          ? out_opt
          : torch::empty({num_q, committed}, qc.options().dtype(torch::kFloat32));
  if (committed == 0) return out;
  const bool* c_ptr = (cc.defined() && cc.scalar_type() == torch::kBool &&
                       cc.size(0) == num_q && cc.size(1) == committed)
                          ? cc.data_ptr<bool>()
                          : nullptr;
  static const bool w8_idx_mq = []() {
    const char* e = std::getenv("XLLM_DSV41_W8_IDX_MULTIQ");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w8i_idx_m16 = []() {
    const char* e = std::getenv("XLLM_DSV41_W8I_IDX_M16");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  const uint32_t raw_g = static_cast<uint32_t>((committed + 63) / 64);
  const uint32_t gx = (raw_g > 60u) ? 60u : raw_g;
  const auto stream = current_musa_stream(qc.device());
  auto launch = [&](auto* tbl_ptr, auto* pos_ptr) {
    if (w8i_idx_m16 && (index_cache.size(1) % 32) == 0 &&
        (num_q == 1 || num_q == 2 || num_q == 3 || num_q == 4 || num_q == 6 || num_q == 8 || num_q == 12 || num_q == 16)) {
      if (num_q == 1) {
        const uint32_t tg_g = static_cast<uint32_t>((committed + 255) / 256);
        const uint32_t gxx = (tg_g > 120u) ? 120u : (tg_g > 0u ? tg_g : 1u);
        w8i_indexer_score_paged_qN_tG_wmma_kernel<1, 4><<<dim3(gxx, 1u, 1u), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr, c_ptr, out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
        return;
      }
      const uint32_t tg2_g = static_cast<uint32_t>((committed + 127) / 128);
      if ((num_q % 3) == 0) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 3);
        const uint32_t gxx = (tg2_g > 120u) ? (gy > 1 ? 60u : 120u) : (tg2_g > 0u ? tg2_g : 1u);
        w8i_indexer_score_paged_qN_tG_wmma_kernel<3, 2><<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr, c_ptr, out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
        return;
      }
      const uint32_t gy = static_cast<uint32_t>(num_q / 2);
      const uint32_t gxx = (tg2_g > 120u) ? (gy > 1 ? 60u : 120u) : (tg2_g > 0u ? tg2_g : 1u);
      w8i_indexer_score_paged_qN_tG_wmma_kernel<2, 2><<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
          tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
          pos_ptr, c_ptr, out.data_ptr<float>(),
          committed, index_cache.size(1), tc.size(1), ratio);
      return;
    }
    if (w8_idx_mq && (num_q == 2 || num_q == 3 || num_q == 4 || num_q == 6 || num_q == 8)) {
      const uint32_t mq_gx = (raw_g > 120u) ? 120u : raw_g;
      if (num_q == 4 || num_q == 8) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 4);
        const uint32_t gxx = (gy > 1 && mq_gx > 60u) ? 60u : mq_gx;
        w8_indexer_score_paged_qN_cand_wmma_kernel<4><<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr, c_ptr, out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
        return;
      }
      if (num_q == 3 || num_q == 6) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 3);
        const uint32_t gxx = (gy > 1 && mq_gx > 60u) ? 60u : mq_gx;
        w8_indexer_score_paged_qN_cand_wmma_kernel<3><<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr, c_ptr, out.data_ptr<float>(),
            committed, index_cache.size(1), tc.size(1), ratio);
        return;
      }
      w8_indexer_score_paged_qN_cand_wmma_kernel<2><<<dim3(mq_gx, 1u, 1u), 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
          tbl_ptr, reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
          pos_ptr, c_ptr, out.data_ptr<float>(),
          committed, index_cache.size(1), tc.size(1), ratio);
      return;
    }
    const dim3 grid(gx, static_cast<uint32_t>(num_q), 1u);
    w6m_indexer_score_paged_q1_3grid_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const uint16_t*>(index_cache.data_ptr<c10::BFloat16>()),
        tbl_ptr,
        reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
        pos_ptr,
        c_ptr,
        out.data_ptr<float>(),
        committed, index_cache.size(1), tc.size(1), ratio);
  };
  if (tc.scalar_type() == torch::kInt32) {
    if (pc.scalar_type() == torch::kInt64) launch(tc.data_ptr<int32_t>(), pc.data_ptr<int64_t>());
    else launch(tc.data_ptr<int32_t>(), pc.data_ptr<int32_t>());
  } else {
    if (pc.scalar_type() == torch::kInt64) launch(tc.data_ptr<int64_t>(), pc.data_ptr<int64_t>());
    else launch(tc.data_ptr<int64_t>(), pc.data_ptr<int32_t>());
  }
  check_musa_kernel_launch("v13_w6m_indexer_score_paged_cand_bf16");
  return out;
}

torch::Tensor v13_vit_bhsd_to_shd(const torch::Tensor& x_bhsd) {
  CHECK_EQ(x_bhsd.dim(), 4);
  const torch::Tensor xc = x_bhsd.contiguous();
  const int64_t B = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t S = xc.size(2);
  const int64_t D = xc.size(3);
  if ((D % 8) != 0 || xc.scalar_type() != torch::kBFloat16 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0) {
    return xc.transpose(1, 2).reshape({B * S, H * D}).contiguous();
  }
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({B * S, H * D}, xc.options());
  if (B * S == 0) return out;
  const auto stream = current_musa_stream(xc.device());
  const uint32_t grid_bs = (H * (D / 8) == 128)
      ? static_cast<uint32_t>((B * S + 1) / 2)
      : static_cast<uint32_t>(B * S);
  w6m_vit_bhsd_to_shd_kernel<<<grid_bs, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(xc.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      static_cast<int32_t>(B), static_cast<int32_t>(H),
      static_cast<int32_t>(S), static_cast<int32_t>(D / 8));
  check_musa_kernel_launch("v13_vit_bhsd_to_shd");
  return out;
}

torch::Tensor v13_vit_bhsd_to_shd_pad(const torch::Tensor& x_bhsd, int64_t padded_rows) {
  CHECK_EQ(x_bhsd.dim(), 4);
  const torch::Tensor xc = x_bhsd.contiguous();
  const int64_t B = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t S = xc.size(2);
  const int64_t D = xc.size(3);
  const int64_t total_rows = B * S;
  const int64_t out_rows = std::max(total_rows, padded_rows);
  if ((D % 8) != 0 || xc.scalar_type() != torch::kBFloat16 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0) {
    torch::Tensor base = xc.transpose(1, 2).reshape({total_rows, H * D}).contiguous();
    if (out_rows == total_rows) return base;
    torch::Tensor padded = torch::zeros({out_rows, H * D}, base.options());
    padded.narrow(0, 0, total_rows).copy_(base);
    return padded;
  }
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({out_rows, H * D}, xc.options());
  if (out_rows == 0) return out;
  const auto stream = current_musa_stream(xc.device());
  mk_vit_bhsd_to_shd_pad_kernel<<<static_cast<uint32_t>(out_rows), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(xc.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      static_cast<int32_t>(B), static_cast<int32_t>(H),
      static_cast<int32_t>(S), static_cast<int32_t>(D / 8),
      static_cast<int32_t>(out_rows));
  check_musa_kernel_launch("v13_vit_bhsd_to_shd_pad");
  return out;
}

torch::Tensor v13_mk_u8_to_bf16_norm_lut(const torch::Tensor& u8_gpu) {
  CHECK(u8_gpu.defined() && u8_gpu.scalar_type() == torch::kUInt8);
  const torch::Tensor uc = u8_gpu.is_contiguous() ? u8_gpu : u8_gpu.contiguous();
  torch::DeviceGuard guard(uc.device());
  const int32_t dev_idx = uc.device().index();
  static std::mutex s_lut_mu;
  static std::unordered_map<int32_t, torch::Tensor> s_lut_map;
  torch::Tensor lut;
  {
    std::lock_guard<std::mutex> lk(s_lut_mu);
    auto& entry = s_lut_map[dev_idx];
    if (!entry.defined()) {
      auto t = torch::arange(256, torch::kFloat32);
      t = ((t / 255.0) - 0.5) / 0.5;
      entry = t.to(torch::kBFloat16).contiguous().to(uc.device());
    }
    lut = entry;
  }
  torch::Tensor out = torch::empty(
      uc.sizes(),
      uc.options().dtype(torch::kBFloat16));
  const int64_t n_elems = uc.numel();
  if (n_elems == 0) return out;
  const auto stream = current_musa_stream(uc.device());
  const int64_t n_vec = n_elems >> 4;
  const uint32_t grid = static_cast<uint32_t>(
      std::max<int64_t>(1, std::min<int64_t>(240, (std::max<int64_t>(1, n_vec) + 255) / 256)));
  mk_u8_to_bf16_norm_lut_kernel<<<grid, 256, 0, stream>>>(
      uc.data_ptr<uint8_t>(),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(lut.data_ptr()),
      n_elems);
  check_musa_kernel_launch("v13_mk_u8_to_bf16_norm_lut");
  return out;
}

// =============================================================================
// Wave 6S-3: Fused 3-Layer Draft KV RMSNorm + RoPE(tail64) + block32 FP8 QDQ + SWA Scatter
// Grid = 3 * rows, Block = 256 (each thread owns col = tid and col = tid + 256).
// Warp alignment: warp w (0..7) owns [w*32 .. w*32+31] on pass 0 and
// [256 + w*32 .. 256 + w*32+31] on pass 1 -> exact 32-element block for v13_qdq_group32!
// 100% latest-wins identical to deepseek_v41_scatter_small_cache_native.
// =============================================================================
template <typename PosT, typename SlotT>
__global__ void w6s_draft_kv_norm_rope_qdq_scatter_3l_kernel(
    const c10::BFloat16* __restrict__ kv_all,
    const c10::BFloat16* __restrict__ norm_w_3l,
    const PosT* __restrict__ positions,
    const float* __restrict__ rope_table,
    const SlotT* __restrict__ slots,
    c10::BFloat16* __restrict__ cache0,
    c10::BFloat16* __restrict__ cache1,
    c10::BFloat16* __restrict__ cache2,
    int32_t rows,
    int64_t total_slots0,
    int64_t total_slots1,
    int64_t total_slots2,
    int64_t table_rows,
    float eps,
    int32_t do_qdq) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kRotary = 64;
  constexpr int32_t kStart = kHidden - kRotary;  // 448
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = bid / rows;
  const int32_t row = bid - layer * rows;
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0) return;
  const int64_t max_slots =
      (layer == 0) ? total_slots0 : ((layer == 1) ? total_slots1 : total_slots2);
  if (slot >= max_slots) return;
  // Latest-wins dedup (exact match to scatter_small_cache_native; rows <= 384, typically <= 24)
  for (int32_t r2 = row + 1; r2 < rows; ++r2) {
    if (static_cast<int64_t>(slots[r2]) == slot) return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const c10::BFloat16* src =
      kv_all + (static_cast<size_t>(row) * 3 + static_cast<size_t>(layer)) * kHidden;
  const c10::BFloat16* nw = norm_w_3l + static_cast<size_t>(layer) * kHidden;

  const float x0 = w5l_to_f32(src[tid]);
  const float x1 = w5l_to_f32(src[tid + 256]);
  float sq = x0 * x0 + x1 * x1;
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
  }
  __shared__ float warp_sq[8];
  __shared__ c10::BFloat16 smem[kHidden];
  if (lane == 0) {
    warp_sq[warp] = sq;
  }
  __syncthreads();
  float sum_sq = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    sum_sq += warp_sq[w];
  }
  const float inv = rsqrtf(sum_sq * (1.0f / 512.0f) + eps);
  smem[tid] = w5l_to_bf16(x0 * inv * w5l_to_f32(nw[tid]));
  smem[tid + 256] = w5l_to_bf16(x1 * inv * w5l_to_f32(nw[tid + 256]));
  __syncthreads();

  if (tid < 32) {
    const int64_t pos = static_cast<int64_t>(positions[row]);
    if (pos >= 0 && pos < table_rows) {
      const float* tbl = rope_table + pos * kRotary;
      const int32_t c0 = kStart + tid * 2;
      const float rx = w5l_to_f32(smem[c0]);
      const float ry = w5l_to_f32(smem[c0 + 1]);
      const float cv = tbl[tid];
      const float sv = tbl[32 + tid];
      smem[c0] = w5l_to_bf16(rx * cv - ry * sv);
      smem[c0 + 1] = w5l_to_bf16(ry * cv + rx * sv);
    }
  }
  __syncthreads();

  c10::BFloat16* dst_base =
      (layer == 0) ? cache0 : ((layer == 1) ? cache1 : cache2);
  c10::BFloat16* dst = dst_base + slot * kHidden;
  if (do_qdq) {
    dst[tid] = v13_qdq_group32(w5l_to_f32(smem[tid]));
    dst[tid + 256] = v13_qdq_group32(w5l_to_f32(smem[tid + 256]));
  } else {
    dst[tid] = smem[tid];
    dst[tid + 256] = smem[tid + 256];
  }
}

void v13_w6s_draft_kv_norm_rope_qdq_scatter_3L(
    const torch::Tensor& kv_all,
    const torch::Tensor& norm_weights_3l,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    const torch::Tensor& slots,
    const torch::Tensor& cache0,
    const torch::Tensor& cache1,
    const torch::Tensor& cache2,
    double epsilon,
    bool do_qdq) {
  CHECK_EQ(kv_all.dim(), 2);
  CHECK_EQ(kv_all.size(1), 1536);
  CHECK_EQ(kv_all.scalar_type(), torch::kBFloat16);
  CHECK_EQ(norm_weights_3l.sizes(), torch::IntArrayRef({3, 512}));
  CHECK_EQ(norm_weights_3l.scalar_type(), torch::kBFloat16);
  CHECK_EQ(rope_table.dim(), 2);
  CHECK_EQ(rope_table.size(1), 64);
  CHECK_EQ(rope_table.scalar_type(), torch::kFloat32);
  const int64_t rows = kv_all.size(0);
  if (rows <= 0) return;
  CHECK_EQ(positions.numel(), rows);
  CHECK_EQ(slots.numel(), rows);
  torch::DeviceGuard guard(kv_all.device());
  const torch::Tensor kv_c = kv_all.contiguous();
  const torch::Tensor nw_c = norm_weights_3l.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const torch::Tensor tbl_c = rope_table.contiguous();
  const torch::Tensor sl_c = slots.contiguous();
  const auto stream = current_musa_stream(kv_c.device());
  const dim3 grid(static_cast<uint32_t>(3 * rows));
  const int64_t ts0 = cache0.numel() / 512;
  const int64_t ts1 = cache1.numel() / 512;
  const int64_t ts2 = cache2.numel() / 512;
  const int64_t tr = tbl_c.size(0);
  const float eps_f = static_cast<float>(epsilon);
  const int32_t qdq_i = do_qdq ? 1 : 0;
  auto launch = [&](auto pos_tag, auto slot_tag) {
    using PosT = decltype(pos_tag);
    using SlotT = decltype(slot_tag);
    w6s_draft_kv_norm_rope_qdq_scatter_3l_kernel<PosT, SlotT>
        <<<grid, 256, 0, stream>>>(
            kv_c.data_ptr<c10::BFloat16>(),
            nw_c.data_ptr<c10::BFloat16>(),
            pos_c.data_ptr<PosT>(),
            tbl_c.data_ptr<float>(),
            sl_c.data_ptr<SlotT>(),
            cache0.data_ptr<c10::BFloat16>(),
            cache1.data_ptr<c10::BFloat16>(),
            cache2.data_ptr<c10::BFloat16>(),
            static_cast<int32_t>(rows),
            ts0, ts1, ts2, tr, eps_f, qdq_i);
  };
  const bool pos_i32 = (pos_c.scalar_type() == torch::kInt32);
  const bool slot_i32 = (sl_c.scalar_type() == torch::kInt32);
  if (pos_i32 && slot_i32) launch(int32_t{}, int32_t{});
  else if (pos_i32 && !slot_i32) launch(int32_t{}, int64_t{});
  else if (!pos_i32 && slot_i32) launch(int64_t{}, int32_t{});
  else launch(int64_t{}, int64_t{});
  check_musa_kernel_launch("v13_w6s_draft_kv_norm_rope_qdq_scatter_3L");
}

// =============================================================================
// Wave 6T-3: Single-kernel wctx pre-graph staging (replaces 5 tiny ATen launches!)
// Grid = bucket_rows, Block = 256. Copies src_cap[r, col_offset..col_offset+loc_k],
// copies src_pos[r] / src_slots[r] for r < rows, and writes pos=0 / slot=-1 for r >= rows!
// =============================================================================
template <typename PosT, typename SlotT>
__global__ void w6t_wctx_stage_inputs_kernel(
    const c10::BFloat16* __restrict__ src_cap,
    int64_t src_cap_stride,
    const PosT* __restrict__ src_pos,
    const SlotT* __restrict__ src_slots,
    c10::BFloat16* __restrict__ dst_cap,
    PosT* __restrict__ dst_pos,
    SlotT* __restrict__ dst_slots,
    int32_t rows,
    int32_t loc_k_vec8,
    int64_t col_offset) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (r < rows) {
    if (tid == 0) {
      dst_pos[r] = src_pos[r];
      dst_slots[r] = src_slots[r];
    }
    const uint4* srow = reinterpret_cast<const uint4*>(
        src_cap + static_cast<size_t>(r) * src_cap_stride + col_offset);
    uint4* drow = reinterpret_cast<uint4*>(
        dst_cap + static_cast<size_t>(r) * (static_cast<size_t>(loc_k_vec8) * 8));
    for (int32_t c = tid; c < loc_k_vec8; c += blockDim.x) {
      drow[c] = srow[c];
    }
  } else {
    if (tid == 0) {
      dst_pos[r] = static_cast<PosT>(0);
      dst_slots[r] = static_cast<SlotT>(-1);
    }
  }
}

void v13_w6t_wctx_stage_inputs(
    const torch::Tensor& src_cap,
    const torch::Tensor& src_pos,
    const torch::Tensor& src_slots,
    torch::Tensor& dst_cap,
    torch::Tensor& dst_pos,
    torch::Tensor& dst_slots,
    int64_t col_offset) {
  const int64_t rows = src_cap.size(0);
  const int64_t bucket_rows = dst_cap.size(0);
  const int64_t loc_k = dst_cap.size(1);
  CHECK_LE(rows, bucket_rows);
  CHECK_EQ(loc_k % 8, 0);
  CHECK_EQ(col_offset % 8, 0);
  CHECK(src_cap.is_contiguous() && dst_cap.is_contiguous());
  CHECK(src_pos.is_contiguous() && dst_pos.is_contiguous());
  CHECK(src_slots.is_contiguous() && dst_slots.is_contiguous());
  torch::DeviceGuard guard(dst_cap.device());
  const auto stream = current_musa_stream(dst_cap.device());
  const dim3 grid(static_cast<uint32_t>(bucket_rows));
  const int64_t src_stride = src_cap.size(1);
  const int32_t loc_k_v8 = static_cast<int32_t>(loc_k / 8);
  const bool pos_i32 = (src_pos.scalar_type() == torch::kInt32);
  const bool sl_i32 = (src_slots.scalar_type() == torch::kInt32);
  auto launch = [&](auto pos_tag, auto slot_tag) {
    using PosT = decltype(pos_tag);
    using SlotT = decltype(slot_tag);
    w6t_wctx_stage_inputs_kernel<PosT, SlotT><<<grid, 256, 0, stream>>>(
        src_cap.data_ptr<c10::BFloat16>(),
        src_stride,
        src_pos.data_ptr<PosT>(),
        src_slots.data_ptr<SlotT>(),
        dst_cap.data_ptr<c10::BFloat16>(),
        dst_pos.data_ptr<PosT>(),
        dst_slots.data_ptr<SlotT>(),
        static_cast<int32_t>(rows),
        loc_k_v8,
        col_offset);
  };
  if (pos_i32 && sl_i32) launch(int32_t{}, int32_t{});
  else if (pos_i32 && !sl_i32) launch(int32_t{}, int64_t{});
  else if (!pos_i32 && sl_i32) launch(int64_t{}, int32_t{});
  else launch(int64_t{}, int64_t{});
  check_musa_kernel_launch("v13_w6t_wctx_stage_inputs");
}


// ============================================================================
// W8O_DSPARK_TOP2_IMPL: Unified q=8 Hybrid 2-Branch Speculative Tree Kernels
// ============================================================================
namespace {

__device__ __forceinline__ bool w8o_better(float v_a, int32_t i_a, float v_b, int32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__device__ __forceinline__ void w8o_insert_top2(
    float v, int32_t i, float& v1, int32_t& i1, float& v2, int32_t& i2) {
  if (i == i1) {
    if (v > v1) v1 = v;
    return;
  }
  if (w8o_better(v, i, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = v;
    i1 = i;
  } else if (i != i2 && w8o_better(v, i, v2, i2)) {
    v2 = v;
    i2 = i;
  }
}

template <typename LogitType>
__global__ void w8o_dspark_add_top2_pack_kernel(
    const LogitType* __restrict__ local_base_logits,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ packed_out,
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;

  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        w8o_insert_top2(t0, g0, v1, i1, v2, i2);
        w8o_insert_top2(t1, g0 + 1, v1, i1, v2, i2);
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  if (lane == 0) {
    s_v1[warp] = v1; s_i1[warp] = i1;
    s_v2[warp] = v2; s_i2[warp] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[w], s_i1[w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[w], s_i2[w], bv1, bi1, bv2, bi2);
    }
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

// W8R_FAST_TOP2_SPLIT_AND_MARGIN
template <typename LogitType>
__global__ void w8r_dspark_add_top2_split_kernel(
    const LogitType* __restrict__ local_base_logits,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ part_packed,  // [B, splits, 4]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t splits,
    bool fp32_logits) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  const int32_t b = static_cast<int32_t>(blockIdx.x) / splits;
  const int32_t sp = static_cast<int32_t>(blockIdx.x) - b * splits;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + static_cast<int64_t>(b) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + static_cast<int64_t>(b) * v_local;

  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const int64_t chunk = (vec_v + splits - 1) / splits;
    const int64_t c0 = static_cast<int64_t>(sp) * chunk;
    const int64_t c1 = (c0 + chunk < vec_v) ? (c0 + chunk) : vec_v;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c0 + tid; c < c1; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        w8o_insert_top2(t0, g0, v1, i1, v2, i2);
        w8o_insert_top2(t1, g0 + 1, v1, i1, v2, i2);
      }
    }
    if (sp == splits - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
        const float bv = w5l_to_f32(bs_row[v]);
        const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
        w8o_insert_top2(tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
      }
    }
  } else {
    const int64_t chunk = (v_local + splits - 1) / splits;
    const int64_t v0 = static_cast<int64_t>(sp) * chunk;
    const int64_t v1_lim = (v0 + chunk < v_local) ? (v0 + chunk) : v_local;
    for (int64_t v = v0 + tid; v < v1_lim; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  if (lane == 0) {
    s_v1[warp] = v1; s_i1[warp] = i1;
    s_v2[warp] = v2; s_i2[warp] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[w], s_i1[w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[w], s_i2[w], bv1, bi1, bv2, bi2);
    }
    int32_t* dst = part_packed + (b * splits + sp) * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

__global__ void w8r_dspark_top2_split_reduce_kernel(
    const int32_t* __restrict__ part_packed,  // [B, splits, 4]
    int32_t* __restrict__ packed_out,         // [B, 4]
    int32_t splits) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int32_t sp = 0; sp < splits; ++sp) {
    const int32_t* p = part_packed + (b * splits + sp) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  int32_t* dst = packed_out + b * 4;
  dst[0] = __float_as_int(bv1);
  dst[1] = bi1;
  dst[2] = __float_as_int(bv2);
  dst[3] = bi2;
}

// W8T_REDUCE_TOP2_D0_D1_AND_SEL_ARGMAX
__global__ void w8o_dspark_reduce_tp_top2_packed_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt,
    int64_t* __restrict__ tokens_out,
    float* __restrict__ margin0_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float low_conf_margin) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  prev_alt[b] = static_cast<int64_t>(bi2);
  tokens_out[b * out_cols + 0] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 5] = static_cast<int64_t>(bi2);
  const float margin = bv1 - bv2;
  if (margin0_out != nullptr) margin0_out[b] = margin;
  if (out_cols >= 8) {
    tokens_out[b * out_cols + 7] = (margin < low_conf_margin) ? int64_t{1} : int64_t{0};
  }
}

// W10E_TREE2L_KERNELS
__global__ void w10e_dspark_reduce_tp_top2_leaf1_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ tokens_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float t1_margin) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 1] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 6] = static_cast<int64_t>(bi2);  // b1_d1 (exact parent=a0!)
  const float margin1 = bv1 - bv2;
  if (out_cols >= 8 && margin1 < t1_margin) {
    tokens_out[b * out_cols + 7] |= int64_t{1};
  }
}

__global__ void w8t_dspark_reduce_tp_top2_depth1_kernel(
    const int32_t* __restrict__ gathered,
    const float* __restrict__ margin0_in,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt_inout,
    int32_t* __restrict__ best_depth_out,
    int64_t* __restrict__ tokens_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float low_conf_margin,
    float d1_margin_bias) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 1] = static_cast<int64_t>(bi1);
  // W8U1_STRICT_D0_PROTECT_D1: NEVER steal Depth-0 when root a0 is uncertain (m0 < d0_switch_thresh)!
  // d1_margin_bias acts as d0_switch_thresh (e.g. 2.5): only branch at Depth-1 when m0 >= d0_switch_thresh && m1 < m0!
  const float m0 = margin0_in[b];
  const float m1 = bv1 - bv2;
  const bool pick_d1 = (m0 >= d1_margin_bias) && (m1 < m0);
  const float eff_m = pick_d1 ? m1 : m0;
  const int64_t low_conf = (eff_m < low_conf_margin) ? int64_t{1} : int64_t{0};
  const int32_t depth = pick_d1 ? 1 : 0;
  best_depth_out[b] = depth;
  if (pick_d1) {
    prev_alt_inout[b] = static_cast<int64_t>(bi2);
    tokens_out[b * out_cols + 5] = static_cast<int64_t>(bi2);
  }
  if (out_cols >= 8) {
    // bit 0 = low_conf (for q=6), bit 1 = chosen_depth (0 or 1, for both q=6 & q=8)
    tokens_out[b * out_cols + 7] = low_conf | (static_cast<int64_t>(depth) << 1);
  }
}

// W9R_TREE3B_REDUCE_D1_KERNEL: keeps Depth-0 b0 in col 5 untouched, writes a1 -> col 1, c0 -> col 7!
__global__ void w9r_dspark_reduce_tp_top2_depth1_3b_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt_d1,
    int64_t* __restrict__ tokens_out,
    int64_t world,
    int64_t B,
    int64_t out_cols) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  prev_alt_d1[b] = static_cast<int64_t>(bi2);
  tokens_out[b * out_cols + 1] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 7] = static_cast<int64_t>(bi2);
  if (out_cols >= 10) {
    tokens_out[b * out_cols + 9] = int64_t{0};
  }
}

// Wave 9J: 8/16-way Split-V for Draft Branch-B continuation (B=2 -> 32 blocks instead of 2!)
template <typename LogitType>
__global__ void w9j_dspark_add_argmax_sel_splitv_p1_kernel(
    const LogitType* __restrict__ local_logits_3d,
    const int32_t* __restrict__ best_depth,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ part_out,
    int64_t q_stride,
    int64_t v_local,
    int64_t vocab_offset,
    int32_t split_v,
    bool fp32_logits) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t k_sel = 1 + static_cast<int64_t>(best_depth[b] != 0 ? 1 : 0);
  const LogitType* bl_row = local_logits_3d + (b * q_stride + k_sel) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  const int64_t vec_v = v_local >> 3;
  const int64_t v_chunk = (vec_v + split_v - 1) / split_v;
  const int64_t c0 = static_cast<int64_t>(sp) * v_chunk;
  const int64_t c1 = min(vec_v, c0 + v_chunk);

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  auto upd = [&](float val, int32_t idx) {
    if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
  };
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c0 + tid; c < c1; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv4 = bs_v[c];
      const uint32_t la[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t ba[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((la[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(la[p] & 0xffff0000u);
        const float b0 = __uint_as_float((ba[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(ba[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        upd(t0, g0);
        upd(t1, g0 + 1);
      }
    }
    if (sp == split_v - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
        const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v])));
        upd(tot, static_cast<int32_t>(vocab_offset + v));
      }
    }
  } else {
    const int64_t s0 = c0 << 3;
    const int64_t s1 = (sp == split_v - 1) ? v_local : (c1 << 3);
    for (int64_t v = s0 + tid; v < s1; v += blockDim.x) {
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    upd(ov, oi);
  }
  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_v[0]; int32_t fi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
    }
    const int64_t po = (b * split_v + sp) * 2;
    part_out[po + 0] = __float_as_int(fv);
    part_out[po + 1] = fi;
  }
}

__global__ void w9j_dspark_add_argmax_sel_splitv_p2_kernel(
    const int32_t* __restrict__ part_out,
    int32_t* __restrict__ packed_out,
    int32_t split_v) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  if (lane < split_v) {
    const int64_t po = (b * split_v + lane) * 2;
    bv = __int_as_float(part_out[po + 0]);
    bi = part_out[po + 1];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) {
    packed_out[b * 4 + 0] = __float_as_int(bv);
    packed_out[b * 4 + 1] = bi;
    packed_out[b * 4 + 2] = 0;
    packed_out[b * 4 + 3] = 0;
  }
}

template <typename LogitType>
__global__ void w8t_dspark_add_argmax_sel_kernel(
    const LogitType* __restrict__ local_logits_3d,  // [B, Q, v_local]
    const int32_t* __restrict__ best_depth,         // [B] (0 -> k=1, 1 -> k=2)
    const c10::BFloat16* __restrict__ bias_bf16,    // [B, v_local]
    int32_t* __restrict__ packed_out,               // [B, 4]
    int64_t q_stride,
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t k_sel = 1 + static_cast<int64_t>(best_depth[b] != 0 ? 1 : 0);
  const LogitType* bl_row = local_logits_3d + (b * q_stride + k_sel) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  auto upd = [&](float val, int32_t idx) {
    if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
  };
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv4 = bs_v[c];
      const uint32_t la[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t ba[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((la[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(la[p] & 0xffff0000u);
        const float b0 = __uint_as_float((ba[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(ba[p] & 0xffff0000u);
        const float t0 = fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 = fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        upd(t0, g0);
        upd(t1, g0 + 1);
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float tot = fp32_logits ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                                    : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
    upd(ov, oi);
  }
  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = -INFINITY;
    int32_t fi = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
    }
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(fv);
    dst[1] = fi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

template <typename PosT>
__global__ void w8r_assemble_tree_step_kernel(
    const int64_t* __restrict__ dspark_in,   // [B, dsp_cols] (7 or 8)
    const int64_t* __restrict__ suf_in,      // [B, suf_cols] or nullptr
    const int32_t* __restrict__ suf_mode,    // [B] (0=dspark, 1=hybrid_tree, 2=linear_suf) or nullptr
    int64_t* __restrict__ out_draft,         // [B, K] (K=5 or 7)
    PosT* __restrict__ positions_inout,      // [axes, B * Q]
    int64_t B,
    int64_t dsp_cols,
    int64_t suf_cols,
    int64_t K,
    int64_t Q,
    int64_t pos_axes,
    bool always_tree_dspark,
    int32_t is_tree_2l = 0) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || r >= B) return;
  const int64_t* ds = dspark_in + r * dsp_cols;
  int64_t* od = out_draft + r * K;
  const int32_t mode = (suf_mode != nullptr) ? suf_mode[r] : 0;
  const int64_t b_draft = K - 2;  // 3 for K=5, 5 for K=7, 7 for K=9
  const int64_t b_slot = Q - 2;   // 4 for Q=6, 6 for Q=8, 8 for Q=10
  // W9R_ASSEMBLE_TREE3B_Q10
  int32_t tree_depth = -1;  // -1=linear, 0=Depth-0 (or Tree-2L), 1=Depth-1, 2=Q=10 3-Branch
  const bool is_w10a_q10 = (is_tree_2l == 0 && K == 9 && Q == 10 && dsp_cols >= 12);
  const bool is_3b = (is_tree_2l == 0 && !is_w10a_q10 && K == 9 && Q == 10 && dsp_cols >= 10);
  const int64_t flags = (!is_3b && dsp_cols >= 8) ? ds[7] : int64_t{1};
  const bool low_conf = ((flags & 1) != 0);
  const int32_t dsp_depth = ((flags & 2) != 0) ? 1 : 0;

  // Wave 3.5: Pair-Aligned Wide Multi-Branch Tree (Q=12/K=11 or Q=16/K=15)!
  if ((K == 11 && Q == 12 && dsp_cols == 11) || (K == 15 && Q == 16 && dsp_cols == 15)) {
    if (mode == 2 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < K; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        od[t] = (v >= 0) ? v : ds[t < 5 ? t : 0];
      }
      return;
    }
    for (int64_t t = 0; t < K; ++t) od[t] = ds[t];
    if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < 5 && t < suf_cols; ++t) {
        if (sf[t] >= 0) od[t] = sf[t];
      }
      if (od[0] != ds[0]) {
        od[5] = ds[0]; od[6] = ds[1];
      } else if (od[1] != ds[1]) {
        const int64_t d1_off = (Q == 12) ? 9 : 11;
        od[d1_off] = ds[1]; od[d1_off + 1] = ds[2];
      }
    }
    const int64_t axis_stride = B * Q;
    const int64_t d1_start_slot = (Q == 12) ? 10 : 12;
    for (int64_t ax = 0; ax < pos_axes; ++ax) {
      PosT* pa = positions_inout + ax * axis_stride + r * Q;
      const PosT base = pa[0];
      for (int64_t s = 6; s < Q; s += 2) {
        const int64_t bd = (s >= d1_start_slot) ? 1 : 0;
        pa[s] = base + static_cast<PosT>(1 + bd);
        pa[s + 1] = base + static_cast<PosT>(2 + bd);
      }
    }
    return;
  }
  if (is_tree_2l != 0) {
    if (mode == 2 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < K; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        const int64_t fb = (t < 5) ? ds[t] : ((dsp_cols >= 10 && t < 7) ? ds[8 + (t - 5)] : ds[0]);
        od[t] = (v >= 0) ? v : fb;
      }
      tree_depth = -1;
    } else if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < b_draft; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        const int64_t fb = (t < 5) ? ds[t] : ((dsp_cols >= 10 && t < 7) ? ds[8 + (t - 5)] : ds[0]);
        od[t] = (v >= 0) ? v : fb;
      }
      // Exact-conditioned Tree-2L rescue leaves for partial-suffix row:
      // slot b_draft (parent=root): DSpark a0 if suffix diverged at d=0, else b0
      // slot b_draft+1 (parent=od[0]): DSpark a1 if suffix matched a0 & diverged at d=1, else b1_d1 (or a1)
      od[b_draft] = (od[0] != ds[0]) ? ds[0] : ds[5];
      od[b_draft + 1] = (od[0] == ds[0]) ? ((od[1] != ds[1]) ? ds[1] : ds[6]) : ds[1];
      tree_depth = 0;
    } else if (K == 9 && Q == 10 && dsp_cols >= 10) {
      // Q=10 zero-tradeoff Tree-2L: ALL 7 chain tokens [a0..a6] + BOTH exact leaves [b0, b1_d1]!
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      od[5] = ds[8];
      od[6] = ds[9];
      od[7] = ds[5];
      od[8] = ds[6];
      tree_depth = 0;
    } else if (K == 7 && Q == 8 && dsp_cols >= 8) {
      if (always_tree_dspark || low_conf || dsp_cols < 10) {
        for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
        od[5] = ds[5];  // b0 (parent=root)
        od[6] = ds[6];  // b1_d1 (parent=a0)
        tree_depth = 0;
      } else {
        for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
        od[5] = ds[8];  // a5
        od[6] = ds[9];  // a6
        tree_depth = -1;
      }
    } else {
      // K == 5, Q == 6
      if (always_tree_dspark || low_conf) {
        od[0] = ds[0]; od[1] = ds[1]; od[2] = ds[2];
        od[3] = ds[5];  // b0 (parent=root)
        od[4] = ds[6];  // b1_d1 (parent=a0)
        tree_depth = 0;
      } else {
        for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
        tree_depth = -1;
      }
    }
    if (tree_depth >= 0) {
      const int64_t axis_stride = B * Q;
      for (int64_t ax = 0; ax < pos_axes; ++ax) {
        PosT* pa = positions_inout + ax * axis_stride + r * Q;
        const PosT base = pa[0];
        pa[b_slot] = base + static_cast<PosT>(1);
        pa[b_slot + 1] = base + static_cast<PosT>(2);
      }
    }
    return;
  }

  if (mode == 2 && suf_in != nullptr) {
    const int64_t* sf = suf_in + r * suf_cols;
    for (int64_t t = 0; t < K; ++t) {
      const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
      const int64_t fb = (is_w10a_q10 && t >= 5) ? ds[8 + (t - 5)] : ds[t < 5 ? t : 0];
      od[t] = (v >= 0) ? v : fb;
    }
    tree_depth = -1;
  } else if (is_w10a_q10) {
    if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < 7; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        od[t] = (v >= 0) ? v : ((t < 5) ? ds[t] : ds[8 + (t - 5)]);
      }
      if (od[0] != ds[0]) {
        od[7] = ds[0]; od[8] = ds[1]; tree_depth = 0;
      } else if (od[1] != ds[1]) {
        od[7] = ds[1]; od[8] = ds[2]; tree_depth = 1;
      } else {
        od[7] = ds[5]; od[8] = ds[6]; tree_depth = dsp_depth;
      }
    } else if ((flags & 4) != 0) {
      // Ultra-high-conf linear K=9 [a0..a4, a5, a6, a7, a8] (up to 10 tokens/step!)
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      for (int64_t t = 0; t < 4; ++t) od[5 + t] = ds[8 + t];
      tree_depth = -1;
    } else {
      // Zero-tradeoff Tree+Ext [a0..a4, a5, a6, b0, b1] (up to 8 main + full Depth-0/1 rescue!)
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      od[5] = ds[8];
      od[6] = ds[9];
      od[7] = ds[5];
      od[8] = ds[6];
      tree_depth = dsp_depth;
    }
  } else if (K == 9 && Q == 10 && dsp_cols == 8) {
    // Wave 10B: Zero-Pass-2-Draft Q=10 upgrade when >=1 row has a long own-context suffix hit!
    if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < 7; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        od[t] = (v >= 0) ? v : ds[t < 5 ? t : 4];
      }
      if (od[0] != ds[0]) {
        od[7] = ds[0]; od[8] = ds[1]; tree_depth = 0;
      } else if (od[1] != ds[1]) {
        od[7] = ds[1]; od[8] = ds[2]; tree_depth = 1;
      } else {
        od[7] = ds[5]; od[8] = ds[6]; tree_depth = dsp_depth;
      }
    } else {
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      od[5] = ds[4];
      od[6] = ds[4];
      od[7] = ds[5];
      od[8] = ds[6];
      tree_depth = dsp_depth;
    }
  } else if (is_3b) {
    if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < 5; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        od[t] = (v >= 0) ? v : ds[t];
      }
      if (od[0] != ds[0]) {
        // Suffix root differs from DSpark a0 -> Depth-0 rescue [a0, a1], keep [c0, c1]
        od[5] = ds[0];
        od[6] = ds[1];
        od[7] = ds[7];
        od[8] = ds[8];
      } else if (od[1] != ds[1]) {
        // Suffix matches a0, diverges at a1 -> keep Depth-0 [b0, b1], Depth-1 rescue [a1, a2]
        od[5] = ds[5];
        od[6] = ds[6];
        od[7] = ds[1];
        od[8] = ds[2];
      } else {
        od[5] = ds[5];
        od[6] = ds[6];
        od[7] = ds[7];
        od[8] = ds[8];
      }
    } else {
      for (int64_t t = 0; t < 9; ++t) od[t] = ds[t];
    }
    tree_depth = 2;
  } else if (mode == 1 && suf_in != nullptr) {
    // Hybrid Suffix + Adaptive Depth-0/Depth-1 DSpark Rescue Tree!
    const int64_t* sf = suf_in + r * suf_cols;
    for (int64_t t = 0; t < b_draft; ++t) {
      const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
      od[t] = (v >= 0) ? v : ds[t];
    }
    if (od[0] != ds[0]) {
      od[b_draft] = ds[0];
      od[b_draft + 1] = ds[1];
      tree_depth = 0;
    } else if (od[1] != ds[1]) {
      od[b_draft] = ds[1];
      od[b_draft + 1] = ds[2];
      tree_depth = 1;
    } else {
      od[b_draft] = ds[5];
      od[b_draft + 1] = ds[6];
      tree_depth = dsp_depth;
    }
  } else {
    if (K == 7 && dsp_cols >= 10 && ((flags & 4) != 0)) {
      // Wave 9Y: Per-request high-confidence linear K=7 [a0..a4, a5, a6]!
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      od[5] = ds[8];
      od[6] = ds[9];
      tree_depth = -1;
    } else if (K == 7) {
      for (int64_t t = 0; t < 7; ++t) od[t] = ds[t];
      tree_depth = dsp_depth;
    } else if (always_tree_dspark || low_conf) {
      od[0] = ds[0];
      od[1] = ds[1];
      od[2] = ds[2];
      od[3] = ds[5];
      od[4] = ds[6];
      tree_depth = dsp_depth;
    } else {
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      tree_depth = -1;
    }
  }
  if (tree_depth == 2) {
    const int64_t axis_stride = B * Q;
    for (int64_t ax = 0; ax < pos_axes; ++ax) {
      PosT* pa = positions_inout + ax * axis_stride + r * Q;
      const PosT base = pa[0];
      pa[6] = base + static_cast<PosT>(1);
      pa[7] = base + static_cast<PosT>(2);
      pa[8] = base + static_cast<PosT>(2);
      pa[9] = base + static_cast<PosT>(3);
    }
  } else if (tree_depth >= 0) {
    const int64_t axis_stride = B * Q;
    for (int64_t ax = 0; ax < pos_axes; ++ax) {
      PosT* pa = positions_inout + ax * axis_stride + r * Q;
      const PosT base = pa[0];
      pa[b_slot] = base + static_cast<PosT>(1 + tree_depth);
      pa[b_slot + 1] = base + static_cast<PosT>(2 + tree_depth);
    }
  }
}

template <typename ScoreT, typename TableT, typename PosT>
__global__ void __launch_bounds__(128) w8o_tree_2b_fix_idx_scores_kernel(
    const c10::BFloat16* __restrict__ local_q,
    const c10::BFloat16* __restrict__ index_cache,
    const TableT* __restrict__ req_index_tables,
    const c10::BFloat16* __restrict__ local_w,
    const PosT* __restrict__ positions_all,
    ScoreT* __restrict__ local_scores,
    int64_t tok0,
    int64_t per_req_q,
    int64_t ratio,
    int64_t committed,
    int64_t block_size,
    int64_t num_blocks,
    int64_t tbl_cols,
    int64_t table_req_base,
    int64_t tbl_rows,
    int32_t is_tree_2l = 0) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t gtok = tok0 + t;
  const int64_t req = gtok / per_req_q;
  const int64_t q = gtok - req * per_req_q;
  // W9R_FIX_IDX_SCORES_TREE3B + Wave 3.5 Wide Tree (Q=12/16)
  if (per_req_q != 6 && per_req_q != 8 && per_req_q != 10 && per_req_q != 12 && per_req_q != 16) return;
  const int64_t q_base = req * per_req_q;
  const int64_t start = static_cast<int64_t>(positions_all[q_base]);
  int64_t b_slot = per_req_q - 2;
  const int64_t pos_b = static_cast<int64_t>(positions_all[q_base + b_slot]);
  const bool is_wide_fix = ((per_req_q == 12 || per_req_q == 16) && pos_b == start + 2);
  int64_t branch_depth = -1;
  if (is_wide_fix) {
    if (q < 6) return;
    b_slot = q & ~int64_t{1};
    branch_depth = (per_req_q == 12) ? ((q >= 10) ? 1 : 0) : ((q >= 12) ? 1 : 0);
  } else {
    if (per_req_q == 12 || per_req_q == 16 || q < b_slot) return;
    branch_depth = (pos_b == start + 1) ? 0 : ((pos_b == start + 2) ? 1 : -1);
  }
  if (branch_depth < 0) return;

  int64_t bad_k[2] = {-1, -1};
  int64_t good_k[2] = {-1, -1};
  int32_t n_fix = 0;
  if (!is_wide_fix && is_tree_2l != 0 && branch_depth == 0) {
    if (ratio == 2) {
      const int64_t m = start >> 1;
      const int64_t g_off = b_slot >> 1;
      if ((start & 1) == 0) {
        if (q == b_slot) {
          bad_k[0] = m;
          good_k[0] = m + g_off;
          n_fix = 1;
        }
      } else {
        if (q == b_slot + 1) {
          bad_k[0] = m + 1;
          good_k[0] = m + g_off;
          n_fix = 1;
        }
      }
    } else if (ratio == 1) {
      if (q == b_slot) {
        bad_k[0] = start + 1;
        good_k[0] = start + b_slot;
        n_fix = 1;
      } else if (q == b_slot + 1) {
        bad_k[0] = start + 2;
        good_k[0] = start + b_slot + 1;
        n_fix = 1;
      }
    }
  } else if (ratio == 2) {
    const int64_t m = start >> 1;
    const int64_t g_off = b_slot >> 1;  // 2 for q=6, 3 for q=8
    if (branch_depth == 0) {
      if ((start & 1) == 0) {
        bad_k[0] = m;
        good_k[0] = m + g_off;
        n_fix = 1;
      } else if (q == b_slot + 1) {
        bad_k[0] = m + 1;
        good_k[0] = m + g_off;
        n_fix = 1;
      }
    } else {  // branch_depth == 1
      if ((start & 1) == 0) {
        if (q == b_slot + 1) {
          bad_k[0] = m + 1;
          good_k[0] = m + g_off;
          n_fix = 1;
        }
      } else {
        bad_k[0] = m + 1;
        good_k[0] = m + g_off;
        n_fix = 1;
      }
    }
  } else if (ratio == 1) {
    bad_k[0] = start + 1 + branch_depth;
    good_k[0] = start + b_slot;
    n_fix = 1;
    if (q == b_slot + 1) {
      bad_k[1] = start + 2 + branch_depth;
      good_k[1] = start + b_slot + 1;
      n_fix = 2;
    }
  }
  if (n_fix == 0) return;

  const int64_t tbl_row = req - table_req_base;
  if (tbl_row < 0 || tbl_row >= tbl_rows) return;
  const TableT* tbl = req_index_tables + tbl_row * tbl_cols;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_k[128];
  __shared__ float s_w[32];
  __shared__ float s_part[4];

  if (tid < 32) {
    s_w[tid] = static_cast<float>(local_w[t * 32 + tid]);
  }
  __syncthreads();

  for (int32_t f = 0; f < n_fix; ++f) {
    const int64_t bk = bad_k[f];
    const int64_t gk = good_k[f];
    if (bk < 0 || bk >= committed || gk < 0 || gk >= committed) continue;
    const int64_t blk_idx = gk / block_size;
    if (blk_idx < 0 || blk_idx >= tbl_cols) continue;
    const int64_t phys_blk = static_cast<int64_t>(tbl[blk_idx]);
    if (phys_blk < 0 || phys_blk >= num_blocks) continue;
    const int64_t k_slot = phys_blk * block_size + (gk % block_size);
    s_k[tid] = static_cast<float>(index_cache[k_slot * 128 + tid]);
    __syncthreads();

    float warp_sum = 0.0f;
    for (int32_t dh = 0; dh < 8; ++dh) {
      const int32_t h = warp * 8 + dh;
      const c10::BFloat16* q_ptr = local_q + (t * 32 + h) * 128;
      float dot = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const int32_t d = lane + k * 32;
        dot = fmaf(static_cast<float>(q_ptr[d]), s_k[d], dot);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0 && dot > 0.0f) {
        warp_sum += w5v_bf16_round_f32(w5v_bf16_round_f32(dot) * s_w[h]);
      }
    }
    if (lane == 0) s_part[warp] = warp_sum;
    __syncthreads();
    if (tid == 0) {
      const float tot = w5v_bf16_round_f32(s_part[0] + s_part[1] + s_part[2] + s_part[3]);
      if constexpr (std::is_same_v<ScoreT, c10::BFloat16>) {
        local_scores[t * committed + bk] = static_cast<c10::BFloat16>(tot);
      } else {
        local_scores[t * committed + bk] = tot;
      }
    }
    __syncthreads();
  }
}

template <typename PosT>
__global__ void w8o_linear_scatter_starts_kernel(
    const PosT* __restrict__ positions,
    int64_t* __restrict__ out_starts,
    int64_t num_reqs,
    int64_t per_req_q) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = num_reqs * per_req_q;
  if (idx >= total) return;
  const int64_t req = idx / per_req_q;
  const int64_t q = idx - req * per_req_q;
  out_starts[idx] = static_cast<int64_t>(positions[req * per_req_q]) + q;
}


// Wave 9F: 1-Pass 60-CTA Fused DSpark Markov Top-2 Kernel (eliminates torch::embedding + torch::linear!)
template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) w9f_dspark_markov_shared_b_top2_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local]
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    int32_t* __restrict__ part_packed,                // [total_B, gridX, 4]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t total_B,
    bool fp32_logits) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;
  __shared__ float s_emb[kB][256];
  __shared__ float s_v1[kB][8], s_v2[kB][8];
  __shared__ int32_t s_i1[kB][8], s_i2[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float v1[kB], v2[kB];
  int32_t i1[kB], i2[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    v1[b] = -INFINITY; v2[b] = -INFINITY;
    i1[b] = 0x7fffffff; i2[b] = 0x7fffffff;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < b_rem) {
          const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
          const float blv = w5l_to_f32(local_base_logits[(b_base + b) * v_local + v]);
          const float total = fp32_logits
              ? (blv + bias_val)
              : w5l_to_f32(w5l_to_bf16(blv + bias_val));
          w8o_insert_top2(total, gidx, v1[b], i1[b], v2[b], i2[b]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_v1[b][warp] = v1[b]; s_i1[b][warp] = i1[b];
      s_v2[b][warp] = v2[b]; s_i2[b][warp] = i2[b];
    }
  }
  __syncthreads();

  if (warp < b_rem && lane == 0) {
    const int b = warp;
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[b][w], s_i1[b][w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[b][w], s_i2[b][w], bv1, bi1, bv2, bi2);
    }
    const int64_t out_off = (static_cast<int64_t>(b_base + b) * static_cast<int64_t>(gridDim.x) + static_cast<int64_t>(blockIdx.x)) * 4;
    part_packed[out_off + 0] = __float_as_int(bv1);
    part_packed[out_off + 1] = bi1;
    part_packed[out_off + 2] = __float_as_int(bv2);
    part_packed[out_off + 3] = bi2;
  }
}

__global__ void __launch_bounds__(64) w9f_dspark_markov_top2_reduce_kernel(
    const int32_t* __restrict__ part_packed,
    int32_t* __restrict__ packed_out,
    int32_t n_blocks) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t* base = part_packed + static_cast<int64_t>(b) * n_blocks * 4;
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  if (tid < n_blocks) {
    v1 = __int_as_float(base[tid * 4 + 0]);
    i1 = base[tid * 4 + 1];
    v2 = __int_as_float(base[tid * 4 + 2]);
    i2 = base[tid * 4 + 3];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  __shared__ float sv1[2], sv2[2];
  __shared__ int32_t si1[2], si2[2];
  if ((tid & 31) == 0) {
    const int w = tid >> 5;
    sv1[w] = v1; si1[w] = i1; sv2[w] = v2; si2[w] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = sv1[0], bv2 = sv2[0];
    int32_t bi1 = si1[0], bi2 = si2[0];
    w8o_insert_top2(sv1[1], si1[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(sv2[1], si2[1], bv1, bi1, bv2, bi2);
    int32_t* dst = packed_out + static_cast<int64_t>(b) * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

}  // namespace


__device__ __forceinline__ void mk_insert_top4(
    float val, int32_t idx,
    float v[4], int32_t id[4]) {
  if (idx == 0x7fffffff || val < v[3] || (val == v[3] && idx >= id[3])) return;
  for (int j = 0; j < 4; ++j) {
    if (id[j] == idx) return;
  }
  int pos = 3;
  while (pos > 0 && (val > v[pos - 1] || (val == v[pos - 1] && idx < id[pos - 1]))) {
    v[pos] = v[pos - 1];
    id[pos] = id[pos - 1];
    --pos;
  }
  v[pos] = val;
  id[pos] = idx;
}

template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) mk_dspark_markov_shared_b_top4_kernel(
    const LogitType* __restrict__ local_base_logits,
    const int64_t* __restrict__ prev_ids,
    const c10::BFloat16* __restrict__ m_embed,
    const c10::BFloat16* __restrict__ m_head,
    int32_t* __restrict__ part_packed,
    int64_t v_local,
    int64_t vocab_offset,
    int32_t total_B,
    bool fp32_logits) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;
  __shared__ float s_emb[kB][256];
  __shared__ float s_v[kB][8][4];
  __shared__ int32_t s_i[kB][8][4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float bv[kB][4];
  int32_t bi[kB][4];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      bv[b][k] = -INFINITY;
      bi[b][k] = 0x7fffffff;
    }
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw = reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);
    float dot[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }
    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < b_rem) {
          const float base_l = w5l_to_f32(local_base_logits[(b_base + b) * v_local + v]);
          const float tot = fp32_logits ? (base_l + dot[b])
                                        : w5l_to_f32(w5l_to_bf16(base_l + dot[b]));
          mk_insert_top4(tot, gidx, bv[b], bi[b]);
        }
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s_v[b][warp][k] = bv[b][k];
        s_i[b][warp][k] = bi[b][k];
      }
    }
  }
  __syncthreads();
  if (tid < b_rem) {
    const int b = tid;
    float fv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t fi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    for (int w = 0; w < 8; ++w) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mk_insert_top4(s_v[b][w][k], s_i[b][w][k], fv, fi);
      }
    }
    int32_t* dst = part_packed + ((b_base + b) * static_cast<int64_t>(gridDim.x) + blockIdx.x) * 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      dst[k * 2 + 0] = __float_as_int(fv[k]);
      dst[k * 2 + 1] = fi[k];
    }
  }
}

__global__ void mk_dspark_markov_top4_reduce_kernel(
    const int32_t* __restrict__ part_packed,
    int32_t* __restrict__ packed_out,
    int32_t gx) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0) return;
  float fv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t fi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  for (int32_t g = 0; g < gx; ++g) {
    const int32_t* p = part_packed + (b * gx + g) * 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      mk_insert_top4(__int_as_float(p[k * 2 + 0]), p[k * 2 + 1], fv, fi);
    }
  }
  int32_t* dst = packed_out + b * 8;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    dst[k * 2 + 0] = __float_as_int(fv[k]);
    dst[k * 2 + 1] = fi[k];
  }
}

__global__ void mk_dspark_reduce_tp_top4_packed_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ top4_out,
    int64_t world,
    int64_t B) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float fv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t fi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      mk_insert_top4(__int_as_float(p[k * 2 + 0]), p[k * 2 + 1], fv, fi);
    }
  }
  for (int k = 1; k < 4; ++k) {
    if (fi[k] == 0x7fffffff) fi[k] = fi[0];
  }
  int64_t* dst = top4_out + b * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    dst[k] = static_cast<int64_t>(fi[k]);
  }
}

void v13_mk_dspark_markov_local_pack_top4(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  torch::DeviceGuard guard(local_base_logits.device());
  const torch::Tensor bl = local_base_logits.is_contiguous() ? local_base_logits : local_base_logits.contiguous();
  const torch::Tensor pv = prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em = markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous() ? markov_head_shard : markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t v_local = bl.size(1);
  CHECK_GE(B, 1);
  CHECK_LE(B, 16);
  CHECK_EQ(em.size(1), 256);
  CHECK_EQ(hd.size(1), 256);
  const auto stream = current_musa_stream(bl.device());
  struct MkTop4Buf { torch::Tensor part; };
  static std::mutex s_mu4;
  static std::unordered_map<int32_t, MkTop4Buf> s_map4;
  const int32_t mps = v13_get_mp_count(bl.device());
  const int32_t gx = std::max<int32_t>(1, std::min<int32_t>(64, mps));
  const int64_t need_part = 16LL * std::max<int64_t>(64, gx) * 8LL;
  int32_t* part_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lk(s_mu4);
    auto& buf = s_map4[bl.device().index()];
    if (!buf.part.defined() || buf.part.numel() < need_part) {
      buf.part = torch::empty({need_part}, bl.options().dtype(torch::kInt32));
    }
    part_ptr = buf.part.data_ptr<int32_t>();
  }
  auto launch_t4 = [&](auto tag) {
    using LT = decltype(tag);
    const LT* bl_p = bl.data_ptr<LT>();
    if (B == 1) {
      mk_dspark_markov_shared_b_top4_kernel<LT, 1><<<dim3(gx, 1), 256, 0, stream>>>(
          bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    } else if (B <= 2) {
      mk_dspark_markov_shared_b_top4_kernel<LT, 2><<<dim3(gx, 1), 256, 0, stream>>>(
          bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    } else if (B <= 4) {
      mk_dspark_markov_shared_b_top4_kernel<LT, 4><<<dim3(gx, 1), 256, 0, stream>>>(
          bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    } else {
      const uint32_t gy = static_cast<uint32_t>((B + 7) / 8);
      mk_dspark_markov_shared_b_top4_kernel<LT, 8><<<dim3(gx, gy), 256, 0, stream>>>(
          bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
          part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
    }
  };
  if (bl.scalar_type() == torch::kBFloat16) launch_t4(c10::BFloat16{});
  else launch_t4(float{});
  mk_dspark_markov_top4_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      part_ptr, packed_out.data_ptr<int32_t>(), gx);
  check_musa_kernel_launch("v13_mk_dspark_markov_local_pack_top4");
}

void v13_mk_dspark_reduce_tp_top4_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& top4_out) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor g = gathered_packed.is_contiguous() ? gathered_packed : gathered_packed.contiguous();
  const int64_t world = g.size(0);
  const int64_t B = g.size(1);
  const auto stream = current_musa_stream(g.device());
  mk_dspark_reduce_tp_top4_packed_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      g.data_ptr<int32_t>(), top4_out.data_ptr<int64_t>(), world, B);
  check_musa_kernel_launch("v13_mk_dspark_reduce_tp_top4_packed");
}

void v13_w8o_dspark_markov_local_pack_top2(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  torch::DeviceGuard guard(local_base_logits.device());
  const torch::Tensor pv = prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em = markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous() ? markov_head_shard : markov_head_shard.contiguous();
  const int64_t B = local_base_logits.size(0);
  const int64_t v_local = local_base_logits.size(1);
  static const bool mk_fast_markov_i8_t2 = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_FAST_MARKOV_I8");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (mk_fast_markov_i8_t2 && B >= 1 && B <= 16 && v_local >= 1024 &&
      em.size(1) == 256 && hd.size(1) == 256 &&
      em.scalar_type() == torch::kBFloat16 && hd.scalar_type() == torch::kBFloat16 &&
      pv.scalar_type() == torch::kInt64) {
    const torch::Tensor bl_s =
        (local_base_logits.dim() == 2 && local_base_logits.stride(1) == 1)
            ? local_base_logits
            : local_base_logits.contiguous();
    const int64_t bl_stride = bl_s.stride(0);
    const auto stream_mk = current_musa_stream(bl_s.device());
    int32_t* part_ptr = nullptr;
    const auto mk_i8_pair = mk_get_markov_i8_cached(hd, &part_ptr);
    const int8_t* w_i8_ptr = mk_i8_pair.first;
    const float* w_sc_ptr = mk_i8_pair.second;
    const int32_t mps = v13_get_mp_count(bl_s.device());
    const int32_t gx = (B <= 8)
        ? std::max<int32_t>(1, std::min<int32_t>(64, mps))
        : std::max<int32_t>(1, std::min<int32_t>(64, mps / 2));
    auto launch_t2i = [&](auto tag) {
      using LT = decltype(tag);
      const LT* bl_p = bl_s.data_ptr<LT>();
      if (B == 1) {
        mk_dspark_markov_i8_top2_kernel<LT, 1><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else if (B <= 2) {
        mk_dspark_markov_i8_top2_kernel<LT, 2><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else if (B <= 4) {
        mk_dspark_markov_i8_top2_kernel<LT, 4><<<dim3(gx, 1), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      } else {
        const uint32_t gy = static_cast<uint32_t>((B + 7) / 8);
        mk_dspark_markov_i8_top2_kernel<LT, 8><<<dim3(gx, gy), 256, 0, stream_mk>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(),
            w_i8_ptr, w_sc_ptr, part_ptr, v_local, bl_stride, vocab_offset, static_cast<int32_t>(B));
      }
    };
    if (bl_s.scalar_type() == torch::kBFloat16) launch_t2i(c10::BFloat16{});
    else launch_t2i(float{});
    w9f_dspark_markov_top2_reduce_kernel<<<static_cast<uint32_t>(B), 64, 0, stream_mk>>>(
        part_ptr, packed_out.data_ptr<int32_t>(), gx);
    check_musa_kernel_launch("mk_dspark_markov_i8_top2");
    LOG_FIRST_N(INFO, 4) << "V41_MK_FAST_MARKOV_I8_TOP2_ACTIVE B=" << B
                         << " gx=" << gx << " stride=" << bl_stride;
    return;
  }
  const torch::Tensor bl = local_base_logits.is_contiguous() ? local_base_logits : local_base_logits.contiguous();
  static const bool w9f_fast_top2 = []() {
    const char* e = std::getenv("XLLM_DSV41_W9F_FAST_TOP2_MARKOV");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w9f_fast_top2 && B >= 1 && B <= 16 && v_local >= 1024 &&
      em.size(1) == 256 && hd.size(1) == 256 &&
      em.scalar_type() == torch::kBFloat16 && hd.scalar_type() == torch::kBFloat16 &&
      pv.scalar_type() == torch::kInt64) {
    const auto stream = current_musa_stream(bl.device());
    struct W9fTop2Buf { torch::Tensor part; };
    static std::mutex s_mu9;
    static std::unordered_map<int32_t, W9fTop2Buf> s_map9;
    const int32_t mps = v13_get_mp_count(bl.device());
    const int32_t gx = (B <= 8)
        ? std::max<int32_t>(1, std::min<int32_t>(64, mps))
        : std::max<int32_t>(1, std::min<int32_t>(64, mps / 2));
    const int64_t need_part = 16LL * std::max<int64_t>(64, gx) * 4LL;
    int32_t* part_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(s_mu9);
      auto& buf = s_map9[bl.device().index()];
      if (!buf.part.defined() || buf.part.numel() < need_part) {
        buf.part = torch::empty({need_part}, bl.options().dtype(torch::kInt32));
      }
      part_ptr = buf.part.data_ptr<int32_t>();
    }
    auto launch_t2 = [&](auto tag) {
      using LT = decltype(tag);
      const LT* bl_p = bl.data_ptr<LT>();
      if (B == 1) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 1><<<dim3(gx, 1), 256, 0, stream>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
      } else if (B <= 2) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 2><<<dim3(gx, 1), 256, 0, stream>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
      } else if (B <= 4) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 4><<<dim3(gx, 1), 256, 0, stream>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
      } else {
        const uint32_t gy = static_cast<uint32_t>((B + 7) / 8);
        w9f_dspark_markov_shared_b_top2_kernel<LT, 8><<<dim3(gx, gy), 256, 0, stream>>>(
            bl_p, pv.data_ptr<int64_t>(), em.data_ptr<c10::BFloat16>(), hd.data_ptr<c10::BFloat16>(),
            part_ptr, v_local, vocab_offset, static_cast<int32_t>(B), fp32_logits);
      }
    };
    if (bl.scalar_type() == torch::kBFloat16) launch_t2(c10::BFloat16{});
    else launch_t2(float{});
    w9f_dspark_markov_top2_reduce_kernel<<<static_cast<uint32_t>(B), 64, 0, stream>>>(
        part_ptr, packed_out.data_ptr<int32_t>(), gx);
    check_musa_kernel_launch("w9f_dspark_markov_shared_b_top2");
    return;
  }
  const torch::Tensor emb = torch::embedding(em, pv);
  const torch::Tensor bias_raw = torch::linear(emb, hd);
  const torch::Tensor bias = bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
  // W8R_TOP2_HOST_SPLIT
  const auto stream = current_musa_stream(bl.device());
  if (B <= 8 && v_local >= 4096) {
    const int32_t splits = (B <= 2) ? 16 : ((B <= 4) ? 8 : 4);
    struct W8rTop2Scratch { torch::Tensor part; };
    static std::mutex s_mu;
    static std::unordered_map<int32_t, W8rTop2Scratch> s_map;
    W8rTop2Scratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(s_mu);
      auto& sc = s_map[bl.device().index()];
      if (!sc.part.defined() || sc.part.numel() < B * splits * 4) {
        sc.part = torch::empty({16 * 16 * 4}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    const uint32_t grid = static_cast<uint32_t>(B * splits);
    if (bl.scalar_type() == torch::kBFloat16) {
      w8r_dspark_add_top2_split_kernel<c10::BFloat16><<<grid, 256, 0, stream>>>(
          bl.data_ptr<c10::BFloat16>(), bias.data_ptr<c10::BFloat16>(),
          sc_ptr->part.data_ptr<int32_t>(), v_local, vocab_offset, splits, fp32_logits);
    } else {
      w8r_dspark_add_top2_split_kernel<float><<<grid, 256, 0, stream>>>(
          bl.data_ptr<float>(), bias.data_ptr<c10::BFloat16>(),
          sc_ptr->part.data_ptr<int32_t>(), v_local, vocab_offset, splits, fp32_logits);
    }
    w8r_dspark_top2_split_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        sc_ptr->part.data_ptr<int32_t>(), packed_out.data_ptr<int32_t>(), splits);
    check_musa_kernel_launch("w8r_dspark_add_top2_split");
    return;
  }
  if (bl.scalar_type() == torch::kBFloat16) {
    w8o_dspark_add_top2_pack_kernel<c10::BFloat16><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        bl.data_ptr<c10::BFloat16>(), bias.data_ptr<c10::BFloat16>(),
        packed_out.data_ptr<int32_t>(), v_local, vocab_offset, fp32_logits);
  } else {
    w8o_dspark_add_top2_pack_kernel<float><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        bl.data_ptr<float>(), bias.data_ptr<c10::BFloat16>(),
        packed_out.data_ptr<int32_t>(), v_local, vocab_offset, fp32_logits);
  }
  check_musa_kernel_launch("w8o_dspark_add_top2_pack");
}

// W8T_HOST_WRAPPERS_D0_D1
void v13_w8o_dspark_reduce_tp_top2_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_out,
    torch::Tensor& tokens_out,
    float low_conf_margin,
    const std::optional<torch::Tensor>& margin0_out) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous() ? gathered_packed : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 7);
  float* m0_ptr = (margin0_out.has_value() && margin0_out->defined()) ? margin0_out->data_ptr<float>() : nullptr;
  const auto stream = current_musa_stream(gp.device());
  w8o_dspark_reduce_tp_top2_packed_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(),
      prev_main_out.data_ptr<int64_t>(),
      prev_alt_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      m0_ptr,
      world,
      B,
      out_cols,
      low_conf_margin);
  check_musa_kernel_launch("w8o_dspark_reduce_tp_top2_packed");
}

void v13_w10e_dspark_reduce_tp_top2_leaf1(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& tokens_out,
    float t1_margin) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous() ? gathered_packed : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 8);
  const auto stream = current_musa_stream(gp.device());
  w10e_dspark_reduce_tp_top2_leaf1_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(),
      prev_main_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      world, B, out_cols, t1_margin);
  check_musa_kernel_launch("w10e_dspark_reduce_tp_top2_leaf1");
}

void v13_w8t_dspark_reduce_tp_top2_depth1(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& margin0_in,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_inout,
    torch::Tensor& best_depth_out,
    torch::Tensor& tokens_out,
    float low_conf_margin,
    float d1_margin_bias) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous() ? gathered_packed : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 8);
  const auto stream = current_musa_stream(gp.device());
  w8t_dspark_reduce_tp_top2_depth1_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(),
      margin0_in.data_ptr<float>(),
      prev_main_out.data_ptr<int64_t>(),
      prev_alt_inout.data_ptr<int64_t>(),
      best_depth_out.data_ptr<int32_t>(),
      tokens_out.data_ptr<int64_t>(),
      world,
      B,
      out_cols,
      low_conf_margin,
      d1_margin_bias);
  check_musa_kernel_launch("w8t_dspark_reduce_tp_top2_depth1");
}

void v13_w9r_dspark_reduce_tp_top2_depth1_3b(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_d1_out,
    torch::Tensor& tokens_out) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous() ? gathered_packed : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 10);
  const auto stream = current_musa_stream(gp.device());
  w9r_dspark_reduce_tp_top2_depth1_3b_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(),
      prev_main_out.data_ptr<int64_t>(),
      prev_alt_d1_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      world,
      B,
      out_cols);
  check_musa_kernel_launch("w9r_dspark_reduce_tp_top2_depth1_3b");
}

void v13_w8t_dspark_markov_local_pack_argmax_sel(
    const torch::Tensor& local_logits_3d,
    const torch::Tensor& best_depth_in,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  torch::DeviceGuard guard(local_logits_3d.device());
  const torch::Tensor bl = local_logits_3d.is_contiguous() ? local_logits_3d : local_logits_3d.contiguous();
  const torch::Tensor pv = prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em = markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous() ? markov_head_shard : markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t q_stride = bl.size(1);
  const int64_t v_local = bl.size(2);
  const torch::Tensor emb = torch::embedding(em, pv);
  static const bool w9m_markov_sel_pad16 = []() {
    const char* e = std::getenv("XLLM_DSV41_W9M_MARKOV_PAD16");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  torch::Tensor bias_raw;
  if (w9m_markov_sel_pad16 && B > 0 && B < 16) {
    torch::Tensor emb_pad = torch::zeros({16, emb.size(1)}, emb.options());
    emb_pad.narrow(0, 0, B).copy_(emb);
    bias_raw = torch::linear(emb_pad, hd).narrow(0, 0, B);
  } else {
    bias_raw = torch::linear(emb, hd);
  }
  const torch::Tensor bias = bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
  // Wave 9J: 8/16-way Split-V for B<=8 (16..64 blocks -> -130us/step on Draft Branch-B!)
  const auto stream = current_musa_stream(bl.device());
  if (B <= 8 && v_local >= 4096) {
    const int32_t split_v = (B <= 2) ? 16 : 8;
    torch::Tensor part = torch::empty({B, split_v, 2}, packed_out.options().dtype(torch::kInt32));
    if (bl.scalar_type() == torch::kBFloat16) {
      w9j_dspark_add_argmax_sel_splitv_p1_kernel<c10::BFloat16><<<dim3(static_cast<uint32_t>(split_v), static_cast<uint32_t>(B)), 256, 0, stream>>>(
          bl.data_ptr<c10::BFloat16>(), best_depth_in.data_ptr<int32_t>(),
          bias.data_ptr<c10::BFloat16>(), part.data_ptr<int32_t>(),
          q_stride, v_local, vocab_offset, split_v, fp32_logits);
    } else {
      w9j_dspark_add_argmax_sel_splitv_p1_kernel<float><<<dim3(static_cast<uint32_t>(split_v), static_cast<uint32_t>(B)), 256, 0, stream>>>(
          bl.data_ptr<float>(), best_depth_in.data_ptr<int32_t>(),
          bias.data_ptr<c10::BFloat16>(), part.data_ptr<int32_t>(),
          q_stride, v_local, vocab_offset, split_v, fp32_logits);
    }
    w9j_dspark_add_argmax_sel_splitv_p2_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        part.data_ptr<int32_t>(), packed_out.data_ptr<int32_t>(), split_v);
  } else if (bl.scalar_type() == torch::kBFloat16) {
    w8t_dspark_add_argmax_sel_kernel<c10::BFloat16><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        bl.data_ptr<c10::BFloat16>(), best_depth_in.data_ptr<int32_t>(),
        bias.data_ptr<c10::BFloat16>(), packed_out.data_ptr<int32_t>(),
        q_stride, v_local, vocab_offset, fp32_logits);
  } else {
    w8t_dspark_add_argmax_sel_kernel<float><<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        bl.data_ptr<float>(), best_depth_in.data_ptr<int32_t>(),
        bias.data_ptr<c10::BFloat16>(), packed_out.data_ptr<int32_t>(),
        q_stride, v_local, vocab_offset, fp32_logits);
  }
  check_musa_kernel_launch("w8t_dspark_add_argmax_sel");
}

// =============================================================================
// Wave 9Y Kernels: Hybrid Q=8 Pass-2 + Bayesian Chain Flag + Fused pub+mat + Fast idx_hw
// =============================================================================
namespace {

template <typename TokT, typename PosT>
__global__ void w9y_build_chained_pass2_q8_kernel(
    const TokT* __restrict__ in_tokens,
    const PosT* __restrict__ in_positions,
    const int64_t* __restrict__ pass1_ids,
    int64_t* __restrict__ out_tokens2,
    int64_t* __restrict__ out_positions2,
    int64_t B,
    int64_t out_cols) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = B * 8;
  if (idx >= total) return;
  const int64_t b = idx >> 3;
  const int64_t j = idx & 7;
  const int64_t p0 = static_cast<int64_t>(in_positions[b * 5]);
  out_positions2[idx] = p0 + j;
  if (j == 0) {
    out_tokens2[idx] = static_cast<int64_t>(in_tokens[b * 5 + 0]);
  } else if (j <= 5) {
    out_tokens2[idx] = pass1_ids[b * out_cols + (j - 1)];
  } else {
    out_tokens2[idx] = static_cast<int64_t>(in_tokens[b * 5 + 1]);
  }
}

__device__ __forceinline__ float w9y_sigmoid(float m) {
  if (m > 20.0f) return 1.0f;
  if (m < -20.0f) return 0.0f;
  return 1.0f / (1.0f + expf(-m));
}

__global__ void w9y_dspark_reduce_tp_top2_depth1_prob_kernel(
    const int32_t* __restrict__ gathered,
    const float* __restrict__ margin0_in,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt_inout,
    int32_t* __restrict__ best_depth_out,
    int64_t* __restrict__ tokens_out,
    float* __restrict__ prod_p_out,
    float* __restrict__ eff_p01_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float low_conf_margin,
    float d1_margin_bias) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 1] = static_cast<int64_t>(bi1);
  const float m0 = margin0_in[b];
  const float m1 = (bi2 == bi1) ? 100.0f : fmaxf(0.0f, bv1 - bv2);
  const bool pick_d1 = (m0 >= d1_margin_bias) && (m1 < m0);
  const float eff_m = pick_d1 ? m1 : m0;
  const int64_t low_conf = (eff_m < low_conf_margin) ? int64_t{1} : int64_t{0};
  const int32_t depth = pick_d1 ? 1 : 0;
  best_depth_out[b] = depth;
  if (pick_d1) {
    prev_alt_inout[b] = static_cast<int64_t>(bi2);
    tokens_out[b * out_cols + 5] = static_cast<int64_t>(bi2);
  }
  if (out_cols >= 8) {
    tokens_out[b * out_cols + 7] = low_conf | (static_cast<int64_t>(depth) << 1);
  }
  prod_p_out[b] = w9y_sigmoid(m0) * w9y_sigmoid(m1);
  eff_p01_out[b] = w9y_sigmoid(eff_m);
}

__global__ void w9y_dspark_reduce_tp_prob_chain_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ tokens_out,
    float* __restrict__ prod_p_inout,
    const float* __restrict__ eff_p01_in,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    int64_t col,
    int32_t finalize_flag,
    float chain_ratio) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  prev_main[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + col] = static_cast<int64_t>(bi1);
  const float mk = (bi2 == 0x7fffffff) ? 100.0f : fmaxf(0.0f, bv1 - bv2);
  const float pp = prod_p_inout[b] * w9y_sigmoid(mk);
  prod_p_inout[b] = pp;
  if (finalize_flag && out_cols >= 8) {
    const float p_fail01 = 1.0f - eff_p01_in[b];
    if (pp > chain_ratio * p_fail01) {
      tokens_out[b * out_cols + 7] |= int64_t{4};
    }
  }
}

__device__ __forceinline__ uint8_t w9y_fp4_round_even(float value, float scale) {
  const float magnitude = fabsf(value);
  uint8_t code = 0;
  code += magnitude > 0.25f * scale;
  code += magnitude >= 0.75f * scale;
  code += magnitude > 1.25f * scale;
  code += magnitude >= 1.75f * scale;
  code += magnitude > 2.5f * scale;
  code += magnitude >= 3.5f * scale;
  code += magnitude > 5.0f * scale;
  return code | (signbit(value) ? 8u : 0u);
}

__device__ __forceinline__ float w9y_fp4_decode(uint8_t code) {
  const int32_t magnitude = code & 7;
  const float value = magnitude < 2
                          ? static_cast<float>(magnitude) * 0.5f
                          : ldexpf(static_cast<float>(2 + (magnitude & 1)),
                                   (magnitude >> 1) - 2);
  return (code & 8) ? -value : value;
}

template <typename TableT>
__global__ void __launch_bounds__(128) w9y_fused_pub_key_idx_scatter_kernel(
    const c10::BFloat16* __restrict__ all_lat,
    const c10::BFloat16* __restrict__ wk,
    const c10::BFloat16* __restrict__ k_norm_w,
    const int64_t* __restrict__ rope_starts,
    const int64_t* __restrict__ scatter_starts,
    const float* __restrict__ rope_table,
    int64_t rope_dim,
    c10::BFloat16* __restrict__ key_cache,
    const TableT* __restrict__ key_table,
    int64_t bs_k, int64_t tc_k, int64_t crows_k,
    c10::BFloat16* __restrict__ idx_cache,
    const TableT* __restrict__ idx_table,
    int64_t bs_i, int64_t tc_i, int64_t crows_i,
    int64_t rows_ratio,
    int64_t rows_per_req,
    float eps) {
  __shared__ float s_lat[512];
  __shared__ float s_idx[128];
  __shared__ float s_sum_sq[4];

  const int64_t g = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  const int64_t req = g / rows_per_req;
  const int64_t rpos = rope_starts[g];
  const int64_t logical = w5_floor_div_i64(scatter_starts[g], rows_ratio);

  const uint2* lat_u2 = reinterpret_cast<const uint2*>(all_lat + g * 512);
  const uint2 v2 = lat_u2[tid];
  const c10::BFloat16* bp = reinterpret_cast<const c10::BFloat16*>(&v2);
  s_lat[tid * 4 + 0] = static_cast<float>(bp[0]);
  s_lat[tid * 4 + 1] = static_cast<float>(bp[1]);
  s_lat[tid * 4 + 2] = static_cast<float>(bp[2]);
  s_lat[tid * 4 + 3] = static_cast<float>(bp[3]);
  __syncthreads();

  const float* rt = rope_table + rpos * rope_dim;
  const int32_t half_rd = static_cast<int32_t>(rope_dim >> 1);

  {
    const int64_t pg = w5_floor_div_i64(logical, bs_k);
    const int64_t in_blk = logical - pg * bs_k;
    if (pg >= 0 && pg < tc_k) {
      const int64_t page = static_cast<int64_t>(key_table[req * tc_k + pg]);
      const int64_t target = page * bs_k + in_blk;
      if (target >= 0 && target < crows_k) {
        c10::BFloat16* k_dst = key_cache + target * 512;
        const int32_t k_rope_start = 512 - static_cast<int32_t>(rope_dim);
#pragma unroll
        for (int32_t pass = 0; pass < 4; ++pass) {
          const int32_t col = pass * 128 + tid;
          float val = s_lat[col];
          if (col >= k_rope_start) {
            const int32_t pair = (col - k_rope_start) >> 1;
            const float re = s_lat[col & ~1];
            const float im = s_lat[(col & ~1) + 1];
            const float c = rt[pair];
            const float s = rt[pair + half_rd];
            const float rot = (col & 1) ? (im * c + re * s) : (re * c - im * s);
            val = static_cast<float>(static_cast<c10::BFloat16>(rot));
          }
          float mx = fabsf(val);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const float raw = fminf(fmaxf(mx, 6.0f * 0x1p-9f) * (1.0f / 6.0f), 448.0f);
          const c10::Float8_e4m3fn rounded(raw);
          const float scale = static_cast<float>(rounded);
          const uint8_t code = w9y_fp4_round_even(val, scale);
          k_dst[col] = static_cast<c10::BFloat16>(w9y_fp4_decode(code) * scale);
        }
      }
    }
  }

  {
    const int64_t pg = w5_floor_div_i64(logical, bs_i);
    const int64_t in_blk = logical - pg * bs_i;
    if (pg >= 0 && pg < tc_i) {
      const int64_t page = static_cast<int64_t>(idx_table[req * tc_i + pg]);
      const int64_t target = page * bs_i + in_blk;
      if (target >= 0 && target < crows_i) {
        const uint4* wk_row = reinterpret_cast<const uint4*>(wk + static_cast<int64_t>(tid) * 512);
        float acc = 0.0f;
        for (int32_t k = 0; k < 64; ++k) {
          const uint4 w8 = __ldg(wk_row + k);
          const c10::BFloat16* wb = reinterpret_cast<const c10::BFloat16*>(&w8);
          const int32_t base = k * 8;
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            acc = fmaf(s_lat[base + j], static_cast<float>(wb[j]), acc);
          }
        }
        const float proj = static_cast<float>(static_cast<c10::BFloat16>(acc));
        float sq = proj * proj;
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        if (lane == 0) s_sum_sq[wid] = sq;
        __syncthreads();
        const float inv_rms =
            rsqrtf((s_sum_sq[0] + s_sum_sq[1] + s_sum_sq[2] + s_sum_sq[3]) * (1.0f / 128.0f) + eps);
        const float norm_v = static_cast<float>(
            static_cast<c10::BFloat16>(proj * inv_rms * static_cast<float>(k_norm_w[tid])));
        s_idx[tid] = norm_v;
        __syncthreads();

        float ival = norm_v;
        const int32_t i_rope_start = 128 - static_cast<int32_t>(rope_dim);
        if (tid >= i_rope_start) {
          const int32_t pair = (tid - i_rope_start) >> 1;
          const float re = s_idx[tid & ~1];
          const float im = s_idx[(tid & ~1) + 1];
          const float c = rt[pair];
          const float s = rt[pair + half_rd];
          const float rot = (tid & 1) ? (im * c + re * s) : (re * c - im * s);
          ival = static_cast<float>(static_cast<c10::BFloat16>(rot));
        }
        float imx = fabsf(ival);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          imx = fmaxf(imx, __shfl_xor_sync(0xffffffffu, imx, off));
        }
        const float raw = fmaxf(imx, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
        const uint32_t bits = __float_as_uint(raw);
        const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                                 ((bits & 0x7fffffu) != 0);
        const float iscale = ldexpf(1.0f, exponent);
        const uint8_t icode = w9y_fp4_round_even(ival, iscale);
        c10::BFloat16* i_dst = idx_cache + target * 128;
        i_dst[tid] = static_cast<c10::BFloat16>(w9y_fp4_decode(icode) * iscale);
      }
    }
  }
}


// Wave 9Z-2: 1-Kernel Fused pair_pool_norm_512 + park_tail_512 + wk_gemv + k_norm + idx_rope_fp4 + key_rope_fp4 + scatter_2caches!
template <typename TableT>
__device__ __forceinline__ int64_t w9z_pp_state_slot(
    int64_t pos, const TableT* tbl, int64_t tcols, int64_t bs) {
  const int64_t blk = static_cast<int64_t>(tbl[(pos / bs) % tcols]);
  return (blk < 0 ? 0 : blk) * 32 + (pos & 31);
}

template <typename TableT>
__global__ void __launch_bounds__(128) w9z_fused_pair_pool_pub_scatter_kernel(
    const float* __restrict__ fused_kv_gate,
    const TableT* __restrict__ swa_table,
    float* __restrict__ value_state,
    float* __restrict__ score_state,
    const int64_t* __restrict__ positions,
    const c10::BFloat16* __restrict__ comp_norm_w,
    const c10::BFloat16* __restrict__ wk,
    const c10::BFloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_table,
    int64_t rope_dim,
    c10::BFloat16* __restrict__ key_cache,
    const TableT* __restrict__ key_table,
    int64_t bs_k, int64_t tc_k, int64_t crows_k,
    c10::BFloat16* __restrict__ idx_cache,
    const TableT* __restrict__ idx_table,
    int64_t bs_i, int64_t tc_i, int64_t crows_i,
    int64_t swa_tcols, int64_t swa_bs,
    int64_t per_req_q, int64_t groups_per_req,
    float comp_eps, float idx_eps,
    int32_t is_tree_2l = 0) {
  __shared__ float s_lat[512];
  __shared__ float s_idx[128];
  __shared__ float s_wsq[4];

  const int64_t g = static_cast<int64_t>(blockIdx.x);
  const int64_t req = g / groups_per_req;
  const int64_t grp = g - req * groups_per_req;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  constexpr int64_t kDim = 512;

  const int64_t q_base = req * per_req_q;
  const int64_t start = positions[q_base];
  const bool is_tree3b = false;
  const int64_t b_slot = per_req_q - 2;
  const int64_t pos_b = (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)
                            ? positions[q_base + b_slot]
                            : int64_t{-1};
  const bool is_wide_pp = ((per_req_q == 12 || per_req_q == 16) && pos_b == start + 2);
  const bool is_tree_2b = !is_wide_pp && (pos_b == start + 1 || pos_b == start + 2);
  const int64_t branch_depth = (pos_b == start + 2) ? 1 : 0;

  int64_t rope_pos = (start / 2 + grp) * 2;
  int64_t scat_pos = rope_pos;
  const float* v0_ptr = nullptr;
  const float* s0_ptr = nullptr;
  const float* v1_ptr = nullptr;
  const float* s1_ptr = nullptr;
  const TableT* req_swa = swa_table + req * swa_tcols;

  if (is_wide_pp && grp >= 3) {
    const int64_t bs = grp * 2;
    const int64_t bd = (per_req_q == 12) ? ((grp >= 5) ? 1 : 0) : ((grp >= 6) ? 1 : 0);
    if (bd == 0) {
      if ((start & 1) == 0) {
        rope_pos = start; scat_pos = start + bs;
        v0_ptr = fused_kv_gate + (q_base + 0) * 1024;
        v1_ptr = fused_kv_gate + (q_base + bs) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + bs - 1;
        v0_ptr = fused_kv_gate + (q_base + bs) * 1024;
        v1_ptr = fused_kv_gate + (q_base + bs + 1) * 1024;
      }
    } else {
      if ((start & 1) == 0) {
        rope_pos = start + 2; scat_pos = start + bs;
        v0_ptr = fused_kv_gate + (q_base + bs) * 1024;
        v1_ptr = fused_kv_gate + (q_base + bs + 1) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + bs - 1;
        v0_ptr = fused_kv_gate + (q_base + 1) * 1024;
        v1_ptr = fused_kv_gate + (q_base + bs) * 1024;
      }
    }
    s0_ptr = v0_ptr + kDim;
    s1_ptr = v1_ptr + kDim;
  } else if (is_tree3b && grp >= 3) {
    if (grp == 3) {
      if ((start & 1) == 0) {
        rope_pos = start; scat_pos = start + 6;
        v0_ptr = fused_kv_gate + (q_base + 0) * 1024;
        v1_ptr = fused_kv_gate + (q_base + 6) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + 5;
        v0_ptr = fused_kv_gate + (q_base + 6) * 1024;
        v1_ptr = fused_kv_gate + (q_base + 7) * 1024;
      }
    } else {
      if ((start & 1) == 0) {
        rope_pos = start + 2; scat_pos = start + 8;
        v0_ptr = fused_kv_gate + (q_base + 8) * 1024;
        v1_ptr = fused_kv_gate + (q_base + 9) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + 7;
        v0_ptr = fused_kv_gate + (q_base + 1) * 1024;
        v1_ptr = fused_kv_gate + (q_base + 8) * 1024;
      }
    }
    s0_ptr = v0_ptr + kDim;
    s1_ptr = v1_ptr + kDim;
  } else if (is_tree_2b && grp == groups_per_req - 1) {
    if (branch_depth == 0) {
      if ((start & 1) == 0) {
        rope_pos = start; scat_pos = start + b_slot;
        v0_ptr = fused_kv_gate + (q_base + 0) * 1024;
        v1_ptr = fused_kv_gate + (q_base + b_slot) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + b_slot - 1;
        v0_ptr = fused_kv_gate + (q_base + (is_tree_2l ? int64_t{1} : b_slot)) * 1024;
        v1_ptr = fused_kv_gate + (q_base + b_slot + 1) * 1024;
      }
    } else {
      if ((start & 1) == 0) {
        rope_pos = start + 2; scat_pos = start + b_slot;
        v0_ptr = fused_kv_gate + (q_base + b_slot) * 1024;
        v1_ptr = fused_kv_gate + (q_base + b_slot + 1) * 1024;
      } else {
        rope_pos = start + 1; scat_pos = start + b_slot - 1;
        v0_ptr = fused_kv_gate + (q_base + 1) * 1024;
        v1_ptr = fused_kv_gate + (q_base + b_slot) * 1024;
      }
    }
    s0_ptr = v0_ptr + kDim;
    s1_ptr = v1_ptr + kDim;
  } else {
    const int64_t first_row = rope_pos - start;
    if (first_row >= 0) {
      v0_ptr = fused_kv_gate + (q_base + first_row) * 1024;
      s0_ptr = v0_ptr + kDim;
    } else {
      const int64_t old_slot = w9z_pp_state_slot(rope_pos, req_swa, swa_tcols, swa_bs);
      v0_ptr = value_state + old_slot * kDim;
      s0_ptr = score_state + old_slot * kDim;
    }
    v1_ptr = fused_kv_gate + (q_base + first_row + 1) * 1024;
    s1_ptr = v1_ptr + kDim;
  }

  const float4 v0 = reinterpret_cast<const float4*>(v0_ptr)[tid];
  const float4 s0 = reinterpret_cast<const float4*>(s0_ptr)[tid];
  const float4 v1 = reinterpret_cast<const float4*>(v1_ptr)[tid];
  const float4 s1 = reinterpret_cast<const float4*>(s1_ptr)[tid];
  auto pool_round = [](float a0, float b0, float a1, float b1) -> float {
    const float mx = fmaxf(b0, b1);
    const float e0 = __expf(b0 - mx);
    const float e1 = __expf(b1 - mx);
    const float inv = __frcp_rn(e0 + e1);
    return static_cast<float>(static_cast<c10::BFloat16>(fmaf(a0, e0 * inv, a1 * (e1 * inv))));
  };
  const float r0 = pool_round(v0.x, s0.x, v1.x, s1.x);
  const float r1 = pool_round(v0.y, s0.y, v1.y, s1.y);
  const float r2 = pool_round(v0.z, s0.z, v1.z, s1.z);
  const float r3 = pool_round(v0.w, s0.w, v1.w, s1.w);

  float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if (lane == 0) s_wsq[wid] = sq;
  __syncthreads();
  const float inv_rms = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]) * (1.0f / 512.0f) + comp_eps);
  const int32_t col4 = tid * 4;
  s_lat[col4 + 0] = static_cast<float>(static_cast<c10::BFloat16>(r0 * inv_rms * static_cast<float>(comp_norm_w[col4 + 0])));
  s_lat[col4 + 1] = static_cast<float>(static_cast<c10::BFloat16>(r1 * inv_rms * static_cast<float>(comp_norm_w[col4 + 1])));
  s_lat[col4 + 2] = static_cast<float>(static_cast<c10::BFloat16>(r2 * inv_rms * static_cast<float>(comp_norm_w[col4 + 2])));
  s_lat[col4 + 3] = static_cast<float>(static_cast<c10::BFloat16>(r3 * inv_rms * static_cast<float>(comp_norm_w[col4 + 3])));

#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int64_t row = grp * 2 + sub;
    int64_t park_pos = start + row;
    bool do_park = false;
    if (is_wide_pp && row >= 6) {
      if ((positions[q_base + row] & 1) == 0) {
        park_pos = (start + (start & 1)) + (row & ~int64_t{1});
        do_park = true;
      }
    } else if (is_tree3b && row >= 6) {
      if ((positions[q_base + row] & 1) == 0) {
        park_pos = (start + (start & 1)) + ((row < 8) ? 6 : 8);
        do_park = true;
      }
    } else if (is_tree_2b && row >= b_slot) {
      if ((positions[q_base + row] & 1) == 0) {
        park_pos = (start + (start & 1)) + b_slot;
        do_park = true;
      }
    } else {
      do_park = ((park_pos & 1) == 0);
    }
    if (do_park) {
      const int64_t slot = w9z_pp_state_slot(park_pos, req_swa, swa_tcols, swa_bs);
      reinterpret_cast<float4*>(value_state + slot * kDim)[tid] =
          reinterpret_cast<const float4*>(fused_kv_gate + (q_base + row) * 1024)[tid];
      reinterpret_cast<float4*>(score_state + slot * kDim)[tid] =
          reinterpret_cast<const float4*>(fused_kv_gate + (q_base + row) * 1024 + kDim)[tid];
    }
  }
  __syncthreads();

  const int64_t logical = w5_floor_div_i64(scat_pos, 2);
  const float* rt = rope_table + rope_pos * rope_dim;
  const int32_t half_rd = static_cast<int32_t>(rope_dim >> 1);
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_k);
    const int64_t in_blk = logical - pg * bs_k;
    if (pg >= 0 && pg < tc_k) {
      const int64_t target = static_cast<int64_t>(key_table[req * tc_k + pg]) * bs_k + in_blk;
      if (target >= 0 && target < crows_k) {
        c10::BFloat16* k_dst = key_cache + target * 512;
        const int32_t k_rs = 512 - static_cast<int32_t>(rope_dim);
#pragma unroll
        for (int32_t pass = 0; pass < 4; ++pass) {
          const int32_t col = pass * 128 + tid;
          float val = s_lat[col];
          if (col >= k_rs) {
            const int32_t pair = (col - k_rs) >> 1;
            const float re = s_lat[col & ~1], im = s_lat[(col & ~1) + 1];
            const float c = rt[pair], s = rt[pair + half_rd];
            const float rot = (col & 1) ? fmaf(im, c, re * s) : fmaf(re, c, -(im * s));
            val = static_cast<float>(static_cast<c10::BFloat16>(rot));
          }
          float mx = fabsf(val);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const float raw = fminf(fmaxf(mx, 6.0f * 0x1p-9f) * (1.0f / 6.0f), 448.0f);
          const c10::Float8_e4m3fn rounded(raw);
          const float scale = static_cast<float>(rounded);
          k_dst[col] = static_cast<c10::BFloat16>(w9y_fp4_decode(w9y_fp4_round_even(val, scale)) * scale);
        }
      }
    }
  }
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_i);
    const int64_t in_blk = logical - pg * bs_i;
    if (pg >= 0 && pg < tc_i) {
      const int64_t target = static_cast<int64_t>(idx_table[req * tc_i + pg]) * bs_i + in_blk;
      if (target >= 0 && target < crows_i) {
        const uint4* wk_row = reinterpret_cast<const uint4*>(wk + static_cast<int64_t>(tid) * 512);
        float acc = 0.0f;
        for (int32_t k = 0; k < 64; ++k) {
          const uint4 w8 = __ldg(wk_row + k);
          const c10::BFloat16* wb = reinterpret_cast<const c10::BFloat16*>(&w8);
          const int32_t base = k * 8;
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) acc = fmaf(s_lat[base + j], static_cast<float>(wb[j]), acc);
        }
        const float proj = static_cast<float>(static_cast<c10::BFloat16>(acc));
        float isq = proj * proj;
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) isq += __shfl_xor_sync(0xffffffffu, isq, off);
        if (lane == 0) s_wsq[wid] = isq;
        __syncthreads();
        const float iinv = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]) * (1.0f / 128.0f) + idx_eps);
        const float nv = static_cast<float>(static_cast<c10::BFloat16>(proj * iinv * static_cast<float>(k_norm_w[tid])));
        s_idx[tid] = nv;
        __syncthreads();
        float ival = nv;
        const int32_t i_rs = 128 - static_cast<int32_t>(rope_dim);
        if (tid >= i_rs) {
          const int32_t pair = (tid - i_rs) >> 1;
          const float re = s_idx[tid & ~1], im = s_idx[(tid & ~1) + 1];
          const float c = rt[pair], s = rt[pair + half_rd];
          const float rot = (tid & 1) ? fmaf(im, c, re * s) : fmaf(re, c, -(im * s));
          ival = static_cast<float>(static_cast<c10::BFloat16>(rot));
        }
        float imx = fabsf(ival);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) imx = fmaxf(imx, __shfl_xor_sync(0xffffffffu, imx, off));
        const float raw = fmaxf(imx, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
        const uint32_t bits = __float_as_uint(raw);
        const int32_t exp = static_cast<int32_t>((bits >> 23) & 255u) - 127 + ((bits & 0x7fffffu) != 0);
        const float iscale = ldexpf(1.0f, exp);
        idx_cache[target * 128 + tid] = static_cast<c10::BFloat16>(w9y_fp4_decode(w9y_fp4_round_even(ival, iscale)) * iscale);
      }
    }
  }
}


__global__ void __launch_bounds__(128) w9y_idx_hw_gemm_bf16_kernel(
    const c10::BFloat16* __restrict__ hidden,
    const c10::BFloat16* __restrict__ weight,
    c10::BFloat16* __restrict__ out,
    int32_t M, int32_t N, int32_t K) {
  const int32_t n = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_k = K >> 3;
  const uint4* xp = reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(m) * K);
  const uint4* wp = reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(n) * K);
  float acc = 0.0f;
  for (int32_t i = tid; i < vec_k; i += 128) {
    const uint4 xv = __ldg(xp + i);
    const uint4 wv = __ldg(wp + i);
    const c10::BFloat16* xb = reinterpret_cast<const c10::BFloat16*>(&xv);
    const c10::BFloat16* wb = reinterpret_cast<const c10::BFloat16*>(&wv);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      acc = fmaf(static_cast<float>(xb[j]), static_cast<float>(wb[j]), acc);
    }
  }
  __shared__ float s_w[4];
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) s_w[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    out[static_cast<int64_t>(m) * N + n] =
        static_cast<c10::BFloat16>(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
  }
}

}  // namespace

void v13_w9y_build_chained_pass2_q8(
    const torch::Tensor& in_tokens,
    const torch::Tensor& in_positions,
    const torch::Tensor& pass1_ids,
    torch::Tensor& out_tokens2,
    torch::Tensor& out_positions2) {
  const int64_t B = pass1_ids.size(0);
  const int64_t out_cols = pass1_ids.size(1);
  CHECK_EQ(in_tokens.numel(), B * 5);
  CHECK_EQ(in_positions.numel(), B * 5);
  CHECK_EQ(out_tokens2.numel(), B * 8);
  CHECK_EQ(out_positions2.numel(), B * 8);
  torch::DeviceGuard guard(pass1_ids.device());
  const auto stream = current_musa_stream(pass1_ids.device());
  const uint32_t blocks = static_cast<uint32_t>((B * 8 + 63) / 64);
  if (in_tokens.scalar_type() == torch::kInt64 && in_positions.scalar_type() == torch::kInt64) {
    w9y_build_chained_pass2_q8_kernel<int64_t, int64_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int64_t>(), in_positions.data_ptr<int64_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else if (in_tokens.scalar_type() == torch::kInt32 && in_positions.scalar_type() == torch::kInt64) {
    w9y_build_chained_pass2_q8_kernel<int32_t, int64_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int32_t>(), in_positions.data_ptr<int64_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else if (in_tokens.scalar_type() == torch::kInt64 && in_positions.scalar_type() == torch::kInt32) {
    w9y_build_chained_pass2_q8_kernel<int64_t, int32_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int64_t>(), in_positions.data_ptr<int32_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else {
    w9y_build_chained_pass2_q8_kernel<int32_t, int32_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int32_t>(), in_positions.data_ptr<int32_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  }
  check_musa_kernel_launch("w9y_build_chained_pass2_q8");
}

void v13_w9y_dspark_reduce_tp_top2_depth1_prob(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& margin0_in,
    torch::Tensor& prev_main_inout,
    torch::Tensor& prev_alt_inout,
    torch::Tensor& best_depth_out,
    torch::Tensor& tokens_out,
    torch::Tensor& prod_p_out,
    torch::Tensor& eff_p01_out,
    float low_conf_margin,
    float d1_margin_bias) {
  const torch::Tensor gp = gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  torch::DeviceGuard guard(gp.device());
  const auto stream = current_musa_stream(gp.device());
  w9y_dspark_reduce_tp_top2_depth1_prob_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(), margin0_in.data_ptr<float>(),
      prev_main_inout.data_ptr<int64_t>(), prev_alt_inout.data_ptr<int64_t>(),
      best_depth_out.data_ptr<int32_t>(), tokens_out.data_ptr<int64_t>(),
      prod_p_out.data_ptr<float>(), eff_p01_out.data_ptr<float>(),
      world, B, out_cols, low_conf_margin, d1_margin_bias);
  check_musa_kernel_launch("w9y_dspark_reduce_tp_top2_depth1_prob");
}

void v13_w9y_dspark_reduce_tp_prob_chain(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_inout,
    torch::Tensor& tokens_out,
    torch::Tensor& prod_p_inout,
    const torch::Tensor& eff_p01_in,
    int64_t col,
    bool finalize_flag,
    float chain_ratio) {
  const torch::Tensor gp = gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  torch::DeviceGuard guard(gp.device());
  const auto stream = current_musa_stream(gp.device());
  w9y_dspark_reduce_tp_prob_chain_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(), prev_main_inout.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(), prod_p_inout.data_ptr<float>(),
      eff_p01_in.data_ptr<float>(), world, B, out_cols, col,
      finalize_flag ? 1 : 0, chain_ratio);
  check_musa_kernel_launch("w9y_dspark_reduce_tp_prob_chain");
}

void v13_w9z_fused_pair_pool_pub_scatter(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& comp_norm_weight,
    const torch::Tensor& wk_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& rope_table,
    torch::Tensor& key_cache,
    const torch::Tensor& key_table,
    torch::Tensor& idx_cache,
    const torch::Tensor& idx_table,
    int64_t swa_block_size,
    int64_t num_reqs,
    int64_t per_req_q,
    double comp_eps,
    double idx_eps) {
  torch::DeviceGuard guard(fused_kv_gate.device());
  const auto stream = current_musa_stream(fused_kv_gate.device());
  const auto fg = fused_kv_gate.contiguous();
  const auto stbl = swa_table.contiguous();
  const auto pos = positions.contiguous();
  const auto cnw = comp_norm_weight.contiguous();
  const auto wk = wk_weight.contiguous();
  const auto knw = k_norm_weight.contiguous();
  const auto rt = rope_table.contiguous();
  const auto kt = key_table.contiguous();
  const auto it = idx_table.contiguous();
  const int64_t gpr = per_req_q / 2;
  const int64_t total_g = num_reqs * gpr;
  if (total_g == 0) return;
  const int64_t bs_k = key_cache.size(1), crows_k = key_cache.size(0) * bs_k;
  const int64_t bs_i = idx_cache.size(1), crows_i = idx_cache.size(0) * bs_i;
  if (stbl.scalar_type() == torch::kInt32 && kt.scalar_type() == torch::kInt32 && it.scalar_type() == torch::kInt32) {
    w9z_fused_pair_pool_pub_scatter_kernel<int32_t><<<static_cast<uint32_t>(total_g), 128, 0, stream>>>(
        fg.data_ptr<float>(), stbl.data_ptr<int32_t>(),
        value_state.data_ptr<float>(), score_state.data_ptr<float>(),
        pos.data_ptr<int64_t>(), cnw.data_ptr<c10::BFloat16>(),
        wk.data_ptr<c10::BFloat16>(), knw.data_ptr<c10::BFloat16>(),
        rt.data_ptr<float>(), rt.size(1),
        key_cache.data_ptr<c10::BFloat16>(), kt.data_ptr<int32_t>(), bs_k, kt.size(1), crows_k,
        idx_cache.data_ptr<c10::BFloat16>(), it.data_ptr<int32_t>(), bs_i, it.size(1), crows_i,
        stbl.size(1), swa_block_size, per_req_q, gpr,
        static_cast<float>(comp_eps), static_cast<float>(idx_eps),
        w10e_tree_2l_active_for_batch(num_reqs, per_req_q));
  } else {
    const auto st64 = stbl.to(torch::kInt64).contiguous();
    const auto kt64 = kt.to(torch::kInt64).contiguous();
    const auto it64 = it.to(torch::kInt64).contiguous();
    w9z_fused_pair_pool_pub_scatter_kernel<int64_t><<<static_cast<uint32_t>(total_g), 128, 0, stream>>>(
        fg.data_ptr<float>(), st64.data_ptr<int64_t>(),
        value_state.data_ptr<float>(), score_state.data_ptr<float>(),
        pos.data_ptr<int64_t>(), cnw.data_ptr<c10::BFloat16>(),
        wk.data_ptr<c10::BFloat16>(), knw.data_ptr<c10::BFloat16>(),
        rt.data_ptr<float>(), rt.size(1),
        key_cache.data_ptr<c10::BFloat16>(), kt64.data_ptr<int64_t>(), bs_k, kt64.size(1), crows_k,
        idx_cache.data_ptr<c10::BFloat16>(), it64.data_ptr<int64_t>(), bs_i, it64.size(1), crows_i,
        st64.size(1), swa_block_size, per_req_q, gpr,
        static_cast<float>(comp_eps), static_cast<float>(idx_eps),
        w10e_tree_2l_active_for_batch(num_reqs, per_req_q));
  }
  check_musa_kernel_launch("V4.1 W9Z fused pair_pool + park + pub_scatter");
}


void v13_w9y_fused_pub_key_idx_scatter(
    const torch::Tensor& all_lat,
    const torch::Tensor& wk_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& rope_starts,
    const torch::Tensor& scatter_starts,
    const torch::Tensor& rope_table,
    torch::Tensor& key_cache,
    const torch::Tensor& key_table,
    torch::Tensor& idx_cache,
    const torch::Tensor& idx_table,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t rows_per_req,
    double norm_eps) {
  const torch::Tensor lat_c = all_lat.contiguous();
  const torch::Tensor wk_c = wk_weight.contiguous();
  const torch::Tensor kn_c = k_norm_weight.contiguous();
  const torch::Tensor rs_c = rope_starts.contiguous();
  const torch::Tensor ss_c = scatter_starts.contiguous();
  const torch::Tensor rt_c = rope_table.contiguous();
  const torch::Tensor kt_c = key_table.contiguous();
  const torch::Tensor it_c = idx_table.contiguous();
  const int64_t G = lat_c.size(0);
  CHECK_EQ(lat_c.size(1), 512);
  CHECK_EQ(wk_c.size(0), 128);
  CHECK_EQ(wk_c.size(1), 512);
  CHECK_EQ(kn_c.numel(), 128);
  CHECK_EQ(G, num_reqs * rows_per_req);
  torch::DeviceGuard guard(lat_c.device());
  const auto stream = current_musa_stream(lat_c.device());
  auto launch = [&](auto* kt_ptr, auto* it_ptr) {
    w9y_fused_pub_key_idx_scatter_kernel<<<static_cast<uint32_t>(G), 128, 0, stream>>>(
        lat_c.data_ptr<c10::BFloat16>(),
        wk_c.data_ptr<c10::BFloat16>(),
        kn_c.data_ptr<c10::BFloat16>(),
        rs_c.data_ptr<int64_t>(),
        ss_c.data_ptr<int64_t>(),
        rt_c.data_ptr<float>(),
        rt_c.size(1),
        key_cache.data_ptr<c10::BFloat16>(),
        kt_ptr,
        key_cache.size(1), kt_c.size(1), key_cache.size(0) * key_cache.size(1),
        idx_cache.data_ptr<c10::BFloat16>(),
        it_ptr,
        idx_cache.size(1), it_c.size(1), idx_cache.size(0) * idx_cache.size(1),
        rows_ratio,
        rows_per_req,
        static_cast<float>(norm_eps));
  };
  if (kt_c.scalar_type() == torch::kInt32) {
    launch(kt_c.data_ptr<int32_t>(), it_c.data_ptr<int32_t>());
  } else {
    launch(kt_c.data_ptr<int64_t>(), it_c.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("w9y_fused_pub_key_idx_scatter");
}

torch::Tensor v13_w9y_idx_hw_gemm_bf16(
    const torch::Tensor& hidden_bf16,
    const torch::Tensor& scaled_hw_bf16) {
  const torch::Tensor xc = hidden_bf16.contiguous();
  const torch::Tensor wc = scaled_hw_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  if (M == 0 || N == 0) return out;
  const auto stream = current_musa_stream(xc.device());
  w9y_idx_hw_gemm_bf16_kernel<<<dim3(static_cast<uint32_t>(N), static_cast<uint32_t>(M), 1), 128, 0, stream>>>(
      xc.data_ptr<c10::BFloat16>(), wc.data_ptr<c10::BFloat16>(), out.data_ptr<c10::BFloat16>(),
      static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  check_musa_kernel_launch("w9y_idx_hw_gemm_bf16");
  return out;
}

void v13_w8r_assemble_tree_step(
    const torch::Tensor& dspark_in,
    const torch::Tensor& suf_in,
    const torch::Tensor& suf_mode_in,
    torch::Tensor& out_draft,
    torch::Tensor& positions_inout,
    int64_t K,
    bool always_tree_dspark) {
  torch::DeviceGuard guard(dspark_in.device());
  const torch::Tensor ds = dspark_in.is_contiguous() ? dspark_in : dspark_in.contiguous();
  const int64_t B = ds.size(0);
  const int64_t dsp_cols = ds.size(1);
  const int64_t Q = K + 1;
  const int64_t* suf_ptr = (suf_in.defined() && suf_in.numel() > 0) ? suf_in.data_ptr<int64_t>() : nullptr;
  const int64_t suf_cols = (suf_ptr != nullptr && suf_in.dim() == 2) ? suf_in.size(1) : 0;
  const int32_t* mode_ptr = (suf_mode_in.defined() && suf_mode_in.numel() >= B) ? suf_mode_in.data_ptr<int32_t>() : nullptr;
  const int64_t pos_axes = (positions_inout.dim() == 2) ? positions_inout.size(0) : 1;
  CHECK(positions_inout.is_contiguous());
  const auto stream = current_musa_stream(ds.device());
  const int32_t w10e_t2l_asm = w10e_tree_2l_active_for_batch(B, Q);
  if (positions_inout.scalar_type() == torch::kInt64) {
    w8r_assemble_tree_step_kernel<int64_t><<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        ds.data_ptr<int64_t>(), suf_ptr, mode_ptr, out_draft.data_ptr<int64_t>(),
        positions_inout.data_ptr<int64_t>(), B, dsp_cols, suf_cols, K, Q, pos_axes, always_tree_dspark, w10e_t2l_asm);
  } else {
    w8r_assemble_tree_step_kernel<int32_t><<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        ds.data_ptr<int64_t>(), suf_ptr, mode_ptr, out_draft.data_ptr<int64_t>(),
        positions_inout.data_ptr<int32_t>(), B, dsp_cols, suf_cols, K, Q, pos_axes, always_tree_dspark, w10e_t2l_asm);
  }
  check_musa_kernel_launch("w8r_assemble_tree_step");
}

__global__ void w9x_pack_i32_to_u16_kernel(
    const int32_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_vec4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const int4 v = reinterpret_cast<const int4*>(src)[i];
  const uint16_t a0 = (v.x < 0) ? uint16_t{65535} : static_cast<uint16_t>(v.x);
  const uint16_t a1 = (v.y < 0) ? uint16_t{65535} : static_cast<uint16_t>(v.y);
  const uint16_t a2 = (v.z < 0) ? uint16_t{65535} : static_cast<uint16_t>(v.z);
  const uint16_t a3 = (v.w < 0) ? uint16_t{65535} : static_cast<uint16_t>(v.w);
  reinterpret_cast<uint2*>(dst)[i] = make_uint2(
      static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
      static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16));
}

__global__ void w9x_unpack_u16_to_i32_kernel(
    const uint16_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int64_t n_vec4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const uint2 p = reinterpret_cast<const uint2*>(src)[i];
  const uint32_t u0 = p.x & 0xFFFFu;
  const uint32_t u1 = p.x >> 16;
  const uint32_t u2 = p.y & 0xFFFFu;
  const uint32_t u3 = p.y >> 16;
  reinterpret_cast<int4*>(dst)[i] = make_int4(
      (u0 == 65535u) ? -1 : static_cast<int32_t>(u0),
      (u1 == 65535u) ? -1 : static_cast<int32_t>(u1),
      (u2 == 65535u) ? -1 : static_cast<int32_t>(u2),
      (u3 == 65535u) ? -1 : static_cast<int32_t>(u3));
}

__global__ void w9x_split_2cols_bf16_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst0,
    uint4* __restrict__ dst1,
    int64_t rows,
    int64_t v0,
    int64_t v1) {
  const int64_t vt = v0 + v1;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * vt;
  if (idx >= total) return;
  const int64_t r = idx / vt;
  const int64_t c = idx - r * vt;
  const uint4 val = src[idx];
  if (c < v0) {
    dst0[r * v0 + c] = val;
  } else {
    dst1[r * v1 + (c - v0)] = val;
  }
}

torch::Tensor v13_w9x_pack_i32_to_u16(const torch::Tensor& src_i32) {
  const torch::Tensor sc = src_i32.contiguous();
  const int64_t n = sc.numel();
  CHECK_EQ(n % 4, 0);
  torch::Tensor out = torch::empty(sc.sizes(), sc.options().dtype(torch::kInt16));
  const int64_t nv = n >> 2;
  if (nv > 0) {
    auto stream = current_musa_stream(sc.device());
    w9x_pack_i32_to_u16_kernel<<<static_cast<uint32_t>((nv + 255) / 256), 256, 0, stream>>>(
        sc.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(out.data_ptr<int16_t>()), nv);
    check_musa_kernel_launch("w9x_pack_i32_to_u16");
  }
  return out;
}

torch::Tensor v13_w9x_unpack_u16_to_i32(const torch::Tensor& src_u16) {
  const torch::Tensor sc = src_u16.contiguous();
  const int64_t n = sc.numel();
  CHECK_EQ(n % 4, 0);
  torch::Tensor out = torch::empty(sc.sizes(), sc.options().dtype(torch::kInt32));
  const int64_t nv = n >> 2;
  if (nv > 0) {
    auto stream = current_musa_stream(sc.device());
    w9x_unpack_u16_to_i32_kernel<<<static_cast<uint32_t>((nv + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(sc.data_ptr<int16_t>()), out.data_ptr<int32_t>(), nv);
    check_musa_kernel_launch("w9x_unpack_u16_to_i32");
  }
  return out;
}

std::pair<torch::Tensor, torch::Tensor> v13_w9x_split_2cols_bf16(
    const torch::Tensor& cat_bf16, int64_t cols0) {
  const torch::Tensor sc = cat_bf16.contiguous();
  const int64_t rows = sc.size(0);
  const int64_t cols = sc.size(1);
  const int64_t cols1 = cols - cols0;
  CHECK_EQ(cols0 % 8, 0);
  CHECK_EQ(cols1 % 8, 0);
  torch::Tensor o0 = torch::empty({rows, cols0}, sc.options());
  torch::Tensor o1 = torch::empty({rows, cols1}, sc.options());
  const int64_t v0 = cols0 >> 3;
  const int64_t v1 = cols1 >> 3;
  const int64_t total = rows * (v0 + v1);
  if (total > 0) {
    auto stream = current_musa_stream(sc.device());
    w9x_split_2cols_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(sc.data_ptr()),
        reinterpret_cast<uint4*>(o0.data_ptr()),
        reinterpret_cast<uint4*>(o1.data_ptr()),
        rows, v0, v1);
    check_musa_kernel_launch("w9x_split_2cols_bf16");
  }
  return {std::move(o0), std::move(o1)};
}

void v13_w8o_tree_2b_fix_idx_scores(
    const torch::Tensor& local_q,
    const torch::Tensor& index_cache,
    const torch::Tensor& req_index_tables,
    const torch::Tensor& local_w,
    const torch::Tensor& positions_all,
    torch::Tensor& local_scores,
    int64_t tok0,
    int64_t local_toks,
    int64_t per_req_q,
    int64_t ratio,
    int64_t committed,
    int64_t table_req_base) {
  if ((per_req_q != 6 && per_req_q != 8 && per_req_q != 10) || local_toks <= 0 || !local_scores.defined()) return;  // W9R_FIX_IDX_HOST_Q6_Q8_Q10
  torch::DeviceGuard guard(local_scores.device());
  const torch::Tensor lq = local_q.is_contiguous() ? local_q : local_q.contiguous();
  const torch::Tensor ic = index_cache.is_contiguous() ? index_cache : index_cache.contiguous();
  const torch::Tensor it = (req_index_tables.dim() == 1 ? req_index_tables.unsqueeze(0) : req_index_tables).contiguous();
  const torch::Tensor lw = local_w.is_contiguous() ? local_w : local_w.contiguous();
  const torch::Tensor pa = positions_all.is_contiguous() ? positions_all : positions_all.contiguous();
  const auto stream = current_musa_stream(local_scores.device());
  const int64_t num_blocks = ic.size(0);
  const int64_t block_size = ic.size(1);
  const int64_t tbl_rows = it.size(0);
  const int64_t tbl_cols = it.size(1);

  auto dispatch_pos = [&](auto* score_ptr, auto* tbl_ptr) {
    using ScoreT = std::remove_pointer_t<decltype(score_ptr)>;
    using TableT = std::remove_const_t<std::remove_pointer_t<decltype(tbl_ptr)>>;
    const int64_t total_reqs = (per_req_q > 0) ? (pa.numel() / per_req_q) : int64_t{0};
    const int32_t w10e_t2l_idx = w10e_tree_2l_active_for_batch(total_reqs, per_req_q);
    if (pa.scalar_type() == torch::kInt64) {
      w8o_tree_2b_fix_idx_scores_kernel<ScoreT, TableT, int64_t><<<static_cast<uint32_t>(local_toks), 128, 0, stream>>>(
          lq.data_ptr<c10::BFloat16>(), ic.data_ptr<c10::BFloat16>(), tbl_ptr,
          lw.data_ptr<c10::BFloat16>(), pa.data_ptr<int64_t>(), score_ptr,
          tok0, per_req_q, ratio, committed, block_size, num_blocks, tbl_cols, table_req_base, tbl_rows, w10e_t2l_idx);
    } else {
      w8o_tree_2b_fix_idx_scores_kernel<ScoreT, TableT, int32_t><<<static_cast<uint32_t>(local_toks), 128, 0, stream>>>(
          lq.data_ptr<c10::BFloat16>(), ic.data_ptr<c10::BFloat16>(), tbl_ptr,
          lw.data_ptr<c10::BFloat16>(), pa.data_ptr<int32_t>(), score_ptr,
          tok0, per_req_q, ratio, committed, block_size, num_blocks, tbl_cols, table_req_base, tbl_rows, w10e_t2l_idx);
    }
  };
  auto dispatch_tbl = [&](auto* score_ptr) {
    if (it.scalar_type() == torch::kInt32) {
      dispatch_pos(score_ptr, it.data_ptr<int32_t>());
    } else {
      dispatch_pos(score_ptr, it.data_ptr<int64_t>());
    }
  };
  if (local_scores.scalar_type() == torch::kBFloat16) {
    dispatch_tbl(local_scores.data_ptr<c10::BFloat16>());
  } else {
    dispatch_tbl(local_scores.data_ptr<float>());
  }
  check_musa_kernel_launch("w8o_tree_2b_fix_idx_scores");
}

torch::Tensor v13_w8o_linear_scatter_starts(
    const torch::Tensor& positions,
    int64_t num_reqs,
    int64_t per_req_q) {
  torch::DeviceGuard guard(positions.device());
  const torch::Tensor p = positions.contiguous();
  const int64_t total = num_reqs * per_req_q;
  torch::Tensor out = torch::empty({total}, p.options().dtype(torch::kInt64));
  const auto stream = current_musa_stream(p.device());
  const uint32_t blocks = static_cast<uint32_t>((total + 63) / 64);
  if (p.scalar_type() == torch::kInt64) {
    w8o_linear_scatter_starts_kernel<int64_t><<<blocks, 64, 0, stream>>>(
        p.data_ptr<int64_t>(), out.data_ptr<int64_t>(), num_reqs, per_req_q);
  } else {
    w8o_linear_scatter_starts_kernel<int32_t><<<blocks, 64, 0, stream>>>(
        p.data_ptr<int32_t>(), out.data_ptr<int64_t>(), num_reqs, per_req_q);
  }
  check_musa_kernel_launch("w8o_linear_scatter_starts");
  return out;
}

// Wave 8W: Build [B*10] chained Pass-2 DSpark inputs [anchor, a0..a4, noise*4] on GPU
template <typename TokT, typename PosT>
__global__ void w8w_build_chained_pass2_inputs_kernel(
    const TokT* __restrict__ in_tokens,
    const PosT* __restrict__ in_positions,
    const int64_t* __restrict__ pass1_ids,
    int64_t* __restrict__ out_tokens2,
    int64_t* __restrict__ out_positions2,
    int64_t B,
    int64_t out_cols) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = B * 10;
  if (idx >= total) return;
  const int64_t b = idx / 10;
  const int64_t j = idx - b * 10;
  const int64_t p0 = static_cast<int64_t>(in_positions[b * 5]);
  out_positions2[idx] = p0 + j;
  if (j == 0) {
    out_tokens2[idx] = static_cast<int64_t>(in_tokens[b * 5 + 0]);
  } else if (j <= 5) {
    out_tokens2[idx] = pass1_ids[b * out_cols + (j - 1)];
  } else {
    out_tokens2[idx] = static_cast<int64_t>(in_tokens[b * 5 + 1]);
  }
}

void v13_w8w_build_chained_pass2_inputs(
    const torch::Tensor& in_tokens,
    const torch::Tensor& in_positions,
    const torch::Tensor& pass1_ids,
    torch::Tensor& out_tokens2,
    torch::Tensor& out_positions2) {
  CHECK_EQ(pass1_ids.dim(), 2);
  const int64_t B = pass1_ids.size(0);
  const int64_t out_cols = pass1_ids.size(1);
  CHECK_GE(out_cols, 5);
  CHECK_EQ(in_tokens.numel(), B * 5);
  CHECK_EQ(in_positions.numel(), B * 5);
  CHECK_EQ(out_tokens2.numel(), B * 10);
  CHECK_EQ(out_positions2.numel(), B * 10);
  const auto stream = current_musa_stream(in_tokens.device());
  const uint32_t blocks = static_cast<uint32_t>((B * 10 + 63) / 64);
  if (in_tokens.scalar_type() == torch::kInt64 && in_positions.scalar_type() == torch::kInt64) {
    w8w_build_chained_pass2_inputs_kernel<int64_t, int64_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int64_t>(), in_positions.data_ptr<int64_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else if (in_tokens.scalar_type() == torch::kInt32 && in_positions.scalar_type() == torch::kInt64) {
    w8w_build_chained_pass2_inputs_kernel<int32_t, int64_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int32_t>(), in_positions.data_ptr<int64_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else if (in_tokens.scalar_type() == torch::kInt64 && in_positions.scalar_type() == torch::kInt32) {
    w8w_build_chained_pass2_inputs_kernel<int64_t, int32_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int64_t>(), in_positions.data_ptr<int32_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  } else {
    w8w_build_chained_pass2_inputs_kernel<int32_t, int32_t><<<blocks, 64, 0, stream>>>(
        in_tokens.data_ptr<int32_t>(), in_positions.data_ptr<int32_t>(),
        pass1_ids.data_ptr<int64_t>(), out_tokens2.data_ptr<int64_t>(),
        out_positions2.data_ptr<int64_t>(), B, out_cols);
  }
  check_musa_kernel_launch("w8w_build_chained_pass2_inputs");
}

// W8X_MIN_MARGIN_KERNEL
__global__ void w8x_dspark_reduce_tp_min_margin_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_out,
    int64_t* __restrict__ tokens_out,
    float* __restrict__ min_margin_buf,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    int64_t col,
    int64_t out_margin_col) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  prev_out[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + col] = static_cast<int64_t>(bi1);
  float margin = (bi2 == 0x7fffffff) ? 100.0f : (bv1 - bv2);
  if (margin < 0.0f) margin = 0.0f;
  if (margin > 100.0f) margin = 100.0f;
  float mm = (col == 0) ? margin : fminf(min_margin_buf[b], margin);
  min_margin_buf[b] = mm;
  if (out_margin_col >= 0 && out_margin_col < out_cols) {
    tokens_out[b * out_cols + out_margin_col] =
        static_cast<int64_t>(mm * 1000.0f + 0.5f);
  }
}

void v13_w8x_dspark_reduce_tp_min_margin(
    const torch::Tensor& gathered,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    torch::Tensor& min_margin_buf,
    int64_t col,
    int64_t out_margin_col) {
  CHECK_EQ(gathered.dim(), 3);
  const int64_t world = gathered.size(0);
  const int64_t B = gathered.size(1);
  CHECK_EQ(gathered.size(2), 4);
  CHECK_EQ(tokens_out.dim(), 2);
  CHECK_EQ(tokens_out.size(0), B);
  const int64_t out_cols = tokens_out.size(1);
  const torch::Tensor gp = gathered.contiguous();
  const auto stream = current_musa_stream(gp.device());
  w8x_dspark_reduce_tp_min_margin_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      gp.data_ptr<int32_t>(),
      prev_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      min_margin_buf.data_ptr<float>(),
      world, B, out_cols, col, out_margin_col);
  check_musa_kernel_launch("w8x_dspark_reduce_tp_min_margin");
}

// ============================================================================
// Fused Non-Greedy TP-Sharded Penalty + Top-K / Merge Top-P / Sparse Verify
// ============================================================================
namespace {

__device__ __forceinline__ uint16_t ng_f32_to_bf16_bits(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float ng_bf16_bits_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ng_read_param_f32(const void* ptr,
                                                   int64_t idx,
                                                   bool is_bf16) {
  if (is_bf16) {
    return ng_bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
  }
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ uint16_t ng_bf16_to_ordered_u16(uint16_t b) {
  if ((b & 0x7fffu) > 0x7f80u) {
    return 0u;  // NaN -> lowest
  }
  if (b == 0x8000u) {
    b = 0x0000u;  // -0.0 -> +0.0
  }
  return (b & 0x8000u) ? static_cast<uint16_t>(~b)
                       : static_cast<uint16_t>(b ^ 0x8000u);
}

__device__ __forceinline__ bool ng_cand_better(float va,
                                               int32_t ia,
                                               float vb,
                                               int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float mk_splitmix64_u01(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// Wave 4B: Multi-block (P=8 chunks/row -> 8*M blocks) zero-atomic 4-pass 16-bin
// warp-reduced radix top-K kernel. 100% read-only on local_logits, 100% bit-exact.
// Wave 8.2: 1-Kernel SMEM 2-Pass 256-Bin Radix Local Penalty + Top-K (V_local <= 16384, k_out <= 64).
// 100% bit-exact with v13_local_penalty_topk_chunk8 + merge8, ZERO 512-elem bitonic sort, ZERO 2nd kernel!
__device__ __forceinline__ uint16_t mk_desc16_to_bf16_bits(uint16_t d) {
  const uint16_t ord = static_cast<uint16_t>(~d);
  return (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                         : static_cast<uint16_t>(~ord);
}

__global__ void __launch_bounds__(512) mk_local_penalty_topk_bf16_radix256_kernel(
    const uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t hs = wid & 3;
  const int32_t len = static_cast<int32_t>(V_local);

  __shared__ uint16_t s_chunk[16384];
  __shared__ uint32_t hp[4][256];
  __shared__ uint32_t s_wsum[16];
  __shared__ uint32_t s_wbase[16];
  __shared__ uint32_t s_b0, s_rem0, s_thresh16, s_gt_cnt, s_need_ties, s_mode;
  __shared__ uint32_t s_gt_cur;
  __shared__ int32_t s_eq_written, s_saw_tok0;

  const uint16_t* g_row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  if (((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u) && ((len & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_row);
    uint4* s_v = reinterpret_cast<uint4*>(s_chunk);
    const int32_t nvec = len >> 3;
    for (int32_t i = tid; i < nvec; i += 512) {
      s_v[i] = __ldg(g_v + i);
    }
  } else {
    for (int32_t c = tid; c < len; c += 512) {
      s_chunk[c] = g_row[c];
    }
  }
  for (int32_t i = tid; i < 4 * 256; i += 512) {
    hp[i >> 8][i & 255] = 0u;
  }
  __syncthreads();

  // Step 1: Exact local-shard penalties (fast-skipped when fp==0 && pp==0 && rp==1).
  const bool has_fp = (freq_pen != nullptr && pres_pen != nullptr &&
                       unique_ids != nullptr && unique_counts != nullptr &&
                       max_unique > 0);
  const bool has_rep = (rep_pen != nullptr && unique_ids != nullptr && max_unique > 0);
  if (has_fp || has_rep) {
    const float fp = has_fp ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp = has_fp ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    if (fp != 0.0f || pp != 0.0f || rp != 1.0f) {
      if (tid == 0) s_saw_tok0 = 0;
      __syncthreads();
      int64_t u_len = max_unique;
      if (unique_lens != nullptr) {
        int64_t l = static_cast<int64_t>(unique_lens[r]);
        if (l < 0) l = 0;
        if (l < u_len) u_len = l;
      }
      const int64_t* u_ids = unique_ids + r * max_unique;
      const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
      const int64_t g_lo = vocab_offset;
      const int64_t g_hi = vocab_offset + V_local;
      for (int64_t j = tid; j < u_len; j += 512) {
        const int64_t tok = u_ids[j];
        if (tok == 0) s_saw_tok0 = 1;
        if (tok >= g_lo && tok < g_hi) {
          const int32_t col = static_cast<int32_t>(tok - g_lo);
          float s = ng_bf16_bits_to_f32(s_chunk[col]);
          if (has_fp) {
            const int32_t c = u_cnts[j];
            const float c_fp = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
            if (c > 0) s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
          if (has_rep) {
            s = (s < 0.0f) ? (s * rp) : (s / rp);
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
          }
          s_chunk[col] = ng_f32_to_bf16_bits(s);
        }
      }
      __syncthreads();
      if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
          len > 0 && s_saw_tok0 == 0) {
        float s = ng_bf16_bits_to_f32(s_chunk[0]);
        s = (s < 0.0f) ? (s * rp) : (s / rp);
        s_chunk[0] = ng_f32_to_bf16_bits(s);
      }
      __syncthreads();
    }
  }

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  // Step 2: Convert in-place to descending uint16 (largest -> 0, NaN -> 0xFFFF) + 256-bin Pass-0 hist!
  for (int32_t c = tid; c < len; c += 512) {
    uint16_t b = s_chunk[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
    }
    const uint16_t d16 = static_cast<uint16_t>(~ng_bf16_to_ordered_u16(b));
    s_chunk[c] = d16;
    atomicAdd(&hp[hs][d16 >> 8], 1u);
  }
  __syncthreads();

  // Pass-0 prefix scan over 256 bins (8 warps, tid < 256).
  uint32_t bc0 = 0u, sc0 = 0u;
  if (tid < 256) {
    bc0 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid];
    sc0 = bc0;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, sc0, off);
      if (lane >= off) sc0 += up;
    }
    if (lane == 31) s_wsum[wid] = sc0;
  }
  __syncthreads();
  if (wid == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
  }
  if (tid == 0) {
    s_mode = 0u;
    s_gt_cnt = 0u;
    s_need_ties = 0u;
    s_gt_cur = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint32_t uk = static_cast<uint32_t>(k_out);
  if (tid < 256) {
    const uint32_t incl = sc0 + s_wbase[wid];
    const uint32_t excl = incl - bc0;
    if (excl < uk && incl >= uk) {
      s_b0 = static_cast<uint32_t>(tid);
      s_rem0 = uk - excl;
      s_gt_cnt = excl;
      if (bc0 == (uk - excl)) {
        s_thresh16 = (static_cast<uint32_t>(tid) << 8) | 0xFFu;
        s_mode = 2u;  // exact cut at bin boundary: take all d16 <= thresh16
      }
    }
  }
  __syncthreads();

  // Pass-1: refine lower 8 bits only for elements inside bin s_b0.
  if (s_mode == 0u) {
    for (int32_t i = tid; i < 4 * 256; i += 512) hp[i >> 8][i & 255] = 0u;
    __syncthreads();
    const uint32_t b0 = s_b0;
    for (int32_t c = tid; c < len; c += 512) {
      const uint32_t d16 = s_chunk[c];
      if ((d16 >> 8) == b0) {
        atomicAdd(&hp[hs][d16 & 0xFFu], 1u);
      }
    }
    __syncthreads();
    uint32_t bc1 = 0u, sc1 = 0u;
    if (tid < 256) {
      bc1 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid];
      sc1 = bc1;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, sc1, off);
        if (lane >= off) sc1 += up;
      }
      if (lane == 31) s_wsum[wid] = sc1;
    }
    __syncthreads();
    if (wid == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
    }
    __syncthreads();
    if (tid < 256) {
      const uint32_t rem0 = s_rem0;
      const uint32_t incl = sc1 + s_wbase[wid];
      const uint32_t excl = incl - bc1;
      if (excl < rem0 && incl >= rem0) {
        s_thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
        s_gt_cnt = s_gt_cnt + excl;
        s_need_ties = rem0 - excl;
        if (bc1 == (rem0 - excl)) s_mode = 2u;
      }
    }
    __syncthreads();
  }

  // Step 3: Collect strictly-greater (or <= thresh16 if exact boundary) + deterministic ascending-ID ties!
  const uint32_t mode = s_mode;
  const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
  const uint32_t gt_cnt = s_gt_cnt;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (mode == 2u) {
    for (int32_t c = tid; c < len; c += 512) {
      const uint16_t d16 = s_chunk[c];
      if (d16 <= thresh16) {
        const uint32_t pos = atomicAdd(&s_gt_cur, 1u);
        if (pos < uk) {
          const bool is_nan = (d16 >= 0xFF81u);
          out_row[pos * 2] = __float_as_int(is_nan ? -INFINITY : ng_bf16_bits_to_f32(mk_desc16_to_bf16_bits(d16)));
          out_row[pos * 2 + 1] = is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
  } else {
    if (gt_cnt > 0u) {
      for (int32_t c = tid; c < len; c += 512) {
        const uint16_t d16 = s_chunk[c];
        if (d16 < thresh16) {
          const uint32_t pos = atomicAdd(&s_gt_cur, 1u);
          if (pos < gt_cnt) {
            const bool is_nan = (d16 >= 0xFF81u);
            out_row[pos * 2] = __float_as_int(is_nan ? -INFINITY : ng_bf16_bits_to_f32(mk_desc16_to_bf16_bits(d16)));
            out_row[pos * 2 + 1] = is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
          }
        }
      }
      __syncthreads();
    }
    const uint32_t lane_mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int32_t base = 0; base < len; base += 512) {
      if (s_eq_written >= need_ties) break;
      const int32_t c = base + tid;
      const bool match = (c < len) && (s_chunk[c] == thresh16);
      const uint32_t bm = __ballot_sync(0xffffffffu, match);
      const int32_t w_tot = __popc(bm);
      const int32_t w_rank = __popc(bm & lane_mask_lt);
      if (lane == 0) s_wsum[wid] = static_cast<uint32_t>(w_tot);
      __syncthreads();
      if (wid == 0) {
        uint32_t ws = (lane < 16) ? s_wsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 16; off <<= 1) {
          const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < 16) s_wbase[lane] = wi - ws;
        if (lane == 15) s_wsum[0] = wi;
      }
      __syncthreads();
      const int32_t prev_w = s_eq_written;
      if (match) {
        const int32_t tie_idx = prev_w + static_cast<int32_t>(s_wbase[wid]) + w_rank;
        if (tie_idx < need_ties) {
          const int32_t pos = static_cast<int32_t>(gt_cnt) + tie_idx;
          const bool is_nan = (thresh16 >= 0xFF81u);
          out_row[pos * 2] = __float_as_int(is_nan ? -INFINITY : ng_bf16_bits_to_f32(mk_desc16_to_bf16_bits(thresh16)));
          out_row[pos * 2 + 1] = is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
        }
      }
      __syncthreads();
      if (tid == 0) {
        s_eq_written = prev_w + static_cast<int32_t>(s_wsum[0]);
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256) v13_local_penalty_topk_chunk8_kernel(
    const uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ tmp_packed,
    int64_t M,
    int64_t V_local,
    int64_t chunk_len,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t r = blk >> 3;
  const int64_t p = blk & 7;
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t c_start = p * chunk_len;
  const int64_t c_end = (c_start + chunk_len < V_local) ? (c_start + chunk_len) : V_local;
  const int32_t len = static_cast<int32_t>(c_end > c_start ? (c_end - c_start) : 0);
  int32_t* out_row = tmp_packed + blk * static_cast<int64_t>(k_out) * 2;
  if (len <= 0) {
    for (int32_t i = tid; i < k_out; i += 256) {
      out_row[i * 2] = __float_as_int(-INFINITY);
      out_row[i * 2 + 1] = -1;
    }
    return;
  }

  __shared__ uint16_t s_chunk[2048];
  __shared__ uint16_t s_ord[2048];
  __shared__ uint64_t s_whist[8][4];
  __shared__ int32_t s_wcnt[8];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_prefix_val;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  const uint16_t* g_chunk = local_logits + r * V_local + c_start;
  if (((reinterpret_cast<uintptr_t>(g_chunk) & 15u) == 0u) && ((len & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_chunk);
    uint4* s_v = reinterpret_cast<uint4*>(s_chunk);
    const int32_t nvec = len >> 3;
    for (int32_t i = tid; i < nvec; i += 256) {
      s_v[i] = g_v[i];
    }
  } else {
    for (int32_t c = tid; c < len; c += 256) {
      s_chunk[c] = g_chunk[c];
    }
  }
  __syncthreads();

  // Step 1: Exact local-shard penalties on tokens falling in this chunk.
  const bool has_fp = (freq_pen != nullptr && pres_pen != nullptr &&
                       unique_ids != nullptr && unique_counts != nullptr &&
                       max_unique > 0);
  const bool has_rep = (rep_pen != nullptr && unique_ids != nullptr &&
                        max_unique > 0);
  if (has_fp || has_rep) {
    const float fp = has_fp ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp = has_fp ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    if (fp != 0.0f || pp != 0.0f || rp != 1.0f) {
    if (tid == 0) s_saw_tok0 = 0;
    __syncthreads();
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[r]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + r * max_unique;
    const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
    const int64_t g_lo = vocab_offset + c_start;
    const int64_t g_hi = vocab_offset + c_end;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok == 0 && p == 0) {
        s_saw_tok0 = 1;
      }
      if (tok >= g_lo && tok < g_hi) {
        const int32_t col = static_cast<int32_t>(tok - g_lo);
        float s = ng_bf16_bits_to_f32(s_chunk[col]);
        if (has_fp) {
          const int32_t c = u_cnts[j];
          const float c_fp = ng_bf16_bits_to_f32(
              ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
          if (c > 0) {
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
        }
        if (has_rep) {
          s = (s < 0.0f) ? (s * rp) : (s / rp);
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
        }
        s_chunk[col] = ng_f32_to_bf16_bits(s);
      }
    }
    __syncthreads();
    if (tid == 0 && p == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
        len > 0 && s_saw_tok0 == 0) {
      float s = ng_bf16_bits_to_f32(s_chunk[0]);
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      s_chunk[0] = ng_f32_to_bf16_bits(s);
    }
    __syncthreads();
    }
  }

  // Step 2: Temperature scaling + compute ordered_u16 in SMEM.
  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  if (len <= k_out) {
    for (int32_t i = tid; i < k_out; i += 256) {
      if (i < len) {
        uint16_t b = s_chunk[i];
        if (apply_temp) b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
        out_row[i * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[i * 2 + 1] = static_cast<int32_t>(vocab_offset + c_start + i);
      } else {
        out_row[i * 2] = __float_as_int(-INFINITY);
        out_row[i * 2 + 1] = -1;
      }
    }
    return;
  }

  // Load up to 8 elements per thread into registers while computing temp + ordered key!
  uint16_t r_ord[8];
  int32_t n_mine = 0;
  for (int32_t c = tid; c < len; c += 256) {
    uint16_t b = s_chunk[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      s_chunk[c] = b;
    }
    const uint16_t o = ng_bf16_to_ordered_u16(b);
    s_ord[c] = o;
    r_ord[n_mine++] = o;
  }
  if (tid == 0) {
    s_prefix_val = 0u;
    s_gt_count = 0u;
  }
  __syncthreads();

  // Step 3: 4-pass 16-bin ZERO-ATOMIC warp-reduced radix selection (bits 12, 8, 4, 0).
  uint32_t prefix_mask = 0u;
  uint32_t prefix_val = 0u;
  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(12 - pass * 4);
    uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL, h3 = 0ULL;
    for (int i = 0; i < n_mine; ++i) {
      const uint32_t o = static_cast<uint32_t>(r_ord[i]);
      if ((o & prefix_mask) == prefix_val) {
        const uint32_t nib = (o >> shift) & 0xFu;
        const uint32_t grp = nib >> 2;
        const uint64_t add = 1ULL << ((nib & 3u) * 16u);
        if (grp == 0u) h0 += add;
        else if (grp == 1u) h1 += add;
        else if (grp == 2u) h2 += add;
        else h3 += add;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      h0 += __shfl_down_sync(0xffffffffu, h0, off);
      h1 += __shfl_down_sync(0xffffffffu, h1, off);
      h2 += __shfl_down_sync(0xffffffffu, h2, off);
      h3 += __shfl_down_sync(0xffffffffu, h3, off);
    }
    if (lane == 0) {
      s_whist[warp][0] = h0;
      s_whist[warp][1] = h1;
      s_whist[warp][2] = h2;
      s_whist[warp][3] = h3;
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t bins[16];
      #pragma unroll
      for (int b = 0; b < 16; ++b) bins[b] = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint64_t v0 = s_whist[w][0], v1 = s_whist[w][1], v2 = s_whist[w][2], v3 = s_whist[w][3];
        bins[0]  += static_cast<uint32_t>(v0 & 0xFFFFu);
        bins[1]  += static_cast<uint32_t>((v0 >> 16) & 0xFFFFu);
        bins[2]  += static_cast<uint32_t>((v0 >> 32) & 0xFFFFu);
        bins[3]  += static_cast<uint32_t>((v0 >> 48) & 0xFFFFu);
        bins[4]  += static_cast<uint32_t>(v1 & 0xFFFFu);
        bins[5]  += static_cast<uint32_t>((v1 >> 16) & 0xFFFFu);
        bins[6]  += static_cast<uint32_t>((v1 >> 32) & 0xFFFFu);
        bins[7]  += static_cast<uint32_t>((v1 >> 48) & 0xFFFFu);
        bins[8]  += static_cast<uint32_t>(v2 & 0xFFFFu);
        bins[9]  += static_cast<uint32_t>((v2 >> 16) & 0xFFFFu);
        bins[10] += static_cast<uint32_t>((v2 >> 32) & 0xFFFFu);
        bins[11] += static_cast<uint32_t>((v2 >> 48) & 0xFFFFu);
        bins[12] += static_cast<uint32_t>(v3 & 0xFFFFu);
        bins[13] += static_cast<uint32_t>((v3 >> 16) & 0xFFFFu);
        bins[14] += static_cast<uint32_t>((v3 >> 32) & 0xFFFFu);
        bins[15] += static_cast<uint32_t>((v3 >> 48) & 0xFFFFu);
      }
      uint32_t acc = s_gt_count;
      uint32_t win = 0u;
      for (int b = 15; b >= 0; --b) {
        if (acc + bins[b] >= static_cast<uint32_t>(k_out)) {
          win = static_cast<uint32_t>(b);
          break;
        }
        acc += bins[b];
      }
      s_gt_count = acc;
      s_prefix_val = prefix_val | (win << shift);
      if (pass == 3) {
        s_need_ties = static_cast<uint32_t>(k_out) - acc;
        s_gt_cursor = 0u;
        s_eq_written = 0;
      }
    }
    __syncthreads();
    prefix_mask |= (0xFu << shift);
    prefix_val = s_prefix_val;
  }

  const uint16_t thresh_ord = static_cast<uint16_t>(prefix_val);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  // Step 4a: Collect strictly-greater elements (at most k_out-1 <= 63 hits).
  if (gt_count > 0u) {
    for (int32_t c = tid; c < len; c += 256) {
      if (s_ord[c] > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(s_chunk[c]));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c_start + c);
        }
      }
    }
    __syncthreads();
  }

  // Step 4b: Deterministic ascending-ID tie collection via warp __ballot_sync (<= 8 iters!).
  const uint32_t lane_mask_lt = (1u << lane) - 1u;
  for (int32_t base = 0; base < len; base += 256) {
    if (s_eq_written >= need_ties) break;
    const int32_t c = base + tid;
    const bool match = (c < len) && (s_ord[c] == thresh_ord);
    const uint32_t bm = __ballot_sync(0xffffffffu, match);
    const int32_t w_tot = __popc(bm);
    const int32_t w_rank = __popc(bm & lane_mask_lt);
    if (lane == 0) s_wcnt[warp] = w_tot;
    __syncthreads();
    int32_t w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += s_wcnt[w];
    const int32_t prev_w = s_eq_written;
    if (match && (prev_w + w_off + w_rank) < need_ties) {
      const int32_t pos = static_cast<int32_t>(gt_count) + prev_w + w_off + w_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(s_chunk[c]));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c_start + c);
    }
    __syncthreads();
    if (tid == 0) {
      int32_t tot_iter = 0;
      for (int w = 0; w < 8; ++w) tot_iter += s_wcnt[w];
      s_eq_written = prev_w + tot_iter;
    }
    __syncthreads();
  }
}

// Kernel 2: Merge 8 chunks * k_out (<= 512) candidates per row into exact top-k_out.
__global__ void __launch_bounds__(256) v13_local_penalty_topk_merge8_kernel(
    const int32_t* __restrict__ tmp_packed,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int32_t k_out,
    int32_t P) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t N = 8 * k_out;
  const int32_t* in_row = tmp_packed + r * static_cast<int64_t>(N) * 2;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];
  for (int idx = tid; idx < P; idx += 256) {
    if (idx < N) {
      const float v = __int_as_float(in_row[idx * 2]);
      const int32_t id = in_row[idx * 2 + 1];
      if (id >= 0 && !isnan(v)) {
        s_v[idx] = v;
        s_i[idx] = id;
      } else {
        s_v[idx] = -INFINITY;
        s_i[idx] = 0x7fffffff;
      }
    } else {
      s_v[idx] = -INFINITY;
      s_i[idx] = 0x7fffffff;
    }
  }
  __syncthreads();

  // Wave 9.5b: Relative-max 256-bin filter + 1-warp 64-elem register bitonic sort!
  bool m8_fast_sorted = false;
  if (P <= 512 && k_out <= 64 && N > 64) {
    __shared__ uint32_t m8h[256];
    __shared__ uint32_t m8wsum[8];
    __shared__ uint32_t m8wbase[8];
    __shared__ uint32_t m8_cut;
    __shared__ uint32_t m8_cnt;
    __shared__ uint32_t m8_max_asc;
    __shared__ float m8v64[64];
    __shared__ int32_t m8i64[64];
    auto m8_to_asc = [](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 0u;
      if (isinf(v)) return 0xffffffffu;
      uint32_t u = __float_as_uint(v);
      if (u == 0x80000000u) u = 0u;
      return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    uint32_t lmax = 0u;
    for (int idx = tid; idx < N; idx += 256) {
      const uint32_t a = m8_to_asc(s_v[idx], s_i[idx]);
      if (a > lmax) lmax = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o = __shfl_xor_sync(0xffffffffu, lmax, off, 32);
      if (o > lmax) lmax = o;
    }
    if ((tid & 31) == 0) m8wsum[tid >> 5] = lmax;
    m8h[tid] = 0u;
    if (tid == 0) { m8_cut = 255u; m8_cnt = 0u; }
    __syncthreads();
    if (tid < 32) {
      uint32_t m = (tid < 8) ? m8wsum[tid] : 0u;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, m, off, 32);
        if (o > m) m = o;
      }
      if (tid == 0) m8_max_asc = m;
    }
    __syncthreads();
    const uint32_t max_asc = m8_max_asc;
    auto m8_bin = [max_asc, &m8_to_asc](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 255u;
      if (isinf(v)) return 0u;
      const uint32_t asc = m8_to_asc(v, id);
      const uint32_t diff = (max_asc >= asc) ? (max_asc - asc) : 0u;
      const uint32_t b = diff >> 15;
      return (b < 255u) ? b : 255u;
    };
    for (int idx = tid; idx < N; idx += 256) {
      atomicAdd(&m8h[m8_bin(s_v[idx], s_i[idx])], 1u);
    }
    __syncthreads();
    const int w = tid >> 5;
    const int ln = tid & 31;
    uint32_t bc = m8h[tid];
    uint32_t sc = bc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (ln >= off) sc += up;
    }
    if (ln == 31) m8wsum[w] = sc;
    __syncthreads();
    if (w == 0) {
      uint32_t ws = (ln < 8) ? m8wsum[ln] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (ln >= off) wi += up;
      }
      if (ln < 8) m8wbase[ln] = wi - ws;
    }
    __syncthreads();
    const uint32_t incl = sc + m8wbase[w];
    const uint32_t excl = incl - bc;
    if (excl < static_cast<uint32_t>(k_out) && incl >= static_cast<uint32_t>(k_out)) {
      m8_cut = static_cast<uint32_t>(tid);
      m8_cnt = incl;
    }
    __syncthreads();
    if (m8_cnt >= static_cast<uint32_t>(k_out) && m8_cnt <= 64u) {
      const uint32_t cut = m8_cut;
      if (tid == 0) m8wsum[0] = 0u;
      if (tid < 64) { m8v64[tid] = -INFINITY; m8i64[tid] = 0x7fffffff; }
      __syncthreads();
      for (int idx = tid; idx < N; idx += 256) {
        if (m8_bin(s_v[idx], s_i[idx]) <= cut) {
          uint32_t pos = atomicAdd(&m8wsum[0], 1u);
          if (pos < 64u) { m8v64[pos] = s_v[idx]; m8i64[pos] = s_i[idx]; }
        }
      }
      __syncthreads();
      if (tid < 32) {
        float v0 = m8v64[tid], v1 = m8v64[tid + 32];
        int32_t i0 = m8i64[tid], i1 = m8i64[tid + 32];
        auto cmp_shfl = [&](int k_st, int j_st) {
          for (int j = j_st; j > 0; j >>= 1) {
            if (j == 32) {
              const bool desc0 = ((tid & k_st) == 0);
              const bool a_bet = ng_cand_better(v0, i0, v1, i1);
              if (desc0 ? !a_bet : a_bet) {
                float tv = v0; v0 = v1; v1 = tv;
                int32_t ti = i0; i0 = i1; i1 = ti;
              }
            } else {
              const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
              const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
              const bool d0 = ((tid & k_st) == 0) == ((tid & j) == 0);
              const bool b0 = ng_cand_better(v0, i0, o0v, o0i);
              if (d0 ? !b0 : b0) { v0 = o0v; i0 = o0i; }
              const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
              const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
              const bool d1 = (((tid + 32) & k_st) == 0) == (((tid + 32) & j) == 0);
              const bool b1 = ng_cand_better(v1, i1, o1v, o1i);
              if (d1 ? !b1 : b1) { v1 = o1v; i1 = o1i; }
            }
          }
        };
        for (int k = 2; k <= 64; k <<= 1) cmp_shfl(k, k >> 1);
        s_v[tid] = v0; s_i[tid] = i0;
        s_v[tid + 32] = v1; s_i[tid + 32] = i1;
      }
      __syncthreads();
      m8_fast_sorted = true;
    }
  }
  // Wave 6: Register warp-shuffle bitonic sort for all j < 32 (cuts 35/45 barriers at P=512!).
  if (!m8_fast_sorted && P <= 512) {
    auto shfl_j_lt32 = [&](int k_stage, int start_j) {
      const int idx0 = tid;
      float v0 = (idx0 < P) ? s_v[idx0] : -INFINITY;
      int32_t i0 = (idx0 < P) ? s_i[idx0] : 0x7fffffff;
      const int idx1 = tid + 256;
      float v1 = (idx1 < P) ? s_v[idx1] : -INFINITY;
      int32_t i1 = (idx1 < P) ? s_i[idx1] : 0x7fffffff;
      const bool desc0 = ((idx0 & k_stage) == 0);
      const bool desc1 = ((idx1 & k_stage) == 0);
      for (int j = start_j; j > 0; j >>= 1) {
        const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
        const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
        const bool is_lo0 = ((idx0 & j) == 0);
        const bool keep_better0 = (desc0 == is_lo0);
        const bool a_bet0 = ng_cand_better(v0, i0, o0v, o0i);
        if (keep_better0 ? !a_bet0 : a_bet0) {
          v0 = o0v;
          i0 = o0i;
        }
        if (P > 256) {
          const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
          const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
          const bool is_lo1 = ((idx1 & j) == 0);
          const bool keep_better1 = (desc1 == is_lo1);
          const bool a_bet1 = ng_cand_better(v1, i1, o1v, o1i);
          if (keep_better1 ? !a_bet1 : a_bet1) {
            v1 = o1v;
            i1 = o1i;
          }
        }
      }
      if (idx0 < P) { s_v[idx0] = v0; s_i[idx0] = i0; }
      if (idx1 < P) { s_v[idx1] = v1; s_i[idx1] = i1; }
      __syncthreads();
    };
    for (int k = 2; k <= P; k <<= 1) {
      int j = k >> 1;
      for (; j >= 32; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
      if (j > 0) {
        shfl_j_lt32(k, j);
      }
    }
  } else {
    for (int k = 2; k <= P; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  for (int i = tid; i < k_out; i += 256) {
    out_row[i * 2] = __float_as_int(s_v[i]);
    out_row[i * 2 + 1] = (s_i[i] != 0x7fffffff) ? s_i[i] : -1;
  }
}

// Wave 4B: Vectorized pack/unpack of FP8 input + gate (weights f32 + ids i32) into 1 u8 buffer.
__global__ void __launch_bounds__(256) mk_pack_fp8_gate_u8_kernel(
    const uint8_t* __restrict__ fp8_in,
    const float* __restrict__ weights_f32,
    const int64_t* __restrict__ indices_i64,
    uint8_t* __restrict__ out_u8,
    int64_t rows,
    int64_t H,
    int64_t K) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t stride = H + K * 8;
  uint8_t* dst = out_u8 + r * stride;
  const uint4* src_v = reinterpret_cast<const uint4*>(fp8_in + r * H);
  uint4* dst_v = reinterpret_cast<uint4*>(dst);
  const int64_t nvec = H >> 4;
  for (int64_t i = tid; i < nvec; i += 256) {
    dst_v[i] = src_v[i];
  }
  if (tid < K) {
    float* w_dst = reinterpret_cast<float*>(dst + H);
    int32_t* i_dst = reinterpret_cast<int32_t*>(dst + H + K * 4);
    w_dst[tid] = weights_f32[r * K + tid];
    i_dst[tid] = static_cast<int32_t>(indices_i64[r * K + tid]);
  }
}

__global__ void __launch_bounds__(256) mk_unpack_fp8_gate_u8_kernel(
    const uint8_t* __restrict__ packed_all,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ weights_out,
    int64_t* __restrict__ indices_out,
    int64_t rows,
    int64_t H,
    int64_t K) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t stride = H + K * 8;
  const uint8_t* src = packed_all + r * stride;
  const uint4* src_v = reinterpret_cast<const uint4*>(src);
  uint4* dst_v = reinterpret_cast<uint4*>(fp8_out + r * H);
  const int64_t nvec = H >> 4;
  for (int64_t i = tid; i < nvec; i += 256) {
    dst_v[i] = src_v[i];
  }
  if (tid < K) {
    const float* w_src = reinterpret_cast<const float*>(src + H);
    const int32_t* i_src = reinterpret_cast<const int32_t*>(src + H + K * 4);
    weights_out[r * K + tid] = w_src[tid];
    indices_out[r * K + tid] = static_cast<int64_t>(i_src[tid]);
  }
}

__global__ void v13_local_penalty_topk_bf16_smem16k_kernel(
    const uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* g_row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint16_t s_row[16384];
  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  if (((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u) && ((V_local & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_row);
    uint4* s_v = reinterpret_cast<uint4*>(s_row);
    const int64_t nvec = V_local >> 3;
    for (int64_t i = tid; i < nvec; i += 256) {
      s_v[i] = g_v[i];
    }
  } else {
    for (int64_t c = tid; c < V_local; c += 256) {
      s_row[c] = g_row[c];
    }
  }
  __syncthreads();

  const bool has_fp = (freq_pen != nullptr && pres_pen != nullptr &&
                       unique_ids != nullptr && unique_counts != nullptr &&
                       max_unique > 0);
  const bool has_rep = (rep_pen != nullptr && unique_ids != nullptr &&
                        max_unique > 0);
  if (has_fp || has_rep) {
    if (tid == 0) s_saw_tok0 = 0;
    __syncthreads();
    const float fp = has_fp ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp = has_fp ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[r]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + r * max_unique;
    const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok == 0) {
        s_saw_tok0 = 1;
      }
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int64_t col = tok - vocab_offset;
        float s = ng_bf16_bits_to_f32(s_row[col]);
        if (has_fp) {
          const int32_t c = u_cnts[j];
          const float c_fp = ng_bf16_bits_to_f32(
              ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
          if (c > 0) {
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
        }
        if (has_rep) {
          s = (s < 0.0f) ? (s * rp) : (s / rp);
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
        }
        s_row[col] = ng_f32_to_bf16_bits(s);
      }
    }
    __syncthreads();
    if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
        V_local > 0 && s_saw_tok0 == 0) {
      float s = ng_bf16_bits_to_f32(s_row[0]);
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      s_row[0] = ng_f32_to_bf16_bits(s);
    }
    __syncthreads();
  }

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = s_row[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      s_row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(s_row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = s_row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) break;
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = s_row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

__global__ void v13_local_penalty_topk_bf16_kernel(
    uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  uint16_t* row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  // Step 1: Apply exact local-shard penalties in-place on `row` (matching
  // Sampler::apply_logits_processors order: freq+pres -> BF16 -> rep -> BF16).
  const bool has_fp = (freq_pen != nullptr && pres_pen != nullptr &&
                       unique_ids != nullptr && unique_counts != nullptr &&
                       max_unique > 0);
  const bool has_rep = (rep_pen != nullptr && unique_ids != nullptr &&
                        max_unique > 0);
  if (has_fp || has_rep) {
    if (tid == 0) s_saw_tok0 = 0;
    __syncthreads();
    const float fp = has_fp ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp = has_fp ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[r]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + r * max_unique;
    const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok == 0) {
        s_saw_tok0 = 1;
      }
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int64_t col = tok - vocab_offset;
        float s = ng_bf16_bits_to_f32(row[col]);
        if (has_fp) {
          const int32_t c = u_cnts[j];
          // Match logits_utils.cpp:31-32 exact two-step BF16 sub_ rounding.
          const float c_fp = ng_bf16_bits_to_f32(
              ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
          if (c > 0) {
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
        }
        if (has_rep) {
          s = (s < 0.0f) ? (s * rp) : (s / rp);
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
        }
        row[col] = ng_f32_to_bf16_bits(s);
      }
    }
    __syncthreads();
    // Exact parity with dense gather/scatter repetition penalty when
    // unique_token_ids is zero-padded beyond u_len (applies rep once to tok 0).
    if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
        V_local > 0 && s_saw_tok0 == 0) {
      float s = ng_bf16_bits_to_f32(row[0]);
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      row[0] = ng_f32_to_bf16_bits(s);
    }
    __syncthreads();
  }

  // Step 2: Apply temperature in-place (matching logits_utils::apply_temperatures)
  // and build pass-1 radix histogram over top 8 bits of ordered BF16.
  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  // Trivial small-shard fast path (V_local <= k_out).
  if (V_local <= static_cast<int64_t>(k_out)) {
    for (int32_t c = tid; c < k_out; c += 256) {
      if (static_cast<int64_t>(c) < V_local) {
        uint16_t b = row[c];
        if (apply_temp) {
          b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
        }
        out_row[c * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[c * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
      } else {
        out_row[c * 2] = __float_as_int(-INFINITY);
        out_row[c * 2 + 1] = -1;
      }
    }
    return;
  }

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = row[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  // Pass 2: low 8 bits histogram within s_hi_bin.
  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  // Pass 3a: Collect all strictly-greater elements (count == gt_count < k_out).
  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  // Pass 3b: Collect first `need_ties` elements with ord == thresh_ord in
  // strictly ascending global token ID order via deterministic SMEM scan.
  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) break;
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

// Wave 5D: One-shot per-slot initialization of GPU-resident local-vocab
// penalty table [max_slots, V_local] (uint16 encoded: 0=unseen, 1=prompt-only,
// 2..65535=generated count=e-1 saturating at 65535).
__global__ void v13_w5_penalty_table_init_slots_kernel(
    uint16_t* __restrict__ penalty_table,
    const int32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ init_mask,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t B,
    int64_t max_slots,
    int64_t V_local,
    int64_t max_unique,
    int64_t vocab_offset) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B) return;
  if (init_mask == nullptr || init_mask[b] == 0u) return;
  const int32_t slot = slot_ids[b];
  if (slot < 0 || static_cast<int64_t>(slot) >= max_slots) return;
  const int tid = static_cast<int>(threadIdx.x);
  uint16_t* row = penalty_table + static_cast<int64_t>(slot) * V_local;

  for (int64_t c = tid; c < V_local; c += 256) {
    row[c] = 0u;
  }
  __syncthreads();

  if (unique_ids != nullptr && max_unique > 0) {
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[b]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + b * max_unique;
    const int32_t* u_cnts =
        (unique_counts != nullptr) ? (unique_counts + b * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int32_t c = (u_cnts != nullptr) ? u_cnts[j] : 0;
        uint16_t enc = 1u;
        if (c > 0) {
          enc = (c >= 65534) ? static_cast<uint16_t>(65535u)
                             : static_cast<uint16_t>(1 + c);
        }
        row[tok - vocab_offset] = enc;
      }
    }
  }
}

// Wave 5D: Fused single-pass GPU penalty-table lookup + exact two-step BF16
// freq/pres/rep penalties + temperature + deterministic radix top-K.
// Capturable inside SampleVerifyGraph (strictly read-only on penalty_table).
__device__ __forceinline__ uint16_t w5_apply_pen_and_temp_bf16(
    uint16_t b,
    const uint16_t* pen_row,
    int64_t c,
    bool row_has_pen,
    bool row_has_fp,
    bool row_has_rep,
    float fp,
    float pp,
    float rp,
    bool apply_temp,
    float temp) {
  if (row_has_pen) {
    const uint16_t e = pen_row[c];
    if (e > 0u) {
      float s = ng_bf16_bits_to_f32(b);
      if (row_has_fp && e >= 2u) {
        const int32_t cnt = static_cast<int32_t>(e) - 1;
        // Match logits_utils.cpp:31-32 exact two-step BF16 sub_ rounding.
        const float c_fp = ng_bf16_bits_to_f32(
            ng_f32_to_bf16_bits(static_cast<float>(cnt) * fp));
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
      }
      if (row_has_rep) {
        s = (s < 0.0f) ? (s * rp) : (s / rp);
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
      }
      b = ng_f32_to_bf16_bits(s);
    }
  }
  if (apply_temp) {
    b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
  }
  return b;
}

__global__ void v13_local_penalty_topk_table_bf16_kernel(
    uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t B,
    int64_t Q,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const uint16_t* __restrict__ penalty_table,
    int64_t max_slots,
    const int32_t* __restrict__ slot_ids_b,
    const float* __restrict__ freq_pen_b,
    const float* __restrict__ pres_pen_b,
    const float* __restrict__ rep_pen_b,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t M = B * Q;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t seq = r / Q;
  uint16_t* row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  const int32_t slot =
      (slot_ids_b != nullptr && seq < B) ? slot_ids_b[seq] : -1;
  const bool valid_slot =
      (penalty_table != nullptr && slot >= 0 &&
       static_cast<int64_t>(slot) < max_slots);
  const float fp =
      (valid_slot && freq_pen_b != nullptr) ? freq_pen_b[seq] : 0.0f;
  const float pp =
      (valid_slot && pres_pen_b != nullptr) ? pres_pen_b[seq] : 0.0f;
  const float rp =
      (valid_slot && rep_pen_b != nullptr) ? rep_pen_b[seq] : 1.0f;
  const bool row_has_fp = valid_slot && (fp != 0.0f || pp != 0.0f);
  const bool row_has_rep = valid_slot && (rp != 1.0f);
  const bool row_has_pen = row_has_fp || row_has_rep;
  const uint16_t* pen_row =
      row_has_pen ? (penalty_table + static_cast<int64_t>(slot) * V_local)
                  : nullptr;

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);
  const bool mutate_row = row_has_pen || apply_temp;

  if (V_local <= static_cast<int64_t>(k_out)) {
    for (int32_t c = tid; c < k_out; c += 256) {
      if (static_cast<int64_t>(c) < V_local) {
        uint16_t b = row[c];
        if (mutate_row) {
          b = w5_apply_pen_and_temp_bf16(
              b, pen_row, c, row_has_pen, row_has_fp, row_has_rep,
              fp, pp, rp, apply_temp, temp);
        }
        out_row[c * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[c * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
      } else {
        out_row[c * 2] = __float_as_int(-INFINITY);
        out_row[c * 2 + 1] = -1;
      }
    }
    return;
  }

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = row[c];
    if (mutate_row) {
      b = w5_apply_pen_and_temp_bf16(
          b, pen_row, c, row_has_pen, row_has_fp, row_has_rep,
          fp, pp, rp, apply_temp, temp);
      row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) break;
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

// Wave 5D: Deterministic post-validate accepted-token update (runs strictly
// outside graph capture on compute_stream_). Sequential per-sequence thread 0
// handles duplicate accepted tokens within the same step with zero atomics.
__global__ void v13_w5_penalty_table_update_accepted_kernel(
    uint16_t* __restrict__ penalty_table,
    const int32_t* __restrict__ slot_ids,
    const int64_t* __restrict__ next_tokens,
    int64_t B,
    int64_t Q,
    int64_t max_slots,
    int64_t V_local,
    int64_t vocab_offset) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B || threadIdx.x != 0) return;
  const int32_t slot = slot_ids[b];
  if (slot < 0 || static_cast<int64_t>(slot) >= max_slots) return;
  uint16_t* row = penalty_table + static_cast<int64_t>(slot) * V_local;
  const int64_t* toks = next_tokens + b * Q;
  for (int64_t q = 0; q < Q; ++q) {
    const int64_t tok = toks[q];
    if (tok < 0) continue;
    if (tok >= vocab_offset && tok < vocab_offset + V_local) {
      const int64_t col = tok - vocab_offset;
      const uint16_t cur = row[col];
      if (cur == 0u) {
        row[col] = 2u;
      } else if (cur < 65535u) {
        row[col] = static_cast<uint16_t>(cur + 1u);
      }
    }
  }
}

// Wave 4D: Stateless Philox-4x32-10 PRNG (Salmon et al. SC11 constants) for
// TP8-lockstep in-graph sampling & rejection verify with 0 torch::rand / 0 AG.
__device__ __forceinline__ uint4 w4_philox4x32_10(uint4 ctr, uint2 key) {
  constexpr uint32_t kPhiloxM4x32A = 0xD2511F53u;
  constexpr uint32_t kPhiloxM4x32B = 0xCD9E8D57u;
  constexpr uint32_t kPhiloxW32A   = 0x9E3779B9u;
  constexpr uint32_t kPhiloxW32B   = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = __umulhi(kPhiloxM4x32A, ctr.x);
    const uint32_t lo0 = kPhiloxM4x32A * ctr.x;
    const uint32_t hi1 = __umulhi(kPhiloxM4x32B, ctr.z);
    const uint32_t lo1 = kPhiloxM4x32B * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kPhiloxW32A;
    key.y += kPhiloxW32B;
  }
  return ctr;
}

__device__ __forceinline__ float w4_philox_u01(uint32_t x) {
  return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

__global__ void v13_merge_topk_topp_sample_kernel(
    const int32_t* __restrict__ gathered,
    int64_t world,
    int64_t M,
    int32_t k_in,
    int32_t P,
    const int64_t* __restrict__ top_k,
    const void* __restrict__ top_p,
    bool top_p_bf16,
    const bool* __restrict__ do_sample,
    const float* __restrict__ uniform_rand,
    uint64_t rng_seed,
    int64_t* __restrict__ out_next_tokens,
    int32_t* __restrict__ out_sparse_ids,
    float* __restrict__ out_sparse_probs,
    const uint32_t* __restrict__ rng_meta = nullptr) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t N = static_cast<int32_t>(world) * k_in;

  __shared__ float s_v[2048];
  __shared__ int32_t s_i[2048];
  __shared__ float s_p[256];

  // Load world * k_in candidates for row r; pad up to power-of-2 P <= 2048.
  for (int idx = tid; idx < P; idx += 256) {
    if (idx < N) {
      const int32_t w = idx / k_in;
      const int32_t k = idx - w * k_in;
      const int64_t off =
          ((static_cast<int64_t>(w) * M + r) * static_cast<int64_t>(k_in) + k) *
          2;
      const float v = __int_as_float(gathered[off]);
      const int32_t id = gathered[off + 1];
      if (id >= 0 && !isnan(v)) {
        s_v[idx] = v;
        s_i[idx] = id;
      } else {
        s_v[idx] = -INFINITY;
        s_i[idx] = 0x7fffffff;
      }
    } else {
      s_v[idx] = -INFINITY;
      s_i[idx] = 0x7fffffff;
    }
  }
  __syncthreads();

  // Wave 9.5a: Relative-to-max fine mantissa 256-bin filter ((max_asc - asc) >> 15) reduces
  // 320 -> <=64 elements in 99.99% of rows, then 1 warp (ZERO __syncthreads) sorts top-64!
  bool mk_fast_sorted = false;
  if (P <= 512 && k_in <= 64 && N > 64) {
    __shared__ uint32_t mh[256];
    __shared__ uint32_t mwsum[8];
    __shared__ uint32_t mwbase[8];
    __shared__ uint32_t mb_cut;
    __shared__ uint32_t mk_cnt;
    __shared__ uint32_t m_max_asc;
    __shared__ float kv64[64];
    __shared__ int32_t ki64[64];
    auto f32_to_asc = [](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 0u;
      if (isinf(v)) return 0xffffffffu;
      uint32_t u = __float_as_uint(v);
      if (u == 0x80000000u) u = 0u;
      return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    uint32_t local_max = 0u;
    for (int idx = tid; idx < N; idx += 256) {
      const uint32_t a = f32_to_asc(s_v[idx], s_i[idx]);
      if (a > local_max) local_max = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o = __shfl_xor_sync(0xffffffffu, local_max, off, 32);
      if (o > local_max) local_max = o;
    }
    if ((tid & 31) == 0) mwsum[tid >> 5] = local_max;
    mh[tid] = 0u;
    if (tid == 0) { mb_cut = 255u; mk_cnt = 0u; }
    __syncthreads();
    if (tid < 32) {
      uint32_t m = (tid < 8) ? mwsum[tid] : 0u;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, m, off, 32);
        if (o > m) m = o;
      }
      if (tid == 0) m_max_asc = m;
    }
    __syncthreads();
    const uint32_t max_asc = m_max_asc;
    auto f32_hi8_desc = [max_asc, &f32_to_asc](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 255u;
      if (isinf(v)) return 0u;
      const uint32_t asc = f32_to_asc(v, id);
      const uint32_t diff = (max_asc >= asc) ? (max_asc - asc) : 0u;
      const uint32_t b = diff >> 15;
      return (b < 255u) ? b : 255u;
    };
    for (int idx = tid; idx < N; idx += 256) {
      atomicAdd(&mh[f32_hi8_desc(s_v[idx], s_i[idx])], 1u);
    }
    __syncthreads();
    const int w = tid >> 5;
    const int ln = tid & 31;
    uint32_t bc = mh[tid];
    uint32_t sc = bc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (ln >= off) sc += up;
    }
    if (ln == 31) mwsum[w] = sc;
    __syncthreads();
    if (w == 0) {
      uint32_t ws = (ln < 8) ? mwsum[ln] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (ln >= off) wi += up;
      }
      if (ln < 8) mwbase[ln] = wi - ws;
    }
    __syncthreads();
    const uint32_t incl = sc + mwbase[w];
    const uint32_t excl = incl - bc;
    if (excl < static_cast<uint32_t>(k_in) && incl >= static_cast<uint32_t>(k_in)) {
      mb_cut = static_cast<uint32_t>(tid);
      mk_cnt = incl;
    }
    __syncthreads();
    if (mk_cnt >= static_cast<uint32_t>(k_in) && mk_cnt <= 64u) {
      const uint32_t cut = mb_cut;
      if (tid == 0) mwsum[0] = 0u;
      if (tid < 64) { kv64[tid] = -INFINITY; ki64[tid] = 0x7fffffff; }
      __syncthreads();
      for (int idx = tid; idx < N; idx += 256) {
        if (f32_hi8_desc(s_v[idx], s_i[idx]) <= cut) {
          uint32_t pos = atomicAdd(&mwsum[0], 1u);
          if (pos < 64u) { kv64[pos] = s_v[idx]; ki64[pos] = s_i[idx]; }
        }
      }
      __syncthreads();
      // 1-warp 64-element bitonic sort (2 elems/lane, ZERO __syncthreads!)
      if (tid < 32) {
        float v0 = kv64[tid], v1 = kv64[tid + 32];
        int32_t i0 = ki64[tid], i1 = ki64[tid + 32];
        auto cmp_shfl = [&](int k_st, int j_st) {
          for (int j = j_st; j > 0; j >>= 1) {
            if (j == 32) {
              const bool desc0 = ((tid & k_st) == 0);
              const bool a_bet = ng_cand_better(v0, i0, v1, i1);
              if (desc0 ? !a_bet : a_bet) {
                float tv = v0; v0 = v1; v1 = tv;
                int32_t ti = i0; i0 = i1; i1 = ti;
              }
            } else {
              const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
              const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
              const bool d0 = ((tid & k_st) == 0) == ((tid & j) == 0);
              const bool b0 = ng_cand_better(v0, i0, o0v, o0i);
              if (d0 ? !b0 : b0) { v0 = o0v; i0 = o0i; }
              const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
              const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
              const bool d1 = (((tid + 32) & k_st) == 0) == (((tid + 32) & j) == 0);
              const bool b1 = ng_cand_better(v1, i1, o1v, o1i);
              if (d1 ? !b1 : b1) { v1 = o1v; i1 = o1i; }
            }
          }
        };
        for (int k = 2; k <= 64; k <<= 1) cmp_shfl(k, k >> 1);
        s_v[tid] = v0; s_i[tid] = i0;
        s_v[tid + 32] = v1; s_i[tid + 32] = i1;
      }
      __syncthreads();
      mk_fast_sorted = true;
    }
  }
  if (!mk_fast_sorted && P <= 512) {
    auto shfl_j_lt32 = [&](int k_stage, int start_j) {
      const int idx0 = tid;
      float v0 = (idx0 < P) ? s_v[idx0] : -INFINITY;
      int32_t i0 = (idx0 < P) ? s_i[idx0] : 0x7fffffff;
      const int idx1 = tid + 256;
      float v1 = (idx1 < P) ? s_v[idx1] : -INFINITY;
      int32_t i1 = (idx1 < P) ? s_i[idx1] : 0x7fffffff;
      const bool desc0 = ((idx0 & k_stage) == 0);
      const bool desc1 = ((idx1 & k_stage) == 0);
      for (int j = start_j; j > 0; j >>= 1) {
        const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
        const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
        const bool is_lo0 = ((idx0 & j) == 0);
        const bool keep_better0 = (desc0 == is_lo0);
        const bool a_bet0 = ng_cand_better(v0, i0, o0v, o0i);
        if (keep_better0 ? !a_bet0 : a_bet0) {
          v0 = o0v;
          i0 = o0i;
        }
        if (P > 256) {
          const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
          const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
          const bool is_lo1 = ((idx1 & j) == 0);
          const bool keep_better1 = (desc1 == is_lo1);
          const bool a_bet1 = ng_cand_better(v1, i1, o1v, o1i);
          if (keep_better1 ? !a_bet1 : a_bet1) {
            v1 = o1v;
            i1 = o1i;
          }
        }
      }
      if (idx0 < P) { s_v[idx0] = v0; s_i[idx0] = i0; }
      if (idx1 < P) { s_v[idx1] = v1; s_i[idx1] = i1; }
      __syncthreads();
    };
    for (int k = 2; k <= P; k <<= 1) {
      int j = k >> 1;
      for (; j >= 32; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
      if (j > 0) {
        shfl_j_lt32(k, j);
      }
    }
  } else if (!mk_fast_sorted) {
    for (int k = 2; k <= P; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  // Wave 8.2: Compute expf(s_v[i] - max_v) in parallel across threads 0..rk-1,
  // then thread 0 runs exact left-to-right FP32 cumsum (100% bit-exact!).
  int32_t rk_par = k_in;
  if (top_k != nullptr) {
    int64_t tk = top_k[r];
    if (tk > 0 && tk < static_cast<int64_t>(rk_par)) {
      rk_par = static_cast<int32_t>(tk);
    }
  }
  if (rk_par > N) rk_par = N;
  const float max_v_par = s_v[0];
  for (int32_t i = tid; i < rk_par; i += 256) {
    if (s_i[i] != 0x7fffffff && isfinite(s_v[i])) {
      s_p[i] = expf(s_v[i] - max_v_par);
    } else {
      s_p[i] = 0.0f;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int32_t rk = rk_par;
    const bool sample_row = (do_sample == nullptr) ? true : do_sample[r];
    float z1 = 0.0f;
    for (int32_t i = 0; i < rk; ++i) {
      z1 += s_p[i];
    }
    if (z1 > 0.0f) {
      const float inv_z1 = 1.0f / z1;
      for (int32_t i = 0; i < rk; ++i) {
        s_p[i] *= inv_z1;
      }
    } else if (rk > 0) {
      s_p[0] = 1.0f;
    }

    if (top_p != nullptr) {
      const float tp = ng_read_param_f32(top_p, r, top_p_bf16);
      if (tp < 1.0f) {
        float csum = 0.0f;
        float z2 = 0.0f;
        for (int32_t i = 0; i < rk; ++i) {
          const float p = s_p[i];
          const float prev_sum = csum;
          csum += p;
          if (i > 0 && prev_sum > tp) {
            s_p[i] = 0.0f;
          } else {
            z2 += p;
          }
        }
        if (z2 > 0.0f) {
          const float inv_z2 = 1.0f / z2;
          for (int32_t i = 0; i < rk; ++i) {
            s_p[i] *= inv_z2;
          }
        } else if (rk > 0) {
          s_p[0] = 1.0f;
        }
      }
    }

    int32_t* dst_ids = out_sparse_ids + r * static_cast<int64_t>(k_in);
    float* dst_probs = out_sparse_probs + r * static_cast<int64_t>(k_in);
    for (int32_t i = 0; i < k_in; ++i) {
      if (i < rk && s_i[i] != 0x7fffffff && s_p[i] > 0.0f) {
        dst_ids[i] = s_i[i];
        dst_probs[i] = s_p[i];
      } else {
        dst_ids[i] = -1;
        dst_probs[i] = 0.0f;
      }
    }

    if (!sample_row) {
      out_next_tokens[r] =
          static_cast<int64_t>(s_i[0] != 0x7fffffff ? s_i[0] : 0);
    } else {
      float u;
      if (rng_meta != nullptr) {
        const uint4 rv = w4_philox4x32_10(
            make_uint4(rng_meta[2], rng_meta[3], static_cast<uint32_t>(r), 0u),
            make_uint2(rng_meta[0], rng_meta[1]));
        u = w4_philox_u01(rv.x);
      } else {
        u = (uniform_rand != nullptr)
                ? uniform_rand[r]
                : mk_splitmix64_u01(rng_seed, static_cast<uint64_t>(r));
      }
      float csum = 0.0f;
      int32_t picked = (s_i[0] != 0x7fffffff ? s_i[0] : 0);
      for (int32_t i = 0; i < rk; ++i) {
        const float p = s_p[i];
        if (p > 0.0f && s_i[i] != 0x7fffffff) {
          picked = s_i[i];
          csum += p;
          if (csum > u) {
            break;
          }
        }
      }
      out_next_tokens[r] = static_cast<int64_t>(picked);
    }
  }
}

__global__ void v13_sparse_rejection_verify_kernel(
    const int64_t* __restrict__ draft_ids,
    const int32_t* __restrict__ sparse_ids,
    const float* __restrict__ sparse_probs,
    const int64_t* __restrict__ bonus_ids,
    const bool* __restrict__ do_sample,
    const float* __restrict__ u_acc,
    const float* __restrict__ u_rec,
    const int32_t* __restrict__ draft_sids,
    const float* __restrict__ draft_sprobs,
    int64_t* __restrict__ out_tokens,
    int64_t B,
    int64_t n_spec,
    int64_t num_val,
    int64_t K,
    int64_t K_d) {
  __shared__ float s_res[256];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B || threadIdx.x != 0) return;
  const bool sample_row = (do_sample == nullptr) ? true : do_sample[b];
  const int64_t* d_row = draft_ids + b * n_spec;
  int64_t* o_row = out_tokens + b * num_val;
  const float* ua_row = u_acc + b * n_spec;
  const float* ur_row = u_rec + b * n_spec;

  for (int64_t s = 0; s < n_spec; ++s) {
    const int64_t dt = d_row[s];
    const int64_t base = (b * num_val + s) * K;
    const int32_t* sids = sparse_ids + base;
    const float* sprobs = sparse_probs + base;

    if (!sample_row) {
      const int32_t best = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
      if (dt == static_cast<int64_t>(best)) {
        o_row[s] = dt;
        continue;
      }
      o_row[s] = static_cast<int64_t>(best);
      for (int64_t t = s + 1; t < num_val; ++t) {
        o_row[t] = -1;
      }
      return;
    }

    int64_t match_j = -1;
    float p_t = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      const int32_t sid = sids[j];
      if (sid < 0) continue;
      if (static_cast<int64_t>(sid) == dt) {
        match_j = j;
        p_t = sprobs[j];
        break;
      }
    }

    if (draft_sids != nullptr) {
      const int32_t* dsids = draft_sids + (b * n_spec + s) * K_d;
      const float* dsprobs = draft_sprobs + (b * n_spec + s) * K_d;
      float q_d = 0.0f;
      for (int64_t m = 0; m < K_d; ++m) {
        const int32_t did = dsids[m];
        if (did < 0) continue;
        if (static_cast<int64_t>(did) == dt) {
          q_d = dsprobs[m];
          break;
        }
      }
      // Exact division-free min(1, p_t / q_d) acceptance check.
      const bool accept = (q_d > 0.0f) ? (ua_row[s] * q_d < p_t) : (ua_row[s] < p_t);
      if (accept) {
        o_row[s] = dt;
        continue;
      }

      // Rejected: exact lossless residual norm(max(0, p_t - q_d)).
      // 100% of positive support lies inside sids (since p_t == 0 outside sids).
      float rem_sum = 0.0f;
      for (int64_t j = 0; j < K; ++j) {
        const int32_t tid = sids[j];
        if (tid < 0) {
          s_res[j] = 0.0f;
          continue;
        }
        const float pt = sprobs[j];
        if (pt <= 0.0f) {
          s_res[j] = 0.0f;
          continue;
        }
        float qd = 0.0f;
        for (int64_t m = 0; m < K_d; ++m) {
          const int32_t did = dsids[m];
          if (did < 0) continue;
          if (did == tid) {
            qd = dsprobs[m];
            break;
          }
        }
        const float r = (pt > qd) ? (pt - qd) : 0.0f;
        s_res[j] = r;
        rem_sum += r;
      }
      int32_t recovered = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
      if (rem_sum > 1e-6f) {
        const float thresh = ur_row[s] * rem_sum;
        float csum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
          if (sids[j] < 0) continue;
          const float r = s_res[j];
          if (r > 0.0f) {
            recovered = sids[j];
            csum += r;
            if (csum > thresh) {
              break;
            }
          }
        }
      } else {
        // FP rounding edge case where p_t == q_d: sample directly from p_t.
        float t_sum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
          if (sids[j] >= 0 && sprobs[j] > 0.0f) t_sum += sprobs[j];
        }
        if (t_sum > 0.0f) {
          const float thresh = ur_row[s] * t_sum;
          float csum = 0.0f;
          for (int64_t j = 0; j < K; ++j) {
            if (sids[j] >= 0 && sprobs[j] > 0.0f) {
              recovered = sids[j];
              csum += sprobs[j];
              if (csum > thresh) {
                break;
              }
            }
          }
        }
      }
      o_row[s] = static_cast<int64_t>(recovered);
      for (int64_t t = s + 1; t < num_val; ++t) {
        o_row[t] = -1;
      }
      return;
    }

    if (ua_row[s] < p_t) {
      o_row[s] = dt;
      continue;
    }

    // Rejected (greedy draft q_d = delta(dt)): sample from normalized (p_t with p[dt]=0).
    float rem_sum = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      if (j == match_j || sids[j] < 0) continue;
      const float p = sprobs[j];
      if (p > 0.0f) rem_sum += p;
    }
    int32_t recovered = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
    if (rem_sum > 0.0f) {
      const float thresh = ur_row[s] * rem_sum;
      float csum = 0.0f;
      for (int64_t j = 0; j < K; ++j) {
        if (j == match_j || sids[j] < 0) continue;
        const float p = sprobs[j];
        if (p > 0.0f) {
          recovered = sids[j];
          csum += p;
          if (csum > thresh) {
            break;
          }
        }
      }
    }
    o_row[s] = static_cast<int64_t>(recovered);
    for (int64_t t = s + 1; t < num_val; ++t) {
      o_row[t] = -1;
    }
    return;
  }

  // All n_spec draft tokens accepted -> emit bonus token.
  o_row[n_spec] = bonus_ids[b];
}

template <typename PosT>
__global__ void v13_sparse_tree_2b_rejection_verify_kernel(
    const int64_t* __restrict__ draft,     // [B, K]
    const int32_t* __restrict__ sparse_ids,   // [B, Q, K_s]
    const float* __restrict__ sparse_probs,   // [B, Q, K_s]
    const PosT* __restrict__ positions,    // [B * Q]
    const bool* __restrict__ do_sample,    // [B] or nullptr
    const float* __restrict__ u_acc,       // [B, Q]
    const float* __restrict__ u_rec,       // [B, Q]
    int64_t* __restrict__ output,          // [B, Q]
    int64_t* __restrict__ branch_b_win,    // [B]
    uint8_t* __restrict__ embeddings,      // [B, Q, emb_row_bytes] or nullptr
    int64_t emb_row_bytes,
    int32_t K,
    int32_t Q,
    int32_t K_s,
    int32_t is_tree_2l,
    uint64_t rng_seed,
    const uint32_t* __restrict__ rng_meta = nullptr) {
  __shared__ int32_t s_bwin;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t b_slot = Q - 2;
  const int32_t b_draft = K - 2;

  if (tid == 0) {
    const bool sample_row = (do_sample == nullptr) ? true : do_sample[r];
    const int64_t* d = draft + r * K;
    int64_t* o = output + r * Q;
    float ua_local[16];
    float ur_local[16];
    const float* ua = nullptr;
    const float* ur = nullptr;
    const int32_t eff_tree_2l =
        (rng_meta != nullptr) ? static_cast<int32_t>(rng_meta[4]) : is_tree_2l;
    if (rng_meta != nullptr) {
      const uint2 key = make_uint2(rng_meta[0], rng_meta[1]);
      const uint32_t s_lo = rng_meta[2];
      const uint32_t s_hi = rng_meta[3];
      for (int32_t s = 0; s < Q && s < 16; ++s) {
        const uint4 rv = w4_philox4x32_10(
            make_uint4(s_lo, s_hi, static_cast<uint32_t>(r * 32 + s), 1u), key);
        ua_local[s] = w4_philox_u01(rv.x);
        ur_local[s] = w4_philox_u01(rv.y);
      }
      ua = ua_local;
      ur = ur_local;
    } else if (u_acc != nullptr && u_rec != nullptr) {
      ua = u_acc + r * Q;
      ur = u_rec + r * Q;
    } else {
      for (int32_t s = 0; s < Q && s < 16; ++s) {
        ua_local[s] = mk_splitmix64_u01(rng_seed, static_cast<uint64_t>(r * 32 + s * 2));
        ur_local[s] = mk_splitmix64_u01(rng_seed, static_cast<uint64_t>(r * 32 + s * 2 + 1));
      }
      ua = ua_local;
      ur = ur_local;
    }

    auto slot_sids = [&](int32_t s) -> const int32_t* {
      return sparse_ids + (r * Q + s) * K_s;
    };
    auto slot_sprobs = [&](int32_t s) -> const float* {
      return sparse_probs + (r * Q + s) * K_s;
    };
    auto top0_of = [&](int32_t s) -> int64_t {
      const int32_t* sids = slot_sids(s);
      for (int32_t j = 0; j < K_s; ++j) {
        if (sids[j] >= 0) return static_cast<int64_t>(sids[j]);
      }
      return int64_t{0};
    };
    auto lookup_p = [&](int32_t s, int64_t tok) -> float {
      if (tok < 0) return 0.0f;
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        if (static_cast<int64_t>(sid) == tok) {
          return sprobs[j];
        }
      }
      return 0.0f;
    };
    auto sample_slot = [&](int32_t s, float u_val) -> int64_t {
      if (!sample_row) return top0_of(s);
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float t_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        if (sids[j] >= 0 && sprobs[j] > 0.0f) t_sum += sprobs[j];
      }
      int64_t picked = top0_of(s);
      if (t_sum > 0.0f) {
        const float thresh = u_val * t_sum;
        float csum = 0.0f;
        for (int32_t j = 0; j < K_s; ++j) {
          if (sids[j] >= 0 && sprobs[j] > 0.0f) {
            picked = static_cast<int64_t>(sids[j]);
            csum += sprobs[j];
            if (csum > thresh) break;
          }
        }
      }
      return picked;
    };
    auto sample_excl = [&](int32_t s, int64_t ex0, int64_t ex1, float u_val) -> int64_t {
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float rem_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        const int64_t id64 = static_cast<int64_t>(sid);
        if (id64 == ex0 || id64 == ex1) continue;
        const float p = sprobs[j];
        if (p > 0.0f) rem_sum += p;
      }
      if (rem_sum > 1e-6f) {
        const float thresh = u_val * rem_sum;
        float csum = 0.0f;
        int64_t picked = top0_of(s);
        for (int32_t j = 0; j < K_s; ++j) {
          const int32_t sid = sids[j];
          if (sid < 0) continue;
          const int64_t id64 = static_cast<int64_t>(sid);
          if (id64 == ex0 || id64 == ex1) continue;
          const float p = sprobs[j];
          if (p > 0.0f) {
            picked = id64;
            csum += p;
            if (csum > thresh) break;
          }
        }
        return picked;
      }
      return sample_slot(s, u_val);
    };
    auto verify_1 = [&](int32_t s, int64_t dt, int64_t& emitted) -> bool {
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        if (dt == t0) {
          emitted = dt;
          return true;
        }
        emitted = t0;
        return false;
      }
      const float pa = lookup_p(s, dt);
      if (ua[s] < pa) {
        emitted = dt;
        return true;
      }
      emitted = sample_excl(s, dt, int64_t{-1}, ur[s]);
      return false;
    };
    // Returns 1 if da accepted, 2 if db accepted (db >= 0 && db != da), 0 if both rejected.
    auto verify_2 = [&](int32_t s, int64_t da, int64_t db, int64_t& emitted) -> int32_t {
      const bool has_b = (db >= 0 && db != da);
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        if (da == t0) {
          emitted = da;
          return 1;
        }
        if (has_b && db == t0) {
          emitted = db;
          return 2;
        }
        emitted = t0;
        return 0;
      }
      const float pa = lookup_p(s, da);
      if (ua[s] < pa) {
        emitted = da;
        return 1;
      }
      if (has_b) {
        const float pb = lookup_p(s, db);
        if (pb > 0.0f && ua[s] < pa + pb) {
          emitted = db;
          return 2;
        }
        emitted = sample_excl(s, da, db, ur[s]);
        return 0;
      }
      emitted = sample_excl(s, da, int64_t{-1}, ur[s]);
      return 0;
    };
    auto fill_tail = [&](int32_t start) {
      for (int32_t i = start; i < Q; ++i) o[i] = int64_t{-1};
    };

    auto sample_excl_k = [&](int32_t s, const int64_t* ex, int32_t n_ex, float u_val) -> int64_t {
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float rem_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        const int64_t id64 = static_cast<int64_t>(sid);
        bool skip = false;
        for (int32_t e = 0; e < n_ex; ++e) {
          if (id64 == ex[e]) { skip = true; break; }
        }
        if (skip) continue;
        const float p = sprobs[j];
        if (p > 0.0f) rem_sum += p;
      }
      if (rem_sum > 1e-6f) {
        const float thresh = u_val * rem_sum;
        float csum = 0.0f;
        int64_t picked = top0_of(s);
        for (int32_t j = 0; j < K_s; ++j) {
          const int32_t sid = sids[j];
          if (sid < 0) continue;
          const int64_t id64 = static_cast<int64_t>(sid);
          bool skip = false;
          for (int32_t e = 0; e < n_ex; ++e) {
            if (id64 == ex[e]) { skip = true; break; }
          }
          if (skip) continue;
          const float p = sprobs[j];
          if (p > 0.0f) {
            picked = id64;
            csum += p;
            if (csum > thresh) break;
          }
        }
        return picked;
      }
      return sample_slot(s, u_val);
    };
    auto verify_k = [&](int32_t s, const int64_t* cands, int32_t n_c, int64_t& emitted) -> int32_t {
      int64_t uniq[4];
      int32_t orig_idx[4];
      int32_t nu = 0;
      for (int32_t i = 0; i < n_c; ++i) {
        const int64_t tok = cands[i];
        if (tok < 0) continue;
        bool dup = false;
        for (int32_t u = 0; u < nu; ++u) {
          if (uniq[u] == tok) { dup = true; break; }
        }
        if (!dup) {
          uniq[nu] = tok;
          orig_idx[nu] = i + 1;
          ++nu;
        }
      }
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        for (int32_t u = 0; u < nu; ++u) {
          if (uniq[u] == t0) { emitted = t0; return orig_idx[u]; }
        }
        emitted = t0;
        return 0;
      }
      float cum_p = 0.0f;
      for (int32_t u = 0; u < nu; ++u) {
        const float pu = lookup_p(s, uniq[u]);
        if (pu > 0.0f && ua[s] < cum_p + pu) {
          emitted = uniq[u];
          return orig_idx[u];
        }
        cum_p += pu;
      }
      emitted = sample_excl_k(s, uniq, nu, ur[s]);
      return 0;
    };

    const int64_t p0 = static_cast<int64_t>(positions[r * Q]);
    const int64_t pb = static_cast<int64_t>(positions[r * Q + b_slot]);
    const bool is_wide_rej = ((Q == 12 || Q == 16) && pb == p0 + 2);
    const int32_t branch_depth = is_wide_rej
        ? ((Q == 12) ? 4 : 5)
        : ((Q == 6 || Q == 8 || Q == 10) ? ((pb == p0 + 1) ? 0 : ((pb == p0 + 2) ? 1 : -1)) : -1);
    int32_t bwin = 0;

    if (is_wide_rej) {
      int64_t d0_cands[4] = {d[0], d[5], d[7], (Q == 16) ? d[9] : int64_t{-1}};
      int32_t n_d0 = (Q == 16) ? 4 : 3;
      int64_t tok0 = 0;
      const int32_t res0 = verify_k(0, d0_cands, n_d0, tok0);
      o[0] = tok0;
      if (res0 == 0) {
        fill_tail(1);
      } else if (res0 >= 2) {
        const int32_t win_grp = 3 + (res0 - 2);
        const int32_t win_slot = win_grp * 2;
        const int32_t cont_draft = win_slot;
        int64_t tok1 = 0;
        if (verify_1(win_slot, d[cont_draft], tok1)) {
          o[1] = tok1;
          o[2] = sample_slot(win_slot + 1, ur[win_slot + 1]);
          bwin = (win_grp << 8) | 3;
          fill_tail(3);
        } else {
          o[1] = tok1;
          bwin = (win_grp << 8) | 2;
          fill_tail(2);
        }
      } else {
        const int32_t d1_base_grp = (Q == 12) ? 5 : 6;
        int64_t d1_cands[4] = {
            d[1],
            d[d1_base_grp * 2 - 1],
            (Q == 16) ? d[(d1_base_grp + 1) * 2 - 1] : int64_t{-1},
            int64_t{-1}};
        int32_t n_d1 = (Q == 16) ? 3 : 2;
        int64_t tok1 = 0;
        const int32_t res1 = verify_k(1, d1_cands, n_d1, tok1);
        o[1] = tok1;
        if (res1 == 0) {
          fill_tail(2);
        } else if (res1 >= 2) {
          const int32_t win_grp = d1_base_grp + (res1 - 2);
          const int32_t win_slot = win_grp * 2;
          const int32_t cont_draft = win_slot;
          int64_t tok2 = 0;
          if (verify_1(win_slot, d[cont_draft], tok2)) {
            o[2] = tok2;
            o[3] = sample_slot(win_slot + 1, ur[win_slot + 1]);
            bwin = (win_grp << 8) | 14;
            fill_tail(4);
          } else {
            o[2] = tok2;
            bwin = (win_grp << 8) | 13;
            fill_tail(3);
          }
        } else {
          bool all_a = true;
          for (int32_t i = 2; i < 5; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[5] = sample_slot(5, ur[5]);
            fill_tail(6);
          }
        }
      }
    } else if (branch_depth < 0) {
      // Linear fallback when tree positions are linear.
      bool all_acc = true;
      for (int32_t i = 0; i < K; ++i) {
        int64_t tok = 0;
        if (!verify_1(i, d[i], tok)) {
          o[i] = tok;
          fill_tail(i + 1);
          all_acc = false;
          break;
        }
        o[i] = tok;
      }
      if (all_acc) {
        o[K] = sample_slot(K, ur[K]);
      }
    } else if (branch_depth == 0 && eff_tree_2l != 0) {
      // Tree-2L: Leaf 0 = d[b_draft] at b_slot (parent=root), Leaf 1 = d[b_draft+1] at b_slot+1 (parent=a0).
      int64_t tok0 = 0;
      const int32_t res0 = verify_2(0, d[0], d[b_draft], tok0);
      o[0] = tok0;
      if (res0 == 2) {
        o[1] = sample_slot(b_slot, ur[b_slot]);
        bwin = 2;
        fill_tail(2);
      } else if (res0 == 0) {
        fill_tail(1);
      } else {
        int64_t tok1 = 0;
        const int32_t res1 = verify_2(1, d[1], d[b_draft + 1], tok1);
        o[1] = tok1;
        if (res1 == 2) {
          o[2] = sample_slot(b_slot + 1, ur[b_slot + 1]);
          bwin = 23;
          fill_tail(3);
        } else if (res1 == 0) {
          fill_tail(2);
        } else {
          bool all_a = true;
          for (int32_t i = 2; i < b_draft; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[b_draft] = sample_slot(b_draft, ur[b_draft]);
            fill_tail(b_draft + 1);
          }
        }
      }
    } else if (branch_depth == 0) {
      // Depth-0 Tree-2B: Branch B = [d[b_draft], d[b_draft+1]] at [b_slot, b_slot+1].
      int64_t tok0 = 0;
      const int32_t res0 = verify_2(0, d[0], d[b_draft], tok0);
      o[0] = tok0;
      if (res0 == 1) {
        bool all_a = true;
        for (int32_t i = 1; i < b_draft; ++i) {
          int64_t tok = 0;
          if (!verify_1(i, d[i], tok)) {
            o[i] = tok;
            fill_tail(i + 1);
            all_a = false;
            break;
          }
          o[i] = tok;
        }
        if (all_a) {
          o[b_draft] = sample_slot(b_draft, ur[b_draft]);
          fill_tail(b_draft + 1);
        }
      } else if (res0 == 2) {
        int64_t tok1 = 0;
        if (verify_1(b_slot, d[b_draft + 1], tok1)) {
          o[1] = tok1;
          o[2] = sample_slot(b_slot + 1, ur[b_slot + 1]);
          bwin = 3;
          fill_tail(3);
        } else {
          o[1] = tok1;
          o[2] = int64_t{-1};
          bwin = 2;
          fill_tail(3);
        }
      } else {
        fill_tail(1);
      }
    } else {
      // Depth-1 Tree-2B: Branch B forks from a0 (slot 1): [d[b_draft], d[b_draft+1]] at [b_slot, b_slot+1].
      int64_t tok0 = 0;
      if (!verify_1(0, d[0], tok0)) {
        o[0] = tok0;
        fill_tail(1);
      } else {
        o[0] = tok0;
        int64_t tok1 = 0;
        const int32_t res1 = verify_2(1, d[1], d[b_draft], tok1);
        o[1] = tok1;
        if (res1 == 1) {
          bool all_a = true;
          for (int32_t i = 2; i < b_draft; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[b_draft] = sample_slot(b_draft, ur[b_draft]);
            fill_tail(b_draft + 1);
          }
        } else if (res1 == 2) {
          int64_t tok2 = 0;
          if (verify_1(b_slot, d[b_draft + 1], tok2)) {
            o[2] = tok2;
            o[3] = sample_slot(b_slot + 1, ur[b_slot + 1]);
            bwin = 14;
            fill_tail(4);
          } else {
            o[2] = tok2;
            o[3] = int64_t{-1};
            bwin = 13;
            fill_tail(4);
          }
        } else {
          fill_tail(2);
        }
      }
    }
    branch_b_win[r] = static_cast<int64_t>(bwin);
    s_bwin = bwin;
  }
  __syncthreads();
  const int32_t bwin = s_bwin;
  const int64_t src_b = static_cast<int64_t>(b_slot);
  if (bwin >= 2 && embeddings != nullptr && emb_row_bytes > 0) {
    uint8_t* base = embeddings + r * Q * emb_row_bytes;
    auto copy_row = [&](int64_t src_slot, int64_t dst_slot) {
      const uint8_t* src = base + src_slot * emb_row_bytes;
      uint8_t* dst = base + dst_slot * emb_row_bytes;
      if ((emb_row_bytes & 15) == 0 &&
          ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const int64_t vecs = emb_row_bytes >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t v = tid; v < vecs; v += blockDim.x) {
          dv[v] = sv[v];
        }
      } else {
        for (int64_t b = tid; b < emb_row_bytes; b += blockDim.x) {
          dst[b] = src[b];
        }
      }
    };
    if (bwin >= 256) {
      const int64_t w_src = static_cast<int64_t>(bwin >> 8) * 2;
      const int32_t w_low = bwin & 0xFF;
      if (w_low < 10) {
        copy_row(w_src, 1);
        if (w_low >= 3) copy_row(w_src + 1, 2);
      } else {
        copy_row(w_src, 2);
        if (w_low >= 14) copy_row(w_src + 1, 3);
      }
    } else if (bwin == 23) {
      copy_row(src_b + 1, 2);
    } else if (bwin < 10) {
      copy_row(src_b, 1);
      if (bwin >= 3) copy_row(src_b + 1, 2);
    } else {
      copy_row(src_b, 2);
      if (bwin >= 14) copy_row(src_b + 1, 3);
    }
  }
}

}  // namespace

torch::Tensor v13_local_penalty_topk_bf16(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    const torch::Tensor& frequency_penalties,
    const torch::Tensor& presence_penalties,
    const torch::Tensor& repetition_penalties,
    const torch::Tensor& temperatures) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  auto out_packed = torch::empty(
      {M, k_out, 2},
      torch::TensorOptions().dtype(torch::kInt32).device(local_logits.device()));
  if (M == 0) {
    return out_packed;
  }

  torch::Tensor uid = unique_token_ids.defined() ? unique_token_ids.contiguous() : torch::Tensor();
  torch::Tensor ucnt = unique_token_counts.defined() ? unique_token_counts.contiguous() : torch::Tensor();
  torch::Tensor ulen = unique_token_ids_lens.defined() ? unique_token_ids_lens.contiguous() : torch::Tensor();
  torch::Tensor fpen = frequency_penalties.defined() ? frequency_penalties.contiguous() : torch::Tensor();
  torch::Tensor ppen = presence_penalties.defined() ? presence_penalties.contiguous() : torch::Tensor();
  torch::Tensor rpen = repetition_penalties.defined() ? repetition_penalties.contiguous() : torch::Tensor();
  torch::Tensor tvec = temperatures.defined() ? temperatures.contiguous() : torch::Tensor();

  const int64_t max_unique = (uid.defined() && uid.dim() == 2) ? uid.size(1) : 0;
  if (fpen.defined()) CHECK(fpen.scalar_type() == torch::kBFloat16 || fpen.scalar_type() == torch::kFloat32);
  if (ppen.defined()) CHECK(ppen.scalar_type() == torch::kBFloat16 || ppen.scalar_type() == torch::kFloat32);
  if (rpen.defined()) CHECK(rpen.scalar_type() == torch::kBFloat16 || rpen.scalar_type() == torch::kFloat32);
  if (tvec.defined()) CHECK(tvec.scalar_type() == torch::kBFloat16 || tvec.scalar_type() == torch::kFloat32);

  const auto stream = current_musa_stream(local_logits.device());
  static const bool mk_topk_radix256 = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_TOPK_RADIX256");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  static const int64_t mk_radix256_min_m = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_TOPK_RADIX256_MIN_M");
    return (e && e[0]) ? std::stoll(e) : int64_t{4};
  }();
  if (mk_topk_radix256 && V_local <= 16384 && V_local > k_out &&
      k_out <= 64 && M >= mk_radix256_min_m && M <= 128) {
    mk_local_penalty_topk_bf16_radix256_kernel<<<static_cast<uint32_t>(M), 512, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        out_packed.data_ptr<int32_t>(),
        M,
        V_local,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    check_musa_kernel_launch("mk_local_penalty_topk_bf16_radix256_kernel");
    return out_packed;
  }
  static const bool mk_topk_chunk8 = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_TOPK_CHUNK8");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  const int64_t chunk_len = (V_local + 7) / 8;
  if (mk_topk_chunk8 && V_local <= 16384 && V_local > k_out &&
      k_out <= 64 && M <= 128 && chunk_len <= 2048 && chunk_len >= k_out) {
    static std::mutex s_c8_mu;
    static std::unordered_map<int32_t, torch::Tensor> s_c8_buf;
    const int64_t need_elems = M * 8 * k_out * 2;
    torch::Tensor tmp_packed;
    {
      std::lock_guard<std::mutex> lk(s_c8_mu);
      auto& buf = s_c8_buf[local_logits.device().index()];
      if (!buf.defined() || buf.numel() < need_elems) {
        buf = torch::empty(
            {std::max<int64_t>(need_elems, 128LL * 8 * 64 * 2)},
            torch::TensorOptions().dtype(torch::kInt32).device(local_logits.device()));
      }
      tmp_packed = buf;
    }
    v13_local_penalty_topk_chunk8_kernel<<<static_cast<uint32_t>(M * 8), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        tmp_packed.data_ptr<int32_t>(),
        M,
        V_local,
        chunk_len,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    int32_t Pm = 1;
    while (Pm < static_cast<int32_t>(8 * k_out)) Pm <<= 1;
    v13_local_penalty_topk_merge8_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        tmp_packed.data_ptr<int32_t>(),
        out_packed.data_ptr<int32_t>(),
        M,
        static_cast<int32_t>(k_out),
        Pm);
    check_musa_kernel_launch("v13_local_penalty_topk_chunk8");
    return out_packed;
  }
  if (V_local <= 16384 && V_local > k_out) {
    v13_local_penalty_topk_bf16_smem16k_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        out_packed.data_ptr<int32_t>(),
        M,
        V_local,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    CHECK_EQ(musaGetLastError(), musaSuccess) << "v13_local_penalty_topk_bf16_smem16k_kernel";
    return out_packed;
  }
  v13_local_penalty_topk_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      reinterpret_cast<uint16_t*>(local_logits.data_ptr()),
      out_packed.data_ptr<int32_t>(),
      M,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
      ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
      ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
      max_unique,
      fpen.defined() ? fpen.data_ptr() : nullptr,
      fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
      ppen.defined() ? ppen.data_ptr() : nullptr,
      ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
      rpen.defined() ? rpen.data_ptr() : nullptr,
      rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
      tvec.defined() ? tvec.data_ptr() : nullptr,
      tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
  check_musa_kernel_launch("v13_local_penalty_topk_bf16");
  return out_packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_merge_topk_topp_sample(
    const torch::Tensor& gathered,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    const torch::Tensor& uniform_rand,
    uint64_t rng_seed) {
  CHECK_EQ(gathered.dim(), 4);
  CHECK_EQ(gathered.size(3), 2);
  CHECK_EQ(gathered.scalar_type(), torch::kInt32);
  const int64_t world = gathered.size(0);
  const int64_t M = gathered.size(1);
  const int64_t k_in = gathered.size(2);
  CHECK_GE(k_in, 1);
  CHECK_LE(k_in, 256);
  CHECK_LE(world * k_in, 2048);

  const auto dev = gathered.device();
  auto next_tokens = torch::empty({M}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  auto sparse_ids = torch::empty({M, k_in}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  auto sparse_probs = torch::empty({M, k_in}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  if (M == 0) {
    return {next_tokens, sparse_ids, sparse_probs};
  }

  const torch::Tensor g = gathered.contiguous();
  const torch::Tensor tk = top_k.defined() ? top_k.contiguous() : torch::Tensor();
  const torch::Tensor tp = top_p.defined() ? top_p.contiguous() : torch::Tensor();
  const torch::Tensor ds = do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  const torch::Tensor ur = uniform_rand.defined() ? uniform_rand.contiguous() : torch::Tensor();
  if (tp.defined()) CHECK(tp.scalar_type() == torch::kBFloat16 || tp.scalar_type() == torch::kFloat32);

  int32_t P = 1;
  while (P < static_cast<int32_t>(world * k_in)) P <<= 1;
  CHECK_LE(P, 2048);

  const auto stream = current_musa_stream(dev);
  v13_merge_topk_topp_sample_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      g.data_ptr<int32_t>(),
      world,
      M,
      static_cast<int32_t>(k_in),
      P,
      tk.defined() ? tk.data_ptr<int64_t>() : nullptr,
      tp.defined() ? tp.data_ptr() : nullptr,
      tp.defined() && tp.scalar_type() == torch::kBFloat16,
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ur.defined() ? ur.data_ptr<float>() : nullptr,
      rng_seed,
      next_tokens.data_ptr<int64_t>(),
      sparse_ids.data_ptr<int32_t>(),
      sparse_probs.data_ptr<float>());
  check_musa_kernel_launch("v13_merge_topk_topp_sample");
  return {next_tokens, sparse_ids, sparse_probs};
}

torch::Tensor v13_sparse_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& bonus_token_ids,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    const torch::Tensor& draft_sparse_ids,
    const torch::Tensor& draft_sparse_probs) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  const int64_t B = draft_token_ids.size(0);
  const int64_t n_spec = draft_token_ids.size(1);
  const int64_t num_val = sparse_ids.size(1);
  const int64_t K = sparse_ids.size(2);
  CHECK_LE(K, 256);
  CHECK_EQ(sparse_ids.size(0), B);
  CHECK_EQ(num_val, n_spec + 1);
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes());

  const auto dev = sparse_ids.device();
  auto out_tokens = torch::empty(
      {B, num_val}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  if (B == 0) return out_tokens;

  const torch::Tensor d = draft_token_ids.to(dev, torch::kInt64).contiguous();
  const torch::Tensor sids = sparse_ids.contiguous();
  const torch::Tensor sprobs = sparse_probs.contiguous();
  const torch::Tensor bonus = bonus_token_ids.to(dev, torch::kInt64).reshape({B}).contiguous();
  const torch::Tensor ds = do_sample.defined() ? do_sample.to(dev, torch::kBool).contiguous() : torch::Tensor();
  const torch::Tensor ua = u_acc.to(dev, torch::kFloat32).contiguous();
  const torch::Tensor ur = u_rec.to(dev, torch::kFloat32).contiguous();

  torch::Tensor dsids;
  torch::Tensor dsprobs;
  int64_t K_d = 0;
  if (draft_sparse_ids.defined() && draft_sparse_probs.defined()) {
    CHECK_EQ(draft_sparse_ids.dim(), 3);
    CHECK_EQ(draft_sparse_probs.dim(), 3);
    CHECK_EQ(draft_sparse_ids.size(0), B);
    CHECK_EQ(draft_sparse_ids.size(1), n_spec);
    CHECK_EQ(draft_sparse_probs.sizes(), draft_sparse_ids.sizes());
    K_d = draft_sparse_ids.size(2);
    dsids = draft_sparse_ids.to(dev, torch::kInt32).contiguous();
    dsprobs = draft_sparse_probs.to(dev, torch::kFloat32).contiguous();
  }

  const auto stream = current_musa_stream(dev);
  v13_sparse_rejection_verify_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      d.data_ptr<int64_t>(),
      sids.data_ptr<int32_t>(),
      sprobs.data_ptr<float>(),
      bonus.data_ptr<int64_t>(),
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ua.data_ptr<float>(),
      ur.data_ptr<float>(),
      dsids.defined() ? dsids.data_ptr<int32_t>() : nullptr,
      dsprobs.defined() ? dsprobs.data_ptr<float>() : nullptr,
      out_tokens.data_ptr<int64_t>(),
      B,
      n_spec,
      num_val,
      K,
      K_d);
  check_musa_kernel_launch("v13_sparse_rejection_verify");
  return out_tokens;
}

torch::Tensor v13_sparse_tree_2b_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    torch::Tensor& branch_b_win_out,
    torch::Tensor& embeddings_inout,
    int32_t is_tree_2l_override,
    uint64_t rng_seed) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  const int64_t B = draft_token_ids.size(0);
  const int32_t K = static_cast<int32_t>(draft_token_ids.size(1));
  const int32_t Q = static_cast<int32_t>(sparse_ids.size(1));
  const int32_t K_s = static_cast<int32_t>(sparse_ids.size(2));
  CHECK(Q == K + 1 && (Q == 6 || Q == 8 || Q == 10 || Q == 12 || Q == 16));
  CHECK_LE(K_s, 256);
  CHECK_EQ(sparse_ids.size(0), B);
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes());
  CHECK_EQ(branch_b_win_out.numel(), B);

  const auto dev = sparse_ids.device();
  auto out_tokens = torch::empty(
      {B, Q}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  if (B == 0) return out_tokens;

  const torch::Tensor d = draft_token_ids.to(dev, torch::kInt64).contiguous();
  const torch::Tensor sids = sparse_ids.contiguous();
  const torch::Tensor sprobs = sparse_probs.contiguous();
  const torch::Tensor pos_c =
      (positions.dim() == 2 ? positions.select(0, 0) : positions)
          .to(dev)
          .contiguous();
  const torch::Tensor ds =
      do_sample.defined() ? do_sample.to(dev, torch::kBool).contiguous() : torch::Tensor();
  const bool use_ext_u = u_acc.defined() && u_rec.defined() && u_acc.numel() > 0 && u_rec.numel() > 0;
  torch::Tensor ua, ur;
  if (use_ext_u) {
    ua = u_acc.to(dev, torch::kFloat32).contiguous();
    ur = u_rec.to(dev, torch::kFloat32).contiguous();
    CHECK_EQ(ua.size(0), B);
    CHECK_GE(ua.size(1), Q);
    CHECK_EQ(ur.size(0), B);
    CHECK_GE(ur.size(1), Q);
  }
  CHECK(branch_b_win_out.is_contiguous());
  CHECK_EQ(branch_b_win_out.scalar_type(), torch::kInt64);

  uint8_t* emb_ptr = nullptr;
  int64_t emb_row_bytes = 0;
  if (embeddings_inout.defined() && embeddings_inout.numel() > 0 &&
      embeddings_inout.is_contiguous() &&
      embeddings_inout.size(0) == B && embeddings_inout.size(1) == Q) {
    emb_ptr = static_cast<uint8_t*>(embeddings_inout.data_ptr());
    emb_row_bytes = (embeddings_inout.numel() / (B * Q)) *
                    static_cast<int64_t>(embeddings_inout.element_size());
  }

  const int32_t is_tree_2l = (is_tree_2l_override >= 0)
      ? is_tree_2l_override
      : w10e_tree_2l_active_for_batch(B, Q);
  const auto stream = current_musa_stream(dev);
  if (pos_c.scalar_type() == torch::kInt64) {
    v13_sparse_tree_2b_rejection_verify_kernel<int64_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            d.data_ptr<int64_t>(),
            sids.data_ptr<int32_t>(),
            sprobs.data_ptr<float>(),
            pos_c.data_ptr<int64_t>(),
            ds.defined() ? ds.data_ptr<bool>() : nullptr,
            use_ext_u ? ua.data_ptr<float>() : nullptr,
            use_ext_u ? ur.data_ptr<float>() : nullptr,
            out_tokens.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            K,
            Q,
            K_s,
            is_tree_2l,
            rng_seed);
  } else {
    v13_sparse_tree_2b_rejection_verify_kernel<int32_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            d.data_ptr<int64_t>(),
            sids.data_ptr<int32_t>(),
            sprobs.data_ptr<float>(),
            pos_c.data_ptr<int32_t>(),
            ds.defined() ? ds.data_ptr<bool>() : nullptr,
            use_ext_u ? ua.data_ptr<float>() : nullptr,
            use_ext_u ? ur.data_ptr<float>() : nullptr,
            out_tokens.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            K,
            Q,
            K_s,
            is_tree_2l,
            rng_seed);
  }
  check_musa_kernel_launch("v13_sparse_tree_2b_rejection_verify");
  return out_tokens;
}

// =============================================================================
// Wave 2 MegaKernels: Rowwise FP8 + Fused ViT/SwiGLU + Graph-safe Late128 SWA
// =============================================================================
namespace {

__device__ __forceinline__ float mk_w2_block_max(float v) {
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(kMask, v, delta));
  }
  __shared__ float s_max[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_max[warp] = v;
  __syncthreads();
  float bmax = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
  for (int delta = 4; delta > 0; delta >>= 1) {
    bmax = fmaxf(bmax, __shfl_xor_sync(kMask, bmax, delta));
  }
  if (threadIdx.x == 0) s_max[0] = bmax;
  __syncthreads();
  return s_max[0];
}

__device__ __forceinline__ float mk_w2_block_sum(float v) {
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v += __shfl_xor_sync(kMask, v, delta);
  }
  __shared__ float s_sum[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_sum[warp] = v;
  __syncthreads();
  float bsum = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
  for (int delta = 4; delta > 0; delta >>= 1) {
    bsum += __shfl_xor_sync(kMask, bsum, delta);
  }
  if (threadIdx.x == 0) s_sum[0] = bsum;
  __syncthreads();
  return s_sum[0];
}

__device__ __forceinline__ uint2 mk_w2_pack8_fp8(const float vals[8], float inv_s) {
  const float4 f0 = make_float4(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s);
  const float4 f1 = make_float4(vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s);
  return make_uint2(
      static_cast<uint32_t>(__musa_cvt_float4_to_fp8x4(f0, __MT_SATFINITE, __MT_E4M3)),
      static_cast<uint32_t>(__musa_cvt_float4_to_fp8x4(f1, __MT_SATFINITE, __MT_E4M3)));
}

__global__ void __launch_bounds__(256) mk_bf16_to_rowwise_fp8_pad16_kernel(
    const torch::BFloat16* __restrict__ x,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t M,
    int64_t K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t k8 = K >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * K);
  if (row >= M) {
    if (tid == 0) out_scale[row] = 1.0f;
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < k8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* src8 = reinterpret_cast<const uint4*>(x + row * K);
  if (k8 <= 256) {
    float vals[8];
    float local_max = 0.0f;
    if (tid < k8) {
      const uint4 raw = src8[tid];
      const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vals[i] = w5l_to_f32(b[i]);
        local_max = fmaxf(local_max, fabsf(vals[i]));
      }
    }
    const float bmax = mk_w2_block_max(local_max);
    const float scale = fmaxf(bmax / 448.0f, 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;
    if (tid < k8) {
      dst8[tid] = mk_w2_pack8_fp8(vals, inv_s);
    }
    return;
  }
  float local_max = 0.0f;
  for (int64_t c = tid; c < k8; c += 256) {
    const uint4 raw = src8[c];
    const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      local_max = fmaxf(local_max, fabsf(w5l_to_f32(b[i])));
    }
  }
  const float bmax = mk_w2_block_max(local_max);
  const float scale = fmaxf(bmax / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[row] = scale;
  for (int64_t c = tid; c < k8; c += 256) {
    const uint4 raw = src8[c];
    const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&raw);
    float vals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] = w5l_to_f32(b[i]);
    }
    dst8[c] = mk_w2_pack8_fp8(vals, inv_s);
  }
}

// Single-pass register-cached ViT RMSNorm (FP32 weight) -> Rowwise FP8 (padded to mult 16) for C <= 2048, C % 8 == 0
__global__ void __launch_bounds__(256) mk_vit_rmsnorm_rowwise_fp8_pad16_kernel(
    const torch::BFloat16* __restrict__ x,
    const float* __restrict__ w,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t S,
    int64_t C,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t c8 = C >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * C);
  if (row >= S) {
    if (tid == 0) out_scale[row] = 1.0f;
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < c8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* src8 = reinterpret_cast<const uint4*>(x + row * C);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  if (c8 <= 256) {
    // Each active thread (tid < c8) holds 8 elements in registers (e.g. C=1024 -> 128 active threads).
    float xv[8];
    float wv[8];
    float sq = 0.0f;
    if (tid < c8) {
      const uint4 xr = src8[tid];
      const float4 wf0 = w4[tid * 2];
      const float4 wf1 = w4[tid * 2 + 1];
      const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
      wv[0] = wf0.x; wv[1] = wf0.y; wv[2] = wf0.z; wv[3] = wf0.w;
      wv[4] = wf1.x; wv[5] = wf1.y; wv[6] = wf1.z; wv[7] = wf1.w;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        xv[i] = w5l_to_f32(xb[i]);
        sq += xv[i] * xv[i];
      }
    }
    const float inv_rms = rsqrtf(mk_w2_block_sum(sq) / static_cast<float>(C) + eps);
    float yv[8];
    float lmax = 0.0f;
    if (tid < c8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        yv[i] = xv[i] * inv_rms * wv[i];
        lmax = fmaxf(lmax, fabsf(yv[i]));
      }
    }
    const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;
    if (tid < c8) {
      dst8[tid] = mk_w2_pack8_fp8(yv, inv_s);
    }
    return;
  }
  // General C > 2048 fallback
  float sq = 0.0f;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = src8[c];
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = w5l_to_f32(xb[i]);
      sq += v * v;
    }
  }
  const float inv_rms = rsqrtf(mk_w2_block_sum(sq) / static_cast<float>(C) + eps);
  float lmax = 0.0f;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = src8[c];
    const float4 wf0 = w4[c * 2];
    const float4 wf1 = w4[c * 2 + 1];
    const float wv[8] = {wf0.x, wf0.y, wf0.z, wf0.w, wf1.x, wf1.y, wf1.z, wf1.w};
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      lmax = fmaxf(lmax, fabsf(w5l_to_f32(xb[i]) * inv_rms * wv[i]));
    }
  }
  const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[row] = scale;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = src8[c];
    const float4 wf0 = w4[c * 2];
    const float4 wf1 = w4[c * 2 + 1];
    const float wv[8] = {wf0.x, wf0.y, wf0.z, wf0.w, wf1.x, wf1.y, wf1.z, wf1.w};
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
    float yv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      yv[i] = w5l_to_f32(xb[i]) * inv_rms * wv[i];
    }
    dst8[c] = mk_w2_pack8_fp8(yv, inv_s);
  }
}

// Single-pass fused x_inout += y (+ opt bias) -> RMSNorm(x_inout, norm_w FP32) -> Rowwise FP8 (padded to mult 16)
__global__ void __launch_bounds__(256) mk_vit_add_bias_rmsnorm_rowwise_fp8_pad16_kernel(
    torch::BFloat16* __restrict__ x_inout,
    const torch::BFloat16* __restrict__ y,
    const torch::BFloat16* __restrict__ bias,
    const float* __restrict__ norm_w,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t S,
    int64_t C,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t c8 = C >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * C);
  if (row >= S) {
    if (tid == 0) out_scale[row] = 1.0f;
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < c8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  uint4* x8 = reinterpret_cast<uint4*>(x_inout + row * C);
  const uint4* y8 = y ? reinterpret_cast<const uint4*>(y + row * C) : nullptr;
  const uint4* b8 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;
  const float4* w4 = reinterpret_cast<const float4*>(norm_w);
  if (c8 <= 256) {
    float xv[8];
    float wv[8];
    float sq = 0.0f;
    if (tid < c8) {
      const uint4 xr = x8[tid];
      uint4 yr;
      const torch::BFloat16* yb = nullptr;
      if (y8) {
        yr = y8[tid];
        yb = reinterpret_cast<const torch::BFloat16*>(&yr);
      }
      const float4 wf0 = w4[tid * 2];
      const float4 wf1 = w4[tid * 2 + 1];
      const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
      wv[0] = wf0.x; wv[1] = wf0.y; wv[2] = wf0.z; wv[3] = wf0.w;
      wv[4] = wf1.x; wv[5] = wf1.y; wv[6] = wf1.z; wv[7] = wf1.w;
      uint4 br;
      const torch::BFloat16* bb = nullptr;
      if (b8) {
        br = b8[tid];
        bb = reinterpret_cast<const torch::BFloat16*>(&br);
      }
      uint4 x_out_raw;
      torch::BFloat16* xo = reinterpret_cast<torch::BFloat16*>(&x_out_raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum_v = w5l_to_f32(xb[i]) + (yb ? w5l_to_f32(yb[i]) : 0.0f) + (bb ? w5l_to_f32(bb[i]) : 0.0f);
        const torch::BFloat16 bf_v = w5l_to_bf16(sum_v);
        xo[i] = bf_v;
        const float fv = w5l_to_f32(bf_v);
        xv[i] = fv;
        sq += fv * fv;
      }
      x8[tid] = x_out_raw;
    }
    const float inv_rms = rsqrtf(mk_w2_block_sum(sq) / static_cast<float>(C) + eps);
    float yv[8];
    float lmax = 0.0f;
    if (tid < c8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        yv[i] = xv[i] * inv_rms * wv[i];
        lmax = fmaxf(lmax, fabsf(yv[i]));
      }
    }
    const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;
    if (tid < c8) {
      dst8[tid] = mk_w2_pack8_fp8(yv, inv_s);
    }
    return;
  }
  float sq = 0.0f;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = x8[c];
    uint4 yr;
    const torch::BFloat16* yb = nullptr;
    if (y8) {
      yr = y8[c];
      yb = reinterpret_cast<const torch::BFloat16*>(&yr);
    }
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
    uint4 br;
    const torch::BFloat16* bb = nullptr;
    if (b8) {
      br = b8[c];
      bb = reinterpret_cast<const torch::BFloat16*>(&br);
    }
    uint4 x_out_raw;
    torch::BFloat16* xo = reinterpret_cast<torch::BFloat16*>(&x_out_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sum_v = w5l_to_f32(xb[i]) + (yb ? w5l_to_f32(yb[i]) : 0.0f) + (bb ? w5l_to_f32(bb[i]) : 0.0f);
      const torch::BFloat16 bf_v = w5l_to_bf16(sum_v);
      xo[i] = bf_v;
      const float fv = w5l_to_f32(bf_v);
      sq += fv * fv;
    }
    x8[c] = x_out_raw;
  }
  const float inv_rms = rsqrtf(mk_w2_block_sum(sq) / static_cast<float>(C) + eps);
  float lmax = 0.0f;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = x8[c];
    const float4 wf0 = w4[c * 2];
    const float4 wf1 = w4[c * 2 + 1];
    const float wv[8] = {wf0.x, wf0.y, wf0.z, wf0.w, wf1.x, wf1.y, wf1.z, wf1.w};
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      lmax = fmaxf(lmax, fabsf(w5l_to_f32(xb[i]) * inv_rms * wv[i]));
    }
  }
  const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[row] = scale;
  for (int64_t c = tid; c < c8; c += 256) {
    const uint4 xr = x8[c];
    const float4 wf0 = w4[c * 2];
    const float4 wf1 = w4[c * 2 + 1];
    const float wv[8] = {wf0.x, wf0.y, wf0.z, wf0.w, wf1.x, wf1.y, wf1.z, wf1.w};
    const torch::BFloat16* xb = reinterpret_cast<const torch::BFloat16*>(&xr);
    float yv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      yv[i] = w5l_to_f32(xb[i]) * inv_rms * wv[i];
    }
    dst8[c] = mk_w2_pack8_fp8(yv, inv_s);
  }
}

// Single-pass register-cached SwiGLU (+ optional clamp limit) -> Rowwise FP8 (padded to mult 16)
__global__ void __launch_bounds__(256) mk_swiglu_rowwise_fp8_pad16_kernel(
    const torch::BFloat16* __restrict__ gate_up,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t valid_rows,
    int64_t I,
    float limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t i8 = I >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * I);
  if (row >= valid_rows) {
    if (tid == 0) out_scale[row] = 1.0f;
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < i8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* g8 = reinterpret_cast<const uint4*>(gate_up + row * (2 * I));
  const uint4* u8 = reinterpret_cast<const uint4*>(gate_up + row * (2 * I) + I);
  // Register-cache up to 2 chunks of 8 (=16 elems/thread => I <= 4096, covers ViT 2816 & Shared 2304!)
  if (i8 <= 512) {
    float act[16];
    float lmax = 0.0f;
    int n_chunks = 0;
    for (int64_t c = tid; c < i8; c += 256) {
      const uint4 gr = g8[c];
      const uint4 ur = u8[c];
      const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
      const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
      const int base = n_chunks * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float g = w5l_to_f32(gb[i]);
        float u = w5l_to_f32(ub[i]);
        if (limit > 0.0f) {
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
        }
        const float a = (g / (1.0f + expf(-g))) * u;
        act[base + i] = a;
        lmax = fmaxf(lmax, fabsf(a));
      }
      n_chunks++;
    }
    const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) out_scale[row] = scale;
    int ch = 0;
    for (int64_t c = tid; c < i8; c += 256) {
      dst8[c] = mk_w2_pack8_fp8(act + ch * 8, inv_s);
      ch++;
    }
    return;
  }
  float lmax = 0.0f;
  for (int64_t c = tid; c < i8; c += 256) {
    const uint4 gr = g8[c];
    const uint4 ur = u8[c];
    const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
    const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float g = w5l_to_f32(gb[i]);
      float u = w5l_to_f32(ub[i]);
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      const float a = (g / (1.0f + expf(-g))) * u;
      lmax = fmaxf(lmax, fabsf(a));
    }
  }
  const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[row] = scale;
  for (int64_t c = tid; c < i8; c += 256) {
    const uint4 gr = g8[c];
    const uint4 ur = u8[c];
    const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
    const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
    float av[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float g = w5l_to_f32(gb[i]);
      float u = w5l_to_f32(ub[i]);
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      av[i] = (g / (1.0f + expf(-g))) * u;
    }
    dst8[c] = mk_w2_pack8_fp8(av, inv_s);
  }
}

// Wave 3.2: Vectorized uint4 (vec8) 1-block-per-token fused wqkv.bias + unpad + 2D-RoPE + BHSD split
__global__ void mk_vit_qkv_bias_rope_split_vec8_kernel(
    const torch::BFloat16* __restrict__ qkv,
    const torch::BFloat16* __restrict__ bias,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    torch::BFloat16* __restrict__ q_out,
    torch::BFloat16* __restrict__ k_out,
    torch::BFloat16* __restrict__ v_out,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
  const int64_t half = head_dim >> 1;
  const int64_t chunks_per_head = half >> 3;
  const int64_t token_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t b = token_idx / seq_len;
  const int64_t s = token_idx - b * seq_len;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t total_chunks = heads * chunks_per_head;
  if (tid >= total_chunks) return;
  const int64_t h = tid / chunks_per_head;
  const int64_t d = (tid - h * chunks_per_head) << 3;
  const int64_t HD = heads * head_dim;
  const int64_t qkv_base = token_idx * (3 * HD);
  const int64_t k_off = HD;
  const int64_t v_off = 2 * HD;
  const int64_t in_hd = h * head_dim;
  const int64_t out_base = ((b * heads + h) * seq_len + s) * head_dim;

  const float4 c0 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d);
  const float4 c1 = *reinterpret_cast<const float4*>(cos_ptr + s * half + d + 4);
  const float4 s0 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d);
  const float4 s1 = *reinterpret_cast<const float4*>(sin_ptr + s * half + d + 4);
  const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  {
    const uint4 q0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d);
    const uint4 q1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + in_hd + d + half);
    const uint4 b0_raw = *reinterpret_cast<const uint4*>(bias + in_hd + d);
    const uint4 b1_raw = *reinterpret_cast<const uint4*>(bias + in_hd + d + half);
    const torch::BFloat16* q0p = reinterpret_cast<const torch::BFloat16*>(&q0_raw);
    const torch::BFloat16* q1p = reinterpret_cast<const torch::BFloat16*>(&q1_raw);
    const torch::BFloat16* b0p = reinterpret_cast<const torch::BFloat16*>(&b0_raw);
    const torch::BFloat16* b1p = reinterpret_cast<const torch::BFloat16*>(&b1_raw);
    uint4 o0_raw, o1_raw;
    torch::BFloat16* o0p = reinterpret_cast<torch::BFloat16*>(&o0_raw);
    torch::BFloat16* o1p = reinterpret_cast<torch::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(q0p[i]) + w5l_to_f32(b0p[i]);
      const float bb = w5l_to_f32(q1p[i]) + w5l_to_f32(b1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(q_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(q_out + out_base + d + half) = o1_raw;
  }
  {
    const uint4 k0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d);
    const uint4 k1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + k_off + in_hd + d + half);
    const uint4 b0_raw = *reinterpret_cast<const uint4*>(bias + k_off + in_hd + d);
    const uint4 b1_raw = *reinterpret_cast<const uint4*>(bias + k_off + in_hd + d + half);
    const torch::BFloat16* k0p = reinterpret_cast<const torch::BFloat16*>(&k0_raw);
    const torch::BFloat16* k1p = reinterpret_cast<const torch::BFloat16*>(&k1_raw);
    const torch::BFloat16* b0p = reinterpret_cast<const torch::BFloat16*>(&b0_raw);
    const torch::BFloat16* b1p = reinterpret_cast<const torch::BFloat16*>(&b1_raw);
    uint4 o0_raw, o1_raw;
    torch::BFloat16* o0p = reinterpret_cast<torch::BFloat16*>(&o0_raw);
    torch::BFloat16* o1p = reinterpret_cast<torch::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = w5l_to_f32(k0p[i]) + w5l_to_f32(b0p[i]);
      const float bb = w5l_to_f32(k1p[i]) + w5l_to_f32(b1p[i]);
      o0p[i] = w5l_to_bf16(a * cv[i] - bb * sv[i]);
      o1p[i] = w5l_to_bf16(bb * cv[i] + a * sv[i]);
    }
    *reinterpret_cast<uint4*>(k_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(k_out + out_base + d + half) = o1_raw;
  }
  {
    const uint4 v0_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d);
    const uint4 v1_raw = *reinterpret_cast<const uint4*>(qkv + qkv_base + v_off + in_hd + d + half);
    const uint4 b0_raw = *reinterpret_cast<const uint4*>(bias + v_off + in_hd + d);
    const uint4 b1_raw = *reinterpret_cast<const uint4*>(bias + v_off + in_hd + d + half);
    const torch::BFloat16* v0p = reinterpret_cast<const torch::BFloat16*>(&v0_raw);
    const torch::BFloat16* v1p = reinterpret_cast<const torch::BFloat16*>(&v1_raw);
    const torch::BFloat16* b0p = reinterpret_cast<const torch::BFloat16*>(&b0_raw);
    const torch::BFloat16* b1p = reinterpret_cast<const torch::BFloat16*>(&b1_raw);
    uint4 o0_raw, o1_raw;
    torch::BFloat16* o0p = reinterpret_cast<torch::BFloat16*>(&o0_raw);
    torch::BFloat16* o1p = reinterpret_cast<torch::BFloat16*>(&o1_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0p[i] = w5l_to_bf16(w5l_to_f32(v0p[i]) + w5l_to_f32(b0p[i]));
      o1p[i] = w5l_to_bf16(w5l_to_f32(v1p[i]) + w5l_to_f32(b1p[i]));
    }
    *reinterpret_cast<uint4*>(v_out + out_base + d) = o0_raw;
    *reinterpret_cast<uint4*>(v_out + out_base + d + half) = o1_raw;
  }
}

__global__ void __launch_bounds__(256) mk_vit_qkv_bias_rope_split_kernel(
    const torch::BFloat16* __restrict__ qkv,
    const torch::BFloat16* __restrict__ bias,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    torch::BFloat16* __restrict__ q_out,
    torch::BFloat16* __restrict__ k_out,
    torch::BFloat16* __restrict__ v_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t D) {
  const int64_t half_d = D >> 1;
  const int64_t total_pairs = B * S * H * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) return;
  const int64_t d = idx % half_d;
  const int64_t t1 = idx / half_d;
  const int64_t h = t1 % H;
  const int64_t t2 = t1 / H;
  const int64_t s = t2 % S;
  const int64_t b = t2 / S;
  const int64_t tok = b * S + s;
  const int64_t HD = H * D;
  const int64_t src_base = tok * (3 * HD);
  const int64_t hd = h * D;
  const float cv = cos_t[s * half_d + d];
  const float sv = sin_t[s * half_d + d];
  const int64_t q0_col = hd + d;
  const int64_t q1_col = hd + d + half_d;
  const float q0 = w5l_to_f32(qkv[src_base + q0_col]) + w5l_to_f32(bias[q0_col]);
  const float q1 = w5l_to_f32(qkv[src_base + q1_col]) + w5l_to_f32(bias[q1_col]);
  const int64_t k0_col = HD + hd + d;
  const int64_t k1_col = HD + hd + d + half_d;
  const float k0 = w5l_to_f32(qkv[src_base + k0_col]) + w5l_to_f32(bias[k0_col]);
  const float k1 = w5l_to_f32(qkv[src_base + k1_col]) + w5l_to_f32(bias[k1_col]);
  const int64_t v0_col = 2 * HD + hd + d;
  const int64_t v1_col = 2 * HD + hd + d + half_d;
  const float v0 = w5l_to_f32(qkv[src_base + v0_col]) + w5l_to_f32(bias[v0_col]);
  const float v1 = w5l_to_f32(qkv[src_base + v1_col]) + w5l_to_f32(bias[v1_col]);
  const int64_t dst_base = ((b * H + h) * S + s) * D;
  q_out[dst_base + d] = w5l_to_bf16(q0 * cv - q1 * sv);
  q_out[dst_base + d + half_d] = w5l_to_bf16(q1 * cv + q0 * sv);
  k_out[dst_base + d] = w5l_to_bf16(k0 * cv - k1 * sv);
  k_out[dst_base + d + half_d] = w5l_to_bf16(k1 * cv + k0 * sv);
  v_out[dst_base + d] = w5l_to_bf16(v0);
  v_out[dst_base + d + half_d] = w5l_to_bf16(v1);
}

// Graph-safe SWA KV scatter by GPU positions tensor
template <typename TableT, typename PosT>
__global__ void __launch_bounds__(64) mk_swa_commit_by_positions_kernel(
    torch::BFloat16* __restrict__ cache_swa,
    const TableT* __restrict__ swa_table,
    const PosT* __restrict__ positions,
    const torch::BFloat16* __restrict__ current_kv,
    int64_t num_blocks,
    int64_t block_size,
    int64_t table_cols,
    int64_t dim) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t pos = static_cast<int64_t>(positions[row]);
  if (pos < 0) return;
  const int64_t col = (pos / block_size) % table_cols;
  const int64_t blk = static_cast<int64_t>(swa_table[col]);
  if (blk < 0 || blk >= num_blocks) return;
  const int64_t slot = blk * block_size + (pos % block_size);
  const int64_t d8 = dim >> 3;
  const uint4* src8 = reinterpret_cast<const uint4*>(current_kv + row * dim);
  uint4* dst8 = reinterpret_cast<uint4*>(cache_swa + slot * dim);
  for (int64_t c = threadIdx.x; c < d8; c += blockDim.x) {
    dst8[c] = src8[c];
  }
}

// Graph-safe M=128 lower-triangular + compressed picks builder
template <typename PickT>
__global__ void __launch_bounds__(256) mk_late128_concat_picks_kernel(
    const PickT* __restrict__ comp_picks,
    int32_t* __restrict__ out_picks,
    int64_t K_comp,
    int64_t base_rows,
    int64_t comp_limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t total_cols = 128 + K_comp;
  int32_t* dst = out_picks + row * total_cols;
  const PickT* src = comp_picks + row * K_comp;
  for (int64_t c = threadIdx.x; c < total_cols; c += blockDim.x) {
    if (c < 128) {
      dst[c] = (c <= row) ? static_cast<int32_t>(c) : -1;
    } else {
      const int64_t k = c - 128;
      const int64_t v = static_cast<int64_t>(src[k]);
      dst[c] = (v >= 0 && v < comp_limit) ? static_cast<int32_t>(v + base_rows) : -1;
    }
  }
}

}  // namespace

torch::Tensor v13_mk_pack_fp8_gate_u8(
    const torch::Tensor& fp8_in,
    const torch::Tensor& weights_f32,
    const torch::Tensor& indices_i64) {
  CHECK_EQ(fp8_in.dim(), 2);
  CHECK_EQ(fp8_in.scalar_type(), torch::kUInt8);
  CHECK_EQ(weights_f32.dim(), 2);
  CHECK_EQ(indices_i64.dim(), 2);
  const int64_t rows = fp8_in.size(0);
  const int64_t H = fp8_in.size(1);
  const int64_t K = weights_f32.size(1);
  CHECK_EQ(H % 16, 0);
  CHECK_EQ(weights_f32.size(0), rows);
  CHECK_EQ(indices_i64.size(0), rows);
  CHECK_EQ(indices_i64.size(1), K);
  CHECK_LE(K, 32);
  const torch::Tensor fc = fp8_in.contiguous();
  const torch::Tensor wc = weights_f32.contiguous();
  const torch::Tensor ic = indices_i64.contiguous();
  auto out = torch::empty({rows, H + K * 8}, fc.options());
  if (rows == 0) return out;
  const auto stream = current_musa_stream(fc.device());
  mk_pack_fp8_gate_u8_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      fc.data_ptr<uint8_t>(),
      wc.data_ptr<float>(),
      ic.data_ptr<int64_t>(),
      out.data_ptr<uint8_t>(),
      rows, H, K);
  check_musa_kernel_launch("v13_mk_pack_fp8_gate_u8");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mk_unpack_fp8_gate_u8(
    const torch::Tensor& packed_all,
    int64_t hidden_cols,
    int64_t topk) {
  CHECK_EQ(packed_all.dim(), 2);
  CHECK_EQ(packed_all.scalar_type(), torch::kUInt8);
  CHECK_EQ(hidden_cols % 16, 0);
  CHECK_EQ(packed_all.size(1), hidden_cols + topk * 8);
  CHECK_LE(topk, 32);
  const int64_t rows = packed_all.size(0);
  const torch::Tensor pc = packed_all.contiguous();
  auto fp8_out = torch::empty({rows, hidden_cols}, pc.options());
  auto w_out = torch::empty({rows, topk}, pc.options().dtype(torch::kFloat32));
  auto i_out = torch::empty({rows, topk}, pc.options().dtype(torch::kInt64));
  if (rows == 0) return {fp8_out, w_out, i_out};
  const auto stream = current_musa_stream(pc.device());
  mk_unpack_fp8_gate_u8_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      pc.data_ptr<uint8_t>(),
      fp8_out.data_ptr<uint8_t>(),
      w_out.data_ptr<float>(),
      i_out.data_ptr<int64_t>(),
      rows, hidden_cols, topk);
  check_musa_kernel_launch("v13_mk_unpack_fp8_gate_u8");
  return {std::move(fp8_out), std::move(w_out), std::move(i_out)};
}

std::pair<torch::Tensor, torch::Tensor> v13_mk_bf16_to_rowwise_fp8_pad16(
    const torch::Tensor& x_bf16) {
  CHECK_EQ(x_bf16.dim(), 2);
  CHECK_EQ(x_bf16.scalar_type(), torch::kBFloat16);
  const torch::Tensor xc = x_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_EQ(K % 8, 0);
  const int64_t M_pad = ((M + 15) / 16) * 16;
  c10::DeviceGuard guard(xc.device());
  auto out_fp8 = torch::empty({M_pad, K}, xc.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({M_pad, 1}, xc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(xc.device());
  mk_bf16_to_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(M_pad), 256, 0, stream>>>(
      xc.data_ptr<torch::BFloat16>(),
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      M,
      K);
  check_musa_kernel_launch("v13_mk_bf16_to_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

std::pair<torch::Tensor, torch::Tensor> v13_mk_vit_rmsnorm_rowwise_fp8_pad16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& weight_fp32,
    double eps) {
  CHECK_EQ(x_bf16.dim(), 2);
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = weight_fp32.contiguous();
  CHECK_EQ(wc.scalar_type(), torch::kFloat32);
  const int64_t S = xc.size(0);
  const int64_t C = xc.size(1);
  CHECK_EQ(C % 8, 0);
  const int64_t S_pad = ((S + 15) / 16) * 16;
  c10::DeviceGuard guard(xc.device());
  auto out_fp8 = torch::empty({S_pad, C}, xc.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({S_pad, 1}, xc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(xc.device());
  mk_vit_rmsnorm_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(S_pad), 256, 0, stream>>>(
      xc.data_ptr<torch::BFloat16>(),
      wc.data_ptr<float>(),
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      S,
      C,
      static_cast<float>(eps));
  check_musa_kernel_launch("v13_mk_vit_rmsnorm_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

std::pair<torch::Tensor, torch::Tensor> v13_mk_vit_add_bias_rmsnorm_rowwise_fp8_pad16(
    torch::Tensor& x_inout,
    const std::optional<torch::Tensor>& y_bf16,
    const std::optional<torch::Tensor>& bias_bf16,
    const torch::Tensor& norm_w_fp32,
    double eps) {
  CHECK_EQ(x_inout.dim(), 2);
  CHECK(x_inout.is_contiguous());
  torch::Tensor yc;
  if (y_bf16.has_value() && y_bf16->defined()) {
    yc = y_bf16->contiguous();
  }
  const torch::Tensor wc = norm_w_fp32.contiguous();
  CHECK_EQ(wc.scalar_type(), torch::kFloat32);
  torch::Tensor bc;
  if (bias_bf16.has_value() && bias_bf16->defined()) {
    bc = bias_bf16->contiguous();
  }
  const int64_t S = x_inout.size(0);
  const int64_t C = x_inout.size(1);
  if (yc.defined()) {
    CHECK_GE(yc.size(0), S);
    CHECK_EQ(yc.size(1), C);
  }
  CHECK_EQ(C % 8, 0);
  const int64_t S_pad = ((S + 15) / 16) * 16;
  c10::DeviceGuard guard(x_inout.device());
  auto out_fp8 = torch::empty({S_pad, C}, x_inout.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({S_pad, 1}, x_inout.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(x_inout.device());
  mk_vit_add_bias_rmsnorm_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(S_pad), 256, 0, stream>>>(
      x_inout.data_ptr<torch::BFloat16>(),
      yc.defined() ? yc.data_ptr<torch::BFloat16>() : nullptr,
      bc.defined() ? bc.data_ptr<torch::BFloat16>() : nullptr,
      wc.data_ptr<float>(),
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      S,
      C,
      static_cast<float>(eps));
  check_musa_kernel_launch("v13_mk_vit_add_bias_rmsnorm_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

std::pair<torch::Tensor, torch::Tensor> v13_mk_swiglu_rowwise_fp8_pad16(
    const torch::Tensor& gate_up_bf16,
    int64_t valid_rows,
    double limit) {
  CHECK_EQ(gate_up_bf16.dim(), 2);
  const torch::Tensor gc = gate_up_bf16.contiguous();
  const int64_t I = gc.size(1) / 2;
  CHECK_EQ(I * 2, gc.size(1));
  CHECK_EQ(I % 8, 0);
  CHECK_LE(valid_rows, gc.size(0));
  const int64_t M_pad = ((valid_rows + 15) / 16) * 16;
  c10::DeviceGuard guard(gc.device());
  auto out_fp8 = torch::empty({M_pad, I}, gc.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({M_pad, 1}, gc.options().dtype(torch::kFloat32));
  const auto stream = current_musa_stream(gc.device());
  mk_swiglu_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(M_pad), 256, 0, stream>>>(
      gc.data_ptr<torch::BFloat16>(),
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      valid_rows,
      I,
      static_cast<float>(limit));
  check_musa_kernel_launch("v13_mk_swiglu_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mk_vit_qkv_bias_rope_split(const torch::Tensor& qkv_padded,
                               const torch::Tensor& bias_bf16,
                               const torch::Tensor& cos_all,
                               const torch::Tensor& sin_all,
                               int64_t batch,
                               int64_t seq_len,
                               int64_t heads,
                               int64_t head_dim) {
  const torch::Tensor qc = qkv_padded.contiguous();
  const torch::Tensor bc = bias_bf16.contiguous();
  const torch::Tensor cc = cos_all.contiguous();
  const torch::Tensor sc = sin_all.contiguous();
  CHECK_GE(qc.size(0), batch * seq_len);
  CHECK_EQ(qc.size(1), 3 * heads * head_dim);
  CHECK_EQ(bc.numel(), 3 * heads * head_dim);
  c10::DeviceGuard guard(qc.device());
  auto q_out = torch::empty({batch, heads, seq_len, head_dim}, qc.options());
  auto k_out = torch::empty({batch, heads, seq_len, head_dim}, qc.options());
  auto v_out = torch::empty({batch, heads, seq_len, head_dim}, qc.options());
  const auto stream = current_musa_stream(qc.device());
  const int64_t total_tokens = batch * seq_len;
  const int64_t vec_chunks = heads * (head_dim / 16);
  if ((head_dim % 16) == 0 && vec_chunks > 0 && vec_chunks <= 512) {
    const uint32_t threads = static_cast<uint32_t>(((vec_chunks + 31) / 32) * 32);
    mk_vit_qkv_bias_rope_split_vec8_kernel<<<static_cast<uint32_t>(total_tokens), threads, 0, stream>>>(
        qc.data_ptr<torch::BFloat16>(),
        bc.data_ptr<torch::BFloat16>(),
        cc.data_ptr<float>(),
        sc.data_ptr<float>(),
        q_out.data_ptr<torch::BFloat16>(),
        k_out.data_ptr<torch::BFloat16>(),
        v_out.data_ptr<torch::BFloat16>(),
        seq_len,
        heads,
        head_dim);
  } else {
    const int64_t total_pairs = total_tokens * heads * (head_dim / 2);
    const uint32_t grid = static_cast<uint32_t>((total_pairs + 255) / 256);
    mk_vit_qkv_bias_rope_split_kernel<<<grid, 256, 0, stream>>>(
        qc.data_ptr<torch::BFloat16>(),
        bc.data_ptr<torch::BFloat16>(),
        cc.data_ptr<float>(),
        sc.data_ptr<float>(),
        q_out.data_ptr<torch::BFloat16>(),
        k_out.data_ptr<torch::BFloat16>(),
        v_out.data_ptr<torch::BFloat16>(),
        batch,
        seq_len,
        heads,
        head_dim);
  }
  check_musa_kernel_launch("v13_mk_vit_qkv_bias_rope_split");
  return {std::move(q_out), std::move(k_out), std::move(v_out)};
}

void v13_mk_swa_commit_by_positions(torch::Tensor& cache_swa,
                                    const torch::Tensor& swa_table,
                                    const torch::Tensor& positions,
                                    const torch::Tensor& current_kv) {
  CHECK_EQ(cache_swa.dim(), 3);
  CHECK(cache_swa.is_contiguous());
  const torch::Tensor tc = swa_table.contiguous();
  const torch::Tensor pc = positions.contiguous();
  const torch::Tensor kvc = current_kv.contiguous();
  const int64_t M = kvc.size(0);
  const int64_t dim = kvc.size(1);
  CHECK_EQ(pc.numel(), M);
  CHECK(pc.scalar_type() == torch::kInt64 || pc.scalar_type() == torch::kInt32);
  CHECK_EQ(dim, cache_swa.size(2));
  CHECK_EQ(dim % 8, 0);
  c10::DeviceGuard guard(cache_swa.device());
  const auto stream = current_musa_stream(cache_swa.device());
  auto launch = [&](auto* t_ptr) {
    if (pc.scalar_type() == torch::kInt32) {
      mk_swa_commit_by_positions_kernel<<<static_cast<uint32_t>(M), 64, 0, stream>>>(
          cache_swa.data_ptr<torch::BFloat16>(),
          t_ptr,
          pc.data_ptr<int32_t>(),
          kvc.data_ptr<torch::BFloat16>(),
          cache_swa.size(0),
          cache_swa.size(1),
          tc.size(1),
          dim);
    } else {
      mk_swa_commit_by_positions_kernel<<<static_cast<uint32_t>(M), 64, 0, stream>>>(
          cache_swa.data_ptr<torch::BFloat16>(),
          t_ptr,
          pc.data_ptr<int64_t>(),
          kvc.data_ptr<torch::BFloat16>(),
          cache_swa.size(0),
          cache_swa.size(1),
          tc.size(1),
          dim);
    }
  };
  if (tc.scalar_type() == torch::kInt32) {
    launch(tc.data_ptr<int32_t>());
  } else {
    launch(tc.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("v13_mk_swa_commit_by_positions");
}

torch::Tensor v13_mk_late128_concat_picks(const torch::Tensor& comp_picks,
                                          int64_t base_rows,
                                          int64_t comp_limit) {
  const torch::Tensor cc = comp_picks.contiguous();
  CHECK_EQ(cc.dim(), 2);
  CHECK_EQ(cc.size(0), 128);
  const int64_t K_comp = cc.size(1);
  c10::DeviceGuard guard(cc.device());
  auto out = torch::empty({128, 128 + K_comp}, cc.options().dtype(torch::kInt32));
  const auto stream = current_musa_stream(cc.device());
  if (cc.scalar_type() == torch::kInt32) {
    mk_late128_concat_picks_kernel<int32_t><<<128, 256, 0, stream>>>(
        cc.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(),
        K_comp,
        base_rows,
        comp_limit);
  } else {
    mk_late128_concat_picks_kernel<int64_t><<<128, 256, 0, stream>>>(
        cc.data_ptr<int64_t>(),
        out.data_ptr<int32_t>(),
        K_comp,
        base_rows,
        comp_limit);
  }
  check_musa_kernel_launch("v13_mk_late128_concat_picks");
  return out;
}


// =============================================================================
// Wave 5A-4: Fused Early-Prefill Output Inverse-RoPE + Transpose + Rowwise FP8
//   1. v13_mk_out_rope_transpose_rowwise_fp8_pad16:
//      [T, 64, 512] BF16 -> [8, T_pad, 4096] FP8 + [8, T_pad, 1] F32 scale
//   2. v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16:
//      8 x [T_pad, 1024] BF16 -> [T_pad, 8192] FP8 + [T_pad, 1] F32 scale
// =============================================================================
namespace {

template <typename PosT>
__global__ void __launch_bounds__(256) mk_out_rope_transpose_rowwise_fp8_pad16_kernel(
    const c10::BFloat16* __restrict__ input,  // [T, 64, 512]
    const PosT* __restrict__ positions,       // [T]
    const float* __restrict__ table,          // [table_rows, 64]
    c10::Float8_e4m3fn* __restrict__ out_fp8, // [8, T_pad, 4096]
    float* __restrict__ out_scale,            // [8, T_pad]
    int64_t T,
    int64_t T_pad,
    int64_t table_rows) {
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t g = bid / T_pad;
  const int64_t t = bid - g * T_pad;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + (g * T_pad + t) * 4096);
  if (t >= T) {
    const uint2 z = make_uint2(0u, 0u);
    dst8[tid] = z;
    dst8[tid + 256] = z;
    if (tid == 0) out_scale[g * T_pad + t] = 1.0f;
    return;
  }

  const int64_t pos = static_cast<int64_t>(positions[t]);
  const float* tbl = table + ((pos >= 0 && pos < table_rows) ? pos : 0) * 64;
  // 8 warps -> warp w handles head g*8 + w (512 elems = 64 uint4s = 2 uint4s/lane!).
  const int64_t head = g * 8 + warp;
  const uint4* src8 = reinterpret_cast<const uint4*>(input + (t * 64 + head) * 512);

  float v0[8], v1[8];
  const uint4 r0 = src8[lane];
  const uint4 r1 = src8[32 + lane];
  const torch::BFloat16* b0 = reinterpret_cast<const torch::BFloat16*>(&r0);
  const torch::BFloat16* b1 = reinterpret_cast<const torch::BFloat16*>(&r1);
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] = w5l_to_f32(b0[i]);
    local_max = fmaxf(local_max, fabsf(v0[i]));
  }
  const int32_t col1_base = 256 + (lane << 3);
  if (col1_base >= 448) {
    // Rotary tail [448..511]: 4 adjacent pairs inside v1[0..7], zero shuffles!
    const int32_t pair0 = (col1_base - 448) >> 1;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x = w5l_to_f32(b1[2 * p]);
      const float y = w5l_to_f32(b1[2 * p + 1]);
      const float c = tbl[pair0 + p];
      const float s = -tbl[32 + pair0 + p];
      const float re = w5l_to_f32(static_cast<torch::BFloat16>(x * c - y * s));
      const float ro = w5l_to_f32(static_cast<torch::BFloat16>(y * c + x * s));
      v1[2 * p] = re;
      v1[2 * p + 1] = ro;
      local_max = fmaxf(local_max, fmaxf(fabsf(re), fabsf(ro)));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v1[i] = w5l_to_f32(b1[i]);
      local_max = fmaxf(local_max, fabsf(v1[i]));
    }
  }

  const float bmax = mk_w2_block_max(local_max);
  const float scale = fmaxf(bmax / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[g * T_pad + t] = scale;

  uint2* dst_h8 = dst8 + warp * 64;
  dst_h8[lane] = mk_w2_pack8_fp8(v0, inv_s);
  dst_h8[32 + lane] = mk_w2_pack8_fp8(v1, inv_s);
}

struct MkGrpPtrs8 {
  const c10::BFloat16* p[8];
};

__global__ void __launch_bounds__(256) mk_grouped_ptrs_transpose_rowwise_fp8_pad16_kernel(
    MkGrpPtrs8 ptrs,
    c10::Float8_e4m3fn* __restrict__ out_fp8, // [T_pad, 8192]
    float* __restrict__ out_scale,            // [T_pad]
    int64_t T,
    int64_t T_pad) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + t * 8192);
  if (t >= T) {
    const uint2 z = make_uint2(0u, 0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) dst8[tid + j * 256] = z;
    if (tid == 0) out_scale[t] = 1.0f;
    return;
  }

  // 8 warps -> warp g handles group g (1024 elems = 128 uint4s = 4 uint4s/lane!).
  const uint4* src8 = reinterpret_cast<const uint4*>(ptrs.p[warp] + t * 1024);
  float v[4][8];
  float local_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 r = src8[j * 32 + lane];
    const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[j][i] = w5l_to_f32(b[i]);
      local_max = fmaxf(local_max, fabsf(v[j][i]));
    }
  }

  const float bmax = mk_w2_block_max(local_max);
  const float scale = fmaxf(bmax / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) out_scale[t] = scale;

  uint2* dst_g8 = dst8 + warp * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst_g8[j * 32 + lane] = mk_w2_pack8_fp8(v[j], inv_s);
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor>
v13_mk_out_rope_transpose_rowwise_fp8_pad16(const torch::Tensor& attention,
                                            const torch::Tensor& positions,
                                            const torch::Tensor& table) {
  CHECK_EQ(attention.dim(), 3);
  CHECK_EQ(attention.size(1), 64);
  CHECK_EQ(attention.size(2), 512);
  CHECK_EQ(attention.scalar_type(), torch::kBFloat16);
  CHECK_EQ(table.size(1), 64);
  const torch::Tensor ac = attention.contiguous();
  const torch::Tensor pc = positions.contiguous();
  const torch::Tensor tc = table.contiguous();
  const int64_t T = ac.size(0);
  const int64_t T_pad = ((T + 15) / 16) * 16;
  c10::DeviceGuard guard(ac.device());
  auto out_fp8 = torch::empty({8, T_pad, 4096}, ac.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({8, T_pad, 1}, ac.options().dtype(torch::kFloat32));
  if (T_pad == 0) return {std::move(out_fp8), std::move(out_scale)};
  const auto stream = current_musa_stream(ac.device());
  const uint32_t grid = static_cast<uint32_t>(8 * T_pad);
  if (pc.scalar_type() == torch::kInt32) {
    mk_out_rope_transpose_rowwise_fp8_pad16_kernel<int32_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), pc.data_ptr<int32_t>(), tc.data_ptr<float>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(), out_scale.data_ptr<float>(),
        T, T_pad, tc.size(0));
  } else {
    mk_out_rope_transpose_rowwise_fp8_pad16_kernel<int64_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), pc.data_ptr<int64_t>(), tc.data_ptr<float>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(), out_scale.data_ptr<float>(),
        T, T_pad, tc.size(0));
  }
  check_musa_kernel_launch("v13_mk_out_rope_transpose_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

std::pair<torch::Tensor, torch::Tensor>
v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16(
    const std::vector<torch::Tensor>& group_outs,
    int64_t valid_rows) {
  CHECK_EQ(group_outs.size(), 8u);
  const int64_t T_pad = group_outs[0].size(0);
  CHECK_EQ(group_outs[0].size(1), 1024);
  CHECK_EQ(T_pad % 16, 0);
  c10::DeviceGuard guard(group_outs[0].device());
  MkGrpPtrs8 ptrs;
  for (int g = 0; g < 8; ++g) {
    CHECK(group_outs[g].is_contiguous());
    CHECK_EQ(group_outs[g].size(0), T_pad);
    CHECK_EQ(group_outs[g].size(1), 1024);
    ptrs.p[g] = group_outs[g].data_ptr<c10::BFloat16>();
  }
  auto out_fp8 = torch::empty({T_pad, 8192}, group_outs[0].options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale = torch::empty({T_pad, 1}, group_outs[0].options().dtype(torch::kFloat32));
  if (T_pad == 0) return {std::move(out_fp8), std::move(out_scale)};
  const auto stream = current_musa_stream(group_outs[0].device());
  mk_grouped_ptrs_transpose_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(T_pad), 256, 0, stream>>>(
      ptrs, out_fp8.data_ptr<c10::Float8_e4m3fn>(), out_scale.data_ptr<float>(),
      valid_rows, T_pad);
  check_musa_kernel_launch("v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

namespace {

template <typename PosT>
__global__ void __launch_bounds__(256) mk_out_rope_transpose_bf16_pad16_kernel(
    const c10::BFloat16* __restrict__ input,  // [T, 64, 512]
    const PosT* __restrict__ positions,       // [T]
    const float* __restrict__ table,          // [table_rows, 64]
    c10::BFloat16* __restrict__ out_bf16,     // [8, T_pad, 4096]
    int64_t T,
    int64_t T_pad,
    int64_t table_rows) {
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t g = bid / T_pad;
  const int64_t t = bid - g * T_pad;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  uint4* dst8 = reinterpret_cast<uint4*>(out_bf16 + (g * T_pad + t) * 4096);
  if (t >= T) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    dst8[tid] = z;
    dst8[tid + 256] = z;
    return;
  }

  const int64_t pos = static_cast<int64_t>(positions[t]);
  const float* tbl = table + ((pos >= 0 && pos < table_rows) ? pos : 0) * 64;
  const int64_t head = g * 8 + warp;
  const uint4* src8 = reinterpret_cast<const uint4*>(input + (t * 64 + head) * 512);
  uint4* dst_h8 = dst8 + warp * 64;

  dst_h8[lane] = src8[lane];
  uint4 r1 = src8[32 + lane];
  const int32_t col1_base = 256 + (lane << 3);
  if (col1_base >= 448) {
    const int32_t pair0 = (col1_base - 448) >> 1;
    c10::BFloat16* b1 = reinterpret_cast<c10::BFloat16*>(&r1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x = w5l_to_f32(b1[2 * p]);
      const float y = w5l_to_f32(b1[2 * p + 1]);
      const float c = tbl[pair0 + p];
      const float s = -tbl[32 + pair0 + p];
      b1[2 * p] = w5l_to_bf16(x * c - y * s);
      b1[2 * p + 1] = w5l_to_bf16(y * c + x * s);
    }
  }
  dst_h8[32 + lane] = r1;
}

__global__ void __launch_bounds__(128, 4)
mk_mhc_post_pre_norm_fp8_reg_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, 5120]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, 5120]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [5120]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, 5120]
    c10::BFloat16* __restrict__ norm_out,        // [M, 5120]
    uint8_t* __restrict__ fp8_out,               // [M, 5120] or nullptr
    int64_t hidden,
    float eps,
    float inv_fp8_scale) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* hp = attn_post + t * 4;
  const float* hc = attn_comb + t * 16;
  const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
  const float ap0 = attn_pre[t * 4 + 0];
  const float ap1 = attn_pre[t * 4 + 1];
  const float ap2 = attn_pre[t * 4 + 2];
  const float ap3 = attn_pre[t * 4 + 3];

  const W5eBf16Vec8* val_p = reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden);
  const W5eBf16Vec8* r0_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3_p = reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);
  W5eBf16Vec8* o0_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 0) * hidden);
  W5eBf16Vec8* o1_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 1) * hidden);
  W5eBf16Vec8* o2_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 2) * hidden);
  W5eBf16Vec8* o3_p = reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 3) * hidden);

  W5eBf16Vec8 pr[5];
  float sq = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 vraw = val_p[c];
    const W5eBf16Vec8 r0 = r0_p[c];
    const W5eBf16Vec8 r1 = r1_p[c];
    const W5eBf16Vec8 r2 = r2_p[c];
    const W5eBf16Vec8 r3 = r3_p[c];
    W5eBf16Vec8 o0, o1, o2, o3, pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float vf = w5l_to_f32(vraw.elem[k]);
      const float f0 = w5l_to_f32(r0.elem[k]);
      const float f1 = w5l_to_f32(r1.elem[k]);
      const float f2 = w5l_to_f32(r2.elem[k]);
      const float f3 = w5l_to_f32(r3.elem[k]);
      const c10::BFloat16 b0 = w5l_to_bf16(
          hc[0] * f0 + hc[4] * f1 + hc[8] * f2 + hc[12] * f3 + hp0 * vf);
      const c10::BFloat16 b1 = w5l_to_bf16(
          hc[1] * f0 + hc[5] * f1 + hc[9] * f2 + hc[13] * f3 + hp1 * vf);
      const c10::BFloat16 b2 = w5l_to_bf16(
          hc[2] * f0 + hc[6] * f1 + hc[10] * f2 + hc[14] * f3 + hp2 * vf);
      const c10::BFloat16 b3 = w5l_to_bf16(
          hc[3] * f0 + hc[7] * f1 + hc[11] * f2 + hc[15] * f3 + hp3 * vf);
      o0.elem[k] = b0;
      o1.elem[k] = b1;
      o2.elem[k] = b2;
      o3.elem[k] = b3;
      const c10::BFloat16 bn = w5l_to_bf16(
          w5l_to_f32(b0) * ap0 + w5l_to_f32(b1) * ap1 +
          w5l_to_f32(b2) * ap2 + w5l_to_f32(b3) * ap3);
      pv.elem[k] = bn;
      const float fv = w5l_to_f32(bn);
      sq += fv * fv;
    }
    o0_p[c] = o0;
    o1_p[c] = o1;
    o2_p[c] = o2;
    o3_p[c] = o3;
    pr[chunk] = pv;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(tot * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* nov = reinterpret_cast<W5eBf16Vec8*>(norm_out + t * hidden);
  uint2* fp8_v = (fp8_out != nullptr) ? reinterpret_cast<uint2*>(fp8_out + t * hidden) : nullptr;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 wr = wv[c];
    const W5eBf16Vec8 pv = pr[chunk];
    W5eBf16Vec8 ov;
    float nf[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const c10::BFloat16 ob = w5l_to_bf16(w5l_to_f32(pv.elem[k]) * inv * w5l_to_f32(wr.elem[k]));
      ov.elem[k] = ob;
      nf[k] = w5l_to_f32(ob);
    }
    nov[c] = ov;
    if (fp8_v != nullptr) {
      fp8_v[c] = mk_w2_pack8_fp8(nf, inv_fp8_scale);
    }
  }
}

}  // namespace

torch::Tensor v13_mk_out_rope_transpose_bf16_pad16(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& table) {
  CHECK_EQ(attention.dim(), 3);
  CHECK_EQ(attention.size(1), 64);
  CHECK_EQ(attention.size(2), 512);
  CHECK_EQ(table.size(1), 64);
  const torch::Tensor ac = attention.contiguous();
  const torch::Tensor pc = positions.contiguous();
  const torch::Tensor tc = table.contiguous();
  const int64_t T = ac.size(0);
  const int64_t T_pad = ((T + 15) / 16) * 16;
  c10::DeviceGuard guard(ac.device());
  auto out = torch::empty({8, T_pad, 4096}, ac.options());
  if (T_pad == 0) return out;
  const auto stream = current_musa_stream(ac.device());
  const uint32_t grid = static_cast<uint32_t>(8 * T_pad);
  if (pc.scalar_type() == torch::kInt32) {
    mk_out_rope_transpose_bf16_pad16_kernel<int32_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), pc.data_ptr<int32_t>(), tc.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(), T, T_pad, tc.size(0));
  } else {
    mk_out_rope_transpose_bf16_pad16_kernel<int64_t><<<grid, 256, 0, stream>>>(
        ac.data_ptr<c10::BFloat16>(), pc.data_ptr<int64_t>(), tc.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(), T, T_pad, tc.size(0));
  }
  check_musa_kernel_launch("v13_mk_out_rope_transpose_bf16_pad16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mk_mhc_post_pre_norm_fp8(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps,
    double fp8_scale) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = attn_post.contiguous();
  const torch::Tensor cc = attn_comb.contiguous();
  const torch::Tensor apc = attn_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(hidden, 5120);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor res1 = torch::empty_like(rc);
  torch::Tensor ffn_norm = torch::empty({rows, hidden}, rc.options());
  torch::Tensor ffn_fp8;
  const bool want_fp8 = fp8_scale > 0.0;
  if (want_fp8) {
    ffn_fp8 = torch::empty({rows, hidden}, rc.options().dtype(torch::kUInt8));
  }
  if (rows == 0) return {std::move(res1), std::move(ffn_norm), std::move(ffn_fp8)};
  const auto stream = current_musa_stream(rc.device());
  mk_mhc_post_pre_norm_fp8_reg_kernel<<<static_cast<uint32_t>(rows), 128, 0, stream>>>(
      vc.data_ptr<c10::BFloat16>(),
      rc.data_ptr<c10::BFloat16>(),
      pc.data_ptr<float>(),
      cc.data_ptr<float>(),
      apc.data_ptr<float>(),
      wc.data_ptr<c10::BFloat16>(),
      res1.data_ptr<c10::BFloat16>(),
      ffn_norm.data_ptr<c10::BFloat16>(),
      want_fp8 ? ffn_fp8.data_ptr<uint8_t>() : nullptr,
      hidden,
      w5l_to_f32(eps),
      want_fp8 ? (1.0f / static_cast<float>(fp8_scale)) : 1.0f);
  check_musa_kernel_launch("v13_mk_mhc_post_pre_norm_fp8");
  return {std::move(res1), std::move(ffn_norm), std::move(ffn_fp8)};
}


namespace {

__global__ void v13_apply_tree_2b_emb_copy_kernel(
    uint8_t* __restrict__ embeddings,
    const int64_t* __restrict__ branch_b_win,
    int64_t emb_row_bytes,
    int32_t Q) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bwin = static_cast<int32_t>(branch_b_win[r]);
  if (bwin < 2 || emb_row_bytes <= 0) return;
  const int64_t src_b = static_cast<int64_t>(Q - 2);
  uint8_t* base = embeddings + r * Q * emb_row_bytes;
  auto copy_row = [&](int64_t src_slot, int64_t dst_slot) {
    const uint8_t* src = base + src_slot * emb_row_bytes;
    uint8_t* dst = base + dst_slot * emb_row_bytes;
    if ((emb_row_bytes & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) &
         15u) == 0u) {
      const int64_t vecs = emb_row_bytes >> 4;
      const uint4* sv = reinterpret_cast<const uint4*>(src);
      uint4* dv = reinterpret_cast<uint4*>(dst);
      for (int64_t v = tid; v < vecs; v += blockDim.x) {
        dv[v] = sv[v];
      }
    } else {
      for (int64_t b = tid; b < emb_row_bytes; b += blockDim.x) {
        dst[b] = src[b];
      }
    }
  };
  if (bwin == 23) {
    copy_row(src_b + 1, 2);
  } else if (bwin < 10) {
    copy_row(src_b, 1);
    if (bwin >= 3) copy_row(src_b + 1, 2);
  } else {
    copy_row(src_b, 2);
    if (bwin >= 14) copy_row(src_b + 1, 3);
  }
}

__global__ void v13_w4_philox_u01_batch_kernel(
    const uint32_t* __restrict__ rng_meta,
    float* __restrict__ out,
    int64_t count,
    uint32_t stream_tag) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint4 rv = w4_philox4x32_10(
      make_uint4(rng_meta[2], rng_meta[3], static_cast<uint32_t>(i), stream_tag),
      make_uint2(rng_meta[0], rng_meta[1]));
  out[i] = w4_philox_u01(rv.x);
}

struct W4PrevCtx16 {
  int64_t v[16];
};

// Wave 4D: 1-launch fused copy+pad+ring update for DecodeGraph::update().
__global__ void v13_w4_decode_graph_update_inputs_kernel(
    int64_t* __restrict__ dst_tokens,
    const void* __restrict__ src_tokens,
    bool tok_i32,
    int64_t* __restrict__ dst_positions,
    const void* __restrict__ src_positions,
    bool pos_i32,
    int64_t n_tok,
    int32_t* __restrict__ dst_swa,
    const int32_t* __restrict__ src_swa,
    int64_t dst_swa_cols,
    int64_t src_swa_cols,
    int32_t* __restrict__ dst_r1,
    const int32_t* __restrict__ src_r1,
    int64_t dst_r1_cols,
    int64_t src_r1_cols,
    int32_t* __restrict__ dst_r2,
    const int32_t* __restrict__ src_r2,
    int64_t dst_r2_cols,
    int64_t src_r2_cols,
    int64_t B) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n_swa = B * dst_swa_cols;
  const int64_t n_r1 = (dst_r1 != nullptr) ? (B * dst_r1_cols) : 0;
  const int64_t n_r2 = (dst_r2 != nullptr) ? (B * dst_r2_cols) : 0;
  const int64_t total = n_tok + n_swa + n_r1 + n_r2;
  for (int64_t idx = tid; idx < total; idx += stride) {
    if (idx < n_tok) {
      dst_tokens[idx] =
          tok_i32 ? static_cast<int64_t>(
                        reinterpret_cast<const int32_t*>(src_tokens)[idx])
                  : reinterpret_cast<const int64_t*>(src_tokens)[idx];
      dst_positions[idx] =
          pos_i32 ? static_cast<int64_t>(
                        reinterpret_cast<const int32_t*>(src_positions)[idx])
                  : reinterpret_cast<const int64_t*>(src_positions)[idx];
    } else if (idx < n_tok + n_swa) {
      const int64_t k = idx - n_tok;
      const int64_t r = k / dst_swa_cols;
      const int64_t c = k - r * dst_swa_cols;
      const int64_t sc = (src_swa_cols == dst_swa_cols) ? c : (c % src_swa_cols);
      dst_swa[k] = src_swa[r * src_swa_cols + sc];
    } else if (idx < n_tok + n_swa + n_r1) {
      const int64_t k = idx - n_tok - n_swa;
      const int64_t r = k / dst_r1_cols;
      const int64_t c = k - r * dst_r1_cols;
      dst_r1[k] = (c < src_r1_cols) ? src_r1[r * src_r1_cols + c] : int32_t{-1};
    } else {
      const int64_t k = idx - n_tok - n_swa - n_r1;
      const int64_t r = k / dst_r2_cols;
      const int64_t c = k - r * dst_r2_cols;
      dst_r2[k] = (c < src_r2_cols) ? src_r2[r * src_r2_cols + c] : int32_t{-1};
    }
  }
}

// Wave 4D: 1-launch fused copy+ring+prev_ctx update for DraftGraph::prepare_entry().
__global__ void v13_w4_draft_graph_update_inputs_kernel(
    int64_t* __restrict__ dst_tokens,
    const void* __restrict__ src_tokens,
    bool tok_i32,
    int64_t* __restrict__ dst_positions,
    const void* __restrict__ src_positions,
    bool pos_i32,
    int64_t n_tok,
    int32_t* __restrict__ dst_tbl,
    const int32_t* __restrict__ src_tbl,
    int64_t dst_tbl_cols,
    int64_t src_tbl_cols,
    int64_t B,
    int64_t* __restrict__ dst_prev_ctx,
    W4PrevCtx16 prev_ctx,
    int64_t n_prev_ctx) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n_tbl = B * dst_tbl_cols;
  const int64_t total = n_tok + n_tbl + n_prev_ctx;
  for (int64_t idx = tid; idx < total; idx += stride) {
    if (idx < n_tok) {
      dst_tokens[idx] =
          tok_i32 ? static_cast<int64_t>(
                        reinterpret_cast<const int32_t*>(src_tokens)[idx])
                  : reinterpret_cast<const int64_t*>(src_tokens)[idx];
      dst_positions[idx] =
          pos_i32 ? static_cast<int64_t>(
                        reinterpret_cast<const int32_t*>(src_positions)[idx])
                  : reinterpret_cast<const int64_t*>(src_positions)[idx];
    } else if (idx < n_tok + n_tbl) {
      const int64_t k = idx - n_tok;
      const int64_t r = k / dst_tbl_cols;
      const int64_t c = k - r * dst_tbl_cols;
      const int64_t sc = (src_tbl_cols == dst_tbl_cols) ? c : (c % src_tbl_cols);
      dst_tbl[k] = src_tbl[r * src_tbl_cols + sc];
    } else {
      const int64_t r = idx - n_tok - n_tbl;
      dst_prev_ctx[r] = prev_ctx.v[r];
    }
  }
}

}  // namespace

int32_t v13_w10e_tree_2l_active_for_batch(int64_t B, int64_t Q) {
  return w10e_tree_2l_active_for_batch(B, Q);
}

void v13_local_topk_temp_bf16_out(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& temperatures,
    torch::Tensor& packed_out) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK(packed_out.is_contiguous());
  CHECK_EQ(packed_out.scalar_type(), torch::kInt32);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  CHECK_GE(packed_out.numel(), M * k_out * 2);
  if (M == 0) return;
  const auto dev = local_logits.device();
  torch::DeviceGuard guard(dev);
  const bool has_temps = temperatures.defined() && temperatures.numel() >= M;
  const bool temp_bf16 =
      has_temps && (temperatures.scalar_type() == torch::kBFloat16);
  v13_local_penalty_topk_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0,
                                       current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(local_logits.data_ptr<c10::BFloat16>()),
      packed_out.data_ptr<int32_t>(),
      M,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      /*unique_ids=*/nullptr,
      /*unique_counts=*/nullptr,
      /*unique_lens=*/nullptr,
      /*max_unique=*/0,
      /*freq_pen=*/nullptr,
      /*freq_bf16=*/false,
      /*pres_pen=*/nullptr,
      /*pres_bf16=*/false,
      /*rep_pen=*/nullptr,
      /*rep_bf16=*/false,
      has_temps ? temperatures.data_ptr() : nullptr,
      temp_bf16);
  check_musa_kernel_launch("v13_local_topk_temp_bf16_out");
}

void v13_w5_penalty_table_init_slots(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids,
    const torch::Tensor& init_mask,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    int64_t B,
    int64_t vocab_offset) {
  if (B <= 0) return;
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous());
  CHECK(slot_ids.defined() && slot_ids.scalar_type() == torch::kInt32 &&
        slot_ids.numel() >= B && slot_ids.is_contiguous());
  CHECK(init_mask.defined() && init_mask.scalar_type() == torch::kUInt8 &&
        init_mask.numel() >= B && init_mask.is_contiguous());
  const int64_t max_slots = penalty_table.size(0);
  const int64_t V_local = penalty_table.size(1);
  const int64_t max_unique =
      (unique_token_ids.defined() && unique_token_ids.dim() == 2 &&
       unique_token_ids.size(0) >= B)
          ? unique_token_ids.size(1)
          : int64_t{0};
  const int64_t* u_ids_ptr =
      (max_unique > 0) ? unique_token_ids.data_ptr<int64_t>() : nullptr;
  const int32_t* u_cnts_ptr =
      (max_unique > 0 && unique_token_counts.defined() &&
       unique_token_counts.dim() == 2 && unique_token_counts.size(0) >= B &&
       unique_token_counts.size(1) >= max_unique)
          ? unique_token_counts.data_ptr<int32_t>()
          : nullptr;
  const int32_t* u_lens_ptr =
      (max_unique > 0 && unique_token_ids_lens.defined() &&
       unique_token_ids_lens.numel() >= B)
          ? unique_token_ids_lens.data_ptr<int32_t>()
          : nullptr;
  const auto dev = penalty_table.device();
  torch::DeviceGuard guard(dev);
  v13_w5_penalty_table_init_slots_kernel<<<static_cast<uint32_t>(B), 256, 0,
                                           current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(penalty_table.data_ptr<int16_t>()),
      slot_ids.data_ptr<int32_t>(),
      init_mask.data_ptr<uint8_t>(),
      u_ids_ptr,
      u_cnts_ptr,
      u_lens_ptr,
      B,
      max_slots,
      V_local,
      max_unique,
      vocab_offset);
  check_musa_kernel_launch("v13_w5_penalty_table_init_slots");
}

void v13_local_penalty_topk_table_bf16_out(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& freq_pen_b,
    const torch::Tensor& pres_pen_b,
    const torch::Tensor& rep_pen_b,
    const torch::Tensor& temperatures,
    int64_t B,
    int64_t Q,
    torch::Tensor& packed_out) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  CHECK(B >= 0 && Q >= 1);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  CHECK_EQ(M, B * Q);
  CHECK(packed_out.defined() && packed_out.scalar_type() == torch::kInt32 &&
        packed_out.is_contiguous() && packed_out.numel() >= M * k_out * 2);
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous() && penalty_table.size(1) == V_local);
  if (M == 0) return;
  const auto dev = local_logits.device();
  torch::DeviceGuard guard(dev);
  const bool has_slots =
      slot_ids_b.defined() && slot_ids_b.numel() >= B &&
      slot_ids_b.scalar_type() == torch::kInt32 && slot_ids_b.is_contiguous();
  const bool has_fp =
      freq_pen_b.defined() && freq_pen_b.numel() >= B &&
      freq_pen_b.scalar_type() == torch::kFloat32 && freq_pen_b.is_contiguous();
  const bool has_pp =
      pres_pen_b.defined() && pres_pen_b.numel() >= B &&
      pres_pen_b.scalar_type() == torch::kFloat32 && pres_pen_b.is_contiguous();
  const bool has_rp =
      rep_pen_b.defined() && rep_pen_b.numel() >= B &&
      rep_pen_b.scalar_type() == torch::kFloat32 && rep_pen_b.is_contiguous();
  const bool has_temps = temperatures.defined() && temperatures.numel() >= M;
  const bool temp_bf16 =
      has_temps && (temperatures.scalar_type() == torch::kBFloat16);
  v13_local_penalty_topk_table_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0,
                                             current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(local_logits.data_ptr<c10::BFloat16>()),
      packed_out.data_ptr<int32_t>(),
      B,
      Q,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      reinterpret_cast<const uint16_t*>(penalty_table.const_data_ptr<int16_t>()),
      penalty_table.size(0),
      has_slots ? slot_ids_b.const_data_ptr<int32_t>() : nullptr,
      has_fp ? freq_pen_b.const_data_ptr<float>() : nullptr,
      has_pp ? pres_pen_b.const_data_ptr<float>() : nullptr,
      has_rp ? rep_pen_b.const_data_ptr<float>() : nullptr,
      has_temps ? temperatures.data_ptr() : nullptr,
      temp_bf16);
  check_musa_kernel_launch("v13_local_penalty_topk_table_bf16_out");
}

void v13_w5_penalty_table_update_accepted(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& next_tokens_2d,
    int64_t B,
    int64_t Q,
    int64_t vocab_offset) {
  if (B <= 0 || Q <= 0) return;
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous());
  CHECK(slot_ids_b.defined() && slot_ids_b.scalar_type() == torch::kInt32 &&
        slot_ids_b.numel() >= B && slot_ids_b.is_contiguous());
  CHECK(next_tokens_2d.defined() &&
        next_tokens_2d.scalar_type() == torch::kInt64 &&
        next_tokens_2d.numel() >= B * Q && next_tokens_2d.is_contiguous());
  const auto dev = penalty_table.device();
  torch::DeviceGuard guard(dev);
  v13_w5_penalty_table_update_accepted_kernel<<<static_cast<uint32_t>(B), 32, 0,
                                                current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(penalty_table.data_ptr<int16_t>()),
      slot_ids_b.const_data_ptr<int32_t>(),
      next_tokens_2d.const_data_ptr<int64_t>(),
      B,
      Q,
      penalty_table.size(0),
      penalty_table.size(1),
      vocab_offset);
  check_musa_kernel_launch("v13_w5_penalty_table_update_accepted");
}

void v13_merge_topk_topp_sample_philox_out(
    const torch::Tensor& gathered,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_sparse_ids,
    torch::Tensor& out_sparse_probs) {
  CHECK_EQ(gathered.dim(), 4);
  CHECK_EQ(gathered.scalar_type(), torch::kInt32);
  CHECK(gathered.is_contiguous());
  CHECK(rng_meta.defined() && rng_meta.numel() >= 5 && rng_meta.is_contiguous());
  const int64_t world = gathered.size(0);
  const int64_t M = gathered.size(1);
  const int32_t k_in = static_cast<int32_t>(gathered.size(2));
  CHECK_EQ(gathered.size(3), 2);
  const int32_t N = static_cast<int32_t>(world) * k_in;
  CHECK_LE(N, 2048);
  CHECK_LE(k_in, 256);
  if (M == 0) return;
  int32_t P = 1;
  while (P < N) P <<= 1;
  const auto dev = gathered.device();
  torch::DeviceGuard guard(dev);
  const bool has_top_k = top_k.defined() && top_k.numel() >= M;
  const bool has_top_p = top_p.defined() && top_p.numel() >= M;
  const bool top_p_bf16 =
      has_top_p && (top_p.scalar_type() == torch::kBFloat16);
  const bool has_ds = do_sample.defined() && do_sample.numel() >= M;
  v13_merge_topk_topp_sample_kernel<<<static_cast<uint32_t>(M), 256, 0,
                                      current_musa_stream(dev)>>>(
      gathered.data_ptr<int32_t>(),
      world,
      M,
      k_in,
      P,
      has_top_k ? top_k.data_ptr<int64_t>() : nullptr,
      has_top_p ? top_p.data_ptr() : nullptr,
      top_p_bf16,
      has_ds ? do_sample.data_ptr<bool>() : nullptr,
      /*uniform_rand=*/nullptr,
      /*rng_seed=*/0ULL,
      out_next_tokens.data_ptr<int64_t>(),
      out_sparse_ids.data_ptr<int32_t>(),
      out_sparse_probs.data_ptr<float>(),
      reinterpret_cast<const uint32_t*>(rng_meta.data_ptr<int32_t>()));
  check_musa_kernel_launch("v13_merge_topk_topp_sample_philox_out");
}

void v13_sparse_tree_2b_rejection_verify_philox_out(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_branch_b_win) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  CHECK(draft_token_ids.is_contiguous());
  CHECK(sparse_ids.is_contiguous());
  CHECK(sparse_probs.is_contiguous());
  CHECK(positions.is_contiguous());
  CHECK(rng_meta.defined() && rng_meta.numel() >= 5 && rng_meta.is_contiguous());
  const int64_t B = draft_token_ids.size(0);
  const int32_t K = static_cast<int32_t>(draft_token_ids.size(1));
  const int32_t Q = static_cast<int32_t>(sparse_ids.size(1));
  const int32_t K_s = static_cast<int32_t>(sparse_ids.size(2));
  CHECK_EQ(Q, K + 1);
  CHECK_LE(Q, 12);
  if (B == 0) return;
  const auto dev = sparse_ids.device();
  torch::DeviceGuard guard(dev);
  const bool has_ds = do_sample.defined() && do_sample.numel() >= B;
  const auto stream = current_musa_stream(dev);
  const uint32_t* rng_ptr =
      reinterpret_cast<const uint32_t*>(rng_meta.data_ptr<int32_t>());
  if (positions.scalar_type() == torch::kInt64) {
    v13_sparse_tree_2b_rejection_verify_kernel<int64_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            draft_token_ids.data_ptr<int64_t>(),
            sparse_ids.data_ptr<int32_t>(),
            sparse_probs.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            has_ds ? do_sample.data_ptr<bool>() : nullptr,
            /*u_acc=*/nullptr,
            /*u_rec=*/nullptr,
            out_next_tokens.data_ptr<int64_t>(),
            out_branch_b_win.data_ptr<int64_t>(),
            /*embeddings=*/nullptr,
            /*emb_row_bytes=*/0,
            K,
            Q,
            K_s,
            /*is_tree_2l=*/0,
            /*rng_seed=*/0ULL,
            rng_ptr);
  } else {
    v13_sparse_tree_2b_rejection_verify_kernel<int32_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            draft_token_ids.data_ptr<int64_t>(),
            sparse_ids.data_ptr<int32_t>(),
            sparse_probs.data_ptr<float>(),
            positions.data_ptr<int32_t>(),
            has_ds ? do_sample.data_ptr<bool>() : nullptr,
            /*u_acc=*/nullptr,
            /*u_rec=*/nullptr,
            out_next_tokens.data_ptr<int64_t>(),
            out_branch_b_win.data_ptr<int64_t>(),
            /*embeddings=*/nullptr,
            /*emb_row_bytes=*/0,
            K,
            Q,
            K_s,
            /*is_tree_2l=*/0,
            /*rng_seed=*/0ULL,
            rng_ptr);
  }
  check_musa_kernel_launch("v13_sparse_tree_2b_rejection_verify_philox_out");
}

void v13_apply_tree_2b_emb_copy(
    torch::Tensor& embeddings_inout,
    const torch::Tensor& branch_b_win,
    int32_t Q) {
  if (!embeddings_inout.defined() || !branch_b_win.defined() || Q <= 2) return;
  CHECK_EQ(embeddings_inout.dim(), 3);
  const int64_t B = embeddings_inout.size(0);
  if (B == 0) return;
  CHECK_EQ(embeddings_inout.size(1), Q);
  CHECK(embeddings_inout.is_contiguous());
  torch::Tensor bw = branch_b_win.is_contiguous() ? branch_b_win : branch_b_win.contiguous();
  const int64_t emb_row_bytes =
      embeddings_inout.size(2) * static_cast<int64_t>(embeddings_inout.element_size());
  const auto dev = embeddings_inout.device();
  torch::DeviceGuard guard(dev);
  v13_apply_tree_2b_emb_copy_kernel<<<static_cast<uint32_t>(B), 256, 0,
                                      current_musa_stream(dev)>>>(
      static_cast<uint8_t*>(embeddings_inout.data_ptr()),
      bw.data_ptr<int64_t>(),
      emb_row_bytes,
      Q);
  check_musa_kernel_launch("v13_apply_tree_2b_emb_copy");
}

torch::Tensor v13_w4_philox_u01_batch(
    const torch::Tensor& rng_meta,
    int64_t count,
    uint32_t stream_tag) {
  CHECK(rng_meta.defined() && rng_meta.numel() >= 4 && rng_meta.is_contiguous());
  const auto dev = rng_meta.device();
  torch::DeviceGuard guard(dev);
  torch::Tensor out = torch::empty(
      {count}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  if (count <= 0) return out;
  const uint32_t blocks = static_cast<uint32_t>((count + 255) / 256);
  v13_w4_philox_u01_batch_kernel<<<blocks, 256, 0, current_musa_stream(dev)>>>(
      reinterpret_cast<const uint32_t*>(rng_meta.data_ptr<int32_t>()),
      out.data_ptr<float>(),
      count,
      stream_tag);
  check_musa_kernel_launch("v13_w4_philox_u01_batch");
  return out;
}

bool v13_w4_decode_graph_update_inputs(
    torch::Tensor& dst_tokens,
    const torch::Tensor& src_tokens,
    torch::Tensor& dst_positions,
    const torch::Tensor& src_positions,
    torch::Tensor& dst_swa_table,
    const torch::Tensor& src_swa_table,
    torch::Tensor& dst_ratio1_table,
    const torch::Tensor& src_ratio1_table,
    torch::Tensor& dst_ratio2_table,
    const torch::Tensor& src_ratio2_table) {
  if (!dst_tokens.defined() || !src_tokens.defined() ||
      !dst_positions.defined() || !src_positions.defined() ||
      !dst_swa_table.defined() || !src_swa_table.defined()) {
    return false;
  }
  const auto dev = dst_tokens.device();
  if (src_tokens.device() != dev || dst_positions.device() != dev ||
      src_positions.device() != dev || dst_swa_table.device() != dev ||
      src_swa_table.device() != dev) {
    return false;
  }
  if (dst_tokens.scalar_type() != torch::kInt64 ||
      dst_positions.scalar_type() != torch::kInt64 ||
      (src_tokens.scalar_type() != torch::kInt32 &&
       src_tokens.scalar_type() != torch::kInt64) ||
      (src_positions.scalar_type() != torch::kInt32 &&
       src_positions.scalar_type() != torch::kInt64) ||
      dst_swa_table.scalar_type() != torch::kInt32 ||
      src_swa_table.scalar_type() != torch::kInt32) {
    return false;
  }
  if (!dst_tokens.is_contiguous() || !src_tokens.is_contiguous() ||
      !dst_positions.is_contiguous() || !src_positions.is_contiguous() ||
      !dst_swa_table.is_contiguous() || !src_swa_table.is_contiguous()) {
    return false;
  }
  const int64_t n_tok = dst_tokens.numel();
  if (src_tokens.numel() != n_tok || dst_positions.numel() != n_tok ||
      src_positions.numel() != n_tok) {
    return false;
  }
  const int64_t B = dst_swa_table.size(0);
  if (src_swa_table.size(0) != B || src_swa_table.size(1) <= 0 ||
      dst_swa_table.size(1) <= 0) {
    return false;
  }
  const bool has_r1 = dst_ratio1_table.defined() && src_ratio1_table.defined();
  const bool has_r2 = dst_ratio2_table.defined() && src_ratio2_table.defined();
  if (dst_ratio1_table.defined() != src_ratio1_table.defined() ||
      dst_ratio2_table.defined() != src_ratio2_table.defined()) {
    return false;
  }
  if (has_r1 && (dst_ratio1_table.device() != dev ||
                 src_ratio1_table.device() != dev ||
                 dst_ratio1_table.scalar_type() != torch::kInt32 ||
                 src_ratio1_table.scalar_type() != torch::kInt32 ||
                 !dst_ratio1_table.is_contiguous() ||
                 !src_ratio1_table.is_contiguous() ||
                 dst_ratio1_table.size(0) != B ||
                 src_ratio1_table.size(0) != B)) {
    return false;
  }
  if (has_r2 && (dst_ratio2_table.device() != dev ||
                 src_ratio2_table.device() != dev ||
                 dst_ratio2_table.scalar_type() != torch::kInt32 ||
                 src_ratio2_table.scalar_type() != torch::kInt32 ||
                 !dst_ratio2_table.is_contiguous() ||
                 !src_ratio2_table.is_contiguous() ||
                 dst_ratio2_table.size(0) != B ||
                 src_ratio2_table.size(0) != B)) {
    return false;
  }
  const int64_t dst_swa_cols = dst_swa_table.size(1);
  const int64_t src_swa_cols = src_swa_table.size(1);
  const int64_t dst_r1_cols = has_r1 ? dst_ratio1_table.size(1) : 0;
  const int64_t src_r1_cols = has_r1 ? src_ratio1_table.size(1) : 0;
  const int64_t dst_r2_cols = has_r2 ? dst_ratio2_table.size(1) : 0;
  const int64_t src_r2_cols = has_r2 ? src_ratio2_table.size(1) : 0;
  const int64_t total =
      n_tok + B * (dst_swa_cols + dst_r1_cols + dst_r2_cols);
  if (total <= 0) return true;
  torch::DeviceGuard guard(dev);
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(128, (total + 255) / 256));
  v13_w4_decode_graph_update_inputs_kernel<<<blocks, 256, 0,
                                             current_musa_stream(dev)>>>(
      dst_tokens.data_ptr<int64_t>(),
      src_tokens.data_ptr(),
      src_tokens.scalar_type() == torch::kInt32,
      dst_positions.data_ptr<int64_t>(),
      src_positions.data_ptr(),
      src_positions.scalar_type() == torch::kInt32,
      n_tok,
      dst_swa_table.data_ptr<int32_t>(),
      src_swa_table.data_ptr<int32_t>(),
      dst_swa_cols,
      src_swa_cols,
      has_r1 ? dst_ratio1_table.data_ptr<int32_t>() : nullptr,
      has_r1 ? src_ratio1_table.data_ptr<int32_t>() : nullptr,
      dst_r1_cols,
      src_r1_cols,
      has_r2 ? dst_ratio2_table.data_ptr<int32_t>() : nullptr,
      has_r2 ? src_ratio2_table.data_ptr<int32_t>() : nullptr,
      dst_r2_cols,
      src_r2_cols,
      B);
  check_musa_kernel_launch("v13_w4_decode_graph_update_inputs");
  return true;
}

bool v13_w4_draft_graph_update_inputs(
    torch::Tensor& dst_tokens,
    const torch::Tensor& src_tokens,
    torch::Tensor& dst_positions,
    const torch::Tensor& src_positions,
    torch::Tensor& dst_table,
    const torch::Tensor& src_table,
    torch::Tensor& dst_prev_ctx,
    const std::vector<int64_t>& prev_contexts) {
  const int64_t B = static_cast<int64_t>(prev_contexts.size());
  if (B <= 0 || B > 16 || !dst_tokens.defined() || !src_tokens.defined() ||
      !dst_positions.defined() || !src_positions.defined() ||
      !dst_table.defined() || !src_table.defined() || !dst_prev_ctx.defined()) {
    return false;
  }
  const auto dev = dst_tokens.device();
  if (src_tokens.device() != dev || dst_positions.device() != dev ||
      src_positions.device() != dev || dst_table.device() != dev ||
      src_table.device() != dev || dst_prev_ctx.device() != dev) {
    return false;
  }
  if (dst_tokens.scalar_type() != torch::kInt64 ||
      dst_positions.scalar_type() != torch::kInt64 ||
      dst_prev_ctx.scalar_type() != torch::kInt64 ||
      (src_tokens.scalar_type() != torch::kInt32 &&
       src_tokens.scalar_type() != torch::kInt64) ||
      (src_positions.scalar_type() != torch::kInt32 &&
       src_positions.scalar_type() != torch::kInt64) ||
      dst_table.scalar_type() != torch::kInt32 ||
      src_table.scalar_type() != torch::kInt32) {
    return false;
  }
  if (!dst_tokens.is_contiguous() || !src_tokens.is_contiguous() ||
      !dst_positions.is_contiguous() || !src_positions.is_contiguous() ||
      !dst_table.is_contiguous() || !src_table.is_contiguous() ||
      !dst_prev_ctx.is_contiguous()) {
    return false;
  }
  const int64_t n_tok = dst_tokens.numel();
  if (src_tokens.numel() != n_tok || dst_positions.numel() != n_tok ||
      src_positions.numel() != n_tok || dst_table.size(0) != B ||
      src_table.size(0) != B || dst_prev_ctx.numel() != B ||
      src_table.size(1) <= 0 || dst_table.size(1) <= 0) {
    return false;
  }
  W4PrevCtx16 pctx{};
  for (int64_t i = 0; i < B; ++i) pctx.v[i] = prev_contexts[i];
  const int64_t dst_cols = dst_table.size(1);
  const int64_t src_cols = src_table.size(1);
  const int64_t total = n_tok + B * dst_cols + B;
  torch::DeviceGuard guard(dev);
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(64, (total + 255) / 256));
  v13_w4_draft_graph_update_inputs_kernel<<<blocks, 256, 0,
                                            current_musa_stream(dev)>>>(
      dst_tokens.data_ptr<int64_t>(),
      src_tokens.data_ptr(),
      src_tokens.scalar_type() == torch::kInt32,
      dst_positions.data_ptr<int64_t>(),
      src_positions.data_ptr(),
      src_positions.scalar_type() == torch::kInt32,
      n_tok,
      dst_table.data_ptr<int32_t>(),
      src_table.data_ptr<int32_t>(),
      dst_cols,
      src_cols,
      B,
      dst_prev_ctx.data_ptr<int64_t>(),
      pctx,
      B);
  check_musa_kernel_launch("v13_w4_draft_graph_update_inputs");
  return true;
}


namespace {

__device__ __forceinline__ float w5_svg_read_f32(
    const void* ptr, int64_t len, int64_t b, bool is_bf16, float def_val) {
  if (ptr == nullptr || len <= 0) return def_val;
  const int64_t i = (b < len) ? b : 0;
  if (is_bf16) {
    const uint32_t bits =
        static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(ptr)[i]) << 16;
    return __uint_as_float(bits);
  }
  return reinterpret_cast<const float*>(ptr)[i];
}

__global__ void v13_w5_svg_pack_params_kernel(
    const int64_t* __restrict__ top_k_b,
    int64_t top_k_len,
    const void* __restrict__ top_p_b,
    int64_t top_p_len,
    bool top_p_bf16,
    const void* __restrict__ temps_b,
    int64_t temps_len,
    bool temps_bf16,
    const bool* __restrict__ ds_b,
    int64_t ds_len,
    const void* __restrict__ freq_b,
    int64_t freq_len,
    bool freq_bf16,
    const void* __restrict__ pres_b,
    int64_t pres_len,
    bool pres_bf16,
    const void* __restrict__ rep_b,
    int64_t rep_len,
    bool rep_bf16,
    const int32_t* __restrict__ slot_b,
    int64_t slot_len,
    int64_t B,
    int64_t Q,
    int64_t k_pad,
    int64_t pen_max_slots,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step_lo,
    uint32_t step_hi,
    int32_t is_tree_2l,
    int64_t* __restrict__ out_top_k,
    float* __restrict__ out_top_p,
    float* __restrict__ out_temps,
    int32_t* __restrict__ out_rng_meta,
    bool* __restrict__ out_ds_m,
    bool* __restrict__ out_ds_b,
    float* __restrict__ out_freq_b,
    float* __restrict__ out_pres_b,
    float* __restrict__ out_rep_b,
    int32_t* __restrict__ out_slot_b) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t M = B * Q;
  if (tid < B) {
    const int64_t b = static_cast<int64_t>(tid);
    const bool dsv =
        (ds_b != nullptr && ds_len > 0) ? ds_b[(b < ds_len) ? b : 0] : true;
    out_ds_b[b] = dsv;
    out_freq_b[b] = w5_svg_read_f32(freq_b, freq_len, b, freq_bf16, 0.0f);
    out_pres_b[b] = w5_svg_read_f32(pres_b, pres_len, b, pres_bf16, 0.0f);
    out_rep_b[b] = w5_svg_read_f32(rep_b, rep_len, b, rep_bf16, 1.0f);
    int32_t sl =
        (slot_b != nullptr && slot_len >= B) ? slot_b[b] : int32_t{-1};
    if (sl < 0 || static_cast<int64_t>(sl) >= pen_max_slots) {
      sl = -1;
    }
    out_slot_b[b] = sl;
  }
  for (int64_t m = static_cast<int64_t>(tid); m < M; m += blockDim.x) {
    const int64_t b = m / Q;
    const int64_t tkv =
        (top_k_b != nullptr && top_k_len > 0)
            ? top_k_b[(b < top_k_len) ? b : 0]
            : k_pad;
    out_top_k[m] = tkv;
    out_top_p[m] = w5_svg_read_f32(top_p_b, top_p_len, b, top_p_bf16, 1.0f);
    out_temps[m] = w5_svg_read_f32(temps_b, temps_len, b, temps_bf16, 1.0f);
    out_ds_m[m] =
        (ds_b != nullptr && ds_len > 0) ? ds_b[(b < ds_len) ? b : 0] : true;
  }
  if (tid == 0) {
    out_rng_meta[0] = static_cast<int32_t>(seed_lo);
    out_rng_meta[1] = static_cast<int32_t>(seed_hi);
    out_rng_meta[2] = static_cast<int32_t>(step_lo);
    out_rng_meta[3] = static_cast<int32_t>(step_hi);
    out_rng_meta[4] = is_tree_2l;
    out_rng_meta[5] = 0;
    out_rng_meta[6] = 0;
    out_rng_meta[7] = 0;
  }
}

}  // namespace

void v13_w5_svg_pack_params(
    const torch::Tensor& top_k_b,
    const torch::Tensor& top_p_b,
    const torch::Tensor& temps_b,
    const torch::Tensor& do_sample_b,
    const torch::Tensor& freq_b,
    const torch::Tensor& pres_b,
    const torch::Tensor& rep_b,
    const torch::Tensor& slot_b,
    int64_t B,
    int64_t Q,
    int64_t k_pad,
    int64_t pen_max_slots,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step_lo,
    uint32_t step_hi,
    int32_t is_tree_2l,
    torch::Tensor& out_top_k,
    torch::Tensor& out_top_p,
    torch::Tensor& out_temps,
    torch::Tensor& out_rng_meta,
    torch::Tensor& out_ds_m,
    torch::Tensor& out_ds_b,
    torch::Tensor& out_freq_b,
    torch::Tensor& out_pres_b,
    torch::Tensor& out_rep_b,
    torch::Tensor& out_slot_b) {
  const auto dev = out_top_k.device();
  CHECK_GE(B, 1);
  CHECK_GE(Q, 1);
  CHECK_GE(out_top_k.numel(), B * Q);
  CHECK_GE(out_rng_meta.numel(), 8);
  auto prep_dev = [&](const torch::Tensor& t) -> torch::Tensor {
    if (!t.defined() || t.numel() == 0) return torch::Tensor();
    torch::Tensor d = (t.device() == dev) ? t : t.to(dev, /*non_blocking=*/true);
    return d.is_contiguous() ? d : d.contiguous();
  };
  torch::Tensor tk = prep_dev(top_k_b);
  if (tk.defined() && tk.scalar_type() != torch::kInt64) {
    tk = tk.to(torch::kInt64);
  }
  torch::Tensor tp = prep_dev(top_p_b);
  if (tp.defined() && tp.scalar_type() != torch::kFloat32 &&
      tp.scalar_type() != torch::kBFloat16) {
    tp = tp.to(torch::kFloat32);
  }
  torch::Tensor tm = prep_dev(temps_b);
  if (tm.defined() && tm.scalar_type() != torch::kFloat32 &&
      tm.scalar_type() != torch::kBFloat16) {
    tm = tm.to(torch::kFloat32);
  }
  torch::Tensor ds = prep_dev(do_sample_b);
  if (ds.defined() && ds.scalar_type() != torch::kBool) {
    ds = ds.to(torch::kBool);
  }
  torch::Tensor fp = prep_dev(freq_b);
  if (fp.defined() && fp.scalar_type() != torch::kFloat32 &&
      fp.scalar_type() != torch::kBFloat16) {
    fp = fp.to(torch::kFloat32);
  }
  torch::Tensor pp = prep_dev(pres_b);
  if (pp.defined() && pp.scalar_type() != torch::kFloat32 &&
      pp.scalar_type() != torch::kBFloat16) {
    pp = pp.to(torch::kFloat32);
  }
  torch::Tensor rp = prep_dev(rep_b);
  if (rp.defined() && rp.scalar_type() != torch::kFloat32 &&
      rp.scalar_type() != torch::kBFloat16) {
    rp = rp.to(torch::kFloat32);
  }
  torch::Tensor sl = prep_dev(slot_b);
  if (sl.defined() && sl.scalar_type() != torch::kInt32) {
    sl = sl.to(torch::kInt32);
  }
  torch::DeviceGuard guard(dev);
  v13_w5_svg_pack_params_kernel<<<1, 256, 0, current_musa_stream(dev)>>>(
      tk.defined() ? tk.data_ptr<int64_t>() : nullptr,
      tk.defined() ? tk.numel() : 0,
      tp.defined() ? tp.data_ptr() : nullptr,
      tp.defined() ? tp.numel() : 0,
      tp.defined() && tp.scalar_type() == torch::kBFloat16,
      tm.defined() ? tm.data_ptr() : nullptr,
      tm.defined() ? tm.numel() : 0,
      tm.defined() && tm.scalar_type() == torch::kBFloat16,
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ds.defined() ? ds.numel() : 0,
      fp.defined() ? fp.data_ptr() : nullptr,
      fp.defined() ? fp.numel() : 0,
      fp.defined() && fp.scalar_type() == torch::kBFloat16,
      pp.defined() ? pp.data_ptr() : nullptr,
      pp.defined() ? pp.numel() : 0,
      pp.defined() && pp.scalar_type() == torch::kBFloat16,
      rp.defined() ? rp.data_ptr() : nullptr,
      rp.defined() ? rp.numel() : 0,
      rp.defined() && rp.scalar_type() == torch::kBFloat16,
      sl.defined() ? sl.data_ptr<int32_t>() : nullptr,
      sl.defined() ? sl.numel() : 0,
      B,
      Q,
      k_pad,
      pen_max_slots,
      seed_lo,
      seed_hi,
      step_lo,
      step_hi,
      is_tree_2l,
      out_top_k.data_ptr<int64_t>(),
      out_top_p.data_ptr<float>(),
      out_temps.data_ptr<float>(),
      out_rng_meta.data_ptr<int32_t>(),
      out_ds_m.data_ptr<bool>(),
      out_ds_b.data_ptr<bool>(),
      out_freq_b.data_ptr<float>(),
      out_pres_b.data_ptr<float>(),
      out_rep_b.data_ptr<float>(),
      out_slot_b.data_ptr<int32_t>());
  check_musa_kernel_launch("v13_w5_svg_pack_params");
}

}  // namespace xllm::kernel::musa



