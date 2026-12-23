/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xllm::kernel::musa::dsv41 {

constexpr int32_t kMaxCustomCollectiveRanks = 16;
constexpr int32_t kMaxBlocks = 512;
constexpr int32_t kMaxThreadsPerBlock = 1024;
// Conservative fallback matching 56-MP S5000 parts when attribute query fails.
inline constexpr int32_t kDefaultBlockLimit = 56;

enum class IpcFlushMode : int32_t {
  kNone = 0,
  kBypassPre = 1,
  kBypassPrePost = 2,
  kSystemFence = 3,
  kBypassPreOnly = 4,
};
inline constexpr int32_t kDefaultIpcFlushMode =
    static_cast<int32_t>(IpcFlushMode::kSystemFence);

#define DSV41_CUDACHECK(cmd)                                       \
  do {                                                             \
    cudaError_t cuda_check_err__ = (cmd);                          \
    CHECK_EQ(static_cast<int32_t>(cuda_check_err__),               \
             static_cast<int32_t>(cudaSuccess))                    \
        << "Cuda error at " << __FILE__ << ":" << __LINE__ << ": " \
        << cudaGetErrorString(cuda_check_err__);                   \
  } while (0)

inline int32_t get_device_mp_count() {
  int dev = 0;
  int mps = kDefaultBlockLimit;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev) ==
          cudaSuccess &&
      mps > 0) {
    return (mps < kMaxBlocks) ? static_cast<int32_t>(mps) : kMaxBlocks;
  }
  return kDefaultBlockLimit;
}

inline CUpointer_attribute kRangeStartAddrAttr =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;

using FlagType = uint32_t;

struct Signal {
  alignas(128) FlagType start[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType end[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType _flag[kMaxBlocks];
};

struct __align__(16) RankData {
  const void* ptrs[kMaxCustomCollectiveRanks];
};

struct __align__(16) RankSignals {
  Signal* signals[kMaxCustomCollectiveRanks];
};

template <typename T, int sz>
struct __align__(alignof(T) * sz) array_t {
  T data[sz];
  using type = T;
  static constexpr int size = sz;
};

template <typename T>
struct packed_t {
  using P = array_t<T, 16 / sizeof(T)>;
  using A = array_t<float, 16 / sizeof(T)>;
};

#define DSV41_DINLINE __device__ __forceinline__

DSV41_DINLINE float upcast_s(half val) { return __half2float(val); }

template <typename T>
DSV41_DINLINE T downcast_s(float val);

template <>
DSV41_DINLINE half downcast_s(float val) {
  return __float2half(val);
}

DSV41_DINLINE half& assign_add(half& a, half b) {
  a = __hadd(a, b);
  return a;
}

DSV41_DINLINE float& assign_add(float& a, float b) { return a += b; }

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
DSV41_DINLINE float upcast_s(nv_bfloat16 val) { return __bfloat162float(val); }

template <>
DSV41_DINLINE nv_bfloat16 downcast_s(float val) {
  return __float2bfloat16(val);
}

DSV41_DINLINE nv_bfloat16& assign_add(nv_bfloat16& a, nv_bfloat16 b) {
  a = __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
  return a;
}
#endif

template <typename T, int N>
DSV41_DINLINE array_t<T, N>& packed_assign_add(array_t<T, N>& a,
                                               array_t<T, N> b) {
#pragma unroll
  for (int32_t i = 0; i < N; ++i) {
    assign_add(a.data[i], b.data[i]);
  }
  return a;
}

template <typename T, int N>
DSV41_DINLINE array_t<float, N> upcast(array_t<T, N> val) {
  if constexpr (std::is_same<T, float>::value) {
    return val;
  } else {
    array_t<float, N> out;
#pragma unroll
    for (int32_t i = 0; i < N; ++i) {
      out.data[i] = upcast_s(val.data[i]);
    }
    return out;
  }
}

template <typename O>
DSV41_DINLINE O downcast(array_t<float, O::size> val) {
  if constexpr (std::is_same<typename O::type, float>::value) {
    return val;
  } else {
    O out;
#pragma unroll
    for (int32_t i = 0; i < O::size; ++i) {
      out.data[i] = downcast_s<typename O::type>(val.data[i]);
    }
    return out;
  }
}

static DSV41_DINLINE void st_flag_release(FlagType* flag_addr, FlagType flag) {
  volatile_store(static_cast<uint32_t>(flag),
                 reinterpret_cast<uint32_t*>(flag_addr));
}

static DSV41_DINLINE FlagType ld_flag_acquire(FlagType* flag_addr) {
  flushInv_byp();
  return static_cast<uint32_t>(
      volatile_load(reinterpret_cast<uint32_t*>(flag_addr)));
}

static DSV41_DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  volatile_store(flag, flag_addr);
}

static DSV41_DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  return volatile_load(flag_addr);
}

// Parity-aligned start/end barriers: odd flag -> start, even flag -> end.
template <int ngpus>
DSV41_DINLINE void barrier_at_start(const RankSignals& sg,
                                    Signal* self_sg,
                                    int32_t rank) {
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    FlagType* peer_counter_ptr =
        (flag & 1u) ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
                    : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    FlagType* self_counter_ptr = (flag & 1u)
                                     ? &self_sg->start[blockIdx.x][threadIdx.x]
                                     : &self_sg->end[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag) {
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  }
  __syncthreads();
}

template <typename P>
DSV41_DINLINE void st_vec128_wt(P* dst, const P& val) {
  static_assert(sizeof(P) == 16);
  uint4 raw;
  memcpy(&raw, &val, 16);
  __stwt(reinterpret_cast<uint4*>(dst), raw);
}

template <typename P>
DSV41_DINLINE P ld_vec128_cv(const P* src) {
  static_assert(sizeof(P) == 16);
  const uint4 raw = __ldcv(reinterpret_cast<const uint4*>(src));
  P out;
  memcpy(&out, &raw, 16);
  return out;
}

template <int ngpus, int FlushMode = kDefaultIpcFlushMode>
DSV41_DINLINE void barrier_at_start_release(const RankSignals& sg,
                                            Signal* self_sg,
                                            int32_t rank) {
  if constexpr (FlushMode == 3 || FlushMode == 5) {
    __threadfence_system();
  }
  __syncthreads();
  if constexpr (FlushMode == 1 || FlushMode == 2 || FlushMode == 4) {
    if (threadIdx.x == 0) {
      flushInv_byp();
    }
    __syncthreads();
  }
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    FlagType* peer_counter_ptr =
        (flag & 1u) ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
                    : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    FlagType* self_counter_ptr = (flag & 1u)
                                     ? &self_sg->start[blockIdx.x][threadIdx.x]
                                     : &self_sg->end[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag) {
    }
  }
  __syncthreads();
  if constexpr (FlushMode == 2) {
    if (threadIdx.x == 0) {
      flushInv_byp();
      st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
    }
  } else {
    if (threadIdx.x == 0) {
      st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
    }
  }
  __syncthreads();
}

template <int ngpus, bool final_sync = false>
DSV41_DINLINE void barrier_at_end(const RankSignals& sg,
                                  Signal* self_sg,
                                  int32_t rank) {
  __syncthreads();
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    FlagType* peer_counter_ptr =
        (flag & 1u) ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
                    : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    FlagType* self_counter_ptr = (flag & 1u)
                                     ? &self_sg->start[blockIdx.x][threadIdx.x]
                                     : &self_sg->end[blockIdx.x][threadIdx.x];
    if constexpr (!final_sync) {
      st_flag_release(peer_counter_ptr, flag);
      while (ld_flag_acquire(self_counter_ptr) != flag) {
      }
    } else {
      st_flag_volatile(peer_counter_ptr, flag);
      while (ld_flag_volatile(self_counter_ptr) != flag) {
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  }
  __syncthreads();
}

template <typename P, int ngpus, typename A>
DSV41_DINLINE P packed_reduce(const P* ptrs[], int32_t idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int32_t i = 1; i < ngpus; ++i) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}

template <typename P, int ngpus, typename A>
DSV41_DINLINE P packed_reduce_cv(const P* ptrs[], int32_t idx) {
  A tmp = upcast(ld_vec128_cv(ptrs[0] + idx));
#pragma unroll
  for (int32_t i = 1; i < ngpus; ++i) {
    packed_assign_add(tmp, upcast(ld_vec128_cv(ptrs[i] + idx)));
  }
  return downcast<P>(tmp);
}

template <typename P>
DSV41_DINLINE P* get_tmp_buf(Signal* sg) {
  return reinterpret_cast<P*>(sg + 1);
}

DSV41_DINLINE void w9g_barrier_f1(const RankSignals& sg,
                                  Signal* self_sg,
                                  int32_t rank) {
  __threadfence_system();
  __syncthreads();
  uint32_t flag = 0u;
  if (threadIdx.x < 8) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    const int32_t peer = (rank + static_cast<int32_t>(threadIdx.x)) & 7;
    uint32_t* peer_ptr = (flag & 1u)
                             ? &sg.signals[peer]->start[blockIdx.x][rank]
                             : &sg.signals[peer]->end[blockIdx.x][rank];
    uint32_t* self_ptr = (flag & 1u) ? &self_sg->start[blockIdx.x][peer]
                                     : &self_sg->end[blockIdx.x][peer];
    st_flag_volatile(peer_ptr, flag);
    while (ld_flag_volatile(self_ptr) != flag) {
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  }
  __syncthreads();
}

__global__ void __launch_bounds__(256)
    w9f_rmsnorm_finish_20_kernel(nv_bfloat16* __restrict__ norm_out,
                                 const float* __restrict__ psq20,
                                 const nv_bfloat16* __restrict__ norm_w,
                                 int32_t M,
                                 float eps,
                                 int32_t bpr = 1) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int32_t kVecCols = 640;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t t = (bpr > 1) ? (bid / bpr) : bid;
  const int32_t sub = (bpr > 1) ? (bid - t * bpr) : 0;
  if (t >= M) {
    return;
  }
  __shared__ float s_inv;
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 20) ? psq20[t * 20 + threadIdx.x] : 0.0f;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (threadIdx.x == 0) {
      s_inv = rsqrtf(v * (1.0f / 5120.0f) + eps);
    }
  }
  __syncthreads();
  const float inv = s_inv;
  P* out_row = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * 5120);
  const P* w_row = reinterpret_cast<const P*>(norm_w);
  const int32_t stride = bpr * static_cast<int32_t>(blockDim.x);
  const int32_t start = sub * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
  for (int32_t c = start; c < kVecCols; c += stride) {
    P x = out_row[c];
    const P w = w_row[c];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      x.data[k] = downcast_s<nv_bfloat16>(upcast_s(x.data[k]) * inv *
                                          upcast_s(w.data[k]));
    }
    out_row[c] = x;
  }
}

static inline void w9j_launch_fin20(nv_bfloat16* norm_out,
                                    const float* psq20,
                                    const nv_bfloat16* norm_w,
                                    int32_t M,
                                    float eps,
                                    cudaStream_t stream,
                                    int32_t mp_count = kDefaultBlockLimit) {
  const int32_t eff_mps = std::max<int32_t>(1, mp_count);
  if (M <= eff_mps / 2) {
    const int32_t bpr = std::max<int32_t>(1, eff_mps / M);
    w9f_rmsnorm_finish_20_kernel<<<M * bpr, 128, 0, stream>>>(
        norm_out, psq20, norm_w, M, eps, bpr);
  } else {
    w9f_rmsnorm_finish_20_kernel<<<M, 256, 0, stream>>>(
        norm_out, psq20, norm_w, M, eps, 1);
  }
}

}  // namespace xllm::kernel::musa::dsv41
