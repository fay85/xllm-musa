// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright 2026 The xLLM Authors.

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(USE_ROCM)
typedef __hip_bfloat16 nv_bfloat16;
#endif

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>

namespace vllm {
constexpr int kMaxCustomCollectiveRanks = 16;

#define CUDACHECK(cmd)                          \
  do {                                          \
    cudaError_t e = cmd;                        \
    if (e != cudaSuccess) {                     \
      printf("Failed: Cuda error %s:%d '%s'\n", \
             __FILE__,                          \
             __LINE__,                          \
             cudaGetErrorString(e));            \
      exit(EXIT_FAILURE);                       \
    }                                           \
  } while (0)

// Maximal number of blocks in allreduce kernel.
#if 1  // USE_MUSA
constexpr int kMaxBlocks = 512;
#else
constexpr int kMaxBlocks = 36;
#endif

// Default number of blocks in allreduce kernel.
#if 1  // USE_MUSA
inline constexpr int defaultBlockLimit = 60;
inline int get_device_mp_count() {
  int dev = 0;
  int mps = defaultBlockLimit;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev) ==
          cudaSuccess &&
      mps > 0) {
    return (mps < kMaxBlocks) ? mps : kMaxBlocks;
  }
  return defaultBlockLimit;
}
inline CUpointer_attribute rangeStartAddrAttr =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#elif !defined(USE_ROCM)
inline constexpr int defaultBlockLimit = 36;
inline CUpointer_attribute rangeStartAddrAttr =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#else
inline constexpr int defaultBlockLimit = 16;
inline hipPointer_attribute rangeStartAddrAttr =
    HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#endif

// Counter may overflow, but it's fine since unsigned int overflow is
// well-defined behavior.
using FlagType = uint32_t;

// Two sets of peer counters are needed for two syncs: starting and ending an
// operation. The reason is that it's possible for peer GPU block to arrive at
// the second sync point while the current GPU block haven't passed the first
// sync point. Thus, peer GPU may write counter+1 while current GPU is busy
// waiting for counter. We use alternating counter array to avoid this
// possibility.
struct Signal {
  alignas(128) FlagType start[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType end[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType _flag[kMaxBlocks];  // incremental flags for each rank
};

struct __align__(16) RankData {
  const void* ptrs[kMaxCustomCollectiveRanks];
};

struct __align__(16) RankSignals {
  Signal* signals[kMaxCustomCollectiveRanks];
};

// like std::array, but aligned
template <typename T, int sz>
struct __align__(alignof(T) * sz) array_t {
  T data[sz];
  using type = T;
  static constexpr int size = sz;
};

// use packed type to maximize memory efficiency
// goal: generate ld.128 and st.128 instructions
template <typename T>
struct packed_t {
  // the (P)acked type for load/store
  using P = array_t<T, 16 / sizeof(T)>;
  // the (A)ccumulator type for reduction
  using A = array_t<float, 16 / sizeof(T)>;
};

#define DINLINE __device__ __forceinline__

// scalar cast functions
DINLINE float upcast_s(half val) { return __half2float(val); }

template <typename T>
DINLINE T downcast_s(float val);
template <>
DINLINE half downcast_s(float val) {
  return __float2half(val);
}

// scalar add functions
// for some reason when compiling with Pytorch, the + operator for half and
// bfloat is disabled so we call the intrinsics directly
DINLINE half& assign_add(half& a, half b) {
  a = __hadd(a, b);
  return a;
}
DINLINE float& assign_add(float& a, float b) { return a += b; }

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
DINLINE float upcast_s(nv_bfloat16 val) { return __bfloat162float(val); }
template <>
DINLINE nv_bfloat16 downcast_s(float val) {
  return __float2bfloat16(val);
}
DINLINE nv_bfloat16& assign_add(nv_bfloat16& a, nv_bfloat16 b) {
  a = __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
  return a;
}
#endif

template <typename T, int N>
DINLINE array_t<T, N>& packed_assign_add(array_t<T, N>& a, array_t<T, N> b) {
#pragma unroll
  for (int i = 0; i < N; i++) {
    assign_add(a.data[i], b.data[i]);
  }
  return a;
}

template <typename T, int N>
DINLINE array_t<float, N> upcast(array_t<T, N> val) {
  if constexpr (std::is_same<T, float>::value) {
    return val;
  } else {
    array_t<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i++) {
      out.data[i] = upcast_s(val.data[i]);
    }
    return out;
  }
}

template <typename O>
DINLINE O downcast(array_t<float, O::size> val) {
  if constexpr (std::is_same<typename O::type, float>::value) {
    return val;
  } else {
    O out;
#pragma unroll
    for (int i = 0; i < O::size; i++) {
      out.data[i] = downcast_s<typename O::type>(val.data[i]);
    }
    return out;
  }
}

#if !defined(USE_ROCM)

static DINLINE void st_flag_release(FlagType* flag_addr, FlagType flag) {
#if 1  // USE_MUSA
  volatile_store((uint32_t)flag, (uint32_t*)flag_addr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
#else
  asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
#endif
}

static DINLINE FlagType ld_flag_acquire(FlagType* flag_addr) {
#if 1  // USE_MUSA
  flushInv_byp();
  return (uint32_t)volatile_load((uint32_t*)flag_addr);
#endif
  FlagType flag;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
#else
  asm volatile("ld.volatile.global.u32 %0, [%1]; membar.gl;"
               : "=r"(flag)
               : "l"(flag_addr));
#endif
  return flag;
}

static DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  // asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(flag),
  // "l"(flag_addr));
  volatile_store(flag, flag_addr);  // compatibility
}

static DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  FlagType flag;
  // asm volatile("ld.volatile.global.u32 %0, [%1];"
  //              : "=r"(flag)
  //              : "l"(flag_addr));
  flag = volatile_load(flag_addr);  // compatibility
  return flag;
}

// This function is meant to be used as the first synchronization in the all
// reduce kernel. Thus, it doesn't need to make any visibility guarantees for
// prior memory accesses. Note: volatile writes will not be reordered against
// other volatile writes.
// Wave 5C-OPT1: Parity-aligned start/end barriers: odd flag -> start, even flag -> end.
// Guarantees strict alternation across ANY mix of 1-barrier and 2-barrier collectives!
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg,
                              Signal* self_sg,
                              int rank) {
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    auto peer_counter_ptr = (flag & 1u)
        ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
        : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = (flag & 1u)
        ? &self_sg->start[blockIdx.x][threadIdx.x]
        : &self_sg->end[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  __syncthreads();
}

// Wave 5D-2: Hoist flushInv_byp() OUT of spin loop!
// 1 flush before signaling peers (ensures self_buf writes reach HBM/MTLink),
// pure volatile spin (zero cache flushes while waiting), 1 flush after peers arrive.
// Wave 5J-1: Hardware 128-bit cache-bypassing store (__stwt) and load (__ldcv)
// for MTT S5000/X10000 IPC collectives to eliminate L2 flushInv_byp() wipes.
template <typename P>
DINLINE void st_vec128_wt(P* dst, const P& val) {
  static_assert(sizeof(P) == 16);
#if 1  // USE_MUSA
  uint4 raw;
  memcpy(&raw, &val, 16);
  __stwt(reinterpret_cast<uint4*>(dst), raw);
#else
  *dst = val;
#endif
}

template <typename P>
DINLINE P ld_vec128_cv(const P* src) {
  static_assert(sizeof(P) == 16);
#if 1  // USE_MUSA
  const uint4 raw = __ldcv(reinterpret_cast<const uint4*>(src));
  P out;
  memcpy(&out, &raw, 16);
  return out;
#else
  return *src;
#endif
}

// Wave 5E-5 / Wave 5J-1: Parameterized flush_mode for FUSED_1BARRIER:
//   0 = cached + no flush
//   1 = cached + pre-signal flushInv_byp()
//   2 = cached + pre+post flushInv_byp() (legacy safe default)
//   3 = __stwt + __threadfence_system() + volatile 1-barrier + __ldcv (ZERO L2 flush!)
//   4 = __stwt + pre-signal flushInv_byp() + volatile 1-barrier + __ldcv (ZERO post flush!)
//   5 = __stwt + __threadfence() + volatile 1-barrier + __ldcv (ZERO L2 flush, light fence!)
template <int ngpus, int FlushMode = 2>
DINLINE void barrier_at_start_release(const RankSignals& sg,
                                      Signal* self_sg,
                                      int rank) {
#if 1  // USE_MUSA
  if constexpr (FlushMode == 3 || FlushMode == 5) {
    __threadfence_system();
  }
#endif
  __syncthreads();
#if 1  // USE_MUSA
  if constexpr (FlushMode == 1 || FlushMode == 2 || FlushMode == 4) {
    if (threadIdx.x == 0) {
      flushInv_byp();
    }
    __syncthreads();
  }
#endif
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    auto peer_counter_ptr = (flag & 1u)
        ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
        : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = (flag & 1u)
        ? &self_sg->start[blockIdx.x][threadIdx.x]
        : &self_sg->end[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  __syncthreads();
#if 1  // USE_MUSA
  if constexpr (FlushMode == 2) {
    if (threadIdx.x == 0) {
      flushInv_byp();
      st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
    }
  } else {
    if (threadIdx.x == 0) st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  }
#else
  if (threadIdx.x == 0) st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
#endif
  __syncthreads();
}

// Wave 5W-2: Single-Leader Grid Barrier (60x fewer P2P flags & 1 flushInv_byp instead of 60!)
// Safe whenever gridDim.x <= defaultBlockLimit (60 <= num_SMs on MP31).
// Uses reserved Signal slots 125 (arrival/release) and 126 (peer flags), untouched by 0..59.
template <int ngpus, int FlushMode = 2>
DINLINE void barrier_at_start_leader_release(const RankSignals& sg,
                                             Signal* self_sg,
                                             int rank) {
#if 1  // USE_MUSA
  if constexpr (FlushMode == 3 || FlushMode == 5) {
    __threadfence_system();
  } else {
    __threadfence();
  }
#endif
  __syncthreads();
  __shared__ uint32_t s_gen;
  __shared__ int s_is_leader;
  if (threadIdx.x == 0) {
    const uint32_t gen = ld_flag_volatile(&self_sg->_flag[126]) + 1u;
    s_gen = gen;
    const uint32_t p = gen & 1u;
    const uint32_t arrived = atomicAdd(&self_sg->start[125][p], 1u) + 1u;
    s_is_leader = (arrived == gridDim.x) ? 1 : 0;
  }
  __syncthreads();
  const uint32_t gen = s_gen;
  if (s_is_leader) {
    if (threadIdx.x == 0) {
      self_sg->start[125][(gen & 1u) ^ 1u] = 0u;
#if 1  // USE_MUSA
      if constexpr (FlushMode == 1 || FlushMode == 2 || FlushMode == 4) {
        flushInv_byp();
      }
#endif
    }
    __syncthreads();
    if (threadIdx.x < ngpus) {
      const int peer = (rank + static_cast<int>(threadIdx.x)) % ngpus;
      auto peer_counter_ptr = (gen & 1u)
          ? &sg.signals[peer]->start[126][rank]
          : &sg.signals[peer]->end[126][rank];
      auto self_counter_ptr = (gen & 1u)
          ? &self_sg->start[126][peer]
          : &self_sg->end[126][peer];
      st_flag_volatile(peer_counter_ptr, gen);
      while (ld_flag_volatile(self_counter_ptr) != gen);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#if 1  // USE_MUSA
      if constexpr (FlushMode == 2) {
        flushInv_byp();
      }
#endif
      st_flag_volatile(&self_sg->_flag[126], gen);
      __threadfence();
      st_flag_volatile(&self_sg->end[125][0], gen);
    }
  } else {
    if (threadIdx.x == 0) {
      while (ld_flag_volatile(&self_sg->end[125][0]) != gen) {}
    }
  }
  __syncthreads();
}

template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = 0u;
  if (threadIdx.x < ngpus) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    auto peer_counter_ptr = (flag & 1u)
        ? &sg.signals[threadIdx.x]->start[blockIdx.x][rank]
        : &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = (flag & 1u)
        ? &self_sg->start[blockIdx.x][threadIdx.x]
        : &self_sg->end[blockIdx.x][threadIdx.x];
    // Write the expected counter value to peer and wait for correct value from
    // peer.
    if constexpr (!final_sync) {
      st_flag_release(peer_counter_ptr, flag);
      while (ld_flag_acquire(self_counter_ptr) != flag);
    } else {
      st_flag_volatile(peer_counter_ptr, flag);
      while (ld_flag_volatile(self_counter_ptr) != flag);
    }
  }
  __syncthreads();

  // use one thread to update flag
  if (threadIdx.x == 0) st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  __syncthreads();
}

#else

template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg,
                              Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    // simultaneously write to the corresponding flag of all ranks.
    // Latency = 1 p2p write
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                            flag,
                            __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
    // wait until we got true from all ranks
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void barrier_at_start_release(const RankSignals& sg,
                                      Signal* self_sg,
                                      int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                            flag,
                            __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    // simultaneously write to the corresponding flag of all ranks.
    // Latency = 1 p2p write
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->end[blockIdx.x][rank],
                            flag,
                            final_sync ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    // wait until we got true from all ranks
    while (
        __scoped_atomic_load_n(&self_sg->end[blockIdx.x][threadIdx.x],
                               final_sync ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE,
                               __MEMORY_SCOPE_DEVICE) < flag);
  }
  if constexpr (!final_sync) __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

#endif

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce_cv(const P* ptrs[], int idx) {
  A tmp = upcast(ld_vec128_cv(ptrs[0] + idx));
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ld_vec128_cv(ptrs[i] + idx)));
  }
  return downcast<P>(tmp);
}

// Wave 6S-4: 100% BIT-EXACT 0..ngpus-1 reduction reusing self_val from registers!
// Identical summation order to packed_reduce_cv, eliminates 12.5% of uncached HBM/P2P loads!
template <typename P, int ngpus, typename A>
DINLINE P packed_reduce_cv_self_reg(const P* ptrs[], int idx, int rank, const P& self_val) {
  A tmp = upcast((0 == rank) ? self_val : ld_vec128_cv(ptrs[0] + idx));
#pragma unroll
  for (int i = 1; i < ngpus; ++i) {
    const P v = (i == rank) ? self_val : ld_vec128_cv(ptrs[i] + idx);
    packed_assign_add(tmp, upcast(v));
  }
  return downcast<P>(tmp);
}

// Wave 6Q-2: Zero-spill rank-cyclic peer reduction (peer = (rank + step) % ngpus)
// Eliminates 8-to-1 MTLink incast with ZERO extra registers!
template <typename P, int ngpus, typename A>
DINLINE P packed_reduce_cv_rank_cyclic(const P* ptrs[], int idx, int rank) {
  A tmp = upcast(ld_vec128_cv(ptrs[rank] + idx));
#pragma unroll
  for (int step = 1; step < ngpus; ++step) {
    const int peer = (rank + step) % ngpus;
    packed_assign_add(tmp, upcast(ld_vec128_cv(ptrs[peer] + idx)));
  }
  return downcast<P>(tmp);
}

// Wave 6N-2: ZERO-SPILL block-cyclic peer loads + self kept in registers!
// Every rank's block `blk_id` sums in IDENTICAL order (blk_id + 0..7) % 8 -> 100% bit-exact across ranks,
// ZERO vals[8] array (0 extra regs!), ZERO MTLink incast across blocks, ZERO self-HBM reload!
template <typename P, int ngpus, typename A>
DINLINE P packed_reduce_cv_cyclic_self(const P* ptrs[], int idx, int rank, const P& self_val) {
  const int p0 = static_cast<int>(blockIdx.x) % ngpus;
  A tmp = upcast((p0 == rank) ? self_val : ld_vec128_cv(ptrs[p0] + idx));
#pragma unroll
  for (int step = 1; step < ngpus; ++step) {
    const int peer = (p0 + step) % ngpus;
    const P v = (peer == rank) ? self_val : ld_vec128_cv(ptrs[peer] + idx);
    packed_assign_add(tmp, upcast(v));
  }
  return downcast<P>(tmp);
}



}  // namespace vllm
