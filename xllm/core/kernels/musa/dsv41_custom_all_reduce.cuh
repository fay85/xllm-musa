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

#include "core/kernels/musa/dsv41_ar_mhc_kernels.cuh"
#include "core/kernels/musa/dsv41_collective_common.cuh"
#include "core/kernels/musa/dsv41_w4a8_ar_mhc_kernels.cuh"

namespace xllm::kernel::musa::dsv41 {

template <typename T, int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_1stage(RankData* _dp,
                               RankSignals sg,
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  // note: we don't reorder the address so the accumulation order is the same
  // for all ranks, ensuring bitwise identical results
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  // do the actual reduction
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

// Wave 5C-OPT1: Zero-copy 4-slot rotating 1-barrier 1-stage CustomAllReduce.
// Uses upper half of the permanently IPC-registered buffer [base_off +
// (step&3)*stride] so normal 2-barrier ops in [0..base_off) never collide,
// eliminates cudaMemcpyAsync, AND eliminates barrier_at_end! Strictly
// parity-aligned via barrier_at_start_release. Wave 5E-5: Templatized FlushMode
// (0, 1, 2) for FUSED_1BARRIER!
template <typename T, int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_1stage_fused_1barrier(RankData* _dp,
                                              RankSignals sg,
                                              Signal* self_sg,
                                              const T* __restrict__ raw_input,
                                              T* __restrict__ result,
                                              int rank,
                                              int size,
                                              size_t base_slot_bytes,
                                              size_t slot_stride_bytes,
                                              uint32_t slot_id) {
  // Wave 5C-AUDIT1: Uniform per-call slot_id across all blocks prevents slot
  // divergence when consecutive 1-barrier ARs have different gridDim.x!
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    const P val = reinterpret_cast<const P*>(raw_input)[idx];
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_buf + idx, val);
    } else {
      self_buf[idx] = val;
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    if constexpr (FlushMode >= 3) {
      ((P*)result)[idx] = packed_reduce_cv<P, ngpus, A>(peer_ptrs, idx);
    } else {
      ((P*)result)[idx] = packed_reduce<P, ngpus, A>(peer_ptrs, idx);
    }
  }
}

template <int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_allgather_1stage(RankData* _dp,
                                  RankSignals sg,
                                  Signal* self_sg,
                                  uint4* __restrict__ result,
                                  int rank,
                                  int vecs_per_rank) {
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      const int src_rank = (rank + i) % ngpus;
      result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
          reinterpret_cast<const uint4*>(dp.ptrs[src_rank])[idx];
    }
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

// Wave 5F-2: Zero-copy 4-slot rotating 1-barrier AllGather (FlushMode=2).
// Block b writes self_buf[idx], syncs block b across all peers, reads
// peer_buf[src][idx].
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_allgather_1stage_fused_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const uint4* __restrict__ raw_input,
        uint4* __restrict__ result,
        int rank,
        int vecs_per_rank,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  uint4* self_buf = reinterpret_cast<uint4*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_buf + idx, raw_input[idx]);
    } else {
      self_buf[idx] = raw_input[idx];
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const uint4* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const uint4*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      const int src_rank = (rank + i) % ngpus;
      if constexpr (FlushMode >= 3) {
        result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
            ld_vec128_cv(peer_ptrs[src_rank] + idx);
      } else {
        result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
            peer_ptrs[src_rank][idx];
      }
    }
  }
}

// Wave 5F-2: Zero-copy 4-slot rotating 1-barrier ReduceScatter (FlushMode=2).
// Exact per-block producer-consumer copy: block b copies r*slice_vecs+idx for
// ALL r, then after block-b barrier, reduces rank*slice_vecs+idx from every

template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(32, 1)
    cross_device_ag_argmax_1barrier(RankData* _dp,
                                    RankSignals sg,
                                    Signal* self_sg,
                                    const uint4* __restrict__ packed_in,
                                    int64_t* __restrict__ prev_out,
                                    int64_t* __restrict__ tokens_out,
                                    int rank,
                                    int B,
                                    int n_spec,
                                    int step_col,
                                    size_t base_slot_bytes,
                                    size_t slot_stride_bytes,
                                    uint32_t slot_id) {
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  uint4* self_buf = reinterpret_cast<uint4*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  if (threadIdx.x == 0) {
    for (int b = blockIdx.x; b < B; b += gridDim.x) {
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_buf + b, packed_in[b]);
      } else {
        self_buf[b] = packed_in[b];
      }
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const int lane = threadIdx.x;
  const uint4* my_peer_buf =
      (lane < ngpus)
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const char*>(dp.ptrs[lane]) + byte_off)
          : nullptr;
  for (int b = blockIdx.x; b < B; b += gridDim.x) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    if (lane < ngpus) {
      uint4 v;
      if constexpr (FlushMode >= 3) {
        v = ld_vec128_cv(my_peer_buf + b);
      } else {
        v = my_peer_buf[b];
      }
      best_v = __int_as_float(static_cast<int32_t>(v.x));
      best_i = static_cast<int32_t>(v.y);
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
      if (prev_out != nullptr) prev_out[b] = winner;
      tokens_out[static_cast<int64_t>(b) * n_spec + step_col] = winner;
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_2stage(RankData* _dp,
                               RankSignals sg,
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    ptrs[i] = (const P*)_dp->ptrs[target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  // stage 1: reduce scatter
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  // stage 2: allgather. Note: it's important to match the tid between
  // the two stages, because visibility across devices is only guaranteed
  // between threads that have the same tid. If thread i computes the sum of
  // start + i in the first stage, then thread i also gathers start + i from
  // all ranks.

  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t));

class CustomAllreduce final {
 public:
  int rank_;
  int world_size_;
  // Full NVLink or xGMI connection between GPUs.
  bool fully_connected_;
  // 0 selects the size heuristic, 1 forces one-stage, 2 forces two-stage.
  int algorithm_;
  uint32_t fused_slot_seq_ = 0;

  RankSignals sg_;
  // Stores a map from a pointer to its peer pointers from all ranks.
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  // Stores rank data from all ranks. This is mainly for cuda graph purposes.
  // For cuda graph to work, all kernel arguments must be fixed during graph
  // capture time. However, the peer pointers are not known during graph
  // capture time. Therefore, during capture, we increment the rank data
  // pointer and use that as the argument to the kernel. The kernel arguments
  // are stored in graph_unreg_buffers_. The actual peer pointers will be
  // filled in at the memory pointed to by the pointers in
  // graph_unreg_buffers_ when the IPC handles are exchanged between ranks.
  //
  // The overall process looks like this:
  // 1. Graph capture.
  // 2. Each rank obtains the IPC handles for each addresses used during cuda
  // graph capture using get_graph_buffer_ipc_meta.
  // 3. (In Python) all gather the IPC handles.
  // 4. Obtain the peer pointers by opening the IPC handles, and store them in
  // the rank data array at corresponding positions.
  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  // a map from IPC handles to opened IPC pointers
  std::map<IPC_KEY, char*> ipc_handles_;
  float* mhc_psq_ = nullptr;
  int mp_count_ = kDefaultBlockLimit;

  /**
   * Signals are an array of ipc-enabled buffers from all ranks.
   * For each of the buffer, the layout is as follows:
   * | -- sizeof(Signal) -- | ------ a few MB ----- |
   * The first section is for allreduce synchronization, and the second
   * section is for storing the intermediate results required by some
   * allreduce algos.
   *
   * Note: this class does not own any device memory. Any required buffers
   * are passed in from the constructor.
   */
  CustomAllreduce(Signal** signals,
                  void* rank_data,
                  size_t rank_data_sz,
                  int rank,
                  int world_size,
                  bool fully_connected = true)
      : rank_(rank),
        world_size_(world_size),
        fully_connected_(fully_connected),
        algorithm_(0),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)),
        mp_count_(get_device_mp_count()) {
    for (int i = 0; i < world_size_; i++) {
      sg_.signals[i] = signals[i];
    }
    // W6K-1: 4096 u32s = [0..2047] 4 slots x 512 psq (supports up to 24*20=480
    // chunks!) + [2048..2431] done_cnt
    DSV41_CUDACHECK(cudaMalloc(&mhc_psq_, 16384 * sizeof(float)));
    DSV41_CUDACHECK(cudaMemset(mhc_psq_, 0, 16384 * sizeof(float)));
  }

  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] =
        ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      DSV41_CUDACHECK(
          cudaIpcOpenMemHandle((void**)&ipc_ptr,
                               *((const cudaIpcMemHandle_t*)ipc_handle),
                               cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  void set_algorithm(int algorithm) { algorithm_ = algorithm; }

  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      // note: must share the base address of each allocation, or we get wrong
      // address
      CHECK_EQ(cuPointerGetAttribute(&base_ptr,
                                     kRangeStartAddrAttr,
                                     reinterpret_cast<CUdeviceptr>(ptr)),
               CUDA_SUCCESS)
          << "failed to get pointer attr";
      DSV41_CUDACHECK(cudaIpcGetMemHandle(
          reinterpret_cast<cudaIpcMemHandle_t*>(&handles[i * handle_sz]),
          base_ptr));
      offsets[i] =
          reinterpret_cast<char*>(ptr) - reinterpret_cast<char*>(base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    CHECK_LE(d_rank_data_base_ + num, d_rank_data_end_)
        << "Rank data buffer is overflowed by "
        << (d_rank_data_base_ + num - d_rank_data_end_);
  }

  RankData* resolve_rank_data(cudaStream_t stream, void* input) {
    auto reg_it = buffers_.find(input);
    if (reg_it != buffers_.end()) {
      return reg_it->second;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    DSV41_CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      check_rank_data_capacity(graph_unreg_buffers_.size() + 1);
      RankData* ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.emplace_back(input);
      return ptrs;
    }
    LOG(FATAL) << "buffer address " << reinterpret_cast<uint64_t>(input)
               << " is not registered!";
    return nullptr;
  }

  /**
   * Register already-shared IPC pointers.
   */
  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) {
      data.ptrs[i] = ptrs[i];
    }
    auto d_data = d_rank_data_base_++;
    DSV41_CUDACHECK(
        cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  // Note: when registering graph buffers, we intentionally choose to not
  // deduplicate the addresses. That means if the allocator reuses some
  // addresses, they will be registered again. This is to account for the
  // remote possibility of different allocation patterns between ranks. For
  // example, rank 1 may get the same input address for the second allreduce,
  // but rank 2 got a different address. IPC handles have internal reference
  // counting mechanism so overhead should be small.
  void register_graph_buffers(
      const std::vector<std::string>& handles,
      const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          char* handle =
              open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    DSV41_CUDACHECK(cudaMemcpy(d_rank_data_base_,
                               rank_data.data(),
                               sizeof(RankData) * num_buffers,
                               cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  /**
   * Performs allreduce, assuming input has already been registered.
   *
   * Block and grid default configs are results after careful grid search.
   * Using 36 blocks give the best or close to the best runtime on the devices
   * I tried: A100, A10, A30, T4, V100. You'll notice that NCCL kernels also
   * only take a small amount of SMs. Not quite sure the underlying reason,
   * but my guess is that too many SMs will cause contention on NVLink bus.
   */
  static int get_custom_flush_mode() {
    static const int flush_mode = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_FLUSH_MODE");
      int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 2;
      if (v == 5)
        v = 3;  // Upgrade unsafe device-only fence (5) to system fence (3)
      return (v >= 0 && v <= 4) ? v : 2;
    }();
    return flush_mode;
  }

  static int get_custom_small_threads() {
    static const int small_threads = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_THREADS");
      int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 256;
      return (v == 32 || v == 64 || v == 128 || v == 256 || v == 512) ? v : 256;
    }();
    return small_threads;
  }

  template <typename Fn>
  static void dispatch_flush_mode(int fm, Fn&& fn) {
    switch (fm) {
      case 0:
        fn(std::integral_constant<int, 0>{});
        break;
      case 1:
        fn(std::integral_constant<int, 1>{});
        break;
      case 3:
      case 5:
        fn(std::integral_constant<int, 3>{});
        break;
      case 4:
        fn(std::integral_constant<int, 4>{});
        break;
      default:
        fn(std::integral_constant<int, 2>{});
        break;
    }
  }

  template <typename T>
  void allreduce_fused_1barrier(cudaStream_t stream,
                                const T* raw_input,
                                T* output,
                                void* registered_base,
                                size_t registered_bytes,
                                int size,
                                int threads = 512,
                                int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    auto d = packed_t<T>::P::size;
    CHECK_EQ(size % d, 0) << "fused 1barrier AR requires 16B alignment";
    auto reg_it = buffers_.find(registered_base);
    CHECK(reg_it != buffers_.end())
        << "registered_base not found for fused 1barrier AR";
    RankData* ptrs = reg_it->second;
    size /= d;
    auto bytes = static_cast<size_t>(size) * sizeof(typename packed_t<T>::P);
    static const size_t small_max_bytes = []() -> size_t {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BYTES");
      return (e != nullptr && e[0] != '\0')
                 ? static_cast<size_t>(std::stoull(e))
                 : size_t{65536};
    }();
    const int small_threads = get_custom_small_threads();
    if (bytes <= small_max_bytes && threads > small_threads) {
      threads = small_threads;
    }
    static const int small_max_blocks = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    int eff_block_limit = block_limit;
    if (small_max_blocks > 0 && bytes <= small_max_bytes) {
      eff_block_limit = std::min(kMaxBlocks, small_max_blocks);
    }
    int blocks =
        std::min(eff_block_limit, std::max(1, (size + threads - 1) / threads));
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_reduce_1stage_fused_1barrier<T, 2, kFM>
              <<<blocks, threads, 0, stream>>>(ptrs,
                                               sg_,
                                               self_sg_,
                                               raw_input,
                                               output,
                                               rank_,
                                               size,
                                               base_slot_bytes,
                                               slot_stride_bytes,
                                               slot_id);
          break;
        case 4:
          cross_device_reduce_1stage_fused_1barrier<T, 4, kFM>
              <<<blocks, threads, 0, stream>>>(ptrs,
                                               sg_,
                                               self_sg_,
                                               raw_input,
                                               output,
                                               rank_,
                                               size,
                                               base_slot_bytes,
                                               slot_stride_bytes,
                                               slot_id);
          break;
        case 8:
          cross_device_reduce_1stage_fused_1barrier<T, 8, kFM>
              <<<blocks, threads, 0, stream>>>(ptrs,
                                               sg_,
                                               self_sg_,
                                               raw_input,
                                               output,
                                               rank_,
                                               size,
                                               base_slot_bytes,
                                               slot_stride_bytes,
                                               slot_id);
          break;
        default:
          LOG(FATAL) << "unsupported world_size for fused 1barrier AR: "
                     << world_size_;
      }
    });
  }

  template <typename T>
  void allreduce(cudaStream_t stream,
                 T* input,
                 T* output,
                 int size,
                 int threads = 512,
                 int block_limit = -1) {
    if (block_limit <= 0) {
      block_limit = mp_count_;
    }
    auto d = packed_t<T>::P::size;
    CHECK_EQ(size % d, 0)
        << "custom allreduce currently requires input length to be multiple of "
        << d;
    CHECK_LE(block_limit, kMaxBlocks) << "max supported block limit is "
                                      << kMaxBlocks << ". Got " << block_limit;

    RankData* ptrs = resolve_rank_data(stream, input);

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    // Wave 5B-3: use smaller thread count for <=256KB payloads to double
    // SM/MTLink block parallelism.
    const int small_threads = get_custom_small_threads();
    if (bytes <= 256 * 1024 && threads > small_threads) {
      threads = small_threads;
    }
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    static const int32_t kEnvAlgo = []() {
      const char* env_algo = std::getenv("XLLM_CUSTOM_ALLREDUCE_ALGO");
      if (env_algo == nullptr) {
        return 0;
      }
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        return 1;
      }
      if (std::strcmp(env_algo, "2stage") == 0 ||
          std::strcmp(env_algo, "twoshot") == 0) {
        return 2;
      }
      LOG(FATAL) << "Invalid XLLM_CUSTOM_ALLREDUCE_ALGO: " << env_algo
                 << ". Valid values: 1stage, oneshot, 2stage, twoshot";
      return 0;
    }();
    bool force_1stage = (kEnvAlgo == 1);
    bool force_2stage = (kEnvAlgo == 2);
    const bool fp32_exempt = std::is_same<T, float>::value && world_size_ != 2;
    if (!force_1stage && !force_2stage && !fp32_exempt) {
      if (algorithm_ == 1) {
        force_1stage = true;
      } else if (algorithm_ == 2) {
        force_2stage = true;
      }
    }

#define KL(ngpus, name)                           \
  name<T, ngpus><<<blocks, threads, 0, stream>>>( \
      ptrs, sg_, self_sg_, output, rank_, size);
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_1stage) {                                 \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }

    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        LOG(FATAL)
            << "custom allreduce only supports num gpus in (2,4,6,8). Actual "
               "num gpus = "
            << world_size_;
    }
#undef REDUCE_CASE
#undef KL
  }

  void allgather(cudaStream_t stream,
                 void* input,
                 void* output,
                 int64_t bytes_per_rank,
                 int threads = 512,
                 int block_limit = -1) {
    if (block_limit <= 0) {
      block_limit = mp_count_;
    }
    CHECK(bytes_per_rank > 0 && bytes_per_rank % 16 == 0)
        << "custom allgather requires positive 16-byte-aligned payload";
    CHECK_LE(block_limit, kMaxBlocks)
        << "max supported block limit is " << kMaxBlocks;
    RankData* ptrs = resolve_rank_data(stream, input);
    const int vecs_per_rank = static_cast<int>(bytes_per_rank / 16);
    const int blocks = std::min(
        block_limit, std::max(1, (vecs_per_rank + threads - 1) / threads));
#define AG_CASE(ngpus)                                                     \
  case ngpus:                                                              \
    cross_device_allgather_1stage<ngpus>                                   \
        <<<blocks, threads, 0, stream>>>(ptrs,                             \
                                         sg_,                              \
                                         self_sg_,                         \
                                         reinterpret_cast<uint4*>(output), \
                                         rank_,                            \
                                         vecs_per_rank);                   \
    break;
    switch (world_size_) {
      AG_CASE(2)
      AG_CASE(4)
      AG_CASE(6)
      AG_CASE(8)
      default:
        LOG(FATAL) << "custom allgather is only supported for world_size in "
                      "{2,4,6,8}, got "
                   << world_size_;
    }
#undef AG_CASE
  }

  // Wave 5F-2: Zero-copy 1-barrier AllGather host launcher.
  void allgather_fused_1barrier(cudaStream_t stream,
                                const void* raw_input,
                                void* output,
                                void* registered_base,
                                size_t registered_bytes,
                                size_t bytes_per_rank,
                                int threads = 256,
                                int block_limit = -1) {
    if (block_limit <= 0) {
      block_limit = mp_count_;
    }
    CHECK(bytes_per_rank > 0 && bytes_per_rank % 16 == 0)
        << "fused 1barrier AG requires 16B alignment";
    auto reg_it = buffers_.find(registered_base);
    CHECK(reg_it != buffers_.end())
        << "registered_base not found for fused 1barrier AG";
    RankData* ptrs = reg_it->second;
    const int vecs_per_rank = static_cast<int>(bytes_per_rank / 16);
    const int small_threads = get_custom_small_threads();
    if (bytes_per_rank <= 256 * 1024 && threads > small_threads) {
      threads = small_threads;
    }
    static const int ag_small_max_blocks = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    int ag_block_limit = block_limit;
    if (ag_small_max_blocks > 0 && bytes_per_rank <= 65536) {
      ag_block_limit = std::min(kMaxBlocks, ag_small_max_blocks);
    }
    const int blocks = std::min(
        ag_block_limit, std::max(1, (vecs_per_rank + threads - 1) / threads));
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_allgather_1stage_fused_1barrier<2, kFM>
              <<<blocks, threads, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  reinterpret_cast<const uint4*>(raw_input),
                  reinterpret_cast<uint4*>(output),
                  rank_,
                  vecs_per_rank,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
          break;
        case 4:
          cross_device_allgather_1stage_fused_1barrier<4, kFM>
              <<<blocks, threads, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  reinterpret_cast<const uint4*>(raw_input),
                  reinterpret_cast<uint4*>(output),
                  rank_,
                  vecs_per_rank,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
          break;
        case 8:
          cross_device_allgather_1stage_fused_1barrier<8, kFM>
              <<<blocks, threads, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  reinterpret_cast<const uint4*>(raw_input),
                  reinterpret_cast<uint4*>(output),
                  rank_,
                  vecs_per_rank,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
          break;
        default:
          LOG(FATAL) << "unsupported world_size for fused 1barrier AG: "
                     << world_size_;
      }
    });
  }

  void allreduce_mhc_post_norm_1barrier(cudaStream_t stream,
                                        const nv_bfloat16* raw_input,
                                        const nv_bfloat16* opt_addend,
                                        const nv_bfloat16* residual,
                                        const float* h_post,
                                        const float* h_comb,
                                        const float* h_pre,
                                        const nv_bfloat16* norm_w,
                                        nv_bfloat16* res1_out,
                                        nv_bfloat16* norm_out,
                                        int M,
                                        int hidden,
                                        float eps,
                                        void* registered_base,
                                        size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    CHECK(reg_it != buffers_.end())
        << "registered_base not found for fused AR+mHC";
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const bool do_norm =
        (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
    // Wave 9F: Hardware-verified Push1s (M<=24) + Pull2s_FM6 Flat (M<=120)
    // Fused AR+mHC!
    static const int w9f_ar_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_AR_MHC_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w9f_ar_mode > 0 && world_size_ == 8 && mhc_psq_ != nullptr && M >= 1 &&
        M <= 128 && hidden == 5120) {
      float* psq20 = mhc_psq_ + 4096 + static_cast<size_t>(slot_id & 3u) * 2560;
      const int do_norm_i = do_norm ? 1 : 0;
      const int total_vecs = M * 640;
      const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
      const size_t push1s_need =
          static_cast<size_t>(8) * static_cast<size_t>(total_vecs) * 16;
      const size_t push2s_half_need =
          static_cast<size_t>(8) * static_cast<size_t>(chunk) * 16;
      static const int w9l_1pass_min_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9L_1PASS_MIN_M");
        return (e && e[0]) ? std::atoi(e) : 24;
      }();
      static const int w9m_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 56;
      }();
      const size_t row_1pass_need = static_cast<size_t>(M) * 640 * 16;
      const bool w9l_prefer_1pass =
          (w9l_1pass_min_m > 0 && M >= w9l_1pass_min_m &&
           M <= w9m_1pass_max_m && row_1pass_need <= (slot_stride_bytes >> 1));
      if (!w9l_prefer_1pass && (M <= 24 || w9f_ar_mode == 2) &&
          push1s_need <= slot_stride_bytes) {
        static const int w9o_push1s_bpr_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9O_PUSH1S_BPR_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 24;
        }();
        if (w9o_push1s_bpr_max_m > 0 && M <= w9o_push1s_bpr_max_m && M <= 24) {
          uint32_t* done_base = reinterpret_cast<uint32_t*>(mhc_psq_ + 14336) +
                                static_cast<size_t>(slot_id & 3u) * 256;
          if (mp_count_ >= 60) {
            if (M <= 6) {
              w9o_push1s_bpr_1kernel_mhc_kernel<64, 10>
                  <<<static_cast<uint32_t>(M * 10), 64, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 0 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M <= 12) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 5>
                  <<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 1 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M <= 15) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 4>
                  <<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 2 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 2>
                  <<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 3 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            }
          } else {
            // 28-core / 56-MP (mp_count_ < 60): each Bpr uses its own done_base
            // slot
            // (+0*64 exclusively Bpr=8, +1*64 Bpr=5, +2*64 Bpr=4, +3*64 Bpr=2)
            // so ticket % Bpr never collides.
            if (M * 8 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 8>
                  <<<static_cast<uint32_t>(M * 8), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 0 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M * 5 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 5>
                  <<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 1 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M * 4 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 4>
                  <<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 2 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 2>
                  <<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      raw_input,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 3 * 64,
                      rank_,
                      M,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            }
          }
          return;
        }
        w9h_push1s_uint4_mhc_kernel<128>
            <<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
                ptrs,
                sg_,
                self_sg_,
                raw_input,
                opt_addend,
                residual,
                h_post,
                h_comb,
                h_pre,
                res1_out,
                norm_out,
                psq20,
                rank_,
                M,
                do_norm_i,
                base_slot_bytes,
                slot_stride_bytes,
                slot_id);
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
      if (mp_count_ >= 60 && M > mp_count_ && M <= 128 &&
          row_1pass_need <= (slot_stride_bytes >> 1)) {
        w9l_fused_push2s_1pass_mhc_kernel<128>
            <<<static_cast<uint32_t>(M), 128, 0, stream>>>(ptrs,
                                                           sg_,
                                                           self_sg_,
                                                           raw_input,
                                                           opt_addend,
                                                           residual,
                                                           h_post,
                                                           h_comb,
                                                           h_pre,
                                                           res1_out,
                                                           norm_out,
                                                           norm_w,
                                                           rank_,
                                                           M,
                                                           do_norm_i,
                                                           eps,
                                                           base_slot_bytes,
                                                           slot_stride_bytes,
                                                           slot_id);
        return;
      }
      if (M > mp_count_ && M <= std::min(3 * mp_count_, 128) &&
          row_1pass_need <= (slot_stride_bytes >> 1)) {
        const int32_t g2r = std::min(mp_count_, M);
        w9w_fused_push2s_1pass_256_2row_mhc_kernel<<<static_cast<uint32_t>(g2r),
                                                     256,
                                                     0,
                                                     stream>>>(
            ptrs,
            sg_,
            self_sg_,
            raw_input,
            opt_addend,
            residual,
            h_post,
            h_comb,
            h_pre,
            res1_out,
            norm_out,
            norm_w,
            rank_,
            M,
            do_norm_i,
            eps,
            base_slot_bytes,
            slot_stride_bytes,
            slot_id);
        return;
      }
      if (w9l_prefer_1pass) {
        // W9R_1PASS_256_MAX_M_CAP
        static const bool w9q_1pass_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256");
          return e == nullptr || !(e[0] == '0' && e[1] == '\0');
        }();
        static const int w9q_1pass_256_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 56;
        }();
        const int g1p = (M <= mp_count_) ? M
                                         : ((M <= 2 * mp_count_) ? ((M + 1) / 2)
                                                                 : mp_count_);
        if (w9q_1pass_256 && M <= w9q_1pass_256_max_m && M <= mp_count_) {
          w9q_fused_push2s_1pass_256_mhc_kernel<<<static_cast<uint32_t>(M),
                                                  256,
                                                  0,
                                                  stream>>>(ptrs,
                                                            sg_,
                                                            self_sg_,
                                                            raw_input,
                                                            opt_addend,
                                                            residual,
                                                            h_post,
                                                            h_comb,
                                                            h_pre,
                                                            res1_out,
                                                            norm_out,
                                                            norm_w,
                                                            rank_,
                                                            M,
                                                            do_norm_i,
                                                            eps,
                                                            base_slot_bytes,
                                                            slot_stride_bytes,
                                                            slot_id);
        } else {
          w9l_fused_push2s_1pass_mhc_kernel<128>
              <<<static_cast<uint32_t>(g1p), 128, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  raw_input,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  norm_w,
                  rank_,
                  M,
                  do_norm_i,
                  eps,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        }
        return;
      }
      if (push2s_half_need <= (slot_stride_bytes >> 1)) {
        static const bool w9k_push2s_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9K_PUSH2S_THR256");
          return e == nullptr || !(e[0] == '0' && e[1] == '\0');
        }();
        if (w9k_push2s_256) {
          w9g_fused_push2s_sb_mhc_kernel<256>
              <<<static_cast<uint32_t>(mp_count_), 256, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  raw_input,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  psq20,
                  rank_,
                  M,
                  do_norm_i,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        } else {
          w9g_fused_push2s_sb_mhc_kernel<128>
              <<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  raw_input,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  psq20,
                  rank_,
                  M,
                  do_norm_i,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        }
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
    }
    const int blocks = std::min(M, 32);
    const size_t smem =
        do_norm ? static_cast<size_t>((hidden + 8) * sizeof(float)) : 0;
    switch (world_size_) {
      case 2:
        cross_device_ar_mhc_post_norm_1barrier<2, 2>
            <<<blocks, 256, smem, stream>>>(ptrs,
                                            sg_,
                                            self_sg_,
                                            raw_input,
                                            opt_addend,
                                            residual,
                                            h_post,
                                            h_comb,
                                            h_pre,
                                            norm_w,
                                            res1_out,
                                            norm_out,
                                            rank_,
                                            M,
                                            hidden,
                                            eps,
                                            base_slot_bytes,
                                            slot_stride_bytes,
                                            slot_id);
        break;
      case 4:
        cross_device_ar_mhc_post_norm_1barrier<4, 2>
            <<<blocks, 256, smem, stream>>>(ptrs,
                                            sg_,
                                            self_sg_,
                                            raw_input,
                                            opt_addend,
                                            residual,
                                            h_post,
                                            h_comb,
                                            h_pre,
                                            norm_w,
                                            res1_out,
                                            norm_out,
                                            rank_,
                                            M,
                                            hidden,
                                            eps,
                                            base_slot_bytes,
                                            slot_stride_bytes,
                                            slot_id);
        break;
      case 8: {
        // W5W_POSTNORM_FM_LAUNCH
        static const int w5w_pn_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        auto launch_pn8 = [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          cross_device_ar_mhc_post_norm_1barrier<8, kFM>
              <<<blocks, 256, smem, stream>>>(ptrs,
                                              sg_,
                                              self_sg_,
                                              raw_input,
                                              opt_addend,
                                              residual,
                                              h_post,
                                              h_comb,
                                              h_pre,
                                              norm_w,
                                              res1_out,
                                              norm_out,
                                              rank_,
                                              M,
                                              hidden,
                                              eps,
                                              base_slot_bytes,
                                              slot_stride_bytes,
                                              slot_id);
        };
        if (w5w_pn_fm == 0)
          launch_pn8(std::integral_constant<int, 0>{});
        else if (w5w_pn_fm == 1)
          launch_pn8(std::integral_constant<int, 1>{});
        else if (w5w_pn_fm == 3)
          launch_pn8(std::integral_constant<int, 3>{});
        else if (w5w_pn_fm == 4)
          launch_pn8(std::integral_constant<int, 4>{});
        else if (w5w_pn_fm == 5)
          launch_pn8(std::integral_constant<int, 3>{});
        else
          launch_pn8(std::integral_constant<int, 2>{});
        break;
      }
      default:
        LOG(FATAL) << "unsupported world_size for fused AR+mHC: "
                   << world_size_;
    }
  }

  void allgather_argmax_1barrier(cudaStream_t stream,
                                 const void* packed_in,
                                 int64_t* prev_out,
                                 int64_t* tokens_out,
                                 int B,
                                 int n_spec,
                                 int step_col,
                                 void* registered_base,
                                 size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    CHECK(reg_it != buffers_.end())
        << "registered_base not found for fused AG+argmax";
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const int blocks = std::min(B, kMaxBlocks);
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_ag_argmax_1barrier<2, kFM><<<blocks, 32, 0, stream>>>(
              ptrs,
              sg_,
              self_sg_,
              reinterpret_cast<const uint4*>(packed_in),
              prev_out,
              tokens_out,
              rank_,
              B,
              n_spec,
              step_col,
              base_slot_bytes,
              slot_stride_bytes,
              slot_id);
          break;
        case 4:
          cross_device_ag_argmax_1barrier<4, kFM><<<blocks, 32, 0, stream>>>(
              ptrs,
              sg_,
              self_sg_,
              reinterpret_cast<const uint4*>(packed_in),
              prev_out,
              tokens_out,
              rank_,
              B,
              n_spec,
              step_col,
              base_slot_bytes,
              slot_stride_bytes,
              slot_id);
          break;
        case 8:
          cross_device_ag_argmax_1barrier<8, kFM><<<blocks, 32, 0, stream>>>(
              ptrs,
              sg_,
              self_sg_,
              reinterpret_cast<const uint4*>(packed_in),
              prev_out,
              tokens_out,
              rank_,
              B,
              n_spec,
              step_col,
              base_slot_bytes,
              slot_stride_bytes,
              slot_id);
          break;
        default:
          LOG(FATAL) << "unsupported world_size for fused AG+argmax: "
                     << world_size_;
      }
    });
  }

  void w4a8_combine_ar_mhc_1barrier(cudaStream_t stream,
                                    const nv_bfloat16* expert_output,
                                    const int64_t* expert_ids,
                                    const int32_t* route_rows,
                                    const float* route_weights,
                                    const nv_bfloat16* opt_addend,
                                    const nv_bfloat16* residual,
                                    const float* h_post,
                                    const float* h_comb,
                                    const float* h_pre,
                                    const nv_bfloat16* norm_w,
                                    nv_bfloat16* res1_out,
                                    nv_bfloat16* norm_out,
                                    int M,
                                    int hidden,
                                    int topk,
                                    int first_expert,
                                    int capacity,
                                    float eps,
                                    void* registered_base,
                                    size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    CHECK(reg_it != buffers_.end()) << "reg_base not found for w4a8_ar_mhc";
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const bool do_norm =
        (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
    // Wave 9F: Hardware-verified Push1s (M<=24) + Pull2s_FM6 Flat (M<=120)
    // Fused W4A8 Combine+AR+mHC!
    static const int w9f_w4_ar_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_AR_MHC_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w9f_w4_ar_mode > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= 1 && M <= 128 && hidden == 5120) {
      float* psq20 = mhc_psq_ + 4096 + static_cast<size_t>(slot_id & 3u) * 2560;
      const int do_norm_i = do_norm ? 1 : 0;
      const int total_vecs = M * 640;
      const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
      const size_t push1s_need =
          static_cast<size_t>(8) * static_cast<size_t>(total_vecs) * 16;
      const size_t push2s_half_need =
          static_cast<size_t>(8) * static_cast<size_t>(chunk) * 16;
      static const int w9l_w4_1pass_min_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9L_1PASS_MIN_M");
        return (e && e[0]) ? std::atoi(e) : 24;
      }();
      static const int w9m_w4_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 56;
      }();
      const size_t row_w4_1pass_need = static_cast<size_t>(M) * 640 * 16;
      const bool w9l_w4_prefer_1pass =
          (w9l_w4_1pass_min_m > 0 && M >= w9l_w4_1pass_min_m &&
           M <= w9m_w4_1pass_max_m &&
           row_w4_1pass_need <= (slot_stride_bytes >> 1));
      if (!w9l_w4_prefer_1pass && (M <= 24 || w9f_w4_ar_mode == 2) &&
          push1s_need <= slot_stride_bytes) {
        static const int w9o_w4_push1s_bpr_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9O_PUSH1S_BPR_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 24;
        }();
        if (w9o_w4_push1s_bpr_max_m > 0 && M <= w9o_w4_push1s_bpr_max_m &&
            M <= 24) {
          uint32_t* done_base = reinterpret_cast<uint32_t*>(mhc_psq_ + 14336) +
                                static_cast<size_t>(slot_id & 3u) * 256;
          if (mp_count_ >= 60) {
            if (M <= 6) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<64, 10>
                  <<<static_cast<uint32_t>(M * 10), 64, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 0 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M <= 12) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 5>
                  <<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 1 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M <= 15) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 4>
                  <<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 2 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 2>
                  <<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 3 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            }
          } else {
            // 28-core / 56-MP (mp_count_ < 60): each Bpr uses its own done_base
            // slot
            // (+0*64 exclusively Bpr=8, +1*64 Bpr=5, +2*64 Bpr=4, +3*64 Bpr=2)
            // so ticket % Bpr never collides.
            if (M * 8 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 8>
                  <<<static_cast<uint32_t>(M * 8), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 0 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M * 5 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 5>
                  <<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 1 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else if (M * 4 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 4>
                  <<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 2 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            } else {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 2>
                  <<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                      ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      psq20,
                      done_base + 3 * 64,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
            }
          }
          return;
        }
        w9h_push1s_uint4_w4a8_combine_mhc_kernel<128>
            <<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
                ptrs,
                sg_,
                self_sg_,
                expert_output,
                expert_ids,
                route_rows,
                route_weights,
                opt_addend,
                residual,
                h_post,
                h_comb,
                h_pre,
                res1_out,
                norm_out,
                psq20,
                rank_,
                M,
                topk,
                first_expert,
                capacity,
                do_norm_i,
                base_slot_bytes,
                slot_stride_bytes,
                slot_id);
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
      if (mp_count_ >= 60 && M > mp_count_ && M <= 128 &&
          row_w4_1pass_need <= (slot_stride_bytes >> 1)) {
        w9l_fused_push2s_1pass_w4a8_combine_mhc_kernel<128>
            <<<static_cast<uint32_t>(M), 128, 0, stream>>>(ptrs,
                                                           sg_,
                                                           self_sg_,
                                                           expert_output,
                                                           expert_ids,
                                                           route_rows,
                                                           route_weights,
                                                           opt_addend,
                                                           residual,
                                                           h_post,
                                                           h_comb,
                                                           h_pre,
                                                           res1_out,
                                                           norm_out,
                                                           norm_w,
                                                           rank_,
                                                           M,
                                                           topk,
                                                           first_expert,
                                                           capacity,
                                                           do_norm_i,
                                                           eps,
                                                           base_slot_bytes,
                                                           slot_stride_bytes,
                                                           slot_id);
        return;
      }
      if (M > mp_count_ && M <= std::min(3 * mp_count_, 128) &&
          row_w4_1pass_need <= (slot_stride_bytes >> 1)) {
        const int32_t g2r = std::min(mp_count_, M);
        w9w_fused_push2s_1pass_256_2row_w4a8_combine_mhc_kernel<<<
            static_cast<uint32_t>(g2r),
            256,
            0,
            stream>>>(ptrs,
                      sg_,
                      self_sg_,
                      expert_output,
                      expert_ids,
                      route_rows,
                      route_weights,
                      opt_addend,
                      residual,
                      h_post,
                      h_comb,
                      h_pre,
                      res1_out,
                      norm_out,
                      norm_w,
                      rank_,
                      M,
                      topk,
                      first_expert,
                      capacity,
                      do_norm_i,
                      eps,
                      base_slot_bytes,
                      slot_stride_bytes,
                      slot_id);
        return;
      }
      if (w9l_w4_prefer_1pass) {
        static const bool w9q_w4_1pass_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256");
          return e == nullptr || !(e[0] == '0' && e[1] == '\0');
        }();
        static const int w9q_w4_1pass_256_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 56;
        }();
        const int g1p = (M <= mp_count_) ? M
                                         : ((M <= 2 * mp_count_) ? ((M + 1) / 2)
                                                                 : mp_count_);
        if (w9q_w4_1pass_256 && M <= w9q_w4_1pass_256_max_m && M <= mp_count_) {
          w9q_fused_push2s_1pass_256_w4a8_combine_mhc_kernel<<<
              static_cast<uint32_t>(M),
              256,
              0,
              stream>>>(ptrs,
                        sg_,
                        self_sg_,
                        expert_output,
                        expert_ids,
                        route_rows,
                        route_weights,
                        opt_addend,
                        residual,
                        h_post,
                        h_comb,
                        h_pre,
                        res1_out,
                        norm_out,
                        norm_w,
                        rank_,
                        M,
                        topk,
                        first_expert,
                        capacity,
                        do_norm_i,
                        eps,
                        base_slot_bytes,
                        slot_stride_bytes,
                        slot_id);
        } else {
          w9l_fused_push2s_1pass_w4a8_combine_mhc_kernel<128>
              <<<static_cast<uint32_t>(g1p), 128, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  expert_output,
                  expert_ids,
                  route_rows,
                  route_weights,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  norm_w,
                  rank_,
                  M,
                  topk,
                  first_expert,
                  capacity,
                  do_norm_i,
                  eps,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        }
        return;
      }
      if (push2s_half_need <= (slot_stride_bytes >> 1)) {
        static const bool w9k_w4_push2s_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9K_PUSH2S_THR256");
          return e == nullptr || !(e[0] == '0' && e[1] == '\0');
        }();
        if (w9k_w4_push2s_256) {
          w9g_fused_push2s_sb_w4a8_combine_mhc_kernel<256>
              <<<static_cast<uint32_t>(mp_count_), 256, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  expert_output,
                  expert_ids,
                  route_rows,
                  route_weights,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  psq20,
                  rank_,
                  M,
                  topk,
                  first_expert,
                  capacity,
                  do_norm_i,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        } else {
          w9g_fused_push2s_sb_w4a8_combine_mhc_kernel<128>
              <<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
                  ptrs,
                  sg_,
                  self_sg_,
                  expert_output,
                  expert_ids,
                  route_rows,
                  route_weights,
                  opt_addend,
                  residual,
                  h_post,
                  h_comb,
                  h_pre,
                  res1_out,
                  norm_out,
                  psq20,
                  rank_,
                  M,
                  topk,
                  first_expert,
                  capacity,
                  do_norm_i,
                  base_slot_bytes,
                  slot_stride_bytes,
                  slot_id);
        }
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
    }
    const int blocks = std::min(M, 32);
    const size_t smem =
        do_norm ? static_cast<size_t>((hidden + 8) * sizeof(float)) : 0;
    switch (world_size_) {
      case 2:
        cross_device_w4a8_combine_ar_mhc_1barrier<2, 2>
            <<<blocks, 256, smem, stream>>>(ptrs,
                                            sg_,
                                            self_sg_,
                                            expert_output,
                                            expert_ids,
                                            route_rows,
                                            route_weights,
                                            opt_addend,
                                            residual,
                                            h_post,
                                            h_comb,
                                            h_pre,
                                            norm_w,
                                            res1_out,
                                            norm_out,
                                            rank_,
                                            M,
                                            hidden,
                                            topk,
                                            first_expert,
                                            capacity,
                                            eps,
                                            base_slot_bytes,
                                            slot_stride_bytes,
                                            slot_id);
        break;
      case 4:
        cross_device_w4a8_combine_ar_mhc_1barrier<4, 2>
            <<<blocks, 256, smem, stream>>>(ptrs,
                                            sg_,
                                            self_sg_,
                                            expert_output,
                                            expert_ids,
                                            route_rows,
                                            route_weights,
                                            opt_addend,
                                            residual,
                                            h_post,
                                            h_comb,
                                            h_pre,
                                            norm_w,
                                            res1_out,
                                            norm_out,
                                            rank_,
                                            M,
                                            hidden,
                                            topk,
                                            first_expert,
                                            capacity,
                                            eps,
                                            base_slot_bytes,
                                            slot_stride_bytes,
                                            slot_id);
        break;
      case 8: {
        static const int w5x_w4b_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        auto launch_w4b = [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          cross_device_w4a8_combine_ar_mhc_1barrier<8, kFM>
              <<<blocks, 256, smem, stream>>>(ptrs,
                                              sg_,
                                              self_sg_,
                                              expert_output,
                                              expert_ids,
                                              route_rows,
                                              route_weights,
                                              opt_addend,
                                              residual,
                                              h_post,
                                              h_comb,
                                              h_pre,
                                              norm_w,
                                              res1_out,
                                              norm_out,
                                              rank_,
                                              M,
                                              hidden,
                                              topk,
                                              first_expert,
                                              capacity,
                                              eps,
                                              base_slot_bytes,
                                              slot_stride_bytes,
                                              slot_id);
        };
        if (w5x_w4b_fm == 0)
          launch_w4b(std::integral_constant<int, 0>{});
        else if (w5x_w4b_fm == 1)
          launch_w4b(std::integral_constant<int, 1>{});
        else if (w5x_w4b_fm == 3)
          launch_w4b(std::integral_constant<int, 3>{});
        else if (w5x_w4b_fm == 4)
          launch_w4b(std::integral_constant<int, 4>{});
        else if (w5x_w4b_fm == 5)
          launch_w4b(std::integral_constant<int, 3>{});
        else
          launch_w4b(std::integral_constant<int, 2>{});
        break;
      }
      default:
        LOG(FATAL) << "unsupported world_size for w4a8_ar_mhc: " << world_size_;
    }
  }

  ~CustomAllreduce() {
    if (mhc_psq_ != nullptr) {
      const cudaError_t free_err = cudaFree(mhc_psq_);
      if (free_err != cudaSuccess) {
        LOG(WARNING) << "CustomAllreduce::~CustomAllreduce cudaFree failed: "
                     << cudaGetErrorString(free_err);
      }
      mhc_psq_ = nullptr;
    }
    for (auto [_, ptr] : ipc_handles_) {
      const cudaError_t close_err = cudaIpcCloseMemHandle(ptr);
      if (close_err != cudaSuccess) {
        LOG(WARNING) << "CustomAllreduce::~CustomAllreduce "
                        "cudaIpcCloseMemHandle failed: "
                     << cudaGetErrorString(close_err);
      }
    }
  }
};

}  // namespace xllm::kernel::musa::dsv41
