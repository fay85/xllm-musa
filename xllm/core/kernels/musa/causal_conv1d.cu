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

// adapted from
// https://github.com/Dao-AILab/causal-conv1d/blob/main/csrc/causal_conv1d_fwd.cu

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <torch/all.h>

#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>

#include "core/kernels/musa/gdn_ops.h"

namespace {

bool is_accel_device_tensor(const at::Tensor& tensor) {
  const auto dt = tensor.device().type();
  return dt == c10::DeviceType::CUDA || dt == c10::DeviceType::PrivateUse1;
}

}  // namespace

namespace xllm {
namespace kernel {
namespace musa {

namespace {

struct ConvParamsBase {
  using index_t = uint32_t;

  int batch, dim, seqlen, width;
  int64_t pad_slot_id;
  bool silu_activation;

  index_t x_batch_stride;
  index_t x_c_stride;
  index_t x_l_stride;
  index_t weight_c_stride;
  index_t weight_width_stride;
  index_t out_batch_stride;
  index_t out_c_stride;
  index_t out_l_stride;

  int conv_state_len;
  index_t conv_state_batch_stride;
  index_t conv_state_c_stride;
  index_t conv_state_l_stride;

  void* __restrict__ x_ptr;
  void* __restrict__ weight_ptr;
  void* __restrict__ bias_ptr;
  void* __restrict__ out_ptr;

  void* __restrict__ conv_state_ptr;
  void* __restrict__ query_start_loc_ptr;
  void* __restrict__ has_initial_state_ptr;
  void* __restrict__ cache_indices_ptr;
  void* __restrict__ read_cache_indices_ptr;
  int32_t* __restrict__ cache_seqlens;

  int32_t* __restrict__ conv_state_indices_ptr;

  void* __restrict__ seq_idx_ptr;

  void* __restrict__ prefix_x_ptr;
  index_t prefix_x_batch_stride;
  index_t prefix_x_l_stride;
  index_t prefix_x_c_stride;
};

template <typename T>
__device__ inline T shuffle_xor(T val, int offset) {
  return __shfl_xor_sync(uint32_t(-1), val, offset);
}

constexpr size_t custom_max(std::initializer_list<size_t> ilist) {
  return std::max(ilist);
}

template <typename T>
constexpr T constexpr_min(T a, T b) {
  return std::min(a, b);
}

template <int BYTES>
struct BytesToType {};
template <>
struct BytesToType<16> {
  using Type = uint4;
  static_assert(sizeof(Type) == 16);
};
template <>
struct BytesToType<8> {
  using Type = uint64_t;
  static_assert(sizeof(Type) == 8);
};
template <>
struct BytesToType<4> {
  using Type = uint32_t;
  static_assert(sizeof(Type) == 4);
};
template <>
struct BytesToType<2> {
  using Type = uint16_t;
  static_assert(sizeof(Type) == 2);
};
template <>
struct BytesToType<1> {
  using Type = uint8_t;
  static_assert(sizeof(Type) == 1);
};

template <typename T>
struct SumOp {
  __device__ inline T operator()(T const& x, T const& y) { return x + y; }
};

template <int THREADS>
struct Allreduce {
  static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
  template <typename T, typename Operator>
  static __device__ inline T run(T x, Operator& op) {
    constexpr int OFFSET = THREADS / 2;
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
    return Allreduce<OFFSET>::run(x, op);
  }
};

template <>
struct Allreduce<2> {
  template <typename T, typename Operator>
  static __device__ inline T run(T x, Operator& op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
  }
};

#define BOOL_SWITCH(COND, CONST_NAME, ...)      \
  [&] {                                         \
    if (COND) {                                 \
      static constexpr bool CONST_NAME = true;  \
      return __VA_ARGS__();                     \
    } else {                                    \
      static constexpr bool CONST_NAME = false; \
      return __VA_ARGS__();                     \
    }                                           \
  }()

#define CHECK_SHAPE(x, ...)                                   \
  TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
              #x " must have shape (" #__VA_ARGS__ ")")

#define DISPATCH_WTYPE_ITYPE_FLOAT_AND_HALF_AND_BF16(ITYPE, NAME, ...)     \
  if (ITYPE == at::ScalarType::Half) {                                     \
    using input_t = at::Half;                                              \
    using weight_t = at::Half;                                             \
    __VA_ARGS__();                                                         \
  } else if (ITYPE == at::ScalarType::BFloat16) {                          \
    using input_t = at::BFloat16;                                          \
    using weight_t = at::BFloat16;                                         \
    __VA_ARGS__();                                                         \
  } else if (ITYPE == at::ScalarType::Float) {                             \
    using input_t = float;                                                 \
    using weight_t = float;                                                \
    __VA_ARGS__();                                                         \
  } else {                                                                 \
    AT_ERROR(                                                              \
        #NAME, " not implemented for input type '", toString(ITYPE), "'"); \
  }

template <typename input_t, typename weight_t>
void causal_conv1d_fwd_cuda(ConvParamsBase& params, cudaStream_t stream);

void set_conv_params_fwd(
    ConvParamsBase& params,
    const size_t batch,
    const size_t dim,
    const size_t seqlen,
    const size_t width,
    const at::Tensor x,
    const at::Tensor weight,
    const at::Tensor out,
    const std::optional<at::Tensor>& bias,
    bool silu_activation,
    int64_t pad_slot_id,
    const std::optional<at::Tensor>& query_start_loc = std::nullopt,
    const std::optional<at::Tensor>& cache_indices = std::nullopt,
    const std::optional<at::Tensor>& has_initial_state = std::nullopt,
    const std::optional<at::Tensor>& read_cache_indices = std::nullopt) {
  memset(&params, 0, sizeof(params));
  params.batch = batch;
  params.dim = dim;
  params.seqlen = seqlen;
  params.width = width;
  params.pad_slot_id = pad_slot_id;
  params.silu_activation = silu_activation;
  params.x_ptr = x.data_ptr();
  params.weight_ptr = weight.data_ptr();
  params.bias_ptr = bias.has_value() ? bias.value().data_ptr() : nullptr;
  params.out_ptr = out.data_ptr();
  params.query_start_loc_ptr = query_start_loc.has_value()
                                   ? query_start_loc.value().data_ptr()
                                   : nullptr;
  params.cache_indices_ptr =
      cache_indices.has_value() ? cache_indices.value().data_ptr() : nullptr;
  params.read_cache_indices_ptr =
      read_cache_indices.has_value() && read_cache_indices->defined()
          ? read_cache_indices->data_ptr()
          : params.cache_indices_ptr;
  params.has_initial_state_ptr = has_initial_state.has_value()
                                     ? has_initial_state.value().data_ptr()
                                     : nullptr;
  const bool varlen = params.query_start_loc_ptr != nullptr;
  params.x_batch_stride = x.stride(varlen ? 1 : 0);
  params.x_c_stride = x.stride(varlen ? 0 : 1);
  params.x_l_stride = x.stride(varlen ? 1 : -1);
  params.weight_c_stride = weight.stride(0);
  params.weight_width_stride = weight.stride(1);
  params.out_batch_stride = out.stride(varlen ? 1 : 0);
  params.out_c_stride = out.stride(varlen ? 0 : 1);
  params.out_l_stride = out.stride(varlen ? 1 : -1);
}

template <int kNThreads_,
          int kWidth_,
          bool kIsVecLoad_,
          typename input_t_,
          typename weight_t_>
struct Causal_conv1d_fwd_kernel_traits {
  using input_t = input_t_;
  using weight_t = weight_t_;
  static constexpr int kNThreads = kNThreads_;
  static constexpr int kWidth = kWidth_;
  static constexpr int kNBytes = sizeof(input_t);
  static_assert(kNBytes == 2 || kNBytes == 4);
  static constexpr int kNElts = kNBytes == 4 ? 4 : 8;
  static_assert(kWidth <= kNElts);
  static constexpr bool kIsVecLoad = kIsVecLoad_;
  using vec_t = typename BytesToType<kNBytes * kNElts>::Type;
  using BlockLoadT = cub::
      BlockLoad<input_t, kNThreads, kNElts, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using BlockLoadVecT =
      cub::BlockLoad<vec_t, kNThreads, 1, cub::BLOCK_LOAD_DIRECT>;
  using BlockStoreT = cub::
      BlockStore<input_t, kNThreads, kNElts, cub::BLOCK_STORE_WARP_TRANSPOSE>;
  using BlockStoreVecT =
      cub::BlockStore<vec_t, kNThreads, 1, cub::BLOCK_STORE_DIRECT>;
  static constexpr int kSmemIOSize =
      kIsVecLoad ? 0
                 : custom_max({sizeof(typename BlockLoadT::TempStorage),
                               sizeof(typename BlockStoreT::TempStorage)});
  static constexpr int kSmemExchangeSize = kNThreads * kNBytes * kNElts;
  static constexpr int kSmemSize = kSmemIOSize + kSmemExchangeSize;
};

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::kNThreads) void causal_conv1d_fwd_kernel(
    ConvParamsBase params) {
  constexpr int kWidth = Ktraits::kWidth;
  constexpr int kNThreads = Ktraits::kNThreads;
  constexpr int kNElts = Ktraits::kNElts;
  constexpr bool kIsVecLoad = Ktraits::kIsVecLoad;
  using input_t = typename Ktraits::input_t;
  using vec_t = typename Ktraits::vec_t;
  using weight_t = typename Ktraits::weight_t;

  extern __shared__ char smem_[];
  auto& smem_load =
      reinterpret_cast<typename Ktraits::BlockLoadT::TempStorage&>(smem_);
  auto& smem_load_vec =
      reinterpret_cast<typename Ktraits::BlockLoadVecT::TempStorage&>(smem_);
  auto& smem_store =
      reinterpret_cast<typename Ktraits::BlockStoreT::TempStorage&>(smem_);
  auto& smem_store_vec =
      reinterpret_cast<typename Ktraits::BlockStoreVecT::TempStorage&>(smem_);
  vec_t* smem_exchange = reinterpret_cast<vec_t*>(smem_ + Ktraits::kSmemIOSize);

  const bool kVarlen = params.query_start_loc_ptr != nullptr;
  const int tidx = threadIdx.x;
  const int batch_id = blockIdx.x;
  const int channel_id = blockIdx.y;
  const int* query_start_loc =
      kVarlen ? reinterpret_cast<int*>(params.query_start_loc_ptr) : nullptr;
  const int sequence_start_index =
      kVarlen ? query_start_loc[batch_id] : batch_id;
  const int seqlen = kVarlen
                         ? query_start_loc[batch_id + 1] - sequence_start_index
                         : params.seqlen;

  input_t* x = reinterpret_cast<input_t*>(params.x_ptr) +
               sequence_start_index * params.x_batch_stride +
               channel_id * params.x_c_stride;
  weight_t* weight = reinterpret_cast<weight_t*>(params.weight_ptr) +
                     channel_id * params.weight_c_stride;
  input_t* out = reinterpret_cast<input_t*>(params.out_ptr) +
                 sequence_start_index * params.out_batch_stride +
                 channel_id * params.out_c_stride;
  float bias_val =
      params.bias_ptr == nullptr
          ? 0.f
          : float(reinterpret_cast<weight_t*>(params.bias_ptr)[channel_id]);

  bool has_initial_state =
      params.has_initial_state_ptr == nullptr
          ? false
          : reinterpret_cast<bool*>(params.has_initial_state_ptr)[batch_id];

  int* cache_indices = params.cache_indices_ptr == nullptr
                           ? nullptr
                           : reinterpret_cast<int*>(params.cache_indices_ptr);
  int cache_index =
      cache_indices == nullptr ? batch_id : cache_indices[batch_id];
  if (cache_index == params.pad_slot_id) {
    return;
  }
  const int* read_cache_indices =
      params.read_cache_indices_ptr == nullptr
          ? cache_indices
          : reinterpret_cast<const int*>(params.read_cache_indices_ptr);
  const int read_cache_index =
      read_cache_indices == nullptr ? batch_id : read_cache_indices[batch_id];
  input_t* conv_states =
      params.conv_state_ptr == nullptr
          ? nullptr
          : reinterpret_cast<input_t*>(params.conv_state_ptr) +
                cache_index * params.conv_state_batch_stride +
                channel_id * params.conv_state_c_stride;
  const input_t* read_conv_states =
      params.conv_state_ptr == nullptr
          ? nullptr
          : reinterpret_cast<const input_t*>(params.conv_state_ptr) +
                (read_cache_index == params.pad_slot_id ? cache_index
                                                        : read_cache_index) *
                    params.conv_state_batch_stride +
                channel_id * params.conv_state_c_stride;

  if (tidx == 0) {
    input_t initial_state[kNElts] = {0};
    if (has_initial_state) {
#pragma unroll
      for (int w = 0; w < kWidth - 1; ++w) {
        initial_state[kNElts - 1 - (kWidth - 2) + w] = read_conv_states[w];
      }
    }
    smem_exchange[kNThreads - 1] = reinterpret_cast<vec_t*>(initial_state)[0];
  }

  float weight_vals[kWidth];
#pragma unroll
  for (int i = 0; i < kWidth; ++i) {
    weight_vals[i] = float(weight[i * params.weight_width_stride]);
  }

  constexpr int kChunkSize = kNThreads * kNElts;
  const int n_chunks = (seqlen + kChunkSize - 1) / kChunkSize;
  for (int chunk = 0; chunk < n_chunks; ++chunk) {
    input_t x_vals_load[2 * kNElts] = {0};
    if constexpr (kIsVecLoad) {
      typename Ktraits::BlockLoadVecT(smem_load_vec)
          .Load(reinterpret_cast<vec_t*>(x),
                *reinterpret_cast<vec_t(*)[1]>(&x_vals_load[kNElts]),
                (seqlen - chunk * kChunkSize) / kNElts);
    } else {
      __syncthreads();
      typename Ktraits::BlockLoadT(smem_load).Load(
          x,
          *reinterpret_cast<input_t(*)[kNElts]>(&x_vals_load[kNElts]),
          seqlen - chunk * kChunkSize);
    }
    x += kChunkSize;
    __syncthreads();
    if (tidx < kNThreads - 1) {
      smem_exchange[tidx] = reinterpret_cast<vec_t*>(x_vals_load)[1];
    }
    __syncthreads();
    reinterpret_cast<vec_t*>(x_vals_load)[0] =
        smem_exchange[tidx > 0 ? tidx - 1 : kNThreads - 1];
    __syncthreads();
    if (tidx == kNThreads - 1) {
      smem_exchange[tidx] = reinterpret_cast<vec_t*>(x_vals_load)[1];
    }

    float x_vals[2 * kNElts];
#pragma unroll
    for (int i = 0; i < 2 * kNElts; ++i) {
      x_vals[i] = float(x_vals_load[i]);
    }

    float out_vals[kNElts];
#pragma unroll
    for (int i = 0; i < kNElts; ++i) {
      out_vals[i] = bias_val;
#pragma unroll
      for (int w = 0; w < kWidth; ++w) {
        out_vals[i] += weight_vals[w] * x_vals[kNElts + i - (kWidth - w - 1)];
      }
    }

    if (params.silu_activation) {
#pragma unroll
      for (int i = 0; i < kNElts; ++i) {
        out_vals[i] = out_vals[i] / (1 + expf(-out_vals[i]));
      }
    }

    input_t out_vals_store[kNElts];
#pragma unroll
    for (int i = 0; i < kNElts; ++i) {
      out_vals_store[i] = out_vals[i];
    }
    if constexpr (kIsVecLoad) {
      typename Ktraits::BlockStoreVecT(smem_store_vec)
          .Store(reinterpret_cast<vec_t*>(out),
                 reinterpret_cast<vec_t(&)[1]>(out_vals_store),
                 (seqlen - chunk * kChunkSize) / kNElts);
    } else {
      typename Ktraits::BlockStoreT(smem_store)
          .Store(out, out_vals_store, seqlen - chunk * kChunkSize);
    }
    out += kChunkSize;

    int final_state_position =
        ((seqlen - (kWidth - 1)) - (n_chunks - 1) * kChunkSize);
    if (conv_states != nullptr && final_state_position < 0 && seqlen > kWidth) {
      input_t vals_load[kNElts] = {0};
      if ((chunk == n_chunks - 2) && (tidx == kNThreads - 1)) {
        reinterpret_cast<vec_t*>(vals_load)[0] = smem_exchange[kNThreads - 1];
#pragma unroll
        for (int w = 0; w < -final_state_position; ++w) {
          conv_states[w] = vals_load[kNElts + final_state_position + w];
        }
      }
      if ((chunk == n_chunks - 1) && tidx == 0) {
        reinterpret_cast<vec_t*>(vals_load)[0] = smem_exchange[0];
        for (int w = -final_state_position; w < kWidth - 1; ++w) {
          conv_states[w] = vals_load[w + final_state_position];
        }
        return;
      }
    }
  }
  int last_thread =
      ((seqlen - (kWidth - 1)) - (n_chunks - 1) * kChunkSize) / kNElts;
  if (conv_states != nullptr && tidx == last_thread) {
    input_t x_vals_load[kNElts * 2] = {0};
    if (last_thread == 0 && seqlen < kWidth) {
      reinterpret_cast<vec_t*>(x_vals_load)[0] = smem_exchange[0];
      const int offset = seqlen - (kWidth - 1);
#pragma unroll
      for (int w = 0; w < kWidth - 1; ++w) {
        if ((w - seqlen) >= 0 && has_initial_state) {
          conv_states[w - seqlen] = read_conv_states[w];
        } else if ((w - seqlen) >= 0 && !has_initial_state) {
          conv_states[w - seqlen] = input_t(0.0f);
        }
      }
#pragma unroll
      for (int w = 0; w < kWidth - 1; ++w) {
        if (offset + w >= 0) conv_states[w] = x_vals_load[offset + w];
      }
    } else {
      const int offset = ((seqlen - (kWidth - 1)) % (kNElts));
      if ((offset + kWidth - 2) >= kNElts && (last_thread + 1 < kNThreads)) {
        reinterpret_cast<vec_t*>(x_vals_load)[1] =
            smem_exchange[last_thread + 1];
      }
      reinterpret_cast<vec_t*>(x_vals_load)[0] = smem_exchange[last_thread];
#pragma unroll
      for (int w = 0; w < kWidth - 1; ++w) {
        conv_states[w] = x_vals_load[offset + w];
      }
    }
  }
}

template <int kNThreads, int kWidth, typename input_t, typename weight_t>
void causal_conv1d_fwd_launch(ConvParamsBase& params, cudaStream_t stream) {
  static constexpr int kNElts = sizeof(input_t) == 4 ? 4 : 8;
  const bool kVarlen = params.query_start_loc_ptr != nullptr;
  BOOL_SWITCH(params.seqlen % kNElts == 0 && !kVarlen, kIsVecLoad, [&] {
    using Ktraits = Causal_conv1d_fwd_kernel_traits<kNThreads,
                                                    kWidth,
                                                    kIsVecLoad,
                                                    input_t,
                                                    weight_t>;
    constexpr int kSmemSize = Ktraits::kSmemSize;
    dim3 grid(params.batch, params.dim);
    auto kernel = &causal_conv1d_fwd_kernel<Ktraits>;
    if (kSmemSize >= 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSize));
    }
    kernel<<<grid, Ktraits::kNThreads, kSmemSize, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

template <typename input_t, typename weight_t>
void causal_conv1d_fwd_cuda(ConvParamsBase& params, cudaStream_t stream) {
  if (params.width == 2) {
    causal_conv1d_fwd_launch<128, 2, input_t, weight_t>(params, stream);
  } else if (params.width == 3) {
    causal_conv1d_fwd_launch<128, 3, input_t, weight_t>(params, stream);
  } else if (params.width == 4) {
    causal_conv1d_fwd_launch<128, 4, input_t, weight_t>(params, stream);
  }
}

template <typename input_t, typename weight_t, int kBlockTokens>
__global__ void causal_conv1d_fwd_token_major_kernel(ConvParamsBase params) {
  const int seq_idx = blockIdx.x;
  const int token_offset = blockIdx.y * kBlockTokens;
  const int feature = blockIdx.z * blockDim.x + threadIdx.x;
  if (feature >= params.dim) {
    return;
  }

  const int32_t* query_start_loc =
      reinterpret_cast<const int32_t*>(params.query_start_loc_ptr);
  const int seq_start = query_start_loc[seq_idx];
  const int seq_len = query_start_loc[seq_idx + 1] - seq_start;
  if (token_offset >= seq_len) {
    return;
  }

  const int32_t* cache_indices =
      reinterpret_cast<const int32_t*>(params.cache_indices_ptr);
  const int cache_idx = cache_indices[seq_idx];
  if (cache_idx == params.pad_slot_id) {
    return;
  }
  const int32_t* read_cache_indices =
      params.read_cache_indices_ptr == nullptr
          ? cache_indices
          : reinterpret_cast<const int32_t*>(params.read_cache_indices_ptr);
  const int read_cache_idx = read_cache_indices[seq_idx];

  const bool* has_initial_state =
      reinterpret_cast<const bool*>(params.has_initial_state_ptr);
  const bool load_initial_state = has_initial_state[seq_idx];
  const input_t* x = reinterpret_cast<const input_t*>(params.x_ptr);
  input_t* out = reinterpret_cast<input_t*>(params.out_ptr);
  const weight_t* weight =
      reinterpret_cast<const weight_t*>(params.weight_ptr) +
      feature * params.weight_c_stride;
  input_t* conv_state = reinterpret_cast<input_t*>(params.conv_state_ptr) +
                        cache_idx * params.conv_state_batch_stride +
                        feature * params.conv_state_c_stride;
  const input_t* read_conv_state =
      reinterpret_cast<const input_t*>(params.conv_state_ptr) +
      (read_cache_idx == params.pad_slot_id ? cache_idx : read_cache_idx) *
          params.conv_state_batch_stride +
      feature * params.conv_state_c_stride;

  auto load_x = [&](int token_idx) {
    return static_cast<float>(x[(seq_start + token_idx) * params.x_l_stride +
                                feature * params.x_c_stride]);
  };

  float col0 = 0.0f;
  float col1 = 0.0f;
  float col2 = 0.0f;
  if (token_offset == 0) {
    input_t init1 = input_t(0.0f);
    input_t init2 = input_t(0.0f);
    if (load_initial_state) {
      if (params.prefix_x_ptr != nullptr) {
        const input_t* prefix_x =
            reinterpret_cast<const input_t*>(params.prefix_x_ptr) +
            static_cast<size_t>(seq_idx) * params.prefix_x_batch_stride;
        const input_t init0 = prefix_x[0 * params.prefix_x_l_stride +
                                       feature * params.prefix_x_c_stride];
        init1 = prefix_x[1 * params.prefix_x_l_stride +
                         feature * params.prefix_x_c_stride];
        init2 = prefix_x[2 * params.prefix_x_l_stride +
                         feature * params.prefix_x_c_stride];
        col0 = static_cast<float>(init0);
        col1 = static_cast<float>(init1);
        col2 = static_cast<float>(init2);
      } else {
        const input_t init0 = read_conv_state[0 * params.conv_state_l_stride];
        init1 = read_conv_state[1 * params.conv_state_l_stride];
        init2 = read_conv_state[2 * params.conv_state_l_stride];
        col0 = static_cast<float>(init0);
        col1 = static_cast<float>(init1);
        col2 = static_cast<float>(init2);
      }
    }

    if (seq_len >= 3) {
      conv_state[0 * params.conv_state_l_stride] =
          x[(seq_start + seq_len - 3) * params.x_l_stride +
            feature * params.x_c_stride];
      conv_state[1 * params.conv_state_l_stride] =
          x[(seq_start + seq_len - 2) * params.x_l_stride +
            feature * params.x_c_stride];
      conv_state[2 * params.conv_state_l_stride] =
          x[(seq_start + seq_len - 1) * params.x_l_stride +
            feature * params.x_c_stride];
    } else if (seq_len == 2) {
      conv_state[0 * params.conv_state_l_stride] =
          load_initial_state ? init2 : input_t(0.0f);
      conv_state[1 * params.conv_state_l_stride] =
          x[seq_start * params.x_l_stride + feature * params.x_c_stride];
      conv_state[2 * params.conv_state_l_stride] =
          x[(seq_start + 1) * params.x_l_stride + feature * params.x_c_stride];
    } else {
      conv_state[0 * params.conv_state_l_stride] =
          load_initial_state ? init1 : input_t(0.0f);
      conv_state[1 * params.conv_state_l_stride] =
          load_initial_state ? init2 : input_t(0.0f);
      conv_state[2 * params.conv_state_l_stride] =
          x[seq_start * params.x_l_stride + feature * params.x_c_stride];
    }
  } else {
    col0 = load_x(token_offset - 3);
    col1 = load_x(token_offset - 2);
    col2 = load_x(token_offset - 1);
  }

  const float w0 = static_cast<float>(weight[0 * params.weight_width_stride]);
  const float w1 = static_cast<float>(weight[1 * params.weight_width_stride]);
  const float w2 = static_cast<float>(weight[2 * params.weight_width_stride]);
  const float w3 = static_cast<float>(weight[3 * params.weight_width_stride]);
  const float bias = params.bias_ptr == nullptr
                         ? 0.0f
                         : static_cast<float>(reinterpret_cast<const weight_t*>(
                               params.bias_ptr)[feature]);
  const int segment_len = min(kBlockTokens, seq_len - token_offset);
#pragma unroll
  for (int token_i = 0; token_i < kBlockTokens; ++token_i) {
    if (token_i < segment_len) {
      const float current = load_x(token_offset + token_i);
      float value = bias + col0 * w0 + col1 * w1 + col2 * w2 + current * w3;
      col0 = col1;
      col1 = col2;
      col2 = current;
      if (params.silu_activation) {
        constexpr float kLog2e = 1.4426950408889634f;
        value = value / (1.0f + exp2f(-value * kLog2e));
      }
      out[(seq_start + token_offset + token_i) * params.out_l_stride +
          feature * params.out_c_stride] = input_t(value);
    }
  }
}

using Bf16Pack = uint16_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float unpack_bf16(uint16_t value) {
  return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// One lane owns four adjacent BF16 channels, so 32 lanes cover a full head.
// Keep the three previous time steps in BF16 packs and normalize each row
// immediately, using the same four-term sum as the standalone L2 kernel.
template <int32_t BlockTokens, bool SplitQkv>
__global__ void causal_conv1d_bf16_pack4_kernel(ConvParamsBase params,
                                               int32_t qk_channels,
                                               uint16_t* q_out,
                                               uint16_t* k_out,
                                               uint16_t* v_out) {
  const int32_t seq = blockIdx.x;
  const int32_t offset = blockIdx.y * BlockTokens;
  const int32_t ch = 4 * (blockIdx.z * blockDim.x + threadIdx.x);
  const auto* starts = static_cast<const int32_t*>(params.query_start_loc_ptr);
  const int32_t start = starts[seq];
  const int32_t len = starts[seq + 1] - start;
  const auto* slots = static_cast<const int32_t*>(params.cache_indices_ptr);
  const int32_t slot = slots[seq];
  if (ch >= params.dim || offset >= len || slot == params.pad_slot_id) {
    return;
  }
  const auto* x = static_cast<const uint16_t*>(params.x_ptr) +
                  static_cast<int64_t>(start) * params.x_l_stride + ch;
  auto load_row = [&](int32_t t) {
    return *reinterpret_cast<const Bf16Pack*>(x + static_cast<int64_t>(t) *
                                                      params.x_l_stride);
  };
  Bf16Pack h0{}, h1{}, h2{};
  if (offset == 0) {
    auto* state = static_cast<uint16_t*>(params.conv_state_ptr);
    const bool has_state =
        static_cast<const bool*>(params.has_initial_state_ptr)[seq];
    if (has_state) {
      const auto* read_slots =
          static_cast<const int32_t*>(params.read_cache_indices_ptr);
      const int32_t read_slot =
          read_slots == nullptr || read_slots[seq] == params.pad_slot_id
              ? slot
              : read_slots[seq];
      const bool use_prefix = params.prefix_x_ptr != nullptr;
      const auto* prefix =
          use_prefix
              ? static_cast<const uint16_t*>(params.prefix_x_ptr) +
                    static_cast<int64_t>(seq) * params.prefix_x_batch_stride
              : state + static_cast<int64_t>(read_slot) *
                            params.conv_state_batch_stride;
      const int64_t cs =
          use_prefix ? params.prefix_x_c_stride : params.conv_state_c_stride;
      const int64_t ts =
          use_prefix ? params.prefix_x_l_stride : params.conv_state_l_stride;
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        h0[c] = prefix[(ch + c) * cs];
        h1[c] = prefix[(ch + c) * cs + ts];
        h2[c] = prefix[(ch + c) * cs + 2 * ts];
      }
    }
    const Bf16Pack tail0 = len >= 3 ? load_row(len - 3) : (len == 2 ? h2 : h1);
    const Bf16Pack tail1 = len >= 2 ? load_row(len - 2) : h2;
    const Bf16Pack tail2 = load_row(len - 1);
    state += static_cast<int64_t>(slot) * params.conv_state_batch_stride;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      uint16_t* channel = state + (ch + c) * params.conv_state_c_stride;
      channel[0] = tail0[c];
      channel[params.conv_state_l_stride] = tail1[c];
      channel[2 * params.conv_state_l_stride] = tail2[c];
    }
  } else {
    h0 = load_row(offset - 3);
    h1 = load_row(offset - 2);
    h2 = load_row(offset - 1);
  }

  const auto* weight = static_cast<const uint16_t*>(params.weight_ptr);
  Bf16Pack taps[4];
  float bias[4];
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    taps[c] = reinterpret_cast<const Bf16Pack*>(weight)[ch + c];
    bias[c] =
        params.bias_ptr != nullptr
            ? unpack_bf16(static_cast<const uint16_t*>(params.bias_ptr)[ch + c])
            : 0.0f;
  }
  uint16_t* out;
  int64_t out_stride;
  if constexpr (SplitQkv) {
    const int32_t q_channels = qk_channels / 2;
    const int32_t v_channels = params.dim - qk_channels;
    const int64_t first_row = static_cast<int64_t>(start) + offset;
    if (ch < q_channels) {
      out = q_out + first_row * q_channels + ch;
      out_stride = q_channels;
    } else if (ch < qk_channels) {
      out = k_out + first_row * q_channels + (ch - q_channels);
      out_stride = q_channels;
    } else {
      out = v_out + first_row * v_channels + (ch - qk_channels);
      out_stride = v_channels;
    }
  } else {
    out_stride = params.out_l_stride;
    out = static_cast<uint16_t*>(params.out_ptr) +
          static_cast<int64_t>(start + offset) * out_stride + ch;
  }
#pragma unroll 1
  for (int32_t t = 0; t < min(BlockTokens, len - offset); ++t) {
    const Bf16Pack row = load_row(offset + t);
    Bf16Pack rounded;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      float value = bias[c] + unpack_bf16(h0[c]) * unpack_bf16(taps[c][0]) +
                    unpack_bf16(h1[c]) * unpack_bf16(taps[c][1]) +
                    unpack_bf16(h2[c]) * unpack_bf16(taps[c][2]) +
                    unpack_bf16(row[c]) * unpack_bf16(taps[c][3]);
      if (params.silu_activation) {
        constexpr float kLog2e = 1.4426950408889634f;
        value = value / (1.0f + exp2f(-value * kLog2e));
      }
      rounded[c] = static_cast<at::BFloat16>(value).x;
    }
    if (ch < qk_channels) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        const float v = unpack_bf16(rounded[c]);
        sum += v * v;
      }
#pragma unroll
      for (int32_t shift = 16; shift > 0; shift >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, shift, 32);
      }
      const float inv = rsqrtf(sum + 1e-6f);
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        rounded[c] = static_cast<at::BFloat16>(unpack_bf16(rounded[c]) * inv).x;
      }
    }
    *reinterpret_cast<Bf16Pack*>(out + static_cast<int64_t>(t) * out_stride) =
        rounded;
    h0 = h1;
    h1 = h2;
    h2 = row;
  }
}

template <typename input_t, typename weight_t>
void causal_conv1d_fwd_token_major_cuda(ConvParamsBase& params,
                                        cudaStream_t stream) {
  constexpr int kBlockTokens = 8;
  constexpr int kThreads = 256;
  const dim3 grid(params.batch,
                  (params.seqlen + kBlockTokens - 1) / kBlockTokens,
                  (params.dim + kThreads - 1) / kThreads);
  causal_conv1d_fwd_token_major_kernel<input_t, weight_t, kBlockTokens>
      <<<grid, kThreads, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template void causal_conv1d_fwd_cuda<float, float>(ConvParamsBase& params,
                                                   cudaStream_t stream);
template void causal_conv1d_fwd_cuda<at::Half, at::Half>(ConvParamsBase& params,
                                                         cudaStream_t stream);
template void causal_conv1d_fwd_cuda<at::BFloat16, at::BFloat16>(
    ConvParamsBase& params,
    cudaStream_t stream);

}  // namespace

void causal_conv1d_fwd(const at::Tensor& x,
                       const at::Tensor& weight,
                       at::Tensor& out,
                       const std::optional<at::Tensor>& bias_,
                       const std::optional<at::Tensor>& conv_states,
                       const std::optional<at::Tensor>& query_start_loc,
                       const std::optional<at::Tensor>& cache_indices,
                       const std::optional<at::Tensor>& has_initial_state,
                       bool silu_activation,
                       int64_t pad_slot_id,
                       const std::optional<at::Tensor>& read_cache_indices) {
  auto input_type = x.scalar_type();
  auto weight_type = weight.scalar_type();
  TORCH_CHECK(input_type == at::ScalarType::Float ||
              input_type == at::ScalarType::Half ||
              input_type == at::ScalarType::BFloat16);
  TORCH_CHECK(weight_type == at::ScalarType::Float ||
              weight_type == at::ScalarType::Half ||
              weight_type == at::ScalarType::BFloat16);

  TORCH_CHECK(is_accel_device_tensor(x), "x must be a device tensor");
  TORCH_CHECK(is_accel_device_tensor(weight), "weight must be a device tensor");

  const bool varlen = query_start_loc.has_value() ? true : false;
  const auto sizes = x.sizes();
  const int batch_size =
      varlen ? query_start_loc.value().sizes()[0] - 1 : sizes[0];
  const int dim = varlen ? sizes[0] : sizes[1];
  const int seqlen = varlen ? sizes[1] : sizes[2];
  const int width = weight.size(-1);
  if (varlen) {
    CHECK_SHAPE(x, dim, seqlen);
  } else {
    CHECK_SHAPE(x, batch_size, dim, seqlen);
  }
  CHECK_SHAPE(weight, dim, width);

  if (bias_.has_value()) {
    auto bias = bias_.value();
    TORCH_CHECK(bias.scalar_type() == weight_type);
    TORCH_CHECK(is_accel_device_tensor(bias), "bias must be a device tensor");
    TORCH_CHECK(bias.stride(-1) == 1);
    CHECK_SHAPE(bias, dim);
  }

  if (has_initial_state.has_value()) {
    auto has_initial_state_ = has_initial_state.value();
    TORCH_CHECK(has_initial_state_.scalar_type() == at::ScalarType::Bool);
    TORCH_CHECK(is_accel_device_tensor(has_initial_state_),
                "has_initial_state must be a device tensor");
    CHECK_SHAPE(has_initial_state_, batch_size);
  }

  if (query_start_loc.has_value()) {
    auto query_start_loc_ = query_start_loc.value();
    TORCH_CHECK(query_start_loc_.scalar_type() == at::ScalarType::Int);
    TORCH_CHECK(is_accel_device_tensor(query_start_loc_),
                "query_start_loc must be a device tensor");
  }

  if (cache_indices.has_value()) {
    auto cache_indices_ = cache_indices.value();
    TORCH_CHECK(cache_indices_.scalar_type() == at::ScalarType::Int);
    TORCH_CHECK(is_accel_device_tensor(cache_indices_),
                "cache_indices must be a device tensor");
    CHECK_SHAPE(cache_indices_, batch_size);
  }
  if (read_cache_indices.has_value() && read_cache_indices->defined()) {
    auto read_cache_indices_ = read_cache_indices.value();
    CHECK(read_cache_indices_.scalar_type() == at::ScalarType::Int);
    CHECK(is_accel_device_tensor(read_cache_indices_))
        << "read_cache_indices must be a device tensor";
    CHECK_SHAPE(read_cache_indices_, batch_size);
  }

  ConvParamsBase params;
  set_conv_params_fwd(params,
                      batch_size,
                      dim,
                      seqlen,
                      width,
                      x,
                      weight,
                      out,
                      bias_,
                      silu_activation,
                      pad_slot_id,
                      query_start_loc,
                      cache_indices,
                      has_initial_state,
                      read_cache_indices);

  if (conv_states.has_value()) {
    auto conv_states_ = conv_states.value();
    TORCH_CHECK(conv_states_.scalar_type() == input_type);
    TORCH_CHECK(is_accel_device_tensor(conv_states_),
                "conv_states must be a device tensor");
    params.conv_state_ptr = conv_states_.data_ptr();
    params.conv_state_batch_stride = conv_states_.stride(0);
    params.conv_state_c_stride = conv_states_.stride(-2);
    params.conv_state_l_stride = conv_states_.stride(-1);
  } else {
    params.conv_state_ptr = nullptr;
  }

  at::cuda::CUDAGuard device_guard{(char)x.get_device()};
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  DISPATCH_WTYPE_ITYPE_FLOAT_AND_HALF_AND_BF16(
      x.scalar_type(), "causal_conv1d_fwd", [&] {
        causal_conv1d_fwd_cuda<input_t, weight_t>(params, stream);
      });
}

bool causal_conv1d_fwd_token_major(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& out,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& conv_states,
    const at::Tensor& query_start_loc,
    const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    const std::optional<at::Tensor>& prefix_x,
    const std::optional<at::Tensor>& read_cache_indices,
    int32_t qk_channels,
    GdnPrefillQkv* split_qkv) {
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == 4);
  TORCH_CHECK(weight.size(0) == x.size(1));
  TORCH_CHECK(query_start_loc.scalar_type() == at::ScalarType::Int);
  TORCH_CHECK(cache_indices.scalar_type() == at::ScalarType::Int);
  TORCH_CHECK(has_initial_state.scalar_type() == at::ScalarType::Bool);
  if (read_cache_indices.has_value() && read_cache_indices->defined()) {
    CHECK(read_cache_indices->scalar_type() == at::ScalarType::Int);
    CHECK(read_cache_indices->sizes() == cache_indices.sizes());
    CHECK(is_accel_device_tensor(*read_cache_indices))
        << "read_cache_indices must be a device tensor";
  }

  ConvParamsBase params;
  memset(&params, 0, sizeof(params));
  params.batch = query_start_loc.size(0) - 1;
  params.dim = x.size(1);
  params.seqlen = x.size(0);
  params.width = 4;
  params.pad_slot_id = pad_slot_id;
  params.silu_activation = silu_activation;
  params.x_ptr = x.data_ptr();
  params.weight_ptr = weight.data_ptr();
  params.bias_ptr = bias.has_value() ? bias.value().data_ptr() : nullptr;
  params.query_start_loc_ptr = query_start_loc.data_ptr();
  params.cache_indices_ptr = cache_indices.data_ptr();
  params.read_cache_indices_ptr =
      read_cache_indices.has_value() && read_cache_indices->defined()
          ? read_cache_indices->data_ptr()
          : params.cache_indices_ptr;
  params.has_initial_state_ptr = has_initial_state.data_ptr();
  params.x_c_stride = x.stride(1);
  params.x_l_stride = x.stride(0);
  params.weight_c_stride = weight.stride(0);
  params.weight_width_stride = weight.stride(1);
  params.conv_state_ptr = conv_states.data_ptr();
  params.conv_state_batch_stride = conv_states.stride(0);
  params.conv_state_c_stride = conv_states.stride(-2);
  params.conv_state_l_stride = conv_states.stride(-1);
  if (prefix_x.has_value() && prefix_x->defined()) {
    CHECK(prefix_x->scalar_type() == x.scalar_type())
        << "prefix_x dtype must match x";
    CHECK(is_accel_device_tensor(*prefix_x))
        << "prefix_x must be a device tensor";
    if (prefix_x->dim() == 2) {
      CHECK(params.batch == 1)
          << "2D prefix_x is only supported for single-sequence prefill";
      CHECK(prefix_x->size(0) == 3 && prefix_x->size(1) == x.size(1))
          << "2D prefix_x must have shape [3, dim]";
      params.prefix_x_batch_stride = 0;
      params.prefix_x_l_stride = prefix_x->stride(0);
      params.prefix_x_c_stride = prefix_x->stride(1);
    } else {
      CHECK(prefix_x->dim() == 3 && prefix_x->size(0) == params.batch &&
            prefix_x->size(1) == 3 && prefix_x->size(2) == x.size(1))
          << "3D prefix_x must have shape [batch, 3, dim]";
      params.prefix_x_batch_stride = prefix_x->stride(0);
      params.prefix_x_l_stride = prefix_x->stride(1);
      params.prefix_x_c_stride = prefix_x->stride(2);
    }
    params.prefix_x_ptr = prefix_x->data_ptr();
  }

  at::cuda::CUDAGuard device_guard{static_cast<char>(x.get_device())};
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  constexpr uintptr_t kPackAlignment = alignof(Bf16Pack);
  const bool use_pack4 =
      qk_channels > 0 && qk_channels <= x.size(1) && qk_channels % 128 == 0 &&
      x.size(1) % 4 == 0 && x.stride(0) % 4 == 0 &&
      x.scalar_type() == at::kBFloat16 &&
      weight.scalar_type() == at::kBFloat16 &&
      (!bias.has_value() || bias->scalar_type() == at::kBFloat16) &&
      weight.stride(0) == 4 && weight.stride(1) == 1 &&
      reinterpret_cast<uintptr_t>(params.x_ptr) % kPackAlignment == 0 &&
      reinterpret_cast<uintptr_t>(params.weight_ptr) % kPackAlignment == 0;
  const bool write_split = use_pack4 && split_qkv != nullptr &&
                           qk_channels % 256 == 0 && qk_channels < x.size(1);
  if (!write_split) {
    if (!out.defined()) {
      out = at::empty(x.sizes(), x.options());
    }
    TORCH_CHECK(out.sizes() == x.sizes() && out.is_contiguous());
    params.out_ptr = out.data_ptr();
    params.out_c_stride = out.stride(1);
    params.out_l_stride = out.stride(0);
  }
  if (use_pack4 &&
      (write_split ||
       reinterpret_cast<uintptr_t>(params.out_ptr) % kPackAlignment == 0)) {
    constexpr int32_t kPackThreads = 128;
    constexpr int32_t kPackTokens = 8;
    const dim3 grid(params.batch,
                    (params.seqlen + kPackTokens - 1) / kPackTokens,
                    (params.dim + 4 * kPackThreads - 1) / (4 * kPackThreads));
    if (write_split) {
      const int64_t rows = x.size(0);
      const int64_t q_channels = qk_channels / 2;
      split_qkv->q = at::empty({rows, q_channels}, x.options());
      split_qkv->k = at::empty({rows, q_channels}, x.options());
      split_qkv->v = at::empty({rows, x.size(1) - qk_channels}, x.options());
      causal_conv1d_bf16_pack4_kernel<kPackTokens, true>
          <<<grid, kPackThreads, 0, stream>>>(
              params,
              qk_channels,
              static_cast<uint16_t*>(split_qkv->q.data_ptr()),
              static_cast<uint16_t*>(split_qkv->k.data_ptr()),
              static_cast<uint16_t*>(split_qkv->v.data_ptr()));
    } else {
      causal_conv1d_bf16_pack4_kernel<kPackTokens, false>
          <<<grid, kPackThreads, 0, stream>>>(
              params, qk_channels, nullptr, nullptr, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
  DISPATCH_WTYPE_ITYPE_FLOAT_AND_HALF_AND_BF16(
      x.scalar_type(), "causal_conv1d_fwd_token_major", [&] {
        causal_conv1d_fwd_token_major_cuda<input_t, weight_t>(params, stream);
      });
  return false;
}

}  // namespace musa
}  // namespace kernel
}  // namespace xllm
