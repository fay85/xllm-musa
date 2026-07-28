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

#include "cuda_ops_api.h"

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kHcPreDecodeThreads = 256;
constexpr int32_t kHcRsqrtThreads = 256;
constexpr int64_t kDeepseekV4HcMult = 4;
constexpr int64_t kDeepseekV4MixHc = 24;
constexpr int64_t kMateHcPrenormSplits = 32;
constexpr char kMateHcPrefillPrenormUri[] =
    "mate_jit_tf32_hc_prenorm_64x32x32_3stages";
constexpr char kMateHcPrefillFuseUri[] = "mhc_pre_big_fuse_ops";

bool env_flag_enabled(const char* name, bool default_value = false) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return default_value;
  }
  const std::string normalized(value);
  return normalized != "0" && normalized != "false" &&
         normalized != "FALSE";
}

std::string mate_hc_prenorm_uri() {
  const char* value = std::getenv("XLLM_DSV4_MUSA_MATE_HC_PRE_URI");
  return value == nullptr || value[0] == '\0' ? "mhc_prenorm_ops"
                                               : std::string(value);
}

std::string mate_hc_prenorm_func() {
  const char* value = std::getenv("XLLM_DSV4_MUSA_MATE_HC_PRE_FUNC");
  return value == nullptr || value[0] == '\0' ? "tf32_hc_prenorm_gemm"
                                               : std::string(value);
}

ffi::Optional<ffi::Function> try_get_mate_hc_prenorm(std::string* reason) {
  if (!env_flag_enabled("XLLM_DSV4_MUSA_MATE_HC_PRE")) {
    *reason = "XLLM_DSV4_MUSA_MATE_HC_PRE is disabled";
    return ffi::Optional<ffi::Function>();
  }
  const char* root = std::getenv("FLASHINFER_OPS_PATH");
  if (root == nullptr || root[0] == '\0') {
    *reason = "FLASHINFER_OPS_PATH is not set";
    return ffi::Optional<ffi::Function>();
  }
  const std::string uri = mate_hc_prenorm_uri();
  const std::string so_path = path_to_uri_so_lib(uri);
  std::ifstream so_file(so_path);
  if (!so_file.good()) {
    *reason = "Mate HC prenorm module is missing: " + so_path;
    return ffi::Optional<ffi::Function>();
  }
  try {
    auto function = get_module(uri)->GetFunction(mate_hc_prenorm_func());
    if (!function.defined()) {
      *reason = "Mate HC prenorm function is not exported by " + so_path;
    }
    return function;
  } catch (const std::exception& error) {
    *reason = "failed to load Mate HC prenorm: " + std::string(error.what());
    return ffi::Optional<ffi::Function>();
  }
}

ffi::Optional<ffi::Function> try_get_mate_hc_prefill_function(
    const char* uri,
    const char* function_name,
    std::string* reason) {
  if (!env_flag_enabled("XLLM_DSV4_MUSA_MATE_HC_PRE")) {
    *reason = "XLLM_DSV4_MUSA_MATE_HC_PRE is disabled";
    return ffi::Optional<ffi::Function>();
  }
  const char* root = std::getenv("FLASHINFER_OPS_PATH");
  if (root == nullptr || root[0] == '\0') {
    *reason = "FLASHINFER_OPS_PATH is not set";
    return ffi::Optional<ffi::Function>();
  }
  const std::string so_path = path_to_uri_so_lib(uri);
  std::ifstream so_file(so_path);
  if (!so_file.good()) {
    *reason = "Mate HC prefill module is missing: " + so_path;
    return ffi::Optional<ffi::Function>();
  }
  try {
    auto function = get_module(uri)->GetFunction(function_name);
    if (!function.defined()) {
      *reason = "Mate HC prefill function is not exported by " + so_path;
    }
    return function;
  } catch (const std::exception& error) {
    *reason = "failed to load Mate HC prefill module: " +
              std::string(error.what());
    return ffi::Optional<ffi::Function>();
  }
}

void log_mate_hc_fallback_once(const std::string& reason) {
  static std::once_flag once;
  std::call_once(once, [&]() {
    LOG(WARNING) << "[DSV4_MUSA_MATE_HC_PRE] falling back to xLLM HC kernel: "
                 << reason;
  });
}

struct MateHcWorkspace {
  torch::Tensor gemm_partials;
  torch::Tensor sqr_sum_partials;
};

MateHcWorkspace& get_mate_hc_workspace(const torch::Tensor& x,
                                       int64_t tokens,
                                       int64_t mix_hc) {
  // The Mate AOT validates exact output shapes.  Keep one workspace per
  // (device, token count), rather than a capacity-sized buffer whose stale
  // larger shape makes the following T=1 decode fall back and synchronize.
  static thread_local std::unordered_map<int64_t, MateHcWorkspace> workspaces;
  const int32_t device_index = x.device().index();
  const int64_t workspace_key =
      (static_cast<int64_t>(device_index) << 32) ^ tokens;
  auto& workspace = workspaces[workspace_key];
  const auto options = x.options().dtype(torch::kFloat32);
  if (!workspace.gemm_partials.defined() ||
      workspace.gemm_partials.size(1) != tokens ||
      workspace.gemm_partials.size(2) != mix_hc) {
    workspace.gemm_partials = torch::empty(
        {kMateHcPrenormSplits, tokens, mix_hc}, options);
    workspace.sqr_sum_partials =
        torch::empty({kMateHcPrenormSplits, tokens}, options);
  }
  return workspace;
}

__device__ __forceinline__ float stable_sigmoid(float value) {
  if (value >= 0.0f) {
    return 1.0f / (1.0f + expf(-value));
  }
  const float exp_value = expf(value);
  return exp_value / (1.0f + exp_value);
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kHcPreDecodeThreads)
    dsv4_hc_pre_decode_kernel(const scalar_t* __restrict__ x,
                              const float* __restrict__ hc_fn,
                              const float* __restrict__ hc_scale,
                              const float* __restrict__ hc_base,
                              scalar_t* __restrict__ output,
                              float* __restrict__ post,
                              float* __restrict__ comb,
                              const scalar_t* __restrict__ norm_weight,
                              int64_t hc_mult,
                              int64_t dim,
                              int64_t mix_hc,
                              int64_t sinkhorn_iters,
                              float norm_eps,
                              float hc_eps) {
  extern __shared__ float shared[];
  const int32_t tid = threadIdx.x;
  const int64_t token = blockIdx.x;
  const int64_t block_threads = blockDim.x;
  const int64_t x_size = hc_mult * dim;
  const int64_t x_offset = token * x_size;
  float* reduction = shared;
  float* mixes = reduction + (mix_hc + 1) * block_threads;
  float* pre = mixes + mix_hc;
  float* post_shared = pre + hc_mult;
  float* comb_shared = post_shared + hc_mult;
  float* norm_reduction = comb_shared + hc_mult * hc_mult;

  float norm_sum = 0.0f;
  float dot[kDeepseekV4MixHc] = {};
  for (int64_t index = tid; index < x_size; index += block_threads) {
    const float value = convert_to_float(x[x_offset + index]);
    norm_sum += value * value;
    for (int64_t row = 0; row < mix_hc; ++row) {
      dot[row] += value * hc_fn[row * x_size + index];
    }
  }
  for (int64_t row = 0; row < mix_hc; ++row) {
    reduction[row * block_threads + tid] = dot[row];
  }
  reduction[mix_hc * block_threads + tid] = norm_sum;
  __syncthreads();

  for (int32_t stride = block_threads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int64_t row = 0; row <= mix_hc; ++row) {
        reduction[row * block_threads + tid] +=
            reduction[row * block_threads + tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float rsqrt = rsqrtf(reduction[mix_hc * block_threads] /
                                   static_cast<float>(x_size) +
                               norm_eps);
    for (int64_t row = 0; row < mix_hc; ++row) {
      mixes[row] = reduction[row * block_threads] * rsqrt;
    }
    for (int64_t row = 0; row < hc_mult; ++row) {
      pre[row] = stable_sigmoid(mixes[row] * hc_scale[0] + hc_base[row]) +
                 hc_eps;
      post_shared[row] =
          2.0f * stable_sigmoid(mixes[hc_mult + row] * hc_scale[1] +
                                hc_base[hc_mult + row]);
    }

    const int64_t comb_offset = 2 * hc_mult;
    for (int64_t row = 0; row < hc_mult; ++row) {
      float max_value = -CUDART_INF_F;
      for (int64_t col = 0; col < hc_mult; ++col) {
        max_value = fmaxf(
            max_value,
            mixes[comb_offset + row * hc_mult + col] * hc_scale[2] +
                hc_base[comb_offset + row * hc_mult + col]);
      }
      float denom = 0.0f;
      for (int64_t col = 0; col < hc_mult; ++col) {
        const float value =
            mixes[comb_offset + row * hc_mult + col] * hc_scale[2] +
            hc_base[comb_offset + row * hc_mult + col];
        const float exp_value = expf(value - max_value);
        comb_shared[row * hc_mult + col] = exp_value;
        denom += exp_value;
      }
      for (int64_t col = 0; col < hc_mult; ++col) {
        comb_shared[row * hc_mult + col] =
            comb_shared[row * hc_mult + col] / denom + hc_eps;
      }
    }
    for (int64_t col = 0; col < hc_mult; ++col) {
      float denom = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        denom += comb_shared[row * hc_mult + col];
      }
      denom += hc_eps;
      for (int64_t row = 0; row < hc_mult; ++row) {
        comb_shared[row * hc_mult + col] /= denom;
      }
    }
    for (int64_t iter = 1; iter < sinkhorn_iters; ++iter) {
      for (int64_t row = 0; row < hc_mult; ++row) {
        float denom = 0.0f;
        for (int64_t col = 0; col < hc_mult; ++col) {
          denom += comb_shared[row * hc_mult + col];
        }
        denom += hc_eps;
        for (int64_t col = 0; col < hc_mult; ++col) {
          comb_shared[row * hc_mult + col] /= denom;
        }
      }
      for (int64_t col = 0; col < hc_mult; ++col) {
        float denom = 0.0f;
        for (int64_t row = 0; row < hc_mult; ++row) {
          denom += comb_shared[row * hc_mult + col];
        }
        denom += hc_eps;
        for (int64_t row = 0; row < hc_mult; ++row) {
          comb_shared[row * hc_mult + col] /= denom;
        }
      }
    }
  }
  __syncthreads();

  if (norm_weight == nullptr) {
    for (int64_t hidden = tid; hidden < dim; hidden += block_threads) {
      float value = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        value += convert_to_float(x[x_offset + row * dim + hidden]) * pre[row];
      }
      output[token * dim + hidden] = static_cast<scalar_t>(value);
    }
  } else {
    float norm_sum = 0.0f;
    for (int64_t hidden = tid; hidden < dim; hidden += block_threads) {
      float value = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        value += convert_to_float(x[x_offset + row * dim + hidden]) * pre[row];
      }
      // RMSNorm consumes the BF16/FP16 HC output, so quantize the intermediate
      // exactly once before accumulating the norm and applying the weight.
      const scalar_t quantized = static_cast<scalar_t>(value);
      norm_sum += convert_to_float(quantized) * convert_to_float(quantized);
    }
    norm_reduction[tid] = norm_sum;
    __syncthreads();
    for (int32_t stride = block_threads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        norm_reduction[tid] += norm_reduction[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      norm_reduction[0] = rsqrtf(norm_reduction[0] /
                                     static_cast<float>(dim) +
                                 norm_eps);
    }
    __syncthreads();
    const float inv_rms = norm_reduction[0];
    for (int64_t hidden = tid; hidden < dim; hidden += block_threads) {
      float value = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        value += convert_to_float(x[x_offset + row * dim + hidden]) * pre[row];
      }
      const scalar_t quantized = static_cast<scalar_t>(value * inv_rms);
      output[token * dim + hidden] = static_cast<scalar_t>(
          convert_to_float(quantized) *
          convert_to_float(norm_weight[hidden]));
    }
  }
  if (tid < hc_mult) {
    post[token * hc_mult + tid] = post_shared[tid];
  }
  if (tid < hc_mult * hc_mult) {
    comb[token * hc_mult * hc_mult + tid] = comb_shared[tid];
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kHcPreDecodeThreads)
    dsv4_hc_pre_finish_kernel(
        const scalar_t* __restrict__ x,
        const float* __restrict__ gemm_partials,
        const float* __restrict__ sqr_sum_partials,
        const float* __restrict__ hc_scale,
        const float* __restrict__ hc_base,
        scalar_t* __restrict__ output,
        float* __restrict__ post,
        float* __restrict__ comb,
        const scalar_t* __restrict__ norm_weight,
        int64_t dim,
        int64_t sinkhorn_iters,
        float norm_eps,
        float hc_eps) {
  __shared__ float shared[kDeepseekV4MixHc + kDeepseekV4HcMult +
                          kDeepseekV4HcMult +
                          kDeepseekV4HcMult * kDeepseekV4HcMult +
                          kHcPreDecodeThreads + 1];
  const int32_t tid = threadIdx.x;
  const int64_t token = blockIdx.x;
  const int64_t x_size = kDeepseekV4HcMult * dim;
  const int64_t x_offset = token * x_size;
  float* mixes = shared;
  float* pre = mixes + kDeepseekV4MixHc;
  float* post_shared = pre + kDeepseekV4HcMult;
  float* comb_shared = post_shared + kDeepseekV4HcMult;
  float* norm_reduction =
      comb_shared + kDeepseekV4HcMult * kDeepseekV4HcMult;
  float* input_inv_rms = norm_reduction + kHcPreDecodeThreads;

  if (tid < kDeepseekV4MixHc) {
    float value = 0.0f;
#pragma unroll
    for (int64_t split = 0; split < kMateHcPrenormSplits; ++split) {
      value += gemm_partials[(split * gridDim.x + token) *
                                 kDeepseekV4MixHc +
                             tid];
    }
    mixes[tid] = value;
  }
  if (tid == 0) {
    float sqr_sum = 0.0f;
#pragma unroll
    for (int64_t split = 0; split < kMateHcPrenormSplits; ++split) {
      sqr_sum += sqr_sum_partials[split * gridDim.x + token];
    }
    input_inv_rms[0] =
        rsqrtf(sqr_sum / static_cast<float>(x_size) + norm_eps);
  }
  __syncthreads();

  if (tid < kDeepseekV4MixHc) {
    mixes[tid] *= input_inv_rms[0];
  }
  __syncthreads();

  if (tid == 0) {
    for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
      pre[row] = stable_sigmoid(mixes[row] * hc_scale[0] + hc_base[row]) +
                 hc_eps;
      post_shared[row] =
          2.0f * stable_sigmoid(
                     mixes[kDeepseekV4HcMult + row] * hc_scale[1] +
                     hc_base[kDeepseekV4HcMult + row]);
    }

    const int64_t comb_offset = 2 * kDeepseekV4HcMult;
    for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
      float max_value = -CUDART_INF_F;
      for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
        max_value = fmaxf(
            max_value,
            mixes[comb_offset + row * kDeepseekV4HcMult + col] *
                    hc_scale[2] +
                hc_base[comb_offset + row * kDeepseekV4HcMult + col]);
      }
      float denom = 0.0f;
      for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
        const float value =
            mixes[comb_offset + row * kDeepseekV4HcMult + col] * hc_scale[2] +
            hc_base[comb_offset + row * kDeepseekV4HcMult + col];
        const float exp_value = expf(value - max_value);
        comb_shared[row * kDeepseekV4HcMult + col] = exp_value;
        denom += exp_value;
      }
      for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
        comb_shared[row * kDeepseekV4HcMult + col] =
            comb_shared[row * kDeepseekV4HcMult + col] / denom + hc_eps;
      }
    }
    for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
      float denom = 0.0f;
      for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
        denom += comb_shared[row * kDeepseekV4HcMult + col];
      }
      denom += hc_eps;
      for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
        comb_shared[row * kDeepseekV4HcMult + col] /= denom;
      }
    }
    for (int64_t iter = 1; iter < sinkhorn_iters; ++iter) {
      for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
        float denom = 0.0f;
        for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
          denom += comb_shared[row * kDeepseekV4HcMult + col];
        }
        denom += hc_eps;
        for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
          comb_shared[row * kDeepseekV4HcMult + col] /= denom;
        }
      }
      for (int64_t col = 0; col < kDeepseekV4HcMult; ++col) {
        float denom = 0.0f;
        for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
          denom += comb_shared[row * kDeepseekV4HcMult + col];
        }
        denom += hc_eps;
        for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
          comb_shared[row * kDeepseekV4HcMult + col] /= denom;
        }
      }
    }
  }
  __syncthreads();

  float output_norm_sum = 0.0f;
  for (int64_t hidden = tid; hidden < dim; hidden += blockDim.x) {
    float value = 0.0f;
    for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
      value += convert_to_float(x[x_offset + row * dim + hidden]) * pre[row];
    }
    if (norm_weight == nullptr) {
      output[token * dim + hidden] = static_cast<scalar_t>(value);
    } else {
      const scalar_t quantized = static_cast<scalar_t>(value);
      const float quantized_float = convert_to_float(quantized);
      output_norm_sum += quantized_float * quantized_float;
    }
  }

  if (norm_weight != nullptr) {
    norm_reduction[tid] = output_norm_sum;
    __syncthreads();
    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        norm_reduction[tid] += norm_reduction[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      norm_reduction[0] = rsqrtf(
          norm_reduction[0] / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float inv_rms = norm_reduction[0];
    for (int64_t hidden = tid; hidden < dim; hidden += blockDim.x) {
      float value = 0.0f;
      for (int64_t row = 0; row < kDeepseekV4HcMult; ++row) {
        value += convert_to_float(x[x_offset + row * dim + hidden]) * pre[row];
      }
      const scalar_t quantized = static_cast<scalar_t>(value * inv_rms);
      output[token * dim + hidden] = static_cast<scalar_t>(
          convert_to_float(quantized) *
          convert_to_float(norm_weight[hidden]));
    }
  }

  if (tid < kDeepseekV4HcMult) {
    post[token * kDeepseekV4HcMult + tid] = post_shared[tid];
  }
  if (tid < kDeepseekV4HcMult * kDeepseekV4HcMult) {
    comb[token * kDeepseekV4HcMult * kDeepseekV4HcMult + tid] =
        comb_shared[tid];
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kHcRsqrtThreads)
    dsv4_hc_rsqrt_kernel(const scalar_t* __restrict__ x,
                         float* __restrict__ output,
                         int64_t row_size,
                         float eps) {
  __shared__ float reduction[kHcRsqrtThreads];
  const int64_t row = blockIdx.x;
  float sum = 0.0f;
  for (int64_t col = threadIdx.x; col < row_size; col += blockDim.x) {
    const float value = convert_to_float(x[row * row_size + col]);
    sum += value * value;
  }
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[row] =
        rsqrtf(reduction[0] / static_cast<float>(row_size) + eps);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_decode(const torch::Tensor& x,
                          const torch::Tensor& hc_fn,
                          const torch::Tensor& hc_scale,
                          const torch::Tensor& hc_base,
                          int64_t hc_mult,
                          int64_t hc_sinkhorn_iters,
                          double norm_eps,
                          double hc_eps,
                          const std::optional<torch::Tensor>& norm_weight,
                          const std::optional<torch::Tensor>& prefill_hc_fn) {
  CHECK(x.defined() && hc_fn.defined() && hc_scale.defined() &&
        hc_base.defined());
  CHECK(x.is_contiguous() && hc_fn.is_contiguous() && hc_scale.is_contiguous() &&
        hc_base.is_contiguous());
  CHECK_EQ(x.dim(), 3);
  CHECK_EQ(x.size(-2), hc_mult);
  CHECK_EQ(hc_fn.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_base.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_fn.device(), x.device());
  CHECK_EQ(hc_scale.device(), x.device());
  CHECK_EQ(hc_base.device(), x.device());
  CHECK_EQ(hc_mult, kDeepseekV4HcMult);
  CHECK_GE(hc_sinkhorn_iters, 1);
  const int64_t dim = x.size(-1);
  const int64_t tokens = x.numel() / (hc_mult * dim);
  CHECK_GT(tokens, 0);
  const int64_t mix_hc = (2 + hc_mult) * hc_mult;
  CHECK_EQ(mix_hc, kDeepseekV4MixHc);
  CHECK_EQ(hc_fn.sizes(), torch::IntArrayRef({mix_hc, hc_mult * dim}));
  CHECK_EQ(hc_scale.numel(), 3);
  CHECK_EQ(hc_base.numel(), mix_hc);
  if (norm_weight.has_value()) {
    CHECK(norm_weight->defined() && norm_weight->is_contiguous());
    CHECK_EQ(norm_weight->scalar_type(), x.scalar_type());
    CHECK_EQ(norm_weight->device(), x.device());
    CHECK_EQ(norm_weight->numel(), dim);
  }

  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < x.dim() - 2; ++i) {
    output_shape.push_back(x.size(i));
  }
  output_shape.push_back(dim);
  std::vector<int64_t> post_shape;
  for (int64_t i = 0; i < x.dim() - 2; ++i) {
    post_shape.push_back(x.size(i));
  }
  post_shape.push_back(hc_mult);
  auto comb_shape = post_shape;
  comb_shape.push_back(hc_mult);
  auto output_flat = torch::empty({tokens, dim}, x.options());
  auto post_flat = torch::empty({tokens, hc_mult}, hc_scale.options());
  auto comb_flat =
      torch::empty({tokens, hc_mult, hc_mult}, hc_scale.options());
  const auto stream = c10::cuda::getCurrentCUDAStream();

  // Prefill uses a persistent BF16 projection for the Torch fallback.  Mate's
  // split-K and big-fuse kernels intentionally consume the original FP32
  // projection, so keep this path separate and leave the existing decode
  // AOT/fused kernel untouched.  Missing or incompatible modules simply fall
  // through to the xLLM correctness-first kernel below.
  if (tokens > 1 && x.scalar_type() == torch::kBFloat16 &&
      prefill_hc_fn.has_value() && prefill_hc_fn->defined()) {
    std::string prenorm_reason;
    std::string fuse_reason;
    auto prenorm = try_get_mate_hc_prefill_function(
        kMateHcPrefillPrenormUri, "tf32_hc_prenorm_gemm", &prenorm_reason);
    auto fuse = try_get_mate_hc_prefill_function(
        kMateHcPrefillFuseUri, "mhc_pre_big_fuse_kernel", &fuse_reason);
    if (prenorm.defined() && fuse.defined()) {
      try {
        auto& workspace =
            get_mate_hc_workspace(x, tokens, mix_hc);
        auto x_flat = x.reshape({tokens, hc_mult * dim});
        auto residual_flat = x.reshape({tokens, hc_mult, dim});
        bind_musa_tvmffi_current_stream(x.device());
        prenorm.value()(to_ffi_tensor(x_flat),
                        to_ffi_tensor(*prefill_hc_fn),
                        to_ffi_tensor(workspace.gemm_partials),
                        to_ffi_tensor(workspace.sqr_sum_partials),
                        kMateHcPrenormSplits);
        fuse.value()(to_ffi_tensor(workspace.gemm_partials),
                     to_ffi_tensor(workspace.sqr_sum_partials),
                     to_ffi_tensor(hc_scale),
                     to_ffi_tensor(hc_base),
                     to_ffi_tensor(residual_flat),
                     to_ffi_tensor(post_flat),
                     to_ffi_tensor(comb_flat),
                     to_ffi_tensor(output_flat));
        static std::once_flag success_once;
        std::call_once(success_once, []() {
          LOG(INFO) << "[DSV4_MUSA_MATE_HC_PREFILL] enabled: Mate split-K "
                       "TF32 prenorm + TileLang big-fuse";
        });
        return {output_flat.reshape(output_shape),
                post_flat.reshape(post_shape),
                comb_flat.reshape(comb_shape)};
      } catch (const c10::Error& error) {
        sync_current_musa_stream(x.device());
        log_mate_hc_fallback_once(error.what_without_backtrace());
      } catch (const std::exception& error) {
        sync_current_musa_stream(x.device());
        log_mate_hc_fallback_once(error.what());
      }
    } else {
      log_mate_hc_fallback_once(prenorm.defined() ? fuse_reason
                                                   : prenorm_reason);
    }
  }

  if (tokens == 1 && x.scalar_type() == torch::kBFloat16 &&
      env_flag_enabled("XLLM_DSV4_MUSA_MATE_HC_PRE")) {
    std::string reason;
    auto function = try_get_mate_hc_prenorm(&reason);
    if (function.defined()) {
      try {
        auto& workspace = get_mate_hc_workspace(x, tokens, mix_hc);
        auto x_flat = x.reshape({tokens, hc_mult * dim});
#if defined(XLLM_TORCH_MUSA)
        // Keep the prenorm AOT and the fused HC finish on the same Torch MUSA
        // stream.  The current-stream binder deliberately accepts the null
        // handle used by MUSA's valid default stream, so no pooled-stream
        // event handoff is needed for every decoder layer.
        bind_musa_tvmffi_current_stream(x.device());
        try {
          function.value()(to_ffi_tensor(x_flat),
                           to_ffi_tensor(hc_fn),
                           to_ffi_tensor(workspace.gemm_partials),
                           to_ffi_tensor(workspace.sqr_sum_partials),
                           kMateHcPrenormSplits);
        } catch (...) {
          sync_current_musa_stream(x.device());
          throw;
        }
#else
        bind_tvmffi_stream_to_current_torch_stream(x.device());
        function.value()(to_ffi_tensor(x_flat),
                         to_ffi_tensor(hc_fn),
                         to_ffi_tensor(workspace.gemm_partials),
                         to_ffi_tensor(workspace.sqr_sum_partials),
                         kMateHcPrenormSplits);
#endif
        AT_DISPATCH_FLOATING_TYPES_AND2(
            torch::kHalf,
            torch::kBFloat16,
            x.scalar_type(),
            "dsv4_mate_hc_pre_finish",
            [&] {
              dsv4_hc_pre_finish_kernel<scalar_t><<<
                  static_cast<unsigned int>(tokens),
                  kHcPreDecodeThreads,
                  0,
                  stream>>>(x.data_ptr<scalar_t>(),
                            workspace.gemm_partials.data_ptr<float>(),
                            workspace.sqr_sum_partials.data_ptr<float>(),
                            hc_scale.data_ptr<float>(),
                            hc_base.data_ptr<float>(),
                            output_flat.data_ptr<scalar_t>(),
                            post_flat.data_ptr<float>(),
                            comb_flat.data_ptr<float>(),
                            norm_weight.has_value()
                                ? norm_weight->data_ptr<scalar_t>()
                                : nullptr,
                            dim,
                            hc_sinkhorn_iters,
                            static_cast<float>(norm_eps),
                            static_cast<float>(hc_eps));
            });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        static std::once_flag success_once;
        std::call_once(success_once, []() {
          LOG(INFO) << "[DSV4_MUSA_MATE_HC_PRE] enabled: Mate/Mutlass TF32 "
                       "prenorm + xLLM fused HC finish";
        });
        return {output_flat.reshape(output_shape),
                post_flat.reshape(post_shape),
                comb_flat.reshape(comb_shape)};
      } catch (const c10::Error& error) {
#if defined(XLLM_TORCH_MUSA)
        sync_current_musa_stream(x.device());
#endif
        log_mate_hc_fallback_once(error.what_without_backtrace());
      } catch (const std::exception& error) {
#if defined(XLLM_TORCH_MUSA)
        sync_current_musa_stream(x.device());
#endif
        log_mate_hc_fallback_once(error.what());
      }
    } else {
      log_mate_hc_fallback_once(reason);
    }
  }

  const size_t shared_bytes =
      (static_cast<size_t>(mix_hc) + 1) * kHcPreDecodeThreads * sizeof(float) +
      (static_cast<size_t>(mix_hc) + 2 * hc_mult + hc_mult * hc_mult) *
          sizeof(float) +
      (norm_weight.has_value() ?
           static_cast<size_t>(kHcPreDecodeThreads) * sizeof(float) :
           static_cast<size_t>(0));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      x.scalar_type(),
      "dsv4_hc_pre_decode",
      [&] {
        dsv4_hc_pre_decode_kernel<scalar_t><<<
            static_cast<unsigned int>(tokens),
            kHcPreDecodeThreads,
            shared_bytes,
            stream>>>(x.data_ptr<scalar_t>(),
                      hc_fn.data_ptr<float>(),
                      hc_scale.data_ptr<float>(),
                      hc_base.data_ptr<float>(),
                      output_flat.data_ptr<scalar_t>(),
                      post_flat.data_ptr<float>(),
                      comb_flat.data_ptr<float>(),
                      norm_weight.has_value()
                          ? norm_weight->data_ptr<scalar_t>()
                          : nullptr,
                      hc_mult,
                      dim,
                      mix_hc,
                      hc_sinkhorn_iters,
                      static_cast<float>(norm_eps),
                      static_cast<float>(hc_eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output_flat.reshape(output_shape),
          post_flat.reshape(post_shape),
          comb_flat.reshape(comb_shape)};
}

torch::Tensor deepseek_v4_hc_rsqrt(const torch::Tensor& x, double eps) {
  CHECK(x.defined() && x.is_contiguous());
  CHECK_EQ(x.dim(), 2);
  CHECK_GT(x.size(0), 0);
  CHECK_GT(x.size(1), 0);
  auto output = torch::empty({x.size(0), 1}, x.options().dtype(torch::kFloat32));
  const auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      x.scalar_type(),
      "dsv4_hc_rsqrt",
      [&] {
        dsv4_hc_rsqrt_kernel<scalar_t><<<
            static_cast<unsigned int>(x.size(0)),
            kHcRsqrtThreads,
            0,
            stream>>>(x.data_ptr<scalar_t>(),
                      output.data_ptr<float>(),
                      x.size(1),
                      static_cast<float>(eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace xllm::kernel::cuda
