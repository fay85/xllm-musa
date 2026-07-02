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

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>

#include "cuda_ops_api.h"
#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kDecodeAttentionBlockSize = 256;

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_dense_decode_scores_kernel(const scalar_t* __restrict__ q,
                                    const scalar_t* __restrict__ kv,
                                    const scalar_t* __restrict__ compressed_kv,
                                    float* __restrict__ scores,
                                    int64_t num_heads,
                                    int64_t head_dim,
                                    int64_t kv_len,
                                    int64_t compressed_kv_len,
                                    float softmax_scale) {
  const int64_t head = blockIdx.x;
  const int64_t token = blockIdx.y;
  const int64_t total_len = kv_len + compressed_kv_len;
  if (head >= num_heads || token >= total_len) {
    return;
  }

  const scalar_t* row =
      token < kv_len ? kv + token * head_dim
                     : compressed_kv + (token - kv_len) * head_dim;
  const scalar_t* q_row = q + head * head_dim;

  float sum = 0.0f;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    sum += convert_to_float(q_row[dim]) * convert_to_float(row[dim]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[head * total_len + token] = shared[0] * softmax_scale;
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_dense_decode_context_kernel(const float* __restrict__ scores,
                                     const scalar_t* __restrict__ kv,
                                     const scalar_t* __restrict__ compressed_kv,
                                     const float* __restrict__ attn_sink,
                                     scalar_t* __restrict__ output,
                                     int64_t num_heads,
                                     int64_t head_dim,
                                     int64_t kv_len,
                                     int64_t compressed_kv_len,
                                     bool has_attn_sink) {
  const int64_t head = blockIdx.x;
  const int64_t total_len = kv_len + compressed_kv_len;
  if (head >= num_heads || total_len <= 0) {
    return;
  }

  const float* head_scores = scores + head * total_len;

  float local_max = -INFINITY;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_max = fmaxf(local_max, head_scores[token]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = fmaxf(shared[threadIdx.x],
                                  shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = shared[0];

  float local_denom = 0.0f;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_denom += expf(head_scores[token] - max_score);
  }
  shared[threadIdx.x] = local_denom;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float denom = shared[0];
  if (has_attn_sink) {
    denom += expf(attn_sink[head] - max_score);
  }
  denom = fmaxf(denom, 1.0e-20f);

  scalar_t* out_head = output + head * head_dim;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < total_len; ++token) {
      const scalar_t* row =
          token < kv_len ? kv + token * head_dim
                         : compressed_kv + (token - kv_len) * head_dim;
      const float prob = expf(head_scores[token] - max_score) / denom;
      acc += prob * convert_to_float(row[dim]);
    }
    out_head[dim] = static_cast<scalar_t>(acc);
  }
}

}  // namespace

torch::Tensor deepseek_v4_dense_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output) {
  CHECK(q.defined() && kv.defined())
      << "deepseek_v4_dense_attention_decode expects q and kv.";
  CHECK_EQ(q.dim(), 3) << "q must be [1, num_heads, head_dim].";
  CHECK_EQ(q.size(0), 1) << "q must contain exactly one decode token.";
  CHECK_EQ(kv.dim(), 2) << "kv must be [kv_len, head_dim].";
  CHECK_EQ(q.size(2), kv.size(1)) << "q/kv head_dim mismatch.";
  CHECK_EQ(q.scalar_type(), kv.scalar_type()) << "q/kv dtype mismatch.";
  CHECK(q.is_contiguous()) << "q must be contiguous.";
  CHECK(kv.is_contiguous()) << "kv must be contiguous.";

  const bool has_compressed =
      compressed_kv.defined() && compressed_kv.numel() > 0;
  if (has_compressed) {
    CHECK_EQ(compressed_kv.dim(), 2)
        << "compressed_kv must be [compressed_kv_len, head_dim].";
    CHECK_EQ(compressed_kv.size(1), q.size(2))
        << "compressed_kv head_dim mismatch.";
    CHECK_EQ(compressed_kv.scalar_type(), q.scalar_type())
        << "compressed_kv dtype mismatch.";
    CHECK(compressed_kv.is_contiguous()) << "compressed_kv must be contiguous.";
  }

  const bool has_sink = attn_sink.defined() && attn_sink.numel() > 0;
  if (has_sink) {
    CHECK_EQ(attn_sink.dim(), 1) << "attn_sink must be [num_heads].";
    CHECK_EQ(attn_sink.size(0), q.size(1)) << "attn_sink num_heads mismatch.";
    CHECK_EQ(attn_sink.scalar_type(), torch::kFloat32)
        << "attn_sink must be float32.";
    CHECK(attn_sink.is_contiguous()) << "attn_sink must be contiguous.";
  }

  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_len = kv.size(0);
  const int64_t compressed_kv_len = has_compressed ? compressed_kv.size(0) : 0;
  const int64_t total_len = kv_len + compressed_kv_len;

  torch::Tensor out =
      output.has_value() ? output.value() : torch::empty_like(q);
  CHECK(out.defined());
  CHECK(out.sizes() == q.sizes()) << "output must have shape " << q.sizes();
  CHECK_EQ(out.scalar_type(), q.scalar_type()) << "output dtype mismatch.";
  CHECK(out.is_contiguous()) << "output must be contiguous.";

  if (total_len <= 0) {
    out.zero_();
    return out;
  }

  auto scores = torch::empty({num_heads, total_len},
                             torch::TensorOptions()
                                 .dtype(torch::kFloat32)
                                 .device(q.device()));
  const dim3 score_grid(num_heads, total_len);
  const dim3 block(kDecodeAttentionBlockSize);
  DISPATCH_FLOATING_TYPES(q.scalar_type(),
                          "dsv4_dense_decode_scores_kernel",
                          [&] {
                            dsv4_dense_decode_scores_kernel<scalar_t>
                                <<<score_grid,
                                   block,
                                   0,
                                   c10::cuda::getCurrentCUDAStream()>>>(
                                    q.data_ptr<scalar_t>(),
                                    kv.data_ptr<scalar_t>(),
                                    has_compressed
                                        ? compressed_kv.data_ptr<scalar_t>()
                                        : nullptr,
                                    scores.data_ptr<float>(),
                                    num_heads,
                                    head_dim,
                                    kv_len,
                                    compressed_kv_len,
                                    static_cast<float>(softmax_scale));
                          });

  const dim3 context_grid(num_heads);
  DISPATCH_FLOATING_TYPES(q.scalar_type(),
                          "dsv4_dense_decode_context_kernel",
                          [&] {
                            dsv4_dense_decode_context_kernel<scalar_t>
                                <<<context_grid,
                                   block,
                                   0,
                                   c10::cuda::getCurrentCUDAStream()>>>(
                                    scores.data_ptr<float>(),
                                    kv.data_ptr<scalar_t>(),
                                    has_compressed
                                        ? compressed_kv.data_ptr<scalar_t>()
                                        : nullptr,
                                    has_sink ? attn_sink.data_ptr<float>()
                                             : nullptr,
                                    out.data_ptr<scalar_t>(),
                                    num_heads,
                                    head_dim,
                                    kv_len,
                                    compressed_kv_len,
                                    has_sink);
                          });

  return out;
}

}  // namespace xllm::kernel::cuda
