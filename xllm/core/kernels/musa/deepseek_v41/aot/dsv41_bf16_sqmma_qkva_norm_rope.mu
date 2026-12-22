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

#include "dsv41_bf16_sqmma_dense.hpp"

using namespace xllm::dsv41::detail;

template <typename PosT>
__global__ void __launch_bounds__(256)
    w9t_reduce_rmsnorm_split2_rope_key_kernel(
        const float* __restrict__ part,
        const mutlass::bfloat16_t* __restrict__ w_q,
        const mutlass::bfloat16_t* __restrict__ w_kv,
        const PosT* __restrict__ positions,
        const float* __restrict__ table,
        mutlass::bfloat16_t* __restrict__ out_q,
        mutlass::bfloat16_t* __restrict__ out_kv,
        int M,
        int q_dim,
        int kv_dim,
        int rotary,
        int table_rows,
        int split_k,
        float eps) {
  __shared__ float warp_sums[8];
  __shared__ float vals_smem[1280];
  __shared__ float kv_rot[128];

  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int total_dim = q_dim + kv_dim;
  const int dim = (branch == 0) ? q_dim : kv_dim;
  const int col_off = (branch == 0) ? 0 : q_dim;
  const int64_t plane_stride = static_cast<int64_t>(M) * total_dim;
  const int64_t row_off = static_cast<int64_t>(row) * total_dim + col_off;
  const mutlass::bfloat16_t* w = (branch == 0) ? w_q : w_kv;
  mutlass::bfloat16_t* dst =
      (branch == 0) ? (out_q + static_cast<int64_t>(row) * q_dim)
                    : (out_kv + static_cast<int64_t>(row) * kv_dim);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float sq = 0.0f;
  for (int c = tid; c < dim; c += 256) {
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k)
      s += part[static_cast<int64_t>(k) * plane_stride + row_off + c];
    const float v = float(mutlass::bfloat16_t(s));
    vals_smem[c] = v;
    sq += v * v;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d, 32);
    if (lane == 0) warp_sums[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];

  if (branch == 0) {
    for (int c = tid; c < dim; c += 256)
      dst[c] = mutlass::bfloat16_t(vals_smem[c] * inv * float(w[c]));
    return;
  }
  const int start = dim - rotary;
  for (int c = tid; c < dim; c += 256) {
    const mutlass::bfloat16_t nbf =
        mutlass::bfloat16_t(vals_smem[c] * inv * float(w[c]));
    if (c < start)
      dst[c] = nbf;
    else
      kv_rot[c - start] = float(nbf);
  }
  __syncthreads();
  const int half_r = rotary >> 1;
  if (tid < half_r) {
    int64_t pos = static_cast<int64_t>(positions[row]);
    if (pos < 0) pos = 0;
    if (pos >= table_rows) pos = table_rows - 1;
    const float* rt = table + pos * rotary;
    const float x = kv_rot[tid * 2];
    const float y = kv_rot[tid * 2 + 1];
    const float cs = rt[tid];
    const float sn = rt[half_r + tid];
    dst[start + tid * 2] = mutlass::bfloat16_t(x * cs - y * sn);
    dst[start + tid * 2 + 1] = mutlass::bfloat16_t(y * cs + x * sn);
  }
}

static int w9t_qkva_norm_rope_bf16_run(const void* X,
                                       const void* W_qkva,
                                       const void* w_q,
                                       const void* w_kv,
                                       const void* pos,
                                       int pos_is_i32,
                                       const float* rope,
                                       void* out_q,
                                       void* out_kv,
                                       void* part,
                                       int M,
                                       int q_dim,
                                       int kv_dim,
                                       int K,
                                       int rotary,
                                       int table_rows,
                                       float eps,
                                       void* stream_v) {
  const int N = q_dim + kv_dim;
  if (M <= 0 || M > 128 || q_dim > 1280 || kv_dim > 1280 || (N % 64) != 0 ||
      (K % 64) != 0)
    return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  const int sk = (M <= 64) ? 2 : 1;
  if (M <= 16)
    launch_dense<16, 64, 5, true>(X, W_qkva, part, M, N, K, sk, s);
  else if (M <= 32)
    launch_dense<32, 64, 5, true>(X, W_qkva, part, M, N, K, sk, s);
  else
    launch_dense<64, 64, 4, true>(X, W_qkva, part, M, N, K, sk, s);

  dim3 g(static_cast<uint32_t>(M), 2u);
  if (pos_is_i32) {
    w9t_reduce_rmsnorm_split2_rope_key_kernel<int32_t>
        <<<g, 256, 0, s>>>(reinterpret_cast<const float*>(part),
                           reinterpret_cast<const mutlass::bfloat16_t*>(w_q),
                           reinterpret_cast<const mutlass::bfloat16_t*>(w_kv),
                           reinterpret_cast<const int32_t*>(pos),
                           rope,
                           reinterpret_cast<mutlass::bfloat16_t*>(out_q),
                           reinterpret_cast<mutlass::bfloat16_t*>(out_kv),
                           M,
                           q_dim,
                           kv_dim,
                           rotary,
                           table_rows,
                           sk,
                           eps);
  } else {
    w9t_reduce_rmsnorm_split2_rope_key_kernel<int64_t>
        <<<g, 256, 0, s>>>(reinterpret_cast<const float*>(part),
                           reinterpret_cast<const mutlass::bfloat16_t*>(w_q),
                           reinterpret_cast<const mutlass::bfloat16_t*>(w_kv),
                           reinterpret_cast<const int64_t*>(pos),
                           rope,
                           reinterpret_cast<mutlass::bfloat16_t*>(out_q),
                           reinterpret_cast<mutlass::bfloat16_t*>(out_kv),
                           M,
                           q_dim,
                           kv_dim,
                           rotary,
                           table_rows,
                           sk,
                           eps);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

void dsv41_bf16_sqmma_qkva_norm_rope(ffi::TensorView x,
                                     ffi::TensorView w_qkva,
                                     ffi::TensorView w_q,
                                     ffi::TensorView w_kv,
                                     ffi::TensorView pos,
                                     ffi::TensorView rope,
                                     ffi::TensorView out_q,
                                     ffi::TensorView out_kv,
                                     ffi::TensorView part,
                                     int64_t q_dim,
                                     double eps) {
  CHECK_MUSA(x);
  CHECK_DIM(2, x);
  CHECK_DIM(2, w_qkva);
  CHECK_DIM(2, rope);
  check_tensor(x, x, kDLBfloat, 16);
  check_tensor(w_qkva, x, kDLBfloat, 16);
  check_tensor(w_q, x, kDLBfloat, 16);
  check_tensor(w_kv, x, kDLBfloat, 16);
  check_tensor(out_q, x, kDLBfloat, 16);
  check_tensor(out_kv, x, kDLBfloat, 16);
  check_tensor(part, x, kDLFloat, 32);
  check_tensor(rope, x, kDLFloat, 32);
  check_integer(pos, x);
  int64_t m = x.size(0), k = x.size(1), n = w_qkva.size(0), kv = n - q_dim,
          rotary = rope.size(1), rows = rope.size(0);
  TVM_FFI_ICHECK(m > 0 && m <= 128 && k > 0 && k <= INT32_MAX && k % 64 == 0 &&
                 w_qkva.size(1) == k);
  TVM_FFI_ICHECK(q_dim > 0 && q_dim <= 1280 && kv > 0 && kv <= 1280 &&
                 n % 64 == 0);
  TVM_FFI_ICHECK(rotary >= 0 && rotary <= 64 && rotary <= kv &&
                 rotary % 2 == 0 && rows > 0 && rows <= INT32_MAX);
  TVM_FFI_ICHECK(w_q.numel() >= q_dim && w_kv.numel() >= kv &&
                 pos.numel() >= m);
  TVM_FFI_ICHECK(out_q.numel() >= m * q_dim && out_kv.numel() >= m * kv &&
                 part.numel() >= (m <= 64 ? 2 : 1) * m * n);
  ffi::MUSADeviceGuard guard(x.device().device_id);
  auto stream = get_stream(x.device());
  int rc =
      w9t_qkva_norm_rope_bf16_run(x.data_ptr(),
                                  w_qkva.data_ptr(),
                                  w_q.data_ptr(),
                                  w_kv.data_ptr(),
                                  pos.data_ptr(),
                                  pos.dtype().bits == 32,
                                  static_cast<const float*>(rope.data_ptr()),
                                  out_q.data_ptr(),
                                  out_kv.data_ptr(),
                                  part.data_ptr(),
                                  static_cast<int>(m),
                                  static_cast<int>(q_dim),
                                  static_cast<int>(kv),
                                  static_cast<int>(k),
                                  static_cast<int>(rotary),
                                  static_cast<int>(rows),
                                  static_cast<float>(eps),
                                  reinterpret_cast<void*>(stream));
  TVM_FFI_ICHECK(rc == 0) << "qkva launch failed: " << rc;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv41_bf16_sqmma_qkva_norm_rope,
                              dsv41_bf16_sqmma_qkva_norm_rope);
