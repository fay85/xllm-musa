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

__global__ void w9t_reduce_sk_bf16_vec4(const float* __restrict__ part,
                                        mutlass::bfloat16_t* __restrict__ out,
                                        int total,
                                        int split_k) {
  const int v4 = total >> 2;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < v4) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* p4 = reinterpret_cast<const float4*>(part);
    for (int k = 0; k < split_k; ++k) {
      const float4 v = __ldg(p4 + static_cast<int64_t>(k) * v4 + idx);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    mutlass::bfloat16_t* dst = out + (idx << 2);
    dst[0] = mutlass::bfloat16_t(acc.x);
    dst[1] = mutlass::bfloat16_t(acc.y);
    dst[2] = mutlass::bfloat16_t(acc.z);
    dst[3] = mutlass::bfloat16_t(acc.w);
  }
}

static int w9t_woa_bf16_run(const void* A,
                            const void* W,
                            void* out,
                            void* part,
                            int M,
                            int N,
                            int K,
                            void* stream_v) {
  if (M <= 0 || M > 128 || (N % 64) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  const int sk = (M <= 32) ? 4 : ((M <= 96) ? 2 : 1);
  if (sk == 1) {
    launch_dense<64, 64, 4, false>(A, W, out, M, N, K, 1, s);
  } else {
    if (M <= 16)
      launch_dense<16, 64, 5, true>(A, W, part, M, N, K, sk, s);
    else if (M <= 32)
      launch_dense<32, 64, 5, true>(A, W, part, M, N, K, sk, s);
    else
      launch_dense<64, 64, 4, true>(A, W, part, M, N, K, sk, s);
    const int v4 = (M * N) >> 2;
    w9t_reduce_sk_bf16_vec4<<<(v4 + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const float*>(part),
        reinterpret_cast<mutlass::bfloat16_t*>(out),
        M * N,
        sk);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

void dsv41_bf16_sqmma_woa(ffi::TensorView a,
                          ffi::TensorView w,
                          ffi::TensorView out,
                          ffi::Optional<ffi::TensorView> part) {
  check_matrix(a, w, out, 64);
  int64_t m = a.size(0), n = w.size(0), k = a.size(1);
  int64_t sk = m <= 32 ? 4 : (m <= 96 ? 2 : 1);
  TVM_FFI_ICHECK(sk == 1 || part.has_value());
  if (part.has_value()) {
    check_tensor(part.value(), a, kDLFloat, 32);
    TVM_FFI_ICHECK(part.value().numel() >= sk * m * n);
  }
  ffi::MUSADeviceGuard guard(a.device().device_id);
  auto stream = get_stream(a.device());
  int rc =
      w9t_woa_bf16_run(a.data_ptr(),
                       w.data_ptr(),
                       out.data_ptr(),
                       part.has_value() ? part.value().data_ptr() : nullptr,
                       static_cast<int>(m),
                       static_cast<int>(n),
                       static_cast<int>(k),
                       reinterpret_cast<void*>(stream));
  TVM_FFI_ICHECK(rc == 0) << "woa launch failed: " << rc;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv41_bf16_sqmma_woa, dsv41_bf16_sqmma_woa);
