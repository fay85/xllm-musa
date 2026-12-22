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

static int w9t_ob_bf16_run(const void* A,
                           const void* W,
                           void* out,
                           int M,
                           int N,
                           int K,
                           void* stream_v) {
  if (M <= 0 || M > 128 || (N % 128) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  if (M <= 16)
    launch_dense<16, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 32)
    launch_dense<32, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 64)
    launch_dense<64, 128, 3, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 96)
    launch_dense<32, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else
    launch_dense<64, 64, 4, false>(A, W, out, M, N, K, 1, s);
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

void dsv41_bf16_sqmma_ob(ffi::TensorView a,
                         ffi::TensorView w,
                         ffi::TensorView out) {
  check_matrix(a, w, out, 128);
  ffi::MUSADeviceGuard guard(a.device().device_id);
  auto stream = get_stream(a.device());
  int rc = w9t_ob_bf16_run(a.data_ptr(),
                           w.data_ptr(),
                           out.data_ptr(),
                           static_cast<int>(a.size(0)),
                           static_cast<int>(w.size(0)),
                           static_cast<int>(a.size(1)),
                           reinterpret_cast<void*>(stream));
  TVM_FFI_ICHECK(rc == 0) << "ob launch failed: " << rc;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv41_bf16_sqmma_ob, dsv41_bf16_sqmma_ob);
