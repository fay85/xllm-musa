/* Copyright 2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <tvm/ffi/container/tuple.h>

#include <fstream>
#include <string>

#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

torch::Tensor deepseek_v4_gate_bf16_fp32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output,
    const std::string& uri) {
  if (!input.defined() || !weight.defined() || input.dim() != 2 ||
      weight.dim() != 2 || input.scalar_type() != torch::kBFloat16 ||
      weight.scalar_type() != torch::kBFloat16 ||
      input.size(1) != weight.size(1) || input.device() != weight.device()) {
    return torch::Tensor();
  }

  const int64_t m = input.size(0);
  const int64_t n = weight.size(0);
  const int64_t k = input.size(1);
  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
    if (out.dim() != 2 || out.size(0) != m || out.size(1) != n ||
        out.scalar_type() != torch::kFloat32 ||
        out.device() != input.device()) {
      return torch::Tensor();
    }
  } else {
    out = torch::empty({m, n}, input.options().dtype(torch::kFloat32));
  }
  if (m == 0 || n == 0 || k == 0) {
    return out;
  }

  // Avoid get_function's fatal missing-symbol diagnostic for installations
  // that only carry the generic FlashInfer bundle. Missing Mate artifacts are
  // a normal fallback condition for the model layer.
  const std::string so_path = dsv41_ops_path(uri);
  if (!std::ifstream(so_path).good()) {
    LOG_FIRST_N(WARNING, 1)
        << "[DSV4_MUSA_GATE] Mate BF16->FP32 GEMM unavailable: " << so_path;
    return torch::Tensor();
  }

  // Pre-check symbol availability before mutating execution state. Missing
  // MATE symbols are a normal capability fallback; runtime invoke failures
  // must propagate without silent fallback.
  const tvm::ffi::Optional<tvm::ffi::Function> run_opt = [&]() {
    if (uri == "gemm_ops") {
      static const tvm::ffi::Optional<tvm::ffi::Function> default_run = [] {
        return dsv41_module("gemm_ops")->GetFunction("bmm");
      }();
      return default_run;
    }
    return dsv41_module(uri)->GetFunction("bmm");
  }();
  if (!run_opt.defined()) {
    LOG_FIRST_N(WARNING, 1)
        << "[DSV4_MUSA_GATE] " << uri << " does not export MATE 0.2.7 bmm";
    return torch::Tensor();
  }
  const tvm::ffi::Function run = run_opt.value();

  auto input_contig = input.contiguous();
  auto weight_contig = weight.contiguous();
  auto out_contig = out.contiguous();
  auto input_batched = input_contig.unsqueeze(0);
  auto weight_batched = weight_contig.unsqueeze(0);
  auto output_batched = out_contig.unsqueeze(0);

  // On the default Torch stream, TVM FFI dispatches to a pooled stream.
  // Order both input production and the immediate top-k consumer.
  TvmffiStreamGuard stream_guard(input.device());
  try {
    run(to_ffi_tensor(input_batched),
        to_ffi_tensor(weight_batched),
        to_ffi_tensor(output_batched),
        to_ffi_optional_tensor(std::nullopt),
        to_ffi_optional_tensor(std::nullopt),
        to_ffi_optional_tensor(std::nullopt),
        tvm::ffi::Tuple<int64_t, int64_t>(-1, -1),
        tvm::ffi::Tuple<int64_t, int64_t>(-1, -1),
        /*trans_a=*/false,
        /*trans_b=*/true,
        /*fixed_scale_layout=*/false);
  } catch (...) {
    sync_current_stream(input.device());
    throw;
  }

  if (!out.is_contiguous()) {
    out.copy_(out_contig);
  }
  LOG_FIRST_N(INFO, 1) << "[DSV4_MUSA_GATE] Mate 0.2.7 bmm active: M=" << m
                       << " N=" << n << " K=" << k << " output=fp32";
  return out;
}

}  // namespace xllm::kernel::musa
