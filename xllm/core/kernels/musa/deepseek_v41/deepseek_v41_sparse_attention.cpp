/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_sparse_attention.h"

#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>

#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm::kernel::musa {
namespace {

int64_t tensor_byte_span(const torch::Tensor& tensor) {
  if (tensor.numel() == 0) {
    return 0;
  }
  int64_t element_span = 1;
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    element_span += (tensor.size(dim) - 1) * tensor.stride(dim);
  }
  return element_span * static_cast<int64_t>(tensor.element_size());
}

torch::Tensor run_mate_sparse_attention(const torch::Tensor& query,
                                        const torch::Tensor& kv,
                                        const torch::Tensor& indices,
                                        const torch::Tensor& sink,
                                        double scale,
                                        const std::string& library_path,
                                        bool prepared) {
  CHECK(query.defined() && kv.defined() && indices.defined() && sink.defined());
  CHECK(query.device().type() == torch::kPrivateUse1);
  for (const torch::Tensor& value : {kv, indices, sink}) {
    CHECK_EQ(value.device(), query.device());
  }
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  CHECK_EQ(kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(sink.scalar_type(), torch::kFloat32);
  CHECK(indices.scalar_type() == torch::kInt32 ||
        indices.scalar_type() == torch::kInt64);
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(kv.dim(), 2);
  CHECK_EQ(indices.dim(), 2);
  CHECK_EQ(sink.dim(), 1);
  const int64_t heads = query.size(1);
  CHECK(heads == 8 || heads == 64);
  CHECK_EQ(query.size(2), 512);
  CHECK_EQ(kv.size(1), 512);
  CHECK_EQ(sink.size(0), heads);
  CHECK_EQ(indices.size(0), query.size(0));
  CHECK_GT(kv.size(0), 0);
  CHECK_LE(kv.size(0), std::numeric_limits<int32_t>::max());
  CHECK_GT(indices.size(1), 0);
  CHECK_LE(indices.size(1), 4096);
  CHECK_LE(query.size(0), 512);
  CHECK(std::isfinite(scale) && scale > 0.0);
  CHECK(!library_path.empty());
  torch::DeviceGuard guard(query.device());
  torch::Tensor output = torch::empty(query.sizes(), query.options());
  if (query.size(0) == 0) {
    return output;
  }
  torch::Tensor picks = indices;
  if (prepared) {
    CHECK_EQ(indices.scalar_type(), torch::kInt32);
    CHECK(indices.is_contiguous());
    CHECK_EQ(indices.size(1) % 64, 0);
  } else {
    // MATE consumes -1 entries, which never read padding NaNs.
    const torch::Tensor valid =
        indices.ge(0).logical_and(indices.lt(kv.size(0)));
    picks = torch::where(valid, indices, -1).to(torch::kInt32);
    const int64_t padding = (64 - indices.size(1) % 64) % 64;
    if (padding != 0) {
      picks = torch::cat(
          {picks, torch::full({query.size(0), padding}, -1, picks.options())},
          -1);
    }
  }
  const torch::Tensor q = query.contiguous();
  const torch::Tensor keys = kv.contiguous().unsqueeze(1);
  picks = picks.contiguous().unsqueeze(1);
  const torch::Tensor bias = sink.contiguous();
  // XLLM_DSV41_MATE_WS_CACHE: reuse write-only max_logits/lse buffers per (device, stream)
  static const bool kMateWsCache = []() {
    const char* v = std::getenv("XLLM_DSV41_MATE_WS_CACHE");
    return v != nullptr && v[0] == '1';
  }();
  torch::Tensor max_logits;
  torch::Tensor lse;
  const int64_t ws_rows = query.size(0);
  if (kMateWsCache) {
    struct MateWsSlot {
      int64_t cap = 0;
      torch::Tensor max_logits;
      torch::Tensor lse;
    };
    static thread_local std::unordered_map<uint64_t, MateWsSlot> ws_cache;
    const auto stream_ptr = reinterpret_cast<uintptr_t>(
        c10::musa::getCurrentMUSAStream(query.device().index()).stream());
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(query.device().index())) << 48) ^
        static_cast<uint64_t>(stream_ptr);
    auto& slot = ws_cache[key];
    const int64_t need = ws_rows * heads;
    if (slot.cap < need || !slot.max_logits.defined()) {
      const int64_t alloc = std::max(need, int64_t{65536});
      slot.max_logits = torch::empty({alloc}, query.options().dtype(torch::kFloat32));
      slot.lse = torch::empty({alloc}, query.options().dtype(torch::kFloat32));
      slot.cap = alloc;
    }
    max_logits = slot.max_logits.narrow(0, 0, need).view({ws_rows, heads});
    lse = slot.lse.narrow(0, 0, need).view({ws_rows, heads});
  } else {
    max_logits = torch::empty(
        {ws_rows, heads}, query.options().dtype(torch::kFloat32));
    lse = torch::empty_like(max_logits);
  }
  const ffi::Function run = get_function_from_file(library_path, "main");
  // The kernel uses exp2 internally. The sink remains the original logit;
  // its log2 conversion is inside the donor kernel, as in its Python API.
  constexpr double kLog2E = 1.44269504;
  TvmffiStreamGuard stream_guard(query.device());
  run(to_ffi_tensor(q),
      to_ffi_tensor(keys),
      to_ffi_tensor(picks),
      to_ffi_tensor(output),
      to_ffi_tensor(max_logits),
      to_ffi_tensor(lse),
      to_ffi_tensor(bias),
      scale * kLog2E,
      /*persistent_blocks=*/int64_t{0},
      /*kv_span_bytes=*/tensor_byte_span(keys));
  return output;
}

}  // namespace

torch::Tensor deepseek_v41_mate_sparse_attention(
    const torch::Tensor& query,
    const torch::Tensor& kv,
    const torch::Tensor& indices,
    const torch::Tensor& sink,
    double scale,
    const std::string& library_path) {
  return run_mate_sparse_attention(query,
                                   kv,
                                   indices,
                                   sink,
                                   scale,
                                   library_path,
                                   /*prepared=*/false);
}

torch::Tensor deepseek_v41_mate_sparse_attention_prepared(
    const torch::Tensor& query,
    const torch::Tensor& kv,
    const torch::Tensor& indices,
    const torch::Tensor& sink,
    double scale,
    const std::string& library_path) {
  return run_mate_sparse_attention(query,
                                   kv,
                                   indices,
                                   sink,
                                   scale,
                                   library_path,
                                   /*prepared=*/true);
}

}  // namespace xllm::kernel::musa
