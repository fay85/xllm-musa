/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/sparse_attention.h"

#include <glog/logging.h>
#include <torch/utils.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "core/kernels/musa/musa_tvmffi_stream.h"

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
  CHECK_LE(query.size(0), 65536);
  CHECK(std::isfinite(scale) && scale > 0.0);
  CHECK(!library_path.empty());
  torch::DeviceGuard guard(query.device());
  const int64_t total_q = query.size(0);
  torch::Tensor output = torch::empty(query.sizes(), query.options());
  if (total_q == 0) {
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
          {picks, torch::full({total_q, padding}, -1, picks.options())}, -1);
    }
  }
  const torch::Tensor q = query.contiguous();
  const torch::Tensor keys = kv.contiguous().unsqueeze(1);
  picks = picks.contiguous().unsqueeze(1);
  const torch::Tensor bias = sink.contiguous();
  const ffi::Function run = get_function_from_file(library_path, "main");
  // The kernel uses exp2 internally. The sink remains the original logit;
  // its log2 conversion is inside the donor kernel, as in its Python API.
  constexpr double kLog2E = 1.44269504;
  constexpr int64_t kMateQueryTile = 512;
  const int64_t max_tile = std::min<int64_t>(total_q, kMateQueryTile);
  TvmffiStreamGuard stream_guard(query.device());
  using WsMap =
      std::unordered_map<uint64_t, std::pair<torch::Tensor, torch::Tensor>>;
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const ws_mu = new std::mutex();
  static WsMap* const ws_map = new WsMap();
  const int32_t dev_idx = static_cast<int32_t>(query.device().index());
  const uintptr_t stream_id = reinterpret_cast<uintptr_t>(
      c10::musa::getCurrentMUSAStream(dev_idx).stream());
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint8_t>(dev_idx)) << 56) ^
      (static_cast<uint64_t>(static_cast<uint16_t>(heads)) << 44) ^
      static_cast<uint64_t>(stream_id);
  torch::Tensor max_logits;
  torch::Tensor lse;
  {
    std::lock_guard<std::mutex> lock(*ws_mu);
    auto it = ws_map->find(key);
    if (it != ws_map->end()) {
      max_logits = it->second.first.narrow(0, 0, max_tile);
      lse = it->second.second.narrow(0, 0, max_tile);
    } else if (!is_stream_capturing()) {
      const torch::TensorOptions opts = query.options().dtype(torch::kFloat32);
      torch::Tensor buf_max = torch::empty({kMateQueryTile, heads}, opts);
      torch::Tensor buf_lse = torch::empty({kMateQueryTile, heads}, opts);
      max_logits = buf_max.narrow(0, 0, max_tile);
      lse = buf_lse.narrow(0, 0, max_tile);
      ws_map->emplace(key,
                      std::make_pair(std::move(buf_max), std::move(buf_lse)));
    }
  }
  if (!max_logits.defined()) {
    max_logits = torch::empty({max_tile, heads},
                              query.options().dtype(torch::kFloat32));
    lse = torch::empty_like(max_logits);
  }
  const int64_t kv_span_bytes = tensor_byte_span(keys);
  for (int64_t start = 0; start < total_q; start += kMateQueryTile) {
    const int64_t tile = std::min<int64_t>(kMateQueryTile, total_q - start);
    const torch::Tensor q_tile =
        (start == 0 && tile == total_q) ? q : q.narrow(0, start, tile);
    const torch::Tensor picks_tile =
        (start == 0 && tile == total_q) ? picks : picks.narrow(0, start, tile);
    const torch::Tensor out_tile =
        (start == 0 && tile == total_q) ? output : output.narrow(0, start, tile);
    const torch::Tensor max_tile_t =
        (tile == max_tile) ? max_logits : max_logits.narrow(0, 0, tile);
    const torch::Tensor lse_tile_t =
        (tile == max_tile) ? lse : lse.narrow(0, 0, tile);
    run(to_ffi_tensor(q_tile),
        to_ffi_tensor(keys),
        to_ffi_tensor(picks_tile),
        to_ffi_tensor(out_tile),
        to_ffi_tensor(max_tile_t),
        to_ffi_tensor(lse_tile_t),
        to_ffi_tensor(bias),
        scale * kLog2E,
        /*persistent_blocks=*/int64_t{0},
        /*kv_span_bytes=*/kv_span_bytes);
  }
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
