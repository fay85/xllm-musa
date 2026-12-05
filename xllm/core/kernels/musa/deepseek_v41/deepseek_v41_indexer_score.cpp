/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_score.h"

#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <limits>

#include <cstdlib>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_attention_quant.h"
#include "core/kernels/musa/musa_aot_kernel.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {

torch::Tensor deepseek_v41_indexer_score(const torch::Tensor& query,
                                         const torch::Tensor& keys,
                                         const torch::Tensor& weights,
                                         const torch::Tensor& positions,
                                         int64_t committed,
                                         int64_t ratio,
                                         const std::string& aot_directory,
                                         const torch::Tensor& visible_prepared) {
  CHECK(query.defined() && keys.defined() && weights.defined() &&
        positions.defined());
  CHECK(query.device().type() == torch::kPrivateUse1);
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  CHECK_EQ(keys.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weights.scalar_type(), torch::kBFloat16);
  CHECK(positions.scalar_type() == torch::kInt64 ||
        positions.scalar_type() == torch::kInt32);
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(query.size(1), 32);
  CHECK_EQ(query.size(2), 128);
  CHECK_EQ(keys.dim(), 2);
  CHECK_EQ(keys.size(1), 128);
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({query.size(0), 32}));
  CHECK_EQ(positions.sizes(), torch::IntArrayRef({query.size(0)}));
  for (const torch::Tensor& value : {query, keys, weights, positions}) {
    CHECK_EQ(value.device(), query.device());
    CHECK(value.is_contiguous());
  }
  CHECK_GE(committed, 0);
  CHECK_LE(committed, keys.size(0));
  CHECK_LE(keys.size(0), std::numeric_limits<int32_t>::max());
  CHECK(ratio == 1 || ratio == 2);
  CHECK(!aot_directory.empty());
  torch::DeviceGuard guard(query.device());
  torch::Tensor output = torch::empty({query.size(0), keys.size(0)},
                                      query.options().dtype(torch::kFloat32));
  if (output.numel() == 0) {
    return output;
  }
  if (committed == 0) {
    output.fill_(-std::numeric_limits<float>::infinity());
    return output;
  }
  const torch::Tensor visible =
      visible_prepared.defined()
          ? visible_prepared.contiguous()
          : torch::floor_divide(positions + 1, ratio)
                .clamp(0, committed)
                .to(torch::kInt32)
                .contiguous();
  static const std::string mate_indexer_so = []() {
    const char* p = std::getenv("XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO");
    return (p != nullptr && p[0] != 0) ? std::string(p) : std::string();
  }();
  static const int64_t w6f_mate_min_q =
      util::get_int_env("XLLM_DSV41_W6F_MATE_INDEXER_MIN_Q", 16);
  if (!mate_indexer_so.empty() && query.size(0) >= w6f_mate_min_q) {
    const ffi::Function mqa_fn =
        get_function_from_file(mate_indexer_so, "fp8_mqa_logits_out");
    const torch::Tensor keys_valid = keys.narrow(0, 0, committed).contiguous();
    auto [q_fp8, w_eff, k_fp8, kv_scale] =
        deepseek_v41_indexer_quant_fp8(query, weights, keys_valid);
    const torch::Tensor ks =
        torch::zeros({query.size(0)}, query.options().dtype(torch::kInt32));
    const int64_t aligned_q = ((query.size(0) + 3) / 4) * 4;
    const int64_t logits_stride = ((committed + 128 + 7) / 8) * 8;
    torch::Tensor logits_storage =
        torch::empty({aligned_q, logits_stride},
                     query.options().dtype(torch::kFloat32));
    {
      TvmffiStreamGuard stream_guard(query.device());
      mqa_fn(to_ffi_tensor(q_fp8),
             to_ffi_tensor(k_fp8),
             to_ffi_tensor(w_eff),
             to_ffi_tensor(ks),
             to_ffi_tensor(visible),
             to_ffi_tensor(kv_scale),
             to_ffi_tensor(logits_storage),
             true);
    }
    output.narrow(1, 0, committed)
        .copy_(logits_storage.narrow(0, 0, query.size(0)).narrow(1, 0, committed));
    if (committed < keys.size(0)) {
      output.narrow(1, committed, keys.size(0) - committed)
          .fill_(-std::numeric_limits<float>::infinity());
    }
    LOG_FIRST_N(INFO, 4) << "V41_PREFILL_MATE_FP8_INDEXER q=" << query.size(0)
                         << " committed=" << committed
                         << " total_keys=" << keys.size(0)
                         << " so=" << mate_indexer_so;
    return output;
  }
  static const bool enable_batched_q6 =
      util::get_bool_env("XLLM_DSV41_BATCHED_INDEXER_SCORE", true);
  if (enable_batched_q6 && query.size(0) >= 1 && query.size(0) <= 6 &&
      keys.size(0) == committed) {
    return deepseek_v41_indexer_score_batched(
        query, {keys}, weights, positions, committed, ratio, aot_directory);
  }
  int32_t number_keys = static_cast<int32_t>(keys.size(0));
  int32_t committed_rows = static_cast<int32_t>(committed);
  void* keys_pointer = keys.data_ptr();
  // Preserve the original kernel's query tile. Each launch reads the same
  // committed keys and writes only its contiguous range of output rows.
  constexpr int64_t kRowsPerScoreLaunch = 512;
  for (int64_t start = 0; start < query.size(0); start += kRowsPerScoreLaunch) {
    const int64_t rows = std::min(kRowsPerScoreLaunch, query.size(0) - start);
    int32_t number_queries = static_cast<int32_t>(rows);
    void* query_pointer = query.narrow(0, start, rows).data_ptr();
    void* weights_pointer = weights.narrow(0, start, rows).data_ptr();
    void* output_pointer = output.narrow(0, start, rows).data_ptr();
    void* visible_pointer = visible.narrow(0, start, rows).data_ptr();
    std::array<void*, 8> arguments = {&query_pointer,
                                      &keys_pointer,
                                      &weights_pointer,
                                      &output_pointer,
                                      &visible_pointer,
                                      &number_keys,
                                      &number_queries,
                                      &committed_rows};
    launch_musa_aot_kernel(query.device(),
                           aot_directory,
                           "indexer_score",
                           {static_cast<uint32_t>((number_queries + 1) / 2),
                            static_cast<uint32_t>((number_keys + 127) / 128),
                            1},
                           arguments.data());
  }
  return output;
}

torch::Tensor deepseek_v41_indexer_score_batched(
    const torch::Tensor& query,
    const std::vector<torch::Tensor>& keys_views,
    const torch::Tensor& weights,
    const torch::Tensor& positions,
    int64_t committed,
    int64_t ratio,
    const std::string& aot_directory) {
  const int64_t num_reqs = static_cast<int64_t>(keys_views.size());
  CHECK_GE(num_reqs, 1);
  CHECK_LE(num_reqs, 64);
  CHECK(query.defined() && weights.defined() && positions.defined());
  CHECK(query.device().type() == torch::kPrivateUse1);
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weights.scalar_type(), torch::kBFloat16);
  CHECK(positions.scalar_type() == torch::kInt64 ||
        positions.scalar_type() == torch::kInt32);
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(query.size(1), 32);
  CHECK_EQ(query.size(2), 128);
  CHECK_EQ(query.size(0) % num_reqs, 0);
  const int64_t per_req_q = query.size(0) / num_reqs;
  CHECK_GE(per_req_q, 1);
  CHECK_LE(per_req_q, 6);
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({query.size(0), 32}));
  CHECK_EQ(positions.sizes(), torch::IntArrayRef({query.size(0)}));
  CHECK_GE(committed, 0);
  CHECK_LE(committed, std::numeric_limits<int32_t>::max());
  CHECK(ratio == 1 || ratio == 2);
  CHECK(!aot_directory.empty());
  torch::DeviceGuard guard(query.device());
  const torch::Tensor q_contig = query.contiguous();
  const torch::Tensor w_contig = weights.contiguous();
  const torch::Tensor pos_contig = positions.contiguous();
  torch::Tensor output = torch::empty({q_contig.size(0), committed},
                                      q_contig.options().dtype(torch::kFloat32));
  if (output.numel() == 0) {
    return output;
  }
  if (committed == 0) {
    output.fill_(-std::numeric_limits<float>::infinity());
    return output;
  }
  for (int64_t r = 0; r < num_reqs; ++r) {
    const torch::Tensor& kv = keys_views[r];
    CHECK(kv.defined() && kv.is_contiguous());
    CHECK_EQ(kv.device(), q_contig.device());
    CHECK_EQ(kv.scalar_type(), torch::kBFloat16);
    CHECK_EQ(kv.dim(), 2);
    CHECK_EQ(kv.size(0), committed);
    CHECK_EQ(kv.size(1), 128);
  }
  const torch::Tensor visible = torch::floor_divide(pos_contig + 1, ratio)
                                    .clamp(0, committed)
                                    .to(torch::kInt32)
                                    .contiguous();
  int32_t q_i32 = static_cast<int32_t>(per_req_q);
  int32_t committed_i32 = static_cast<int32_t>(committed);
  for (int64_t req_start = 0; req_start < num_reqs; req_start += 8) {
    const int64_t chunk_reqs = std::min<int64_t>(8, num_reqs - req_start);
    const int64_t tok_start = req_start * per_req_q;
    const int64_t chunk_toks = chunk_reqs * per_req_q;
    std::array<int64_t, 8> key_addrs{};
    for (int64_t r = 0; r < chunk_reqs; ++r) {
      key_addrs[r] = reinterpret_cast<int64_t>(
          keys_views[req_start + r].data_ptr());
    }
    for (int64_t r = chunk_reqs; r < 8; ++r) {
      key_addrs[r] = key_addrs[0];
    }
    void* query_ptr = q_contig.narrow(0, tok_start, chunk_toks).data_ptr();
    void* weights_ptr = w_contig.narrow(0, tok_start, chunk_toks).data_ptr();
    void* output_ptr = output.narrow(0, tok_start, chunk_toks).data_ptr();
    void* visible_ptr = visible.narrow(0, tok_start, chunk_toks).data_ptr();
    std::array<void*, 14> arguments = {&query_ptr,
                                       &weights_ptr,
                                       &output_ptr,
                                       &visible_ptr,
                                       &key_addrs[0],
                                       &key_addrs[1],
                                       &key_addrs[2],
                                       &key_addrs[3],
                                       &key_addrs[4],
                                       &key_addrs[5],
                                       &key_addrs[6],
                                       &key_addrs[7],
                                       &q_i32,
                                       &committed_i32};
    launch_musa_aot_kernel(
        q_contig.device(),
        aot_directory,
        "indexer_score_batched_q6",
        {static_cast<uint32_t>((committed_i32 + 127) / 128),
         static_cast<uint32_t>(chunk_reqs),
         1},
        arguments.data());
  }
  LOG_FIRST_N(INFO, 2) << "V41_BATCHED_INDEXER_SCORE_Q6 reqs=" << num_reqs
                       << " per_req_q=" << per_req_q
                       << " committed=" << committed << " ratio=" << ratio;
  return output;
}

torch::Tensor deepseek_v41_indexer_select(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    const std::string& aot_directory) {
  CHECK(scores.defined() && visible.defined());
  CHECK(scores.device().type() == torch::kPrivateUse1);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(visible.sizes(), torch::IntArrayRef({scores.size(0)}));
  CHECK_EQ(visible.device(), scores.device());
  CHECK(visible.scalar_type() == torch::kInt64 ||
        visible.scalar_type() == torch::kInt32);
  CHECK_GT(scores.size(1), 0);
  CHECK_LE(scores.size(1), 32768);
  CHECK_GT(topk, 0);
  CHECK(!aot_directory.empty());
  torch::DeviceGuard guard(scores.device());
  const torch::Tensor values = scores.contiguous();
  const torch::Tensor limits = visible.to(torch::kInt64).contiguous();
  torch::Tensor mask;
  if (candidates.has_value()) {
    CHECK(candidates->defined());
    CHECK_EQ(candidates->device(), scores.device());
    CHECK_EQ(candidates->scalar_type(), torch::kBool);
    CHECK_EQ(candidates->sizes(), scores.sizes());
    mask = candidates->contiguous();
  }
  int32_t width = static_cast<int32_t>(scores.size(1));
  int32_t count = static_cast<int32_t>(std::min(topk, scores.size(1)));
  int32_t padded = 128;
  while (padded < width) {
    padded *= 2;
  }
  torch::Tensor output = torch::empty({scores.size(0), count},
                                      scores.options().dtype(torch::kInt32));
  if (scores.size(0) == 0) {
    return output;
  }
  void* scores_pointer = values.data_ptr();
  void* limits_pointer = limits.data_ptr();
  void* candidates_pointer = mask.defined() ? mask.data_ptr() : nullptr;
  void* output_pointer = output.data_ptr();
  std::array<void*, 6> arguments = {&scores_pointer,
                                    &candidates_pointer,
                                    &limits_pointer,
                                    &output_pointer,
                                    &width,
                                    &count};
  const std::string key = "select_" + std::to_string(padded) + "_" +
                          (candidates.has_value() ? "1" : "0");
  launch_musa_aot_kernel(scores.device(),
                         aot_directory,
                         key,
                         {static_cast<uint32_t>(scores.size(0)), 1, 1},
                         arguments.data());
  return output;
}

}  // namespace xllm::kernel::musa
