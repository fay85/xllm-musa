/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/indexer_score.h"

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <mutex>

#include "core/kernels/musa/deepseek_v41/attention_quant.h"
#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_aot_kernel.h"
#include "core/kernels/musa/musa_device_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

torch::Tensor deepseek_v41_indexer_score(
    const torch::Tensor& query,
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
  torch::DeviceGuard guard(query.device());
  if (query.size(0) == 0 || keys.size(0) == 0) {
    return torch::empty({query.size(0), keys.size(0)},
                        query.options().dtype(torch::kFloat32));
  }
  if (committed == 0) {
    return torch::full({query.size(0), keys.size(0)},
                       -std::numeric_limits<float>::infinity(),
                       query.options().dtype(torch::kFloat32));
  }
  // Reuse precomputed clamp(0, committed) int32 view when supplied by caller.
  torch::Tensor visible;
  if (visible_prepared.defined()) {
    CHECK_EQ(visible_prepared.device(), query.device());
    CHECK_EQ(visible_prepared.scalar_type(), torch::kInt32);
    CHECK_EQ(visible_prepared.sizes(), positions.sizes());
    CHECK(visible_prepared.is_contiguous());
    visible = visible_prepared;
  } else {
    visible = torch::floor_divide(positions + 1, ratio)
                  .clamp(0, committed)
                  .to(torch::kInt32)
                  .contiguous();
  }
  constexpr int64_t kW6fMateMinQ = 16;
  if (query.size(0) >= kW6fMateMinQ &&
      is_musa_operator_built(aot::kDsv41Fp8MqaLogitsOutUri)) {
    const int64_t aligned_q = ((query.size(0) + 3) / 4) * 4;
    const int64_t logits_stride = ((committed + 128 + 7) / 8) * 8;
    torch::Tensor logits_storage = torch::empty(
        {aligned_q, logits_stride}, query.options().dtype(torch::kFloat32));
    {
      const ffi::Function mqa_fn =
          get_function(aot::kDsv41Fp8MqaLogitsOutUri, "fp8_mqa_logits_out");
      const torch::Tensor keys_valid =
          keys.narrow(0, 0, committed).contiguous();
      auto [q_fp8, w_eff, k_fp8, kv_scale] =
          deepseek_v41_indexer_quant_fp8(query, weights, keys_valid);
      const torch::Tensor ks =
          torch::zeros({query.size(0)}, query.options().dtype(torch::kInt32));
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
    if (committed == keys.size(0)) {
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_MATE_FP8_INDEXER q=" << query.size(0)
                           << " committed=" << committed
                           << " total_keys=" << keys.size(0)
                           << " stride=" << logits_stride;
      return logits_storage.narrow(0, 0, query.size(0))
          .narrow(1, 0, committed);
    }
    torch::Tensor output = torch::empty({query.size(0), keys.size(0)},
                                        query.options().dtype(torch::kFloat32));
    output.narrow(1, 0, committed)
        .copy_(
            logits_storage.narrow(0, 0, query.size(0)).narrow(1, 0, committed));
    output.narrow(1, committed, keys.size(0) - committed)
        .fill_(-std::numeric_limits<float>::infinity());
    LOG_FIRST_N(INFO, 4) << "V41_PREFILL_MATE_FP8_INDEXER q=" << query.size(0)
                         << " committed=" << committed
                         << " total_keys=" << keys.size(0);
    return output;
  }
  CHECK(!aot_directory.empty());
  static const bool enable_batched_q6 = []() {
    const char* env = std::getenv("XLLM_DSV41_BATCHED_INDEXER_SCORE");
    if (env == nullptr) {
      return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
  }();
  if (enable_batched_q6 && query.size(0) >= 1 && query.size(0) <= 6 &&
      keys.size(0) == committed) {
    return deepseek_v41_indexer_score_batched(
        query, {keys}, weights, positions, committed, ratio, aot_directory);
  }
  torch::Tensor output = torch::empty({query.size(0), keys.size(0)},
                                      query.options().dtype(torch::kFloat32));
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
  CHECK_LE(num_reqs, 8);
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
  torch::Tensor output = torch::empty(
      {q_contig.size(0), committed}, q_contig.options().dtype(torch::kFloat32));
  if (output.numel() == 0) {
    return output;
  }
  if (committed == 0) {
    output.fill_(-std::numeric_limits<float>::infinity());
    return output;
  }
  std::array<int64_t, 8> key_addrs{};
  for (int64_t r = 0; r < num_reqs; ++r) {
    const torch::Tensor& kv = keys_views[r];
    CHECK(kv.defined() && kv.is_contiguous());
    CHECK_EQ(kv.device(), q_contig.device());
    CHECK_EQ(kv.scalar_type(), torch::kBFloat16);
    CHECK_EQ(kv.dim(), 2);
    CHECK_EQ(kv.size(0), committed);
    CHECK_EQ(kv.size(1), 128);
    key_addrs[r] = reinterpret_cast<int64_t>(kv.data_ptr());
  }
  for (int64_t r = num_reqs; r < 8; ++r) {
    key_addrs[r] = key_addrs[0];
  }
  const torch::Tensor visible = torch::floor_divide(pos_contig + 1, ratio)
                                    .clamp(0, committed)
                                    .to(torch::kInt32)
                                    .contiguous();
  void* query_ptr = q_contig.data_ptr();
  void* weights_ptr = w_contig.data_ptr();
  void* output_ptr = output.data_ptr();
  void* visible_ptr = visible.data_ptr();
  int32_t q_i32 = static_cast<int32_t>(per_req_q);
  int32_t committed_i32 = static_cast<int32_t>(committed);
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
  launch_musa_aot_kernel(q_contig.device(),
                         aot_directory,
                         "indexer_score_batched_q6",
                         {static_cast<uint32_t>((committed_i32 + 127) / 128),
                          static_cast<uint32_t>(num_reqs),
                          1},
                         arguments.data());
  LOG_FIRST_N(INFO, 2) << "V41_BATCHED_INDEXER_SCORE_Q6 reqs=" << num_reqs
                       << " per_req_q=" << per_req_q
                       << " committed=" << committed << " ratio=" << ratio;
  return output;
}

torch::Tensor deepseek_v41_sqmma_indexer_score_paged(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& positions,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    int64_t num_reqs,
    const torch::Tensor& out_opt) {
  // At >=24 total queries (e.g. decode B>=4 with Q=6), pairing 2 queries per
  // SQMMA group yields >=12 groups while halving KV-page traffic per wave.
  constexpr int64_t kSqmmaN2MinQ = 24;
  if (!is_musa_operator_built(aot::kDsv41Bf16PagedMqaUri) || !query.defined() ||
      !index_cache.defined() || !block_table.defined() ||
      !head_weights.defined() || !positions.defined() || query.dim() != 3 ||
      query.size(0) <= 0 || query.size(1) != 32 || query.size(2) != 128 ||
      query.scalar_type() != torch::kBFloat16 || index_cache.dim() != 3 ||
      index_cache.size(2) != 128 || (index_cache.size(1) % 64) != 0 ||
      index_cache.scalar_type() != torch::kBFloat16 ||
      head_weights.scalar_type() != torch::kBFloat16 || num_reqs <= 0 ||
      committed <= 0 || (query.size(0) % num_reqs) != 0) {
    return {};
  }
  const int64_t total_q = query.size(0);
  const int64_t per_req_q = total_q / num_reqs;
  const bool use_n2 = (per_req_q % 2) == 0 && total_q >= kSqmmaN2MinQ;
  const int64_t groups_per_req = use_n2 ? (per_req_q / 2) : per_req_q;

  torch::DeviceGuard guard(query.device());
  const torch::Tensor qc = query.contiguous();
  const torch::Tensor ic = index_cache.contiguous();
  const torch::Tensor bt_raw =
      (block_table.dim() == 1) ? block_table.unsqueeze(0) : block_table;
  CHECK_GE(bt_raw.size(0), num_reqs);
  const torch::Tensor bt = bt_raw.contiguous();
  const torch::Tensor hw = head_weights.contiguous();
  const torch::Tensor pos = positions.contiguous();
  const bool pos_is_i64 = (pos.scalar_type() == torch::kInt64);
  const bool bt_is_i64 = (bt.scalar_type() == torch::kInt64);
  CHECK(pos_is_i64 || pos.scalar_type() == torch::kInt32);
  CHECK(bt_is_i64 || bt.scalar_type() == torch::kInt32);

  const bool has_cand = cand_mask.defined() &&
                        (cand_mask.scalar_type() == torch::kBool ||
                         cand_mask.scalar_type() == torch::kUInt8) &&
                        cand_mask.dim() == 2 && cand_mask.size(0) == total_q &&
                        cand_mask.size(1) == committed;
  torch::Tensor cc;
  if (has_cand) {
    cc = cand_mask.contiguous();
  } else {
    const int32_t dev_idx = static_cast<int32_t>(qc.device().index());
    if (dev_idx >= 0 && dev_idx < kMaxCachedMusaDevices) {
      // Intentionally immortal: MUSA driver teardown may precede atexit().
      static std::mutex* const dummy_mu = new std::mutex();
      static auto* const dummy_by_dev =
          new std::array<torch::Tensor, kMaxCachedMusaDevices>{};
      std::lock_guard<std::mutex> lock(*dummy_mu);
      if ((*dummy_by_dev)[dev_idx].defined()) {
        cc = (*dummy_by_dev)[dev_idx];
      } else if (is_stream_capturing()) {
        cc = torch::empty({1, 1}, qc.options().dtype(torch::kUInt8));
      } else {
        (*dummy_by_dev)[dev_idx] =
            torch::empty({1, 1}, qc.options().dtype(torch::kUInt8));
        cc = (*dummy_by_dev)[dev_idx];
      }
    } else {
      cc = torch::empty({1, 1}, qc.options().dtype(torch::kUInt8));
    }
  }

  torch::Tensor out =
      (out_opt.defined() && out_opt.is_contiguous() &&
       out_opt.scalar_type() == torch::kFloat32 && out_opt.size(0) == total_q &&
       out_opt.size(1) == committed)
          ? out_opt
          : torch::empty({total_q, committed},
                         qc.options().dtype(torch::kFloat32));

  const int32_t mp_count = get_musa_mp_count(qc.device());

  const ffi::Function run =
      get_function(aot::kDsv41Bf16PagedMqaUri, "dsv41_bf16_paged_mqa");
  TvmffiStreamGuard stream_guard(qc.device());
  run(to_ffi_tensor(qc),
      to_ffi_tensor(ic),
      to_ffi_tensor(bt),
      to_ffi_tensor(hw),
      to_ffi_tensor(pos),
      to_ffi_tensor(cc),
      to_ffi_tensor(out),
      static_cast<int64_t>(committed),
      static_cast<int64_t>(ratio),
      static_cast<int64_t>(has_cand ? 1 : 0),
      static_cast<int64_t>(pos_is_i64 ? 1 : 0),
      static_cast<int64_t>(bt_is_i64 ? 1 : 0),
      static_cast<int64_t>(groups_per_req),
      static_cast<int64_t>(mp_count),
      static_cast<int64_t>(use_n2 ? 2 : 1));
  return out;
}

}  // namespace xllm::kernel::musa
