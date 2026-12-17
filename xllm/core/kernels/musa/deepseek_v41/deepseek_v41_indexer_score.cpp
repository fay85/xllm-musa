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
#include <mutex>
#include <musa_runtime.h>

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
  const torch::Tensor visible =
      visible_prepared.defined()
          ? visible_prepared.contiguous()
          : torch::floor_divide(positions + 1, ratio)
                .clamp(0, committed)
                .to(torch::kInt32)
                .contiguous();
  static const std::string bf16_indexer_so = []() {
    const char* p = std::getenv("XLLM_DSV41_PREFILL_BF16_INDEXER_SO");
    return (p != nullptr && p[0] != 0) ? std::string(p) : std::string();
  }();
  static const int64_t bf16_idx_min_q =
      util::get_int_env("XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_Q", 16);
  static const int64_t bf16_idx_min_kv =
      util::get_int_env("XLLM_DSV41_PREFILL_BF16_INDEXER_MIN_KV", 128);
  if (!bf16_indexer_so.empty() && query.size(0) >= bf16_idx_min_q &&
      query.size(0) <= 65535 && committed >= bf16_idx_min_kv) {
    const int64_t q_len = query.size(0);
    const int64_t aligned_q = ((q_len + 1) / 2) * 2;
    const int64_t logits_stride = ((committed + 63) / 64) * 64;
    torch::Tensor logits_storage = torch::empty(
        {aligned_q, logits_stride}, query.options().dtype(torch::kFloat32));
    {
      static const ffi::Function bf16_mqa_fn =
          get_function_from_file(bf16_indexer_so, "bf16_indexer_logits_out");
      const torch::Tensor keys_valid = keys.narrow(0, 0, committed).contiguous();
      const torch::Tensor w_f32 = weights.to(torch::kFloat32).contiguous();
      const torch::Tensor ks =
          torch::zeros({q_len}, query.options().dtype(torch::kInt32));
      // Cache per-device all-ones kv_scale buffer (read-only) to avoid per-layer fill.
      torch::Tensor kv_scale;
      {
        static std::mutex ones_mu;
        static torch::Tensor ones_cache[16];
        const int dev_idx = query.device().index();
        std::lock_guard<std::mutex> lk(ones_mu);
        if (!ones_cache[dev_idx].defined() ||
            ones_cache[dev_idx].numel() < committed) {
          const int64_t cap = std::max<int64_t>(committed, 32768);
          ones_cache[dev_idx] = torch::ones(
              {cap}, query.options().dtype(torch::kFloat32));
        }
        kv_scale = ones_cache[dev_idx].narrow(0, 0, committed);
      }
      TvmffiStreamGuard stream_guard(query.device());
      bf16_mqa_fn(to_ffi_tensor(query),
                  to_ffi_tensor(keys_valid),
                  to_ffi_tensor(w_f32),
                  to_ffi_tensor(ks),
                  to_ffi_tensor(visible),
                  to_ffi_tensor(kv_scale),
                  to_ffi_tensor(logits_storage),
                  true,
                  int64_t{0});
    }
    LOG_FIRST_N(INFO, 4)
        << "V41_PREFILL_BF16_INDEXER_MUTLASS_ACTIVE q=" << q_len
        << " kv=" << committed << " stride=" << logits_stride;
    if (aligned_q == q_len && logits_stride == keys.size(0) &&
        committed == keys.size(0)) {
      return logits_storage;
    }
    torch::Tensor output = torch::empty(
        {q_len, keys.size(0)}, query.options().dtype(torch::kFloat32));
    output.narrow(1, 0, committed)
        .copy_(logits_storage.narrow(0, 0, q_len).narrow(1, 0, committed));
    if (committed < keys.size(0)) {
      output.narrow(1, committed, keys.size(0) - committed)
          .fill_(-std::numeric_limits<float>::infinity());
    }
    return output;
  }
  static const std::string mate_indexer_so = []() {
    const char* p = std::getenv("XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO");
    return (p != nullptr && p[0] != 0) ? std::string(p) : std::string();
  }();
  static const int64_t w6f_mate_min_q =
      util::get_int_env("XLLM_DSV41_W6F_MATE_INDEXER_MIN_Q", 16);
  if (!mate_indexer_so.empty() && query.size(0) >= w6f_mate_min_q) {
    const int64_t aligned_q = ((query.size(0) + 3) / 4) * 4;
    const int64_t logits_stride = ((committed + 128 + 7) / 8) * 8;
    torch::Tensor logits_storage =
        torch::empty({aligned_q, logits_stride},
                     query.options().dtype(torch::kFloat32));
    {
      const ffi::Function mqa_fn =
          get_function_from_file(mate_indexer_so, "fp8_mqa_logits_out");
      const torch::Tensor keys_valid = keys.narrow(0, 0, committed).contiguous();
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
    static const bool w5p_zero_copy_logits =
        util::get_bool_env("XLLM_DSV41_W5P_INDEXER_ZERO_COPY", true);
    if (w5p_zero_copy_logits && committed == keys.size(0)) {
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_MATE_FP8_INDEXER_ZERO_COPY q="
                           << query.size(0) << " committed=" << committed
                           << " stride=" << logits_stride
                           << " so=" << mate_indexer_so;
      return logits_storage.narrow(0, 0, query.size(0)).narrow(1, 0, committed);
    }
    torch::Tensor output = torch::empty({query.size(0), keys.size(0)},
                                        query.options().dtype(torch::kFloat32));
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
  CHECK(!aot_directory.empty());
  static const bool enable_batched_q6 =
      util::get_bool_env("XLLM_DSV41_BATCHED_INDEXER_SCORE", true);
  if (enable_batched_q6 && query.size(0) >= 1 && query.size(0) <= 8 &&
      keys.size(0) == committed) {
    return deepseek_v41_indexer_score_batched(
        query, {keys}, weights, positions, committed, ratio, aot_directory,
        visible);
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
    const std::string& aot_directory,
    const torch::Tensor& visible_prepared) {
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
  CHECK_LE(per_req_q, 16);  // W8X2_Q16_IDX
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
  torch::Tensor visible;
  if (visible_prepared.defined()) {
    CHECK_EQ(visible_prepared.device(), q_contig.device());
    CHECK_EQ(visible_prepared.scalar_type(), torch::kInt32);
    CHECK_EQ(visible_prepared.sizes(), positions.sizes());
    CHECK(visible_prepared.is_contiguous());
    visible = visible_prepared;
  } else {
    visible = torch::floor_divide(pos_contig + 1, ratio)
                  .clamp(0, committed)
                  .to(torch::kInt32)
                  .contiguous();
  }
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
  static const std::string so_n1 = []() {
    const char* e = std::getenv("XLLM_WAVE8K_IDX_SQMMA_N1_SO");
    return (e && e[0]) ? std::string(e) : std::string{};
  }();
  static const std::string so_n2 = []() {
    const char* e = std::getenv("XLLM_WAVE8K_IDX_SQMMA_N2_SO");
    return (e && e[0]) ? std::string(e) : std::string{};
  }();
  static const int64_t n2_min_q = []() {
    const char* e = std::getenv("XLLM_WAVE8K_IDX_SQMMA_N2_MIN_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{2};
  }();
  if ((so_n1.empty() && so_n2.empty()) || !query.defined() || !index_cache.defined() ||
      !block_table.defined() || !head_weights.defined() || !positions.defined() ||
      query.dim() != 3 || query.size(1) != 32 || query.size(2) != 128 ||
      query.scalar_type() != torch::kBFloat16 ||
      index_cache.dim() != 3 || index_cache.size(2) != 128 ||
      (index_cache.size(1) % 64) != 0 ||
      index_cache.scalar_type() != torch::kBFloat16 ||
      head_weights.scalar_type() != torch::kBFloat16 ||
      num_reqs <= 0 || committed <= 0 || (query.size(0) % num_reqs) != 0) {
    return {};
  }
  const int64_t total_q = query.size(0);
  const int64_t per_req_q = total_q / num_reqs;
  const bool use_n2 = (!so_n2.empty() && (per_req_q % 2) == 0 && total_q >= n2_min_q);
  const std::string& chosen_so = use_n2 ? so_n2 : so_n1;
  if (chosen_so.empty()) {
    return {};
  }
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

  const bool has_cand =
      cand_mask.defined() &&
      (cand_mask.scalar_type() == torch::kBool || cand_mask.scalar_type() == torch::kUInt8) &&
      cand_mask.dim() == 2 && cand_mask.size(0) == total_q && cand_mask.size(1) == committed;
  static thread_local torch::Tensor dummy_cand;
  torch::Tensor cc;
  if (has_cand) {
    cc = cand_mask.contiguous();
  } else {
    if (!dummy_cand.defined() || dummy_cand.device() != qc.device()) {
      dummy_cand = torch::empty({1, 1}, qc.options().dtype(torch::kUInt8));
    }
    cc = dummy_cand;
  }

  torch::Tensor out =
      (out_opt.defined() && out_opt.is_contiguous() &&
       out_opt.scalar_type() == torch::kFloat32 &&
       out_opt.size(0) == total_q && out_opt.size(1) == committed)
          ? out_opt
          : torch::empty({total_q, committed}, qc.options().dtype(torch::kFloat32));

  static thread_local int cached_dev = -1;
  static thread_local int cached_mps = 60;
  if (cached_dev != qc.device().index()) {
    int mps = 60;
    if (musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, qc.device().index()) == musaSuccess &&
        mps > 0) {
      cached_mps = mps;
    }
    cached_dev = qc.device().index();
  }

  // W8L-1: Cache ffi::Function statically per .so (zero per-call mutex/map lookup!)
  static const ffi::Function fn_n1 =
      !so_n1.empty() ? get_function_from_file(so_n1, "main") : ffi::Function{};
  static const ffi::Function fn_n2 =
      !so_n2.empty() ? get_function_from_file(so_n2, "main") : ffi::Function{};
  const ffi::Function& run = use_n2 ? fn_n2 : fn_n1;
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
      static_cast<int64_t>(cached_mps));

  LOG_FIRST_N(INFO, 6) << "V41_W8K_SQMMA_IDX_ACTIVE total_q=" << total_q
                       << " num_reqs=" << num_reqs
                       << " committed=" << committed
                       << " next_n=" << (use_n2 ? 2 : 1)
                       << " cand=" << (has_cand ? 1 : 0)
                       << " mps=" << cached_mps;
  return out;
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
