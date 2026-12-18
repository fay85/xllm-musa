/* Copyright 2026 The xLLM Authors.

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

#include "core/kernels/musa/register/qwen38.h"

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "core/framework/config/speculative_config.h"
#include "core/kernels/musa/all_reduce_norm.h"
#include "core/kernels/musa/gdn_int8_checkpoint.h"
#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/param.h"

namespace xllm {
namespace {

bool multi_tensor_pack_bytes_op(const std::vector<torch::Tensor>& srcs,
                                torch::Tensor packed_dst) {
  return kernel::musa::multi_tensor_pack_bytes(srcs, packed_dst);
}

bool multi_tensor_unpack_bytes_op(const torch::Tensor& packed_src,
                                  const std::vector<torch::Tensor>& dsts) {
  return kernel::musa::multi_tensor_unpack_bytes(packed_src, dsts);
}

thread_local bool g_musa_skip_lm_head_gather = false;

void rescore_top_logits_op(const torch::Tensor& input,
                           const torch::Tensor& weight,
                           torch::Tensor logits,
                           int64_t top_k) {
  kernel::musa::rescore_top_logits(input, weight, logits, top_k);
}

std::tuple<torch::Tensor, torch::Tensor> row_argmax_with_values_op(
    const torch::Tensor& input) {
  auto [values, indices] = kernel::musa::row_argmax_with_values(input);
  return std::make_tuple(std::move(values), std::move(indices));
}

void update_gdn_verify_metadata_op(
    const torch::Tensor& read_src,
    const torch::Tensor& write_src,
    const torch::Tensor& accepted_src,
    torch::Tensor read_dst,
    torch::Tensor write_dst,
    torch::Tensor has_initial_dst,
    torch::Tensor ckpt_read_dst,
    torch::Tensor ckpt_write_dst,
    torch::Tensor conv_idx_dst,
    const std::optional<torch::Tensor>& conv_idx_i32_dst,
    torch::Tensor conv_acc_dst,
    int64_t width,
    int64_t requests,
    int64_t capacity,
    bool shared_rw) {
  kernel::musa::update_gdn_verify_metadata(read_src,
                                           write_src,
                                           accepted_src,
                                           read_dst,
                                           write_dst,
                                           has_initial_dst,
                                           ckpt_read_dst,
                                           ckpt_write_dst,
                                           conv_idx_dst,
                                           conv_idx_i32_dst,
                                           conv_acc_dst,
                                           width,
                                           requests,
                                           capacity,
                                           shared_rw);
}

void build_mtp_draft_step_lengths_op(const torch::Tensor& kv_seq_lens,
                                     const torch::Tensor& selected_rows,
                                     torch::Tensor out_step1,
                                     torch::Tensor out_step2) {
  kernel::musa::build_mtp_draft_step_lengths(
      kv_seq_lens, selected_rows, out_step1, out_step2);
}

void build_mtp_draft_step_metadata_op(const torch::Tensor& kv_seq_lens,
                                      const torch::Tensor& block_table,
                                      const torch::Tensor& selected_rows,
                                      int64_t page_size,
                                      torch::Tensor out_step1_lens,
                                      torch::Tensor out_step2_lens,
                                      torch::Tensor out_step1_slots,
                                      torch::Tensor out_step2_slots) {
  kernel::musa::build_mtp_draft_step_metadata(kv_seq_lens,
                                              block_table,
                                              selected_rows,
                                              page_size,
                                              out_step1_lens,
                                              out_step2_lens,
                                              out_step1_slots,
                                              out_step2_slots);
}

void tp_ipc_all_gather_last_dim_op(const torch::Tensor& buffer_ptrs_cpu,
                                   const torch::Tensor& signal_ptrs_cpu,
                                   const torch::Tensor& input,
                                   torch::Tensor output,
                                   int64_t rank,
                                   int64_t world_size,
                                   int64_t max_chunk_bytes) {
  kernel::musa::tp_ipc_all_gather_last_dim(buffer_ptrs_cpu,
                                           signal_ptrs_cpu,
                                           input,
                                           output,
                                           rank,
                                           world_size,
                                           max_chunk_bytes);
}

void tp_ipc_argmax_reduce_op(const torch::Tensor& buf_pointers,
                             const torch::Tensor& signal_pointers,
                             const torch::Tensor& local_values,
                             const torch::Tensor& local_indices,
                             torch::Tensor global_indices,
                             int64_t id_offset,
                             int64_t rank,
                             int64_t world_size) {
  kernel::musa::tp_ipc_argmax_reduce(buf_pointers,
                                     signal_pointers,
                                     local_values,
                                     local_indices,
                                     global_indices,
                                     id_offset,
                                     rank,
                                     world_size);
}

bool musa_has_active_gdn_singlepass_checkpoints_op() {
  return kernel::musa::has_active_gdn_singlepass_checkpoints();
}

void musa_gdn_record_cp2_ownership_op(const std::vector<int64_t>& live_slots,
                                      const std::vector<int64_t>& rank0_lens,
                                      const std::vector<int64_t>& rank1_lens,
                                      int64_t conv_state_len) {
  const size_t n =
      std::min({live_slots.size(), rank0_lens.size(), rank1_lens.size()});
  for (size_t s = 0; s < n; ++s) {
    const int32_t live_slot = static_cast<int32_t>(live_slots[s]);
    const int64_t r0_len = rank0_lens[s];
    const int64_t r1_len = rank1_lens[s];
    for (const auto& t :
         kernel::musa::get_active_gdn_singlepass_checkpoints_for_slot(
             live_slot)) {
      const bool r0_writes =
          t.offset_tokens >= conv_state_len && t.offset_tokens <= r0_len;
      const int64_t r1_off = static_cast<int64_t>(t.offset_tokens) - r0_len;
      const bool r1_writes = r1_off >= conv_state_len && r1_off <= r1_len;
      kernel::musa::record_active_gdn_singlepass_cp2_ownership(
          t.ckpt_logical_id, r0_writes, r1_writes);
    }
  }
}

torch::Tensor get_cached_single_seq_cu_seqlens(int32_t seg_len,
                                               const torch::Device& dev) {
  thread_local std::unordered_map<uint64_t, torch::Tensor> tls_cu_cache;
  const uint64_t cache_key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev.index())) << 32) |
      static_cast<uint32_t>(seg_len);
  auto it = tls_cu_cache.find(cache_key);
  if (it != tls_cu_cache.end()) {
    return it->second;
  }
  if (tls_cu_cache.size() >= 128) {
    tls_cu_cache.clear();
  }
  torch::Tensor t = torch::tensor({int32_t{0}, seg_len},
                                  torch::TensorOptions().dtype(torch::kInt32))
                        .to(dev);
  tls_cu_cache.emplace(cache_key, t);
  return t;
}

torch::Tensor get_reusable_inline_ckpt_state(int64_t num_v_heads,
                                             int64_t head_v_dim,
                                             int64_t head_k_dim,
                                             torch::Device device) {
  const auto opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  static thread_local std::array<torch::Tensor, 2> scratch_ring;
  static thread_local size_t ring_idx = 0;
  torch::Tensor& scratch = scratch_ring[ring_idx];
  ring_idx ^= 1u;
  if (!scratch.defined() || scratch.size(0) != 1 ||
      scratch.size(1) != num_v_heads || scratch.size(2) != head_v_dim ||
      scratch.size(3) != head_k_dim || !scratch.is_contiguous() ||
      scratch.scalar_type() != torch::kFloat32 || scratch.device() != device) {
    scratch = torch::empty({1, num_v_heads, head_v_dim, head_k_dim}, opts);
  }
  return scratch;
}

std::tuple<torch::Tensor, torch::Tensor> musa_gdn_prefill_singlepass_op(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& g,
    const torch::Tensor& beta,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& cu_seqlens,
    const std::vector<int64_t>& cu_seqlens_host,
    const torch::Tensor& pre_conv_rows,
    const torch::Tensor& ssm_cache,
    const std::vector<int64_t>& live_slots,
    const std::vector<int64_t>& global_offsets,
    int64_t conv_state_len,
    bool qk_normalized,
    const std::optional<torch::Tensor>& final_state_out) {
  CHECK_GE(cu_seqlens_host.size(), 2);
  const int64_t num_seqs = static_cast<int64_t>(cu_seqlens_host.size()) - 1;
  CHECK_EQ(global_offsets.size(), static_cast<size_t>(num_seqs));
  std::vector<int32_t> cu_i32;
  cu_i32.reserve(cu_seqlens_host.size());
  for (int64_t x : cu_seqlens_host) {
    cu_i32.push_back(static_cast<int32_t>(x));
  }

  std::vector<std::vector<kernel::musa::GdnSinglepassInteriorTarget>>
      targets_per_seq(static_cast<size_t>(num_seqs));
  for (int64_t s = 0;
       s < num_seqs && static_cast<size_t>(s) < live_slots.size();
       ++s) {
    const int64_t qlen =
        cu_i32[static_cast<size_t>(s) + 1] - cu_i32[static_cast<size_t>(s)];
    for (const auto& target :
         kernel::musa::get_active_gdn_singlepass_checkpoints_for_slot(
             static_cast<int32_t>(live_slots[static_cast<size_t>(s)]))) {
      const int64_t local_cut = static_cast<int64_t>(target.offset_tokens) -
                                global_offsets[static_cast<size_t>(s)];
      if (local_cut >= conv_state_len && local_cut <= qlen) {
        targets_per_seq[static_cast<size_t>(s)].push_back(target);
      }
    }
  }

  torch::Tensor q4 = q.unsqueeze(0);
  torch::Tensor k4 = k.unsqueeze(0);
  torch::Tensor v4 = v.unsqueeze(0);
  torch::Tensor g4 = g.unsqueeze(0);
  torch::Tensor beta4 = beta.to(torch::kFloat32).unsqueeze(0);
  const torch::Device device = q.device();
  torch::Tensor core_attn_out = torch::empty_like(v4);
  torch::Tensor final_state;
  if (final_state_out.has_value() && final_state_out->defined()) {
    final_state = *final_state_out;
    CHECK(
        final_state.device() == device &&
        final_state.scalar_type() == torch::kFloat32 &&
        final_state.is_contiguous() && final_state.dim() == 4 &&
        final_state.size(0) == num_seqs && final_state.size(1) == v4.size(2) &&
        final_state.size(2) == v4.size(3) && final_state.size(3) == k4.size(3))
        << "musa_gdn_prefill_singlepass final_state_out shape/dtype mismatch";
  } else {
    final_state = torch::empty(
        {num_seqs, v4.size(2), v4.size(3), k4.size(3)},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
  }
  bool has_any_targets = false;
  for (const auto& targets_s : targets_per_seq) {
    if (!targets_s.empty()) {
      has_any_targets = true;
      break;
    }
  }
  if (!has_any_targets) {
    kernel::musa::MateGatedDeltaRulePrefillParams batch_params;
    batch_params.q = q4;
    batch_params.k = k4;
    batch_params.v = v4;
    batch_params.g = g4;
    batch_params.beta = beta4;
    batch_params.scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(q4.size(3))));
    batch_params.use_qk_l2norm_in_kernel = !qk_normalized;
    batch_params.cu_seqlens = cu_seqlens;
    batch_params.cu_seqlens_host = cu_i32;
    if (initial_state.has_value() && initial_state->defined()) {
      batch_params.initial_state = initial_state;
    }
    if (has_initial_state.has_value() && has_initial_state->defined()) {
      batch_params.has_initial_state = has_initial_state;
    }
    if (core_attn_out.is_contiguous()) {
      batch_params.output = core_attn_out;
    }
    batch_params.final_state = final_state;
    torch::Tensor batch_out;
    torch::Tensor batch_final;
    std::tie(batch_out, batch_final) =
        kernel::musa::mate_gated_delta_rule_prefill(batch_params);
    if (!core_attn_out.is_contiguous() ||
        batch_out.data_ptr() != core_attn_out.data_ptr()) {
      core_attn_out.copy_(batch_out);
    }
    return std::make_tuple(core_attn_out.squeeze(0), final_state);
  }

  constexpr int64_t kGdnChunkSize = 64;
  const bool strided_inputs_ok =
      q4.stride(-1) == 1 && k4.stride(-1) == 1 && v4.stride(-1) == 1;

  for (int64_t s = 0; s < num_seqs; ++s) {
    const size_t su = static_cast<size_t>(s);
    const int64_t local_start = cu_i32[su];
    const int64_t local_len = cu_i32[su + 1] - local_start;
    const int64_t seq_global_offset = global_offsets[su];
    std::optional<torch::Tensor> cur_state =
        initial_state.has_value() && initial_state->defined()
            ? std::optional<torch::Tensor>(
                  initial_state->narrow(0, s, 1).contiguous())
            : std::nullopt;
    const auto& targets_s = targets_per_seq[su];
    std::vector<int64_t> cut_points;
    cut_points.reserve(targets_s.size() + 1);
    for (const auto& t : targets_s) {
      const int64_t rel_c =
          static_cast<int64_t>(t.offset_tokens) - seq_global_offset;
      if (cut_points.empty() || cut_points.back() != rel_c) {
        cut_points.push_back(rel_c);
      }
    }
    if (cut_points.empty() || cut_points.back() < local_len) {
      cut_points.push_back(local_len);
    }

    int64_t prev_c = 0;
    size_t target_cursor = 0;
    auto flush_checkpoints_at = [&](int64_t cut_pos,
                                    const torch::Tensor& state_1hvk) {
      while (target_cursor < targets_s.size()) {
        const int64_t rel_t =
            static_cast<int64_t>(targets_s[target_cursor].offset_tokens) -
            seq_global_offset;
        if (rel_t != cut_pos) {
          break;
        }
        torch::Tensor conv_3 = pre_conv_rows.narrow(
            0, local_start + cut_pos - conv_state_len, conv_state_len);
        kernel::musa::store_gdn_int8_checkpoint_from_tensors(
            ssm_cache,
            state_1hvk.squeeze(0),
            conv_3,
            targets_s[target_cursor].ckpt_logical_id);
        ++target_cursor;
      }
    };

    for (size_t cut_idx = 0; cut_idx < cut_points.size();) {
      const bool seg_has_init_mask =
          prev_c == 0 && has_initial_state.has_value() &&
          has_initial_state->defined() && cur_state.has_value() &&
          cur_state->defined();
      int64_t inline_ckpt_c = -1;
      int64_t next_c = cut_points[cut_idx];
      size_t step_cuts = 1;
      if (cut_idx + 1 < cut_points.size() && strided_inputs_ok) {
        const int64_t ckpt_c = cut_points[cut_idx];
        const int64_t ckpt_seg_len = ckpt_c - prev_c;
        if (ckpt_seg_len > 0 && (ckpt_seg_len % kGdnChunkSize == 0) &&
            kernel::musa::mate_gdn_prefill_inline_ckpt_available(
                q4.size(2), v4.size(2), q4.scalar_type(), seg_has_init_mask)) {
          inline_ckpt_c = ckpt_c;
          next_c = cut_points[cut_idx + 1];
          step_cuts = 2;
        }
      }

      const int64_t seg_len = next_c - prev_c;
      CHECK_GT(seg_len, 0);
      auto slice_seq_contig = [&](const torch::Tensor& t) {
        if (t.size(0) == 1 && t.is_contiguous()) {
          return t.squeeze(0)
              .narrow(0, local_start + prev_c, seg_len)
              .unsqueeze(0);
        }
        return t.narrow(1, local_start + prev_c, seg_len);
      };
      kernel::musa::MateGatedDeltaRulePrefillParams seg_params;
      seg_params.q = slice_seq_contig(q4);
      seg_params.k = slice_seq_contig(k4);
      seg_params.v = slice_seq_contig(v4);
      seg_params.g = slice_seq_contig(g4);
      seg_params.beta = slice_seq_contig(beta4);
      seg_params.scale =
          static_cast<float>(1.0 / std::sqrt(static_cast<double>(q4.size(3))));
      seg_params.use_qk_l2norm_in_kernel = !qk_normalized;
      seg_params.cu_seqlens = get_cached_single_seq_cu_seqlens(
          static_cast<int32_t>(seg_len), device);
      seg_params.cu_seqlens_host = {int32_t{0}, static_cast<int32_t>(seg_len)};
      seg_params.initial_state = cur_state;
      if (prev_c == 0 && has_initial_state.has_value() &&
          has_initial_state->defined()) {
        seg_params.has_initial_state = has_initial_state->narrow(0, s, 1);
      }
      torch::Tensor inline_ckpt_state;
      if (inline_ckpt_c >= 0) {
        kernel::musa::wait_gdn_int8_checkpoint_side_stream(ssm_cache);
        inline_ckpt_state = get_reusable_inline_ckpt_state(
            v4.size(2), v4.size(3), k4.size(3), device);
        seg_params.interior_ckpt_chunk_idx =
            static_cast<int32_t>((inline_ckpt_c - prev_c) / kGdnChunkSize - 1);
        seg_params.interior_ckpt_state = inline_ckpt_state;
      }
      torch::Tensor target_out = slice_seq_contig(core_attn_out);
      const bool use_direct_out =
          (seg_len > 0) && target_out.size(0) == 1 &&
          target_out.is_contiguous() &&
          target_out.scalar_type() == seg_params.v.scalar_type() &&
          target_out.device() == seg_params.v.device();
      if (use_direct_out) {
        seg_params.output = target_out;
      }
      const bool is_last_seg = (cut_idx + step_cuts >= cut_points.size());
      if (is_last_seg) {
        seg_params.final_state = final_state.narrow(0, s, 1);
      }
      torch::Tensor seg_out;
      torch::Tensor seg_final;
      std::tie(seg_out, seg_final) =
          kernel::musa::mate_gated_delta_rule_prefill(seg_params);
      if (!use_direct_out || seg_out.data_ptr() != target_out.data_ptr()) {
        core_attn_out.narrow(1, local_start + prev_c, seg_len).copy_(seg_out);
      }
      if (!is_last_seg) {
        cur_state = seg_final.scalar_type() == ssm_cache.scalar_type()
                        ? seg_final.clone()
                        : seg_final.to(ssm_cache.dtype());
      } else {
        cur_state = seg_final;
      }
      if (inline_ckpt_c >= 0) {
        flush_checkpoints_at(inline_ckpt_c, inline_ckpt_state);
      }
      flush_checkpoints_at(next_c, *cur_state);
      prev_c = next_c;
      cut_idx += step_cuts;
    }
  }
  return std::make_tuple(core_attn_out.squeeze(0), final_state);
}

bool musa_gdn_mtp_ckpt_available_op(int64_t num_k_heads,
                                    int64_t num_v_heads,
                                    int64_t seq_len) {
  return kernel::musa::mate_gdn_mtp_checkpoint_module_available(
      num_k_heads, num_v_heads, torch::kBFloat16, seq_len);
}

torch::Tensor musa_gdn_mtp_verify_ckpt_op(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& ssm_state,
    const torch::Tensor& checkpoint_read_indices,
    const torch::Tensor& checkpoint_write_indices,
    double scale) {
  CHECK_EQ(a.dim(), 3);
  const int64_t requests = a.size(0);
  const int64_t width = a.size(1);
  const int64_t num_v_heads = a.size(2);
  const int64_t head_v_dim = ssm_state.size(2);
  const int64_t head_k_dim = ssm_state.size(3);
  const int64_t qk_cols = (mixed_qkv.size(-1) - num_v_heads * head_v_dim) / 2;
  const int64_t num_k_heads = qk_cols / head_k_dim;
  const torch::Tensor flat = mixed_qkv.reshape({requests, width, -1});
  kernel::musa::MateGatedDeltaRuleMtpParams params;
  params.q = flat.narrow(/*dim=*/2, /*start=*/0, qk_cols)
                 .view({requests, width, num_k_heads, head_k_dim});
  params.k = flat.narrow(/*dim=*/2, /*start=*/qk_cols, qk_cols)
                 .view({requests, width, num_k_heads, head_k_dim});
  params.v =
      flat.narrow(/*dim=*/2, /*start=*/2 * qk_cols, num_v_heads * head_v_dim)
          .view({requests, width, num_v_heads, head_v_dim});
  params.A_log = a_log;
  params.a = a;
  params.dt_bias = dt_bias;
  params.b = b;
  params.state = ssm_state;
  params.state_indices = checkpoint_read_indices;
  params.checkpoint_state_indices = checkpoint_write_indices;
  params.output = torch::empty({requests, width, num_v_heads, head_v_dim},
                               mixed_qkv.options());
  params.num_k_heads = num_k_heads;
  params.num_v_heads = num_v_heads;
  params.head_k_dim = head_k_dim;
  params.head_v_dim = head_v_dim;
  params.scale = scale;
  return kernel::musa::mate_gated_delta_rule_mtp(params);
}

std::tuple<torch::Tensor, torch::Tensor> fused_gdn_gating_op(
    const torch::Tensor& a_log,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& dt_bias) {
  kernel::FusedGdnGatingParams params;
  params.A_log = a_log;
  params.a = a;
  params.b = b;
  params.dt_bias = dt_bias;
  auto [g, beta] = kernel::musa::fused_gdn_gating(params);
  return std::make_tuple(std::move(g), std::move(beta));
}

torch::Tensor fp8_block_gemm_nt_op(const torch::Tensor& a,
                                   const torch::Tensor& a_scale,
                                   const torch::Tensor& b,
                                   const torch::Tensor& b_scale,
                                   torch::Tensor out) {
  return kernel::musa::gemm_fp8_nt_groupwise(
      a, b, a_scale, b_scale, out.scalar_type(), out);
}

std::tuple<bool, bool, bool, bool, std::vector<int64_t>>
musa_pcp_step_config_op() {
  const auto& cfg = kernel::musa::get_musa_pcp_step_config();
  return std::make_tuple(cfg.skip_pcp_gather,
                         cfg.pcp_input_is_sharded,
                         cfg.defer_pcp_state_sync,
                         cfg.is_final_prefill_chunk,
                         cfg.selected_token_idxes);
}

std::tuple<bool, std::string, bool> musa_mtp_lm_head_config_op() {
  const auto& cfg = SpeculativeConfig::get_instance();
  return std::make_tuple(cfg.enable_mtp_draft_fp8_lm_head(),
                         cfg.mtp_draft_vocab_path(),
                         cfg.enable_mtp_target_fp8_lm_head());
}


}  // namespace

namespace kernel::musa {

namespace {
thread_local MusaPcpStepConfig g_musa_pcp_step_config;
}  // namespace

const MusaPcpStepConfig& get_musa_pcp_step_config() {
  return g_musa_pcp_step_config;
}

ScopedMusaPcpStepConfig::ScopedMusaPcpStepConfig(MusaPcpStepConfig config)
    : previous_(std::move(g_musa_pcp_step_config)) {
  g_musa_pcp_step_config = std::move(config);
}

ScopedMusaPcpStepConfig::~ScopedMusaPcpStepConfig() {
  g_musa_pcp_step_config = std::move(previous_);
}

bool is_musa_skip_lm_head_gather() { return g_musa_skip_lm_head_gather; }

ScopedMusaSkipLmHeadGather::ScopedMusaSkipLmHeadGather(bool skip)
    : previous_(g_musa_skip_lm_head_gather) {
  g_musa_skip_lm_head_gather = skip;
}

ScopedMusaSkipLmHeadGather::~ScopedMusaSkipLmHeadGather() {
  g_musa_skip_lm_head_gather = previous_;
}

void register_qwen38_def(torch::Library& m) {
  m.def(
      "multi_tensor_pack_bytes(Tensor[] srcs, Tensor(a!) packed_dst) -> bool");
  m.def(
      "multi_tensor_unpack_bytes(Tensor packed_src, Tensor(a!)[] dsts) -> "
      "bool");
  m.def(
      "rescore_top_logits(Tensor input, Tensor weight, Tensor(a!) logits, "
      "int top_k) -> ()");
  m.def("row_argmax_with_values(Tensor input) -> (Tensor, Tensor)");
  m.def(
      "greedy_spec_accept(Tensor global_argmax, Tensor draft_token_ids) -> "
      "Tensor");
  m.def(
      "tp_ipc_all_gather_last_dim(Tensor buffer_ptrs_cpu, Tensor "
      "signal_ptrs_cpu, Tensor input, Tensor(a!) output, int rank, "
      "int world_size, int max_chunk_bytes) -> ()");
  m.def(
      "tp_ipc_argmax_reduce(Tensor buf_pointers, Tensor signal_pointers, "
      "Tensor local_values, Tensor local_indices, Tensor(a!) global_indices, "
      "int id_offset, int rank, int world_size) -> ()");
  m.def("musa_mtp_lm_head_config() -> (bool, str, bool)");
  m.def("musa_skip_lm_head_gather() -> bool");
  m.def("musa_has_active_gdn_singlepass_checkpoints() -> bool");
  m.def(
      "musa_gdn_record_cp2_ownership(int[] live_slots, int[] rank0_lens, "
      "int[] rank1_lens, int conv_state_len) -> ()");
  m.def(
      "musa_gdn_prefill_singlepass(Tensor q, Tensor k, Tensor v, Tensor g, "
      "Tensor beta, Tensor? initial_state, Tensor? has_initial_state, "
      "Tensor cu_seqlens, int[] cu_seqlens_host, Tensor pre_conv_rows, "
      "Tensor ssm_cache, int[] live_slots, int[] global_offsets, "
      "int conv_state_len, bool qk_normalized, "
      "Tensor(a!)? final_state_out=None) -> (Tensor, Tensor)");
  m.def(
      "fused_gdn_gating(Tensor a_log, Tensor a, Tensor b, Tensor dt_bias) -> "
      "(Tensor, Tensor)");
  m.def(
      "per_token_group_quant_fp8(Tensor input, int group_size) -> "
      "(Tensor, Tensor)");
  m.def(
      "musa_gdn_mtp_ckpt_available(int num_k_heads, int num_v_heads, "
      "int seq_len) -> bool");
  m.def(
      "musa_gdn_mtp_verify_ckpt(Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor a_log, Tensor dt_bias, Tensor(a!) ssm_state, "
      "Tensor checkpoint_read_indices, Tensor checkpoint_write_indices, "
      "float scale) -> Tensor");
  m.def(
      "fp8_block_gemm_nt(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, "
      "Tensor(a!) out) -> Tensor");
  m.def(
      "update_gdn_verify_metadata(Tensor read_src, Tensor write_src, Tensor "
      "accepted_src, Tensor(a!) read_dst, Tensor(b!) write_dst, Tensor(c!) "
      "has_initial_dst, Tensor(d!) ckpt_read_dst, Tensor(e!) ckpt_write_dst, "
      "Tensor(f!) conv_idx_dst, Tensor(g!)? conv_idx_i32_dst, Tensor(h!) "
      "conv_acc_dst, int width, int requests, int capacity, bool shared_rw) "
      "-> ()");
  m.def(
      "build_mtp_draft_step_lengths(Tensor kv_seq_lens, Tensor selected_rows, "
      "Tensor(a!) out_step1, Tensor(b!) out_step2) -> ()");
  m.def(
      "build_mtp_draft_step_metadata(Tensor kv_seq_lens, Tensor block_table, "
      "Tensor selected_rows, int page_size, Tensor(a!) out_step1_lens, "
      "Tensor(b!) out_step2_lens, Tensor(c!) out_step1_slots, "
      "Tensor(d!) out_step2_slots) -> ()");
  m.def("musa_pcp_step_config() -> (bool, bool, bool, bool, int[])");
}

void register_qwen38_impl(torch::Library& m) {
  m.impl("multi_tensor_pack_bytes", TORCH_FN(xllm::multi_tensor_pack_bytes_op));
  m.impl("multi_tensor_unpack_bytes",
         TORCH_FN(xllm::multi_tensor_unpack_bytes_op));
  m.impl("rescore_top_logits", TORCH_FN(xllm::rescore_top_logits_op));
  m.impl("row_argmax_with_values", TORCH_FN(xllm::row_argmax_with_values_op));
  m.impl("greedy_spec_accept",
         TORCH_FN(xllm::kernel::musa::greedy_spec_accept));
  m.impl("update_gdn_verify_metadata",
         TORCH_FN(xllm::update_gdn_verify_metadata_op));
  m.impl("build_mtp_draft_step_lengths",
         TORCH_FN(xllm::build_mtp_draft_step_lengths_op));
  m.impl("build_mtp_draft_step_metadata",
         TORCH_FN(xllm::build_mtp_draft_step_metadata_op));
  m.impl("tp_ipc_all_gather_last_dim",
         TORCH_FN(xllm::tp_ipc_all_gather_last_dim_op));
  m.impl("tp_ipc_argmax_reduce", TORCH_FN(xllm::tp_ipc_argmax_reduce_op));
  m.impl("musa_gdn_prefill_singlepass",
         TORCH_FN(xllm::musa_gdn_prefill_singlepass_op));
  m.impl("musa_gdn_mtp_verify_ckpt",
         TORCH_FN(xllm::musa_gdn_mtp_verify_ckpt_op));
  m.impl("fp8_block_gemm_nt", TORCH_FN(xllm::fp8_block_gemm_nt_op));
  m.impl("fused_gdn_gating", TORCH_FN(xllm::fused_gdn_gating_op));
  m.impl("per_token_group_quant_fp8",
         TORCH_FN(xllm::kernel::musa::per_token_group_quant_fp8));
}

void register_qwen38_composite(torch::Library& m) {
  m.impl("musa_mtp_lm_head_config", TORCH_FN(xllm::musa_mtp_lm_head_config_op));
  m.impl("musa_skip_lm_head_gather",
         TORCH_FN(xllm::kernel::musa::is_musa_skip_lm_head_gather));
  m.impl("musa_has_active_gdn_singlepass_checkpoints",
         TORCH_FN(xllm::musa_has_active_gdn_singlepass_checkpoints_op));
  m.impl("musa_gdn_record_cp2_ownership",
         TORCH_FN(xllm::musa_gdn_record_cp2_ownership_op));
  m.impl("musa_gdn_mtp_ckpt_available",
         TORCH_FN(xllm::musa_gdn_mtp_ckpt_available_op));
  m.impl("musa_pcp_step_config", TORCH_FN(xllm::musa_pcp_step_config_op));
}

}  // namespace kernel::musa
}  // namespace xllm
