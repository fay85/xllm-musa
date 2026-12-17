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

// Registers torch.ops.xllm_ops for the MUSA dispatcher key. The device
// kernels live in this directory or in shared CUDA sources compiled into the
// MUSA library; this file only binds those kernel::musa entry points.

#include "core/kernels/musa/musa_ops_library.h"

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

}  // namespace kernel::musa

namespace {

torch::Tensor rms_norm(const torch::Tensor& input,
                       const torch::Tensor& weight,
                       double eps) {
  auto output = torch::empty_like(input);
  auto rms_weight = weight;
  kernel::musa::rms_norm(output, input, rms_weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  auto rms_weight = weight;
  kernel::musa::fused_add_rms_norm(input, residual, rms_weight, eps);
  return std::make_tuple(input, residual);
}

torch::Tensor silu_and_mul(const torch::Tensor& input) {
  auto sizes = input.sizes().vec();
  CHECK(!sizes.empty() && sizes.back() % 2 == 0)
      << "silu_and_mul: last dim must be even, got " << input.sizes();
  sizes.back() /= 2;
  auto output = torch::empty(sizes, input.options());
  kernel::musa::active(output, input, "silu", /*is_gated=*/true);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> moe_fused_topk(
    const torch::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::string& scoring_func) {
  CHECK_EQ(gating_output.dim(), 2) << "MoE gating output must be a matrix";
  CHECK_GT(topk, 0) << "MoE topk must be positive";
  CHECK_LE(topk, gating_output.size(1)) << "MoE topk exceeds the expert count";
  auto logits = gating_output;
  return kernel::musa::moe_fused_topk(
      logits, topk, renormalize, std::nullopt, scoring_func);
}

torch::Tensor fused_qk_norm_rope(torch::Tensor& qkv,
                                 int64_t num_heads_q,
                                 int64_t num_heads_k,
                                 int64_t num_heads_v,
                                 int64_t head_dim,
                                 double eps,
                                 const torch::Tensor& q_weight,
                                 const torch::Tensor& k_weight,
                                 const torch::Tensor& cos_sin_cache,
                                 bool interleaved,
                                 const torch::Tensor& position_ids,
                                 int64_t k_head_offset) {
  kernel::musa::fused_qk_norm_rope(qkv,
                                   num_heads_q,
                                   num_heads_k,
                                   num_heads_v,
                                   head_dim,
                                   eps,
                                   q_weight,
                                   k_weight,
                                   cos_sin_cache,
                                   interleaved,
                                   position_ids,
                                   k_head_offset);
  return qkv;
}

torch::Tensor fused_qk_norm_rope_with_cache_op(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    bool interleaved,
    const torch::Tensor& position_ids,
    int64_t k_head_offset,
    torch::Tensor& k_cache,
    torch::Tensor& v_cache,
    const torch::Tensor& slot_mapping) {
  kernel::musa::fused_qk_norm_rope_with_cache(qkv,
                                              num_heads_q,
                                              num_heads_kv,
                                              head_dim,
                                              eps,
                                              q_weight,
                                              k_weight,
                                              cos_sin_cache,
                                              interleaved,
                                              position_ids,
                                              k_head_offset,
                                              k_cache,
                                              v_cache,
                                              slot_mapping);
  return qkv;
}

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_op(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved) {
  return kernel::musa::fused_qk_norm_partial_mrope(qkv,
                                                   num_heads_q,
                                                   num_heads_k,
                                                   head_dim,
                                                   rotary_dim,
                                                   eps,
                                                   q_weight,
                                                   k_weight,
                                                   cos_sin_cache,
                                                   positions,
                                                   k_head_offset,
                                                   mrope_section,
                                                   mrope_interleaved);
}

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_fp8_op(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved,
    std::optional<torch::Tensor> k_cache,
    std::optional<torch::Tensor> v_cache,
    std::optional<torch::Tensor> slot_mapping) {
  return kernel::musa::fused_qk_norm_partial_mrope_fp8(qkv,
                                                       num_heads_q,
                                                       num_heads_k,
                                                       head_dim,
                                                       rotary_dim,
                                                       eps,
                                                       q_weight,
                                                       k_weight,
                                                       cos_sin_cache,
                                                       positions,
                                                       k_head_offset,
                                                       mrope_section,
                                                       mrope_interleaved,
                                                       std::move(k_cache),
                                                       std::move(v_cache),
                                                       std::move(slot_mapping));
}

std::tuple<torch::Tensor, torch::Tensor> gather_fp8_paged_kv_contiguous_op(
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& seqused_k) {
  auto [k_contig, v_contig] = kernel::musa::gather_fp8_paged_kv_contiguous(
      k_cache, v_cache, page_table, seqused_k);
  return std::make_tuple(std::move(k_contig), std::move(v_contig));
}

torch::Tensor reshape_paged_cache_op(const torch::Tensor& slot_mapping,
                                     const torch::Tensor& keys,
                                     const torch::Tensor& values,
                                     torch::Tensor& key_cache,
                                     torch::Tensor& value_cache) {
  kernel::musa::reshape_paged_cache(
      slot_mapping, keys, values, key_cache, value_cache);
  return key_cache;
}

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

torch::Tensor causal_conv1d_decode_op(torch::Tensor x,
                                      torch::Tensor conv_state,
                                      torch::Tensor weight,
                                      torch::Tensor state_indices,
                                      torch::Tensor query_start_loc) {
  xllm::kernel::CausalConv1dUpdateParams params;
  params.x = std::move(x);
  params.conv_state = std::move(conv_state);
  params.weight = std::move(weight);
  params.conv_state_indices = std::move(state_indices);
  params.query_start_loc = std::move(query_start_loc);
  params.max_query_len = 1;
  CHECK_EQ(params.x.dim(), 2);
  CHECK_EQ(params.x.size(0), params.conv_state_indices->size(0));
  CHECK_EQ(params.query_start_loc->dim(), 1);
  CHECK_EQ(params.query_start_loc->numel(), params.x.size(0) + 1);
  // Providing output storage selects the native fused decode kernel instead
  // of the composed tensor reference path.
  torch::Tensor output = torch::empty(params.x.sizes(), params.x.options());
  return xllm::kernel::musa::causal_conv1d_update(params, output);
}

torch::Tensor causal_conv1d_prefill_op(const torch::Tensor& x,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& conv_state,
                                       const torch::Tensor& state_indices,
                                       const torch::Tensor& has_initial_state,
                                       const torch::Tensor& cu_seqlens) {
  return kernel::musa::causal_conv1d_prefill(x,
                                             weight,
                                             conv_state,
                                             std::nullopt,
                                             cu_seqlens,
                                             state_indices,
                                             has_initial_state,
                                             /*silu_activation=*/true);
}

torch::Tensor rms_norm_gated_op(torch::Tensor x,
                                torch::Tensor weight,
                                torch::Tensor z,
                                double eps) {
  xllm::kernel::GatedLayerNormParams params;
  params.x = std::move(x);
  params.weight = std::move(weight);
  params.bias = torch::Tensor();
  params.eps = eps;
  params.z = std::move(z);
  params.group_size = -1;
  params.norm_before_gate = true;
  params.is_rms_norm = true;
  return xllm::kernel::musa::gated_layer_norm(params, std::nullopt);
}

torch::Tensor gemma_rms_norm_op(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                double eps) {
  torch::Tensor output = torch::empty_like(input);
  kernel::musa::gemma_rms_norm(output, input, weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_gemma_rms_norm_op(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  torch::Tensor rms_weight = weight;
  kernel::musa::fused_add_gemma_rms_norm(input, residual, rms_weight, eps);
  return {input, residual};
}

}  // namespace

namespace kernel::musa {

bool is_musa_skip_lm_head_gather() { return g_musa_skip_lm_head_gather; }

ScopedMusaSkipLmHeadGather::ScopedMusaSkipLmHeadGather(bool skip)
    : previous_(g_musa_skip_lm_head_gather) {
  g_musa_skip_lm_head_gather = skip;
}

ScopedMusaSkipLmHeadGather::~ScopedMusaSkipLmHeadGather() {
  g_musa_skip_lm_head_gather = previous_;
}

}  // namespace kernel::musa

void ensure_xllm_ops_registered() {}

}  // namespace xllm

TORCH_LIBRARY(xllm_ops, m) {
  m.def("gdn_gate_projection(Tensor input, Tensor weight) -> Tensor");
  m.def("tp_norm_signal_size() -> int");
  m.def(
      "tp_all_reduce(Tensor rank_data, Tensor partial_pointers, Tensor "
      "signal_pointers, Tensor(a!) input, "
      "int rank, int world_size) -> Tensor(a)");
  m.def(
      "tp_norm_staging_view(Tensor rank_data, int rank, int rows, "
      "int hidden, Device device) -> Tensor");
  m.def(
      "tp_all_reduce_gemma_rms_norm(Tensor rank_data, Tensor partial_pointers, "
      "Tensor signal_pointers, Tensor input, Tensor residual, Tensor weight, "
      "int staging_pointer, int rank, int world_size, float eps, "
      "bool quantized=False, bool skip_end_barrier=False) -> "
      "(Tensor, Tensor, Tensor?)");
  m.def(
      "tp_all_reduce_gemma_rms_norm_quant_out(Tensor rank_data, "
      "Tensor partial_pointers, Tensor signal_pointers, Tensor input, "
      "Tensor(a!) residual, Tensor(b!) residual_out, Tensor(c!) output_q, "
      "Tensor(d!) output_s, Tensor(e!)? normed_bf16_out, Tensor weight, "
      "int staging_pointer, int rank, int world_size, float eps, "
      "bool skip_end_barrier=False) -> ()");
  m.def(
      "causal_conv1d_spec_verify(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor num_accepted_tokens) -> Tensor");
  m.def(
      "causal_conv1d_decode(Tensor x, Tensor(a!) conv_state, Tensor weight, "
      "Tensor state_indices, Tensor query_start_loc) -> "
      "Tensor");
  m.def(
      "causal_conv1d_prefill(Tensor x, Tensor weight, Tensor(a!) conv_state, "
      "Tensor state_indices, Tensor has_initial_state, Tensor cu_seqlens) -> "
      "Tensor");
  m.def(
      "gdn_prefill_conv_norm(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor has_initial_state, Tensor "
      "cu_seqlens, "
      "int key_heads) -> (Tensor, Tensor, Tensor)");
  m.def(
      "rms_norm_gated(Tensor x, Tensor weight, Tensor z, float eps) -> "
      "Tensor");
  m.def("gemma_rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "gemma_rms_norm_fp8(Tensor input, Tensor weight, float eps, "
      "Tensor(a!)? residual=None, bool keep_hidden=False) -> "
      "(Tensor, Tensor, Tensor?)");
  m.def(
      "fused_add_gemma_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");

  m.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");
  m.def("silu_and_mul(Tensor input) -> Tensor");
  m.def(
      "moe_fused_topk(Tensor gating_output, int topk, bool renormalize, str "
      "scoring_func) -> (Tensor, Tensor)");
  m.def(
      "fused_qk_norm_rope(Tensor(a!) qkv, int num_heads_q, int num_heads_k, "
      "int num_heads_v, int head_dim, float eps, Tensor q_weight, Tensor "
      "k_weight, Tensor cos_sin_cache, bool interleaved, Tensor position_ids, "
      "int k_head_offset=0) -> Tensor");
  m.def(
      "fused_qk_norm_rope_with_cache(Tensor(a!) qkv, int num_heads_q, "
      "int num_heads_kv, int head_dim, float eps, Tensor q_weight, Tensor "
      "k_weight, Tensor cos_sin_cache, bool interleaved, Tensor position_ids, "
      "int k_head_offset, Tensor(b!) k_cache, Tensor(c!) v_cache, "
      "Tensor slot_mapping) -> Tensor(a)");
  m.def(
      "fused_qk_norm_partial_mrope(Tensor qkv, int num_heads_q, "
      "int num_heads_k, int head_dim, int rotary_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor positions, int k_head_offset, int[] mrope_section, "
      "bool mrope_interleaved) -> (Tensor, Tensor)");
  m.def(
      "fused_qk_norm_partial_mrope_fp8(Tensor qkv, int num_heads_q, "
      "int num_heads_k, int head_dim, int rotary_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor positions, int k_head_offset, int[] mrope_section, "
      "bool mrope_interleaved, Tensor(a!)? k_cache=None, "
      "Tensor(b!)? v_cache=None, Tensor? slot_mapping=None) -> "
      "(Tensor, Tensor)");
  m.def("query_cast_fp8_e4m3(Tensor query) -> Tensor");
  m.def(
      "gather_fp8_paged_kv_contiguous(Tensor k_cache, Tensor v_cache, "
      "Tensor page_table, Tensor seqused_k) -> (Tensor, Tensor)");
  m.def(
      "fa3_fp8_contig_gqa6_gate_quant(Tensor q, Tensor k_contig, "
      "Tensor v_contig, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_q, float scale, Tensor gate) -> (Tensor, Tensor)");
  m.def(
      "fused_mul_sigmoid_gate_quant_fp8(Tensor input, Tensor gate) -> "
      "(Tensor, Tensor)");
  m.def(
      "fused_gated_rms_norm_quant_fp8(Tensor input, Tensor gate, "
      "Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def(
      "fused_swiglu_quant_fp8(Tensor input, int group_size=128) -> "
      "(Tensor, Tensor)");
  m.def(
      "skinny_bf16_gemm(Tensor input, Tensor weight, Tensor(a!) output) -> ()");
  m.def(
      "fp8_skinny_gemm(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, "
      "Tensor(a!) out) -> ()");
  m.def(
      "causal_conv1d_mtp_verify_with_projection(Tensor x, Tensor weight, "
      "Tensor(a!) conv_state, Tensor cache_indices, Tensor "
      "num_accepted_tokens, "
      "Tensor(b!) output, Tensor proj_input, Tensor proj_weight, "
      "Tensor(c!) proj_output) -> ()");
  m.def(
      "reshape_paged_cache(Tensor slot_mapping, Tensor keys, Tensor values, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor");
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
  m.def("musa_pcp_step_config() -> (bool, bool, bool, bool, int[])");
}

TORCH_LIBRARY_IMPL(xllm_ops, PrivateUse1, m) {
  m.impl("tp_all_reduce", TORCH_FN(xllm::kernel::musa::tp_all_reduce));
  m.impl("gdn_gate_projection",
         TORCH_FN(xllm::kernel::musa::gdn_gate_projection));
  m.impl("tp_all_reduce_gemma_rms_norm",
         TORCH_FN(xllm::kernel::musa::tp_all_reduce_gemma_rms_norm));
  m.impl("causal_conv1d_spec_verify",
         TORCH_FN(xllm::kernel::musa::causal_conv1d_spec_verify));
  m.impl("causal_conv1d_decode", TORCH_FN(xllm::causal_conv1d_decode_op));
  m.impl("causal_conv1d_prefill", TORCH_FN(xllm::causal_conv1d_prefill_op));
  m.impl("gdn_prefill_conv_norm",
         TORCH_FN(xllm::kernel::musa::gdn_prefill_conv_norm));
  m.impl("rms_norm_gated", TORCH_FN(xllm::rms_norm_gated_op));
  m.impl("gemma_rms_norm", TORCH_FN(xllm::gemma_rms_norm_op));
  m.impl("gemma_rms_norm_fp8",
         TORCH_FN(xllm::kernel::musa::gemma_rms_norm_fp8));
  m.impl("fused_add_gemma_rms_norm",
         TORCH_FN(xllm::fused_add_gemma_rms_norm_op));

  m.impl("rms_norm", TORCH_FN(xllm::rms_norm));
  m.impl("fused_add_rms_norm", TORCH_FN(xllm::fused_add_rms_norm));
  m.impl("silu_and_mul", TORCH_FN(xllm::silu_and_mul));
  m.impl("moe_fused_topk", TORCH_FN(xllm::moe_fused_topk));
  m.impl("tp_all_reduce_gemma_rms_norm_quant_out",
         TORCH_FN(xllm::kernel::musa::tp_all_reduce_gemma_rms_norm_quant_out));
  m.impl("fused_qk_norm_rope", TORCH_FN(xllm::fused_qk_norm_rope));
  m.impl("fused_qk_norm_rope_with_cache",
         TORCH_FN(xllm::fused_qk_norm_rope_with_cache_op));
  m.impl("fused_qk_norm_partial_mrope",
         TORCH_FN(xllm::fused_qk_norm_partial_mrope_op));
  m.impl("fused_qk_norm_partial_mrope_fp8",
         TORCH_FN(xllm::fused_qk_norm_partial_mrope_fp8_op));
  m.impl("query_cast_fp8_e4m3",
         TORCH_FN(xllm::kernel::musa::query_cast_fp8_e4m3));
  m.impl("gather_fp8_paged_kv_contiguous",
         TORCH_FN(xllm::gather_fp8_paged_kv_contiguous_op));
  m.impl("fa3_fp8_contig_gqa6_gate_quant",
         TORCH_FN(xllm::kernel::musa::fa3_fp8_contig_gqa6_gate_quant));
  m.impl("fused_mul_sigmoid_gate_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_mul_sigmoid_gate_quant_fp8));
  m.impl("fused_gated_rms_norm_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_gated_rms_norm_quant_fp8));
  m.impl("fused_swiglu_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_swiglu_quant_fp8));
  m.impl("skinny_bf16_gemm", TORCH_FN(xllm::kernel::musa::skinny_bf16_gemm));
  m.impl("fp8_skinny_gemm", TORCH_FN(xllm::kernel::musa::fp8_skinny_gemm));
  m.impl(
      "causal_conv1d_mtp_verify_with_projection",
      TORCH_FN(xllm::kernel::musa::causal_conv1d_mtp_verify_with_projection));
  m.impl("reshape_paged_cache", TORCH_FN(xllm::reshape_paged_cache_op));
  m.impl("multi_tensor_pack_bytes", TORCH_FN(xllm::multi_tensor_pack_bytes_op));
  m.impl("multi_tensor_unpack_bytes",
         TORCH_FN(xllm::multi_tensor_unpack_bytes_op));
  m.impl("rescore_top_logits", TORCH_FN(xllm::rescore_top_logits_op));
  m.impl("row_argmax_with_values", TORCH_FN(xllm::row_argmax_with_values_op));
  m.impl("greedy_spec_accept",
         TORCH_FN(xllm::kernel::musa::greedy_spec_accept));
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

TORCH_LIBRARY_IMPL(xllm_ops, CompositeExplicitAutograd, m) {
  m.impl("tp_norm_staging_view",
         TORCH_FN(xllm::kernel::musa::tp_norm_staging_view));
  m.impl("tp_norm_signal_size",
         TORCH_FN(xllm::kernel::musa::tp_norm_signal_size));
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
