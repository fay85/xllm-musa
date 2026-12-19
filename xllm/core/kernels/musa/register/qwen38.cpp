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

#include <array>
#include <cmath>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kernels/musa/gdn_int8_checkpoint.h"
#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm {
namespace {

bool musa_has_active_gdn_singlepass_checkpoints_op() {
  return kernel::musa::has_active_gdn_singlepass_checkpoints();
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

torch::Tensor fp8_block_gemm_nt_op(const torch::Tensor& a,
                                   const torch::Tensor& a_scale,
                                   const torch::Tensor& b,
                                   const torch::Tensor& b_scale,
                                   torch::Tensor out) {
  return kernel::musa::gemm_fp8_nt_groupwise(
      a, b, a_scale, b_scale, out.scalar_type(), out);
}

}  // namespace

namespace kernel::musa {

void register_qwen38_def(torch::Library& m) {
  m.def("musa_has_active_gdn_singlepass_checkpoints() -> bool");
  m.def(
      "musa_gdn_prefill_singlepass(Tensor q, Tensor k, Tensor v, Tensor g, "
      "Tensor beta, Tensor? initial_state, Tensor? has_initial_state, "
      "Tensor cu_seqlens, int[] cu_seqlens_host, Tensor pre_conv_rows, "
      "Tensor ssm_cache, int[] live_slots, int[] global_offsets, "
      "int conv_state_len, bool qk_normalized, "
      "Tensor(a!)? final_state_out=None) -> (Tensor, Tensor)");
  m.def(
      "per_token_group_quant_fp8(Tensor input, int group_size) -> "
      "(Tensor, Tensor)");
  m.def(
      "fp8_block_gemm_nt(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, "
      "Tensor(a!) out) -> Tensor");
}

void register_qwen38_impl(torch::Library& m) {
  m.impl("musa_gdn_prefill_singlepass",
         TORCH_FN(xllm::musa_gdn_prefill_singlepass_op));
  m.impl("fp8_block_gemm_nt", TORCH_FN(xllm::fp8_block_gemm_nt_op));
  m.impl("per_token_group_quant_fp8",
         TORCH_FN(xllm::kernel::musa::per_token_group_quant_fp8));
}

void register_qwen38_composite(torch::Library& m) {
  m.impl("musa_has_active_gdn_singlepass_checkpoints",
         TORCH_FN(xllm::musa_has_active_gdn_singlepass_checkpoints_op));
}

}  // namespace kernel::musa
}  // namespace xllm
