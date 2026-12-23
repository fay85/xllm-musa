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

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/instance_role_util.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/parallel_state/musa/dsv41_custom_all_reduce.h"
#include "core/framework/sampling/sampler.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/runtime/dflash_worker_impl.h"
#include "core/runtime/dspark_worker_impl.h"
#include "core/runtime/params_utils.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

bool has_tree_incompatible_sampling(const SamplingParameters& sampling) {
  if (sampling.sampling_mode != SamplingMode::GREEDY) {
    const bool ng_supported =
        !sampling.use_beam_search && !sampling.logprobs &&
        !sampling.logprob_token_ids.defined() &&
        !sampling.filter_mask.defined() && !sampling.filter_bitmask.defined() &&
        sampling.top_k.defined() && sampling.all_valid_small_topk &&
        sampling.max_top_k >= 1 && sampling.max_top_k <= 256 &&
        sampling.do_sample.defined();
    return !ng_supported;
  }
  return sampling.sampling_mode != SamplingMode::GREEDY ||
         sampling.use_beam_search || sampling.frequency_penalties.defined() ||
         sampling.presence_penalties.defined() ||
         sampling.repetition_penalties.defined() ||
         sampling.unique_token_ids.defined() ||
         sampling.filter_mask.defined() || sampling.filter_bitmask.defined();
}

}  // namespace

bool DFlashWorkerImpl::use_single_stream_spec_prepare() const {
  return util::is_deepseek_v41_model_type(
      impl_->context_.get_model_args().model_type());
}

bool DFlashWorkerImpl::should_use_cache_only_prefill(
    const ForwardInput& input) const {
  const ModelInputParams& params = input.input_params;
  const std::vector<int32_t>& next_ids = params.embedding.extra_token_ids;
  const bool has_next = next_ids.size() == 1 && next_ids.front() >= 0;
  const bool has_samples = input.sampling_params.selected_token_idxes.defined();
  const bool cache_only_prefill =
      ModelConfig::get_instance().enable_swa_bounded_replay() &&
      (options_.kv_cache_transfer_mode() != "PUSH" ||
       input.transfer_kv_infos.empty()) &&
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      params.meta.num_sequences == 1 && has_next && !has_samples &&
      input.token_ids.numel() > 512;
  if (cache_only_prefill) {
    LOG_FIRST_N(INFO, 4) << "V41_PY_CACHE_ONLY_PREFILL_ACTIVE tokens="
                         << input.token_ids.numel();
  }
  return cache_only_prefill;
}

bool DFlashWorkerImpl::should_skip_unused_dsv41_embedding_cache() const {
  return !enable_schedule_overlap() && !requires_full_target_replay() &&
         SpeculativeConfig::is_dspark_algorithm(
             options_.speculative_algorithm()) &&
         ModelConfig::is_python_v2_model_impl(
             ModelConfig::get_instance().model_impl()) &&
         util::is_deepseek_v41_model_type(
             impl_->context_.get_model_args().model_type());
}

bool DFlashWorkerImpl::try_narrow_dsv41_prefill_context_tail(
    const ForwardInput& processed_target_input,
    const torch::Tensor& embeddings,
    const torch::Tensor& restore_index,
    const torch::Tensor& draft_context_rows,
    int64_t& full_prefill_tokens,
    bool& is_compact_prefill_tail,
    torch::Tensor& wkv_emb,
    torch::Tensor& wkv_pos,
    torch::Tensor& context_cache_slots) {
  if (restore_index.defined() || !embeddings.defined() ||
      embeddings.size(0) <= 0 ||
      !util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type())) {
    return false;
  }
  const int64_t window_size = impl_->context_.get_model_args().window_size();
  const ModelInputParams& wkv_params = processed_target_input.input_params;
  is_compact_prefill_tail = is_dsv41_compact_prefill_tail(
      wkv_params, window_size, embeddings.size(0), &full_prefill_tokens);
  if (draft_context_rows.defined()) {
    return false;
  }
  const int32_t num_wkv_sequences = wkv_params.meta.num_sequences;
  const std::vector<int32_t>& wkv_q_seq_lens =
      wkv_params.attention.host.q_seq_lens;
  if (num_wkv_sequences < 1 || window_size <= 0 ||
      wkv_q_seq_lens.size() != static_cast<size_t>(num_wkv_sequences + 1) ||
      (static_cast<int64_t>(wkv_q_seq_lens.back()) != embeddings.size(0) &&
       !is_compact_prefill_tail)) {
    return false;
  }
  bool any_longer = false;
  for (int32_t seq_idx = 0; seq_idx < num_wkv_sequences; ++seq_idx) {
    if (static_cast<int64_t>(wkv_q_seq_lens[seq_idx + 1] -
                             wkv_q_seq_lens[seq_idx]) > window_size) {
      any_longer = true;
      break;
    }
  }
  if (!any_longer) {
    return false;
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  const bool use_swa_slots = wkv_params.has_swa_block_table();
  std::vector<int32_t> grouped_swa_slots;
  if (use_swa_slots) {
    grouped_swa_slots = build_grouped_prefill_swa_slots(
        processed_target_input,
        draft_swa_cache_enabled_ ? block_size() : options_.block_size(),
        draft_swa_cache_enabled_);
    CHECK_EQ(static_cast<int64_t>(grouped_swa_slots.size()),
             full_prefill_tokens);
  }
  if (num_wkv_sequences == 1) {
    const int64_t seq_len = full_prefill_tokens;
    const int64_t tail_len = std::min(seq_len, window_size);
    const int64_t tail_offset = seq_len - tail_len;
    wkv_emb =
        is_compact_prefill_tail
            ? embeddings
            : embeddings.narrow(/*dim=*/0, tail_offset, tail_len).contiguous();
    wkv_pos = processed_target_input.positions
                  .narrow(/*dim=*/0, tail_offset, tail_len)
                  .contiguous();
    if (use_swa_slots) {
      std::vector<int32_t> tail_slots(grouped_swa_slots.begin() + tail_offset,
                                      grouped_swa_slots.end());
      context_cache_slots =
          dflash_detail::cpu_int_vec_to_device(tail_slots, device_);
    } else {
      CHECK(context_cache_slots.defined());
      context_cache_slots =
          context_cache_slots.narrow(/*dim=*/0, tail_offset, tail_len)
              .contiguous();
    }
  } else {
    std::vector<torch::Tensor> emb_parts;
    std::vector<torch::Tensor> pos_parts;
    std::vector<torch::Tensor> slot_parts;
    std::vector<int32_t> tail_slots;
    emb_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    pos_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    if (use_swa_slots) {
      tail_slots.reserve(static_cast<size_t>(num_wkv_sequences) *
                         static_cast<size_t>(window_size));
    } else {
      CHECK(context_cache_slots.defined());
      slot_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    }
    for (int32_t seq_idx = 0; seq_idx < num_wkv_sequences; ++seq_idx) {
      const int64_t seq_start = static_cast<int64_t>(wkv_q_seq_lens[seq_idx]);
      const int64_t seq_len =
          static_cast<int64_t>(wkv_q_seq_lens[seq_idx + 1]) - seq_start;
      const int64_t tail_len = std::min(seq_len, window_size);
      const int64_t tail_offset = seq_start + seq_len - tail_len;
      if (!is_compact_prefill_tail) {
        emb_parts.emplace_back(
            embeddings.narrow(/*dim=*/0, tail_offset, tail_len));
      }
      pos_parts.emplace_back(processed_target_input.positions.narrow(
          /*dim=*/0, tail_offset, tail_len));
      if (use_swa_slots) {
        tail_slots.insert(tail_slots.end(),
                          grouped_swa_slots.begin() + tail_offset,
                          grouped_swa_slots.begin() + tail_offset + tail_len);
      } else {
        slot_parts.emplace_back(
            context_cache_slots.narrow(/*dim=*/0, tail_offset, tail_len));
      }
    }
    wkv_emb = is_compact_prefill_tail ? embeddings
                                      : torch::cat(emb_parts, 0).contiguous();
    wkv_pos = torch::cat(pos_parts, 0).contiguous();
    if (use_swa_slots) {
      context_cache_slots =
          dflash_detail::cpu_int_vec_to_device(tail_slots, device_);
    } else {
      context_cache_slots = torch::cat(slot_parts, 0).contiguous();
    }
  }
  return true;
}

void DFlashWorkerImpl::maybe_remap_prefill_bootstrap_idxes(
    bool is_compact_prefill_tail,
    const ModelInputParams& params,
    int64_t embeddings_rows,
    torch::Tensor& selected_for_bootstrap) const {
  if (!is_compact_prefill_tail) {
    return;
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  selected_for_bootstrap = remap_dsv41_prefill_tail_selected_idxes(
      selected_for_bootstrap,
      params,
      impl_->context_.get_model_args().window_size(),
      embeddings_rows);
}

bool DFlashWorkerImpl::should_use_per_request_spec_verify(
    const ForwardInput& input,
    bool dsv41_tree_verify) const {
  // DSV4.1 native verification consumes one q=(gamma+1) block per request;
  // tokenwise expansion loses the request's grouped KV tables and transaction.
  return target_is_hybrid_recurrent_ || dsv41_tree_verify ||
         (options_.backend() == "vlm" && options_.dp_size() == 1 &&
          SpeculativeConfig::is_dspark_algorithm(
              options_.speculative_algorithm()) &&
          util::is_deepseek_v41_model_type(
              impl_->context_.get_model_args().model_type()) &&
          ModelConfig::is_python_v2_model_impl(
              ModelConfig::get_instance().model_impl()) &&
          !input.input_params.meta.is_graph_warmup);
}

void DFlashWorkerImpl::strip_redundant_penalty_history_for_validate(
    ForwardInput& prepared_input) const {
  if (prepared_input.sampling_params.penalty_slot_ids.defined()) {
    // Step-0 unique token history is consumed once by
    // prepare_gpu_penalty_table_for_step from `input`; avoid 6x GPU
    // repeat_interleave inside SpeculativeWorkerImpl::prepare_validate_inputs.
    prepared_input.sampling_params.unique_token_ids = torch::Tensor();
    prepared_input.sampling_params.unique_token_counts = torch::Tensor();
    prepared_input.sampling_params.unique_token_ids_lens = torch::Tensor();
  }
}

bool DFlashWorkerImpl::should_expand_dsv41_verify_sampling(
    const ForwardInput& validate_input) const {
  return !validate_input.sampling_params.penalty_slot_ids.defined();
}

bool DFlashWorkerImpl::try_fast_dspark_query_prepare(
    const ForwardInput& input,
    ForwardInput& query_input) const {
  const bool fast_dspark_qprep =
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      !enable_schedule_overlap() && options_.num_speculative_tokens() == 5 &&
      SpeculativeConfig::is_dspark_algorithm(
          options_.speculative_algorithm()) &&
      !input.input_params.meta.is_graph_warmup &&
      input.json_object_states.empty() &&
      // Draft query sampling is always forced greedy below when probabilistic
      // draft is off, so non-greedy target requests can safely take this path.
      (input.sampling_params.sampling_mode == SamplingMode::GREEDY ||
       !options_.enable_probabilistic_draft()) &&
      !input.sampling_params.use_beam_search && !input.sampling_params.logprobs;
  if (!fast_dspark_qprep) {
    return false;
  }
  force_greedy_draft_sampling(query_input.sampling_params);
  query_input.runtime_.device_tensors_ready = true;
  return true;
}

void DFlashWorkerImpl::configure_deferred_sample_verify_gate(
    const ForwardInput& input,
    ForwardInput& validate_input,
    const ForwardOutput& draft_output,
    const torch::Tensor& draft_token_ids,
    int64_t num_sequences,
    int64_t num_verify_tokens,
    bool async_output,
    bool has_json_states) const {
  const auto& sp = input.sampling_params;
  const auto& vsp = validate_input.sampling_params;
  const auto dev = device_.unwrap();
  auto ok_sp_dev = [&](const torch::Tensor& t) -> bool {
    return !t.defined() || t.is_cpu() || t.device() == dev;
  };
  const bool use_gpu_penalty_table =
      sp.penalty_slot_ids.defined() && ok_sp_dev(sp.penalty_slot_ids) &&
      sp.penalty_slot_ids.numel() >= num_sequences &&
      sp.penalty_slot_ids.scalar_type() == torch::kInt32 &&
      ok_sp_dev(sp.frequency_penalties) && ok_sp_dev(sp.presence_penalties) &&
      ok_sp_dev(sp.repetition_penalties) && ok_sp_dev(sp.penalty_init_mask);
  const bool no_penalties =
      !sp.unique_token_ids.defined() && !vsp.unique_token_ids.defined() &&
      !sp.frequency_penalties.defined() && !sp.presence_penalties.defined() &&
      !sp.repetition_penalties.defined();
  const bool can_use_sample_verify_graph =
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      !async_output && !has_json_states &&
      !input.input_params.meta.is_graph_warmup &&
      sp.sampling_mode != SamplingMode::GREEDY &&
      vsp.sampling_mode != SamplingMode::GREEDY &&
      (no_penalties || use_gpu_penalty_table) && !sp.logprobs &&
      !sp.use_beam_search && !sp.is_embeddings &&
      !sp.logprob_token_ids.defined() && !sp.filter_bitmask.defined() &&
      !sp.filter_mask.defined() && sp.top_k.defined() &&
      sp.all_valid_small_topk && sp.max_top_k >= 1 && sp.max_top_k <= 256 &&
      sp.do_sample.defined() && ok_sp_dev(sp.top_k) &&
      ok_sp_dev(sp.do_sample) && ok_sp_dev(sp.top_p) &&
      ok_sp_dev(sp.temperatures) && !draft_output.draft_logits.defined() &&
      options_.synthetic_acceptance_rates().empty() && num_sequences >= 1 &&
      num_sequences <= 16 && num_verify_tokens == 6 &&
      draft_token_ids.defined() && draft_token_ids.dim() == 2 &&
      draft_token_ids.size(0) == num_sequences &&
      draft_token_ids.size(1) == num_verify_tokens - 1 &&
      vsp.selected_token_idxes.defined() && vsp.sample_idxes.defined() &&
      vsp.selected_token_idxes.numel() == num_sequences * num_verify_tokens &&
      vsp.sample_idxes.numel() == num_sequences * num_verify_tokens;
  if (sp.penalty_slot_ids.defined() && !can_use_sample_verify_graph) {
    LOG(FATAL) << "V41_PENALTY_TABLE_GATE_MISMATCH: Master emitted "
               << "penalty_slot_ids but Worker declined "
               << "defer_fast_topk_to_spec_verify (async=" << async_output
               << " json=" << has_json_states
               << " warmup=" << input.input_params.meta.is_graph_warmup
               << " mode=" << static_cast<int32_t>(sp.sampling_mode)
               << " draft_logits=" << draft_output.draft_logits.defined()
               << " bsz=" << num_sequences << " q=" << num_verify_tokens
               << " pen_ok=" << use_gpu_penalty_table
               << " all_small=" << sp.all_valid_small_topk
               << " max_k=" << sp.max_top_k << ")";
  }
  validate_input.defer_fast_topk_to_spec_verify = can_use_sample_verify_graph;
}

bool DFlashWorkerImpl::try_run_dsv41_deferred_sample_verify(
    const ForwardInput& input,
    const ForwardInput& validate_input,
    const ForwardOutput& draft_output,
    const torch::Tensor& verify_draft_token_ids,
    ForwardOutput& target_output,
    int64_t num_sequences,
    int64_t num_verify_tokens,
    bool async_output,
    bool has_json_states,
    SampleOutput& val_output,
    torch::Tensor& branch_wins) {
  last_step_deferred_emb_copy_ = false;
  last_step_penalty_slots_dev_ = torch::Tensor();
  if (input.sampling_params.penalty_slot_ids.defined()) {
    CHECK(target_output.precomputed_local_logits.defined())
        << "V41_PENALTY_TABLE_VALIDATE_MISS: penalty_slot_ids set "
           "without deferred local logits";
  }
  if (target_output.precomputed_local_logits.defined()) {
    torch::Tensor local_logits = target_output.precomputed_local_logits;
    const torch::Tensor& target_hidden = target_output.sample_output.embeddings;
    const bool is_tree_mode = validate_input.input_params.dsv41_tree_verify;
    const auto& sp = input.sampling_params;
    const bool use_gpu_penalty_table =
        sp.penalty_slot_ids.defined() &&
        (sp.penalty_slot_ids.is_cpu() ||
         sp.penalty_slot_ids.device() == local_logits.device()) &&
        sp.penalty_slot_ids.numel() >= num_sequences &&
        sp.penalty_slot_ids.scalar_type() == torch::kInt32;
    const int64_t world_pen = (parallel_args_.tp_group_ != nullptr &&
                               parallel_args_.tp_group_->world_size() > 1)
                                  ? parallel_args_.tp_group_->world_size()
                                  : int64_t{1};
    const int64_t v_off_pen =
        (world_pen > 1)
            ? static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
                  local_logits.size(1)
            : int64_t{0};
    torch::Tensor penalty_slots_dev;
    if (use_gpu_penalty_table) {
      penalty_slots_dev =
          prepare_gpu_penalty_table_for_step(sp,
                                             num_sequences,
                                             local_logits.size(1),
                                             v_off_pen,
                                             local_logits.device());
    }
    const int64_t total_verify_rows =
        static_cast<int64_t>(num_sequences) * num_verify_tokens;
    bool svg_hit = false;
    if (target_output.precomputed_local_logits_is_static) {
      if (auto svg_out = sample_verify_graph_.run(
              local_logits,
              verify_draft_token_ids,
              validate_input.positions,
              sp,
              num_sequences,
              num_verify_tokens,
              sp.max_top_k,
              parallel_args_.tp_group_,
              use_gpu_penalty_table ? penalty_table_ : torch::Tensor())) {
        svg_hit = true;
        if (use_gpu_penalty_table) {
          last_step_penalty_slots_dev_ = svg_out->slot_ids_dev;
        }
        val_output.next_tokens = std::move(svg_out->next_tokens);
        if (is_tree_mode) {
          branch_wins = std::move(svg_out->branch_b_wins);
        }
        if (target_hidden.defined()) {
          val_output.embeddings =
              preslice_tp8_verify_embeddings(target_hidden,
                                             num_sequences,
                                             num_verify_tokens,
                                             /*flat_rows=*/torch::Tensor(),
                                             /*clone_fallback=*/false,
                                             /*allow_preslice=*/is_tree_mode);
          if (!val_output.embeddings.is_contiguous()) {
            val_output.embeddings = val_output.embeddings.contiguous();
          }
          last_step_deferred_emb_copy_ = is_tree_mode;
        }
        LOG_FIRST_N(INFO, 4)
            << "V41_SAMPLE_VERIFY_GRAPH_ACTIVE bsz=" << num_sequences
            << " q=" << num_verify_tokens << " max_k=" << sp.max_top_k
            << " pen_tbl=" << (use_gpu_penalty_table ? 1 : 0)
            << " tree=" << (is_tree_mode ? 1 : 0);
      }
    }
    if (!svg_hit) {
      const int64_t M = total_verify_rows;
      const int64_t k_pad =
          std::min<int64_t>(256, (sp.max_top_k + 1) & ~int64_t{1});
      const auto dev = local_logits.device();
      auto repeat_to_m = [&](const torch::Tensor& t) -> torch::Tensor {
        if (!t.defined()) {
          return torch::Tensor();
        }
        return t.to(dev).repeat_interleave(num_verify_tokens, 0).contiguous();
      };
      torch::Tensor local_c = local_logits.is_contiguous()
                                  ? local_logits
                                  : local_logits.contiguous();
      torch::Tensor packed;
      if (use_gpu_penalty_table) {
        if (!penalty_slots_dev.defined()) {
          penalty_slots_dev = safe_to(
              sp.penalty_slot_ids.narrow(0, 0, num_sequences).contiguous(),
              torch::TensorOptions().dtype(torch::kInt32).device(dev),
              /*non_blocking=*/true);
        }
        last_step_penalty_slots_dev_ = penalty_slots_dev;
        auto to_dev_f32_b = [&](const torch::Tensor& t) -> torch::Tensor {
          if (!t.defined() || t.numel() < num_sequences) {
            return torch::Tensor();
          }
          return t.narrow(0, 0, num_sequences)
              .to(torch::TensorOptions().dtype(torch::kFloat32).device(dev),
                  /*non_blocking=*/true)
              .contiguous();
        };
        packed = torch::empty(
            {M, k_pad * 2},
            torch::TensorOptions().dtype(torch::kInt32).device(dev));
        kernel::musa::v13_local_penalty_topk_table_bf16_out(
            local_c,
            v_off_pen,
            k_pad,
            penalty_table_,
            penalty_slots_dev,
            to_dev_f32_b(sp.frequency_penalties),
            to_dev_f32_b(sp.presence_penalties),
            to_dev_f32_b(sp.repetition_penalties),
            repeat_to_m(sp.temperatures),
            num_sequences,
            num_verify_tokens,
            packed);
      } else {
        packed = kernel::musa::v13_local_penalty_topk_bf16(
            local_c,
            v_off_pen,
            k_pad,
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            repeat_to_m(sp.temperatures));
      }
      torch::Tensor gathered;
      if (world_pen == 1) {
        gathered = packed.view({1, M, k_pad, 2});
      } else {
        torch::Tensor packed_2d = packed.view({M, k_pad * 2});
        if (auto cag =
                dsv41_allgather_custom(parallel_args_.tp_group_, packed_2d)) {
          gathered = cag->view({world_pen, M, k_pad, 2});
        } else {
          gathered =
              parallel_args_.tp_group_->allgather_base_sync(packed_2d).view(
                  {world_pen, M, k_pad, 2});
        }
      }
      torch::Tensor dummy_next;
      torch::Tensor sparse_ids;
      torch::Tensor sparse_probs;
      static uint64_t eager_verify_rng_seq = 0x9e3779b97f4a7c15ULL;
      const uint64_t step_seed = ++eager_verify_rng_seq;
      std::tie(dummy_next, sparse_ids, sparse_probs) =
          kernel::musa::v13_merge_topk_topp_sample(gathered,
                                                   repeat_to_m(sp.top_k),
                                                   repeat_to_m(sp.top_p),
                                                   repeat_to_m(sp.do_sample),
                                                   torch::Tensor(),
                                                   step_seed);
      if (target_hidden.defined()) {
        val_output.embeddings =
            preslice_tp8_verify_embeddings(target_hidden,
                                           num_sequences,
                                           num_verify_tokens,
                                           /*flat_rows=*/torch::Tensor(),
                                           /*clone_fallback=*/true,
                                           /*allow_preslice=*/is_tree_mode);
      }
      torch::Tensor bwin =
          torch::zeros({num_sequences},
                       torch::TensorOptions().dtype(torch::kInt64).device(dev));
      val_output.next_tokens =
          kernel::musa::v13_sparse_tree_2b_rejection_verify(
              verify_draft_token_ids,
              sparse_ids.view({num_sequences, num_verify_tokens, k_pad}),
              sparse_probs.view({num_sequences, num_verify_tokens, k_pad}),
              validate_input.positions,
              sp.do_sample.to(dev),
              torch::Tensor(),
              torch::Tensor(),
              bwin,
              val_output.embeddings,
              /*is_tree_2l_override=*/0,
              step_seed ^ 0x517cc1b727220a95ULL);
      if (is_tree_mode) {
        branch_wins = std::move(bwin);
      }
    }
    return true;
  }

  if (validate_input.input_params.dsv41_tree_verify) {
    CHECK(!async_output && !has_json_states);
    const torch::Tensor& target_hidden = target_output.sample_output.embeddings;
    CHECK_EQ(target_hidden.dim(), 2);
    const int64_t total_verify_rows =
        static_cast<int64_t>(num_sequences) * num_verify_tokens;
    CHECK_EQ(target_hidden.size(0), total_verify_rows);
    const bool preslice_tp8_local =
        can_preslice_tp8_verify_hidden(target_hidden, total_verify_rows);
    if (target_output.sparse_target_ids.defined() &&
        target_output.sparse_target_probs.defined() &&
        !validate_input.sampling_params.logprobs) {
      const int64_t sparse_k = target_output.sparse_target_ids.size(/*dim=*/-1);
      const torch::Tensor sparse_ids_3d = target_output.sparse_target_ids.view(
          {num_sequences, num_verify_tokens, sparse_k});
      const torch::Tensor sparse_probs_3d =
          target_output.sparse_target_probs.view(
              {num_sequences, num_verify_tokens, sparse_k});
      val_output.embeddings = preslice_tp8_verify_embeddings(
          target_hidden, num_sequences, num_verify_tokens);
      if (preslice_tp8_local) {
        LOG_FIRST_N(INFO, 2)
            << "V41_VERIFY_PRESLICE8X_ACTIVE rows=" << total_verify_rows;
      }
      branch_wins = torch::zeros({num_sequences},
                                 torch::TensorOptions()
                                     .dtype(torch::kInt64)
                                     .device(sparse_ids_3d.device()));
      static uint64_t verify_rng_seq = 0x9e3779b97f4a7c15ULL;
      const uint64_t step_seed = ++verify_rng_seq;
      val_output.next_tokens =
          kernel::musa::v13_sparse_tree_2b_rejection_verify(
              verify_draft_token_ids,
              sparse_ids_3d,
              sparse_probs_3d,
              validate_input.positions,
              input.sampling_params.do_sample.defined()
                  ? input.sampling_params.do_sample.to(sparse_ids_3d.device())
                  : torch::Tensor(),
              torch::Tensor(),
              torch::Tensor(),
              branch_wins,
              val_output.embeddings,
              /*is_tree_2l_override=*/0,
              step_seed);
      LOG_FIRST_N(INFO, 4) << "V41_NONGREEDY_TREE_VERIFY_ACTIVE bsz="
                           << num_sequences << " q=" << num_verify_tokens
                           << " k=" << sparse_k
                           << " preslice=" << (preslice_tp8_local ? 1 : 0);
    } else {
      const torch::Tensor& logits = target_output.logits;
      torch::Tensor greedy_tokens;
      if (!validate_input.sampling_params.logprobs &&
          target_output.sample_output.next_tokens.defined() &&
          target_output.sample_output.next_tokens.numel() ==
              num_sequences * num_verify_tokens) {
        greedy_tokens = target_output.sample_output.next_tokens.reshape(
            {num_sequences, num_verify_tokens});
      } else {
        greedy_tokens =
            greedy_sample(logits).reshape({num_sequences, num_verify_tokens});
      }
      // Mirror the row-wise decision before deriving branch winners and row
      // maps. Broadcasting only the accepted token prefix would leave these
      // computed from the losing rank's decisions.
      maybe_broadcast_spec_tokens(greedy_tokens);
      val_output.next_tokens = torch::empty_like(greedy_tokens);
      branch_wins = torch::empty({num_sequences}, greedy_tokens.options());
      torch::Tensor target_rows = torch::empty_like(greedy_tokens);
      kernel::musa::deepseek_v4_tree_2b_greedy_verify_tokens(
          verify_draft_token_ids,
          greedy_tokens,
          validate_input.positions,
          val_output.next_tokens,
          branch_wins,
          {},
          target_rows);
      const torch::Tensor flat_rows = target_rows.flatten();
      CHECK_EQ(target_hidden.size(0), flat_rows.numel());
      val_output.embeddings = preslice_tp8_verify_embeddings(
          target_hidden, num_sequences, num_verify_tokens, flat_rows);
      const SamplingParameters& params = validate_input.sampling_params;
      if (params.logprobs) {
        const torch::Tensor logprobs =
            torch::log_softmax(logits, /*dim=*/-1, torch::kFloat32);
        const torch::Tensor chosen_logprobs = logprobs.gather(
            /*dim=*/1, greedy_tokens.reshape({-1, 1}));
        val_output.logprobs = chosen_logprobs.index_select(/*dim=*/0, flat_rows)
                                  .reshape_as(val_output.next_tokens)
                                  .masked_fill(val_output.next_tokens.lt(0), 0);
        if (params.max_top_logprobs > 0) {
          auto [values, indices] =
              logprobs.topk(params.max_top_logprobs, /*dim=*/-1);
          val_output.top_logprobs = values.index_select(/*dim=*/0, flat_rows)
                                        .reshape({num_sequences,
                                                  num_verify_tokens,
                                                  params.max_top_logprobs});
          val_output.top_tokens = indices.index_select(/*dim=*/0, flat_rows)
                                      .reshape_as(val_output.top_logprobs);
        }
      }
    }
    return true;
  }

  if (target_output.sparse_target_ids.defined() &&
      target_output.sparse_target_probs.defined() &&
      target_output.sample_output.next_tokens.defined() &&
      !draft_output.draft_logits.defined() &&
      !validate_input.sampling_params.logprobs &&
      options_.synthetic_acceptance_rates().empty()) {
    const int64_t sparse_k = target_output.sparse_target_ids.size(/*dim=*/-1);
    const int64_t n_spec = num_verify_tokens - 1;
    const torch::Tensor sparse_ids_3d = target_output.sparse_target_ids.view(
        {num_sequences, num_verify_tokens, sparse_k});
    const torch::Tensor sparse_probs_3d =
        target_output.sparse_target_probs.view(
            {num_sequences, num_verify_tokens, sparse_k});
    const torch::Tensor bonus_token_ids =
        target_output.sample_output.next_tokens
            .view({num_sequences, num_verify_tokens})
            .select(/*dim=*/1, /*index=*/n_spec);
    const auto fp32_opts = torch::TensorOptions()
                               .dtype(torch::kFloat32)
                               .device(sparse_probs_3d.device());
    const torch::Tensor u_acc = torch::rand({num_sequences, n_spec}, fp32_opts);
    const torch::Tensor u_rec = torch::rand({num_sequences, n_spec}, fp32_opts);
    val_output.next_tokens = kernel::musa::v13_sparse_rejection_verify(
        verify_draft_token_ids,
        sparse_ids_3d,
        sparse_probs_3d,
        bonus_token_ids,
        validate_input.sampling_params.do_sample,
        u_acc,
        u_rec);
    const torch::Tensor& embeddings = target_output.sample_output.embeddings;
    if (embeddings.defined()) {
      val_output.embeddings = embeddings.view(
          {num_sequences, num_verify_tokens, embeddings.size(/*dim=*/-1)});
    }
    LOG_FIRST_N(INFO, 4) << "V41_SPARSE_REJECT_VERIFY_ACTIVE bsz="
                         << num_sequences << " q=" << num_verify_tokens
                         << " k=" << sparse_k;
    return true;
  }
  return false;
}

void DFlashWorkerImpl::maybe_update_gpu_penalty_table_accepted(
    const SampleOutput& val_output,
    int64_t num_sequences) {
  if (last_step_penalty_slots_dev_.defined() && penalty_table_.defined() &&
      val_output.next_tokens.defined() && !val_output.next_tokens.is_cpu() &&
      val_output.next_tokens.dim() == 2 &&
      val_output.next_tokens.size(0) == num_sequences &&
      val_output.next_tokens.scalar_type() == torch::kInt64) {
    c10::StreamGuard sg = compute_stream_->set_stream_guard();
    const int64_t world_pen = (parallel_args_.tp_group_ != nullptr &&
                               parallel_args_.tp_group_->world_size() > 1)
                                  ? parallel_args_.tp_group_->world_size()
                                  : int64_t{1};
    const int64_t v_off_pen =
        (world_pen > 1)
            ? static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
                  penalty_table_.size(1)
            : int64_t{0};
    torch::Tensor nt_c = val_output.next_tokens.is_contiguous()
                             ? val_output.next_tokens
                             : val_output.next_tokens.contiguous();
    kernel::musa::v13_w5_penalty_table_update_accepted(
        penalty_table_,
        last_step_penalty_slots_dev_,
        nt_c,
        num_sequences,
        nt_c.size(1),
        v_off_pen);
  }
  last_step_penalty_slots_dev_ = torch::Tensor();
}

bool DFlashWorkerImpl::maybe_finish_dsv41_validate_output(
    const ForwardInput& validate_input,
    SampleOutput& val_output,
    const torch::Tensor& branch_wins,
    int64_t num_sequences,
    int64_t num_verify_tokens,
    bool async_output) {
  if (branch_wins.defined()) {
    const int64_t next_elems = val_output.next_tokens.numel();
    const int64_t win_elems = branch_wins.numel();
    if (!next_tokens_pin_.defined() || next_tokens_pin_.numel() < next_elems) {
      next_tokens_pin_ = torch::empty({std::max<int64_t>(256, next_elems)},
                                      torch::TensorOptions()
                                          .dtype(torch::kInt64)
                                          .device(torch::kCPU)
                                          .pinned_memory(true));
    }
    if (!branch_wins_pin_.defined() || branch_wins_pin_.numel() < win_elems) {
      branch_wins_pin_ = torch::empty({std::max<int64_t>(64, win_elems)},
                                      torch::TensorOptions()
                                          .dtype(torch::kInt64)
                                          .device(torch::kCPU)
                                          .pinned_memory(true));
    }
    torch::Tensor next_pin_view =
        next_tokens_pin_.narrow(/*dim=*/0, /*start=*/0, next_elems)
            .view(val_output.next_tokens.sizes());
    torch::Tensor win_pin_view =
        branch_wins_pin_.narrow(/*dim=*/0, /*start=*/0, win_elems)
            .view(branch_wins.sizes());
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      next_pin_view.copy_(val_output.next_tokens, /*non_blocking=*/true);
      win_pin_view.copy_(branch_wins, /*non_blocking=*/true);
    }
    compute_stream_->synchronize();
    val_output.next_tokens = next_pin_view.clone();
    torch::Tensor branch_wins_cpu = win_pin_view;
    if (!validate_input.input_params.meta.is_graph_warmup) {
      const int64_t* win_ptr = branch_wins_cpu.const_data_ptr<int64_t>();
      bool any_bwin = false;
      for (int32_t i = 0; i < num_sequences; ++i) {
        if (win_ptr[i] >= 2) {
          any_bwin = true;
          break;
        }
      }
      if (any_bwin && last_step_deferred_emb_copy_ &&
          val_output.embeddings.defined()) {
        c10::StreamGuard emb_sg = compute_stream_->set_stream_guard();
        if (!val_output.embeddings.is_contiguous()) {
          val_output.embeddings = val_output.embeddings.contiguous();
        }
        kernel::musa::v13_apply_tree_2b_emb_copy(
            val_output.embeddings, branch_wins, num_verify_tokens);
      }
    }
    const auto& request_ids = validate_input.input_params.embedding.request_ids;
    CHECK_EQ(request_ids.size(), static_cast<size_t>(num_sequences));
    impl_->get_causal_lm()->finish_dsv41_tree_verify(
        request_ids, val_output.next_tokens, branch_wins_cpu);
    return true;
  }
  if (options_.backend() == "vlm" && options_.dp_size() == 1 &&
      SpeculativeConfig::is_dspark_algorithm(
          options_.speculative_algorithm()) &&
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      !validate_input.input_params.meta.is_graph_warmup) {
    compute_stream_->synchronize();
    val_output.next_tokens = val_output.next_tokens.to(torch::kCPU);
    CHECK(!enable_schedule_overlap() && !async_output);
    CHECK(!options_.enable_disagg_pd() ||
          options_.instance_role() == InstanceRole::DECODE);
    const auto& request_ids = validate_input.input_params.embedding.request_ids;
    CHECK_EQ(request_ids.size(), static_cast<size_t>(num_sequences));
    const torch::Tensor accepted =
        val_output.next_tokens.to(torch::kInt64).contiguous();
    const c10::StreamGuard guard = compute_stream_->set_stream_guard();
    impl_->finish_target_verify(request_ids, accepted);
    return true;
  }
  return false;
}

bool DFlashWorkerImpl::try_stage_accepted_context_fast(
    const torch::Tensor& flat_embeddings,
    const std::vector<int64_t>& accepted_idxes,
    const std::vector<int32_t>& positions,
    const std::vector<int32_t>& new_cache_slots,
    int64_t batch_size,
    torch::Tensor& context_hidden,
    torch::Tensor& positions_device,
    torch::Tensor& new_cache_slots_device) {
  if (accepted_idxes.empty() || accepted_idxes.size() > 256) {
    return false;
  }
  bool is_contig_prefix = batch_size == 1 && accepted_idxes.size() <= 16;
  if (is_contig_prefix) {
    for (size_t idx = 0; idx < accepted_idxes.size(); ++idx) {
      if (accepted_idxes[idx] != static_cast<int64_t>(idx)) {
        is_contig_prefix = false;
        break;
      }
    }
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  const int64_t num_accepted = static_cast<int64_t>(accepted_idxes.size());
  const uint32_t slot = (accepted_ctx_pin_ring_.seq++) & 7u;
  torch::Tensor& pos_slot_pin = accepted_ctx_pin_ring_.ps_slots[slot];
  if (!pos_slot_pin.defined()) {
    pos_slot_pin = torch::empty({512},
                                torch::TensorOptions()
                                    .dtype(torch::kInt32)
                                    .device(torch::kCPU)
                                    .pinned_memory(true));
  }
  int32_t* packed_ptr = pos_slot_pin.data_ptr<int32_t>();
  std::memcpy(packed_ptr,
              positions.data(),
              static_cast<size_t>(num_accepted) * sizeof(int32_t));
  std::memcpy(packed_ptr + num_accepted,
              new_cache_slots.data(),
              static_cast<size_t>(num_accepted) * sizeof(int32_t));
  if (is_contig_prefix) {
    // Contiguous C=1 accepted prefix: skip index_select via narrow() and reuse
    // the worker-owned pinned ring buffer for positions/slots H2D.
    context_hidden =
        flat_embeddings.narrow(/*dim=*/0, /*start=*/0, num_accepted);
    torch::Tensor packed_dev =
        pos_slot_pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * num_accepted)
            .to(device_.unwrap(), /*non_blocking=*/true);
    positions_device = packed_dev.narrow(/*dim=*/0, /*start=*/0, num_accepted);
    new_cache_slots_device =
        packed_dev.narrow(/*dim=*/0, /*start=*/num_accepted, num_accepted);
    return true;
  }
  // Worker-owned 8-slot pinned ring buffer for B>1 accepted context eliminates
  // per-step pinned allocations and cross-stream events.
  torch::Tensor& idx_pin = accepted_ctx_pin_ring_.idx_slots[slot];
  if (!idx_pin.defined()) {
    idx_pin = torch::empty({256},
                           torch::TensorOptions()
                               .dtype(torch::kInt64)
                               .device(torch::kCPU)
                               .pinned_memory(true));
  }
  std::memcpy(idx_pin.data_ptr<int64_t>(),
              accepted_idxes.data(),
              static_cast<size_t>(num_accepted) * sizeof(int64_t));
  torch::Tensor idx_dev = idx_pin.narrow(/*dim=*/0, /*start=*/0, num_accepted)
                              .to(device_.unwrap(), /*non_blocking=*/true);
  torch::Tensor pos_slot_dev =
      pos_slot_pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * num_accepted)
          .to(device_.unwrap(), /*non_blocking=*/true);
  if (can_preslice_tp8_verify_hidden(flat_embeddings, num_accepted)) {
    constexpr int64_t kLocalHiddenSize = 1920;
    const int64_t slice_offset =
        static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
        kLocalHiddenSize;
    context_hidden =
        flat_embeddings.narrow(/*dim=*/1, slice_offset, kLocalHiddenSize)
            .index_select(/*dim=*/0, idx_dev);
  } else {
    context_hidden = flat_embeddings.index_select(/*dim=*/0, idx_dev);
  }
  positions_device = pos_slot_dev.narrow(/*dim=*/0, /*start=*/0, num_accepted);
  new_cache_slots_device =
      pos_slot_dev.narrow(/*dim=*/0, /*start=*/num_accepted, num_accepted);
  return true;
}

bool DFlashWorkerImpl::can_preslice_tp8_verify_hidden(
    const torch::Tensor& hidden,
    int64_t rows) const {
  constexpr int64_t kMaxSliceRows = 96;
  return !requires_full_target_replay() && !enable_schedule_overlap() &&
         (!options_.enable_disagg_pd() ||
          options_.instance_role() == InstanceRole::DECODE) &&
         parallel_args_.tp_group_ != nullptr &&
         parallel_args_.tp_group_->world_size() == 8 && hidden.defined() &&
         hidden.dim() == 2 && hidden.scalar_type() == torch::kBFloat16 &&
         hidden.size(1) == 15360 && rows <= kMaxSliceRows;
}

torch::Tensor DFlashWorkerImpl::preslice_tp8_verify_embeddings(
    const torch::Tensor& target_hidden,
    int64_t num_sequences,
    int64_t num_verify_tokens,
    const torch::Tensor& flat_rows,
    bool clone_fallback,
    bool allow_preslice) const {
  const int64_t total_rows = num_sequences * num_verify_tokens;
  if (allow_preslice &&
      can_preslice_tp8_verify_hidden(target_hidden, total_rows)) {
    constexpr int64_t kLocalWidth = 1920;
    const int64_t col_offset =
        static_cast<int64_t>(parallel_args_.tp_group_->rank()) * kLocalWidth;
    torch::Tensor sliced =
        target_hidden.narrow(/*dim=*/1, col_offset, kLocalWidth);
    if (flat_rows.defined()) {
      return sliced.index_select(/*dim=*/0, flat_rows)
          .reshape({num_sequences, num_verify_tokens, kLocalWidth});
    }
    return sliced.contiguous().view(
        {num_sequences, num_verify_tokens, kLocalWidth});
  }
  if (flat_rows.defined()) {
    return target_hidden.index_select(/*dim=*/0, flat_rows)
        .reshape({num_sequences, num_verify_tokens, target_hidden.size(-1)});
  }
  torch::Tensor base = clone_fallback ? target_hidden.clone() : target_hidden;
  return base.view({num_sequences, num_verify_tokens, target_hidden.size(-1)});
}

torch::Tensor DFlashWorkerImpl::prepare_gpu_penalty_table_for_step(
    const SamplingParameters& sp,
    int64_t batch_size,
    int64_t v_local,
    int64_t vocab_offset,
    const torch::Device& dev) {
  constexpr int64_t kMaxSlots = 256;
  if (!penalty_table_.defined() || penalty_table_.size(1) != v_local ||
      penalty_table_.device() != dev) {
    penalty_table_ =
        torch::zeros({kMaxSlots, v_local},
                     torch::TensorOptions().dtype(torch::kInt16).device(dev));
    LOG(INFO) << "V41_PENALTY_TABLE_ALLOCATED slots=" << kMaxSlots
              << " v_local=" << v_local
              << " bytes=" << (kMaxSlots * v_local * 2);
  }
  torch::Tensor slot_ids_dev_fast;
  if (sp.penalty_slot_ids.defined() && !sp.penalty_slot_ids.is_cpu() &&
      sp.penalty_slot_ids.device() == dev &&
      sp.penalty_slot_ids.numel() >= batch_size) {
    slot_ids_dev_fast =
        sp.penalty_slot_ids.narrow(0, 0, batch_size).contiguous();
  }
  if (!sp.penalty_init_mask.defined() ||
      sp.penalty_init_mask.numel() < batch_size ||
      sp.penalty_init_mask.scalar_type() != torch::kUInt8) {
    return slot_ids_dev_fast;
  }
  torch::Tensor slot_ids_dev =
      slot_ids_dev_fast.defined()
          ? slot_ids_dev_fast
          : safe_to(sp.penalty_slot_ids.narrow(0, 0, batch_size).contiguous(),
                    dev,
                    /*non_blocking=*/true);
  torch::Tensor init_mask_dev =
      safe_to(sp.penalty_init_mask.narrow(0, 0, batch_size).contiguous(),
              dev,
              /*non_blocking=*/true);
  torch::Tensor u_ids_dev;
  torch::Tensor u_cnts_dev;
  torch::Tensor u_lens_dev;
  if (sp.unique_token_ids.defined() && sp.unique_token_ids.numel() > 0) {
    u_ids_dev =
        safe_to(sp.unique_token_ids.contiguous(), dev, /*non_blocking=*/true);
    if (sp.unique_token_counts.defined()) {
      u_cnts_dev = safe_to(
          sp.unique_token_counts.contiguous(), dev, /*non_blocking=*/true);
    }
    if (sp.unique_token_ids_lens.defined()) {
      u_lens_dev = safe_to(
          sp.unique_token_ids_lens.contiguous(), dev, /*non_blocking=*/true);
    }
  }
  kernel::musa::v13_w5_penalty_table_init_slots(penalty_table_,
                                                slot_ids_dev,
                                                init_mask_dev,
                                                u_ids_dev,
                                                u_cnts_dev,
                                                u_lens_dev,
                                                batch_size,
                                                vocab_offset);
  return slot_ids_dev;
}

bool DSparkWorkerImpl::try_run_local_suffix_tree_verify(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardOutput& draft_output) {
  if (input.input_params.meta.is_graph_warmup || !can_verify_tree(input)) {
    return false;
  }
  const std::vector<int32_t>& seq_suffix_tokens =
      input.input_params.embedding.local_suffix_draft_tokens;
  const int32_t batch_size = input.input_params.meta.num_sequences;
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const bool have_seq_suffix =
      batch_size > 0 && num_speculative_tokens > 0 &&
      !seq_suffix_tokens.empty() &&
      (static_cast<int32_t>(seq_suffix_tokens.size()) % batch_size) == 0 &&
      (static_cast<int32_t>(seq_suffix_tokens.size()) / batch_size) >=
          num_speculative_tokens &&
      (static_cast<int32_t>(seq_suffix_tokens.size()) / batch_size) <= 16;
  if (!have_seq_suffix) {
    return false;
  }
  const int32_t k_stride =
      static_cast<int32_t>(seq_suffix_tokens.size()) / batch_size;
  LocalSuffixProposal suffix_proposal;
  suffix_proposal.k_stride = k_stride;
  suffix_proposal.tokens.assign(static_cast<size_t>(batch_size) * k_stride,
                                int64_t{-1});
  suffix_proposal.avail.assign(static_cast<size_t>(batch_size), 0);
  for (int32_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
    int32_t take = 0;
    for (int32_t token_idx = 0; token_idx < k_stride; ++token_idx) {
      const int32_t token_id =
          seq_suffix_tokens[static_cast<size_t>(seq_idx) * k_stride +
                            token_idx];
      suffix_proposal
          .tokens[static_cast<size_t>(seq_idx) * k_stride + token_idx] =
          static_cast<int64_t>(token_id);
      if (token_id >= 0 && take == token_idx) {
        ++take;
      }
    }
    suffix_proposal.avail[seq_idx] = take;
    if (take > 0) {
      ++suffix_proposal.rows_with_hit;
    }
    if (take >= num_speculative_tokens) {
      ++suffix_proposal.rows_full_hit;
    }
  }
  if (suffix_proposal.rows_full_hit == batch_size) {
    prepare_validate_inputs(input, validate_input, /*dsv41_tree_verify=*/true);
    if (skip_copy_done_ != nullptr) {
      CHECK(skip_copy_done_->synchronize());
    }
    const int64_t need =
        static_cast<int64_t>(batch_size) * num_speculative_tokens;
    if (!skip_pin_suf_.defined() || skip_pin_suf_.numel() < need) {
      skip_pin_suf_ = torch::empty({std::max<int64_t>(256, need)},
                                   torch::TensorOptions()
                                       .dtype(torch::kInt64)
                                       .device(torch::kCPU)
                                       .pinned_memory(true));
    }
    torch::Tensor pin_view = skip_pin_suf_.narrow(/*dim=*/0, /*start=*/0, need)
                                 .view({batch_size, num_speculative_tokens});
    int64_t* skip_dst = pin_view.data_ptr<int64_t>();
    for (int32_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
      for (int32_t token_idx = 0; token_idx < num_speculative_tokens;
           ++token_idx) {
        skip_dst[static_cast<size_t>(seq_idx) * num_speculative_tokens +
                 token_idx] =
            suffix_proposal
                .tokens[static_cast<size_t>(seq_idx) * k_stride + token_idx];
      }
    }
    ForwardOutput skip_output;
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      if (validate_input.runtime_.metadata_ready_event != nullptr) {
        CHECK(compute_stream_->wait_event(
            validate_input.runtime_.metadata_ready_event));
      }
      skip_output.draft_token_ids = pin_view.to(device_, /*non_blocking=*/true);
      skip_copy_done_ = compute_stream_->record_event();
      CHECK(skip_copy_done_ != nullptr);
    }
    draft_output = std::move(skip_output);
    return true;
  }
  if (suffix_proposal.rows_with_hit > 0) {
    ForwardInput query_input;
    prepare_query_inputs(input, query_input);
    query_input.input_params.use_dflash_proposal_attention = true;
    draft_output = execute_draft_query(input,
                                       std::move(query_input),
                                       /*prepared=*/false,
                                       &validate_input,
                                       &suffix_proposal);
    return true;
  }
  return false;
}

bool DSparkWorkerImpl::should_use_dsv41_single_stream_draft_prepare() const {
  return ModelConfig::is_python_v2_model_impl(
             ModelConfig::get_instance().model_impl()) &&
         util::is_deepseek_v41_model_type(
             impl_->context_.get_model_args().model_type());
}

bool DSparkWorkerImpl::configure_dsv41_draft_proposal_mode(
    const ForwardInput& input,
    bool prepared,
    bool has_validate_input,
    ForwardInput& processed_input) const {
  const bool request_tree_proposal =
      has_validate_input && !prepared && can_verify_tree(input);
  processed_input.input_params.dsv41_tree_verify = request_tree_proposal;
  processed_input.input_params.dsv41_fused_linear_draft =
      !request_tree_proposal && !options_.enable_probabilistic_draft() &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type());
  return request_tree_proposal;
}

bool DSparkWorkerImpl::check_fused_tree_draft_output(
    bool request_tree_proposal,
    int32_t batch_size,
    const ForwardOutput& draft_output) const {
  const bool has_fused_tree =
      request_tree_proposal && draft_output.draft_token_ids.defined() &&
      draft_output.draft_token_ids.dim() == 2 &&
      draft_output.draft_token_ids.size(0) == batch_size &&
      draft_output.draft_token_ids.size(1) == 8;
  CHECK(!request_tree_proposal || has_fused_tree)
      << "DSpark tree verify requires fused [B, 8] draft proposal output.";
  return has_fused_tree;
}

void DSparkWorkerImpl::assemble_fused_tree_draft_output(
    const ForwardInput& input,
    const LocalSuffixProposal* suffix_proposal,
    int32_t batch_size,
    int32_t num_speculative_tokens,
    ForwardInput* validate_input,
    ForwardOutput& draft_output) {
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  if (validate_input->runtime_.metadata_ready_event != nullptr) {
    CHECK(compute_stream_->wait_event(
        validate_input->runtime_.metadata_ready_event));
  }
  torch::Tensor tree = draft_output.draft_token_ids.contiguous();
  const bool warming_graph = input.input_params.meta.is_graph_warmup;
  if (warming_graph) {
    tree = tree.clone();
    tree.select(/*dim=*/1, /*index=*/tree.size(1) - 1).zero_();
  }
  maybe_broadcast_spec_tokens(tree);
  validate_input->positions = validate_input->positions.contiguous();
  draft_output.draft_token_ids =
      torch::empty({batch_size, num_speculative_tokens}, tree.options());
  torch::Tensor suf_dev;
  torch::Tensor mode_dev;
  if (!warming_graph && suffix_proposal != nullptr &&
      suffix_proposal->rows_with_hit > 0) {
    if (suffix_merge_copy_done_ != nullptr) {
      CHECK(suffix_merge_copy_done_->synchronize());
    }
    const int64_t needed_suffix_elems =
        static_cast<int64_t>(batch_size) * num_speculative_tokens;
    if (!suffix_merge_pin_tokens_.defined() ||
        suffix_merge_pin_tokens_.numel() < needed_suffix_elems) {
      suffix_merge_pin_tokens_ =
          torch::empty({std::max<int64_t>(256, needed_suffix_elems)},
                       torch::TensorOptions()
                           .dtype(torch::kInt64)
                           .device(torch::kCPU)
                           .pinned_memory(true));
    }
    if (!suffix_merge_pin_mode_.defined() ||
        suffix_merge_pin_mode_.numel() < batch_size) {
      suffix_merge_pin_mode_ = torch::empty({std::max<int64_t>(64, batch_size)},
                                            torch::TensorOptions()
                                                .dtype(torch::kInt32)
                                                .device(torch::kCPU)
                                                .pinned_memory(true));
    }
    torch::Tensor suffix_pin_view =
        suffix_merge_pin_tokens_
            .narrow(/*dim=*/0, /*start=*/0, needed_suffix_elems)
            .view({batch_size, num_speculative_tokens});
    torch::Tensor mode_pin_view =
        suffix_merge_pin_mode_.narrow(/*dim=*/0, /*start=*/0, batch_size);
    int64_t* suffix_ptr = suffix_pin_view.data_ptr<int64_t>();
    int32_t* mode_ptr = mode_pin_view.data_ptr<int32_t>();
    for (int32_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
      const int32_t avail = suffix_proposal->avail[seq_idx];
      for (int32_t token_idx = 0; token_idx < num_speculative_tokens;
           ++token_idx) {
        suffix_ptr[static_cast<size_t>(seq_idx) * num_speculative_tokens +
                   token_idx] =
            (token_idx < avail)
                ? suffix_proposal->tokens[static_cast<size_t>(seq_idx) *
                                              suffix_proposal->k_stride +
                                          token_idx]
                : int64_t{-1};
      }
      if (avail <= 0) {
        mode_ptr[seq_idx] = 0;
      } else if (avail >= num_speculative_tokens &&
                 suffix_proposal->k_stride >= num_speculative_tokens) {
        mode_ptr[seq_idx] = 2;
      } else {
        mode_ptr[seq_idx] = 1;
      }
    }
    if (!suffix_merge_dev_tokens_.defined() ||
        suffix_merge_dev_tokens_.device() != tree.device() ||
        suffix_merge_dev_tokens_.numel() < needed_suffix_elems) {
      suffix_merge_dev_tokens_ = torch::empty(
          {std::max<int64_t>(256, needed_suffix_elems)},
          torch::TensorOptions().dtype(torch::kInt64).device(tree.device()));
    }
    if (!suffix_merge_dev_mode_.defined() ||
        suffix_merge_dev_mode_.device() != tree.device() ||
        suffix_merge_dev_mode_.numel() < batch_size) {
      suffix_merge_dev_mode_ = torch::empty(
          {std::max<int64_t>(64, batch_size)},
          torch::TensorOptions().dtype(torch::kInt32).device(tree.device()));
    }
    suf_dev = suffix_merge_dev_tokens_
                  .narrow(/*dim=*/0, /*start=*/0, needed_suffix_elems)
                  .view({batch_size, num_speculative_tokens});
    mode_dev =
        suffix_merge_dev_mode_.narrow(/*dim=*/0, /*start=*/0, batch_size);
    suf_dev.copy_(suffix_pin_view, /*non_blocking=*/true);
    mode_dev.copy_(mode_pin_view, /*non_blocking=*/true);
    suffix_merge_copy_done_ = compute_stream_->record_event();
    CHECK(suffix_merge_copy_done_ != nullptr);
  }
  kernel::musa::v13_w8r_assemble_tree_step(tree,
                                           suf_dev,
                                           mode_dev,
                                           draft_output.draft_token_ids,
                                           validate_input->positions,
                                           num_speculative_tokens,
                                           /*always_tree=*/false);
  LOG_FIRST_N(INFO, 4) << "DSV4.1 DSpark Q6 tree verify: batch=" << batch_size
                       << ", logprobs=" << input.sampling_params.logprobs
                       << ", fused_tree=1";
  draft_output.logits.reset();
}

void DSparkWorkerImpl::maybe_validate_python_v2_draft_tokens(
    int32_t num_speculative_tokens,
    ForwardOutput& draft_output) const {
  if (util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl())) {
    CHECK(draft_output.draft_token_ids.dim() != 2 ||
          draft_output.draft_token_ids.size(/*dim=*/1) ==
              num_speculative_tokens);
    draft_output.logits.reset();
  }
}

void DSparkWorkerImpl::maybe_release_low_memory_cache_after_prefill() const {
  if (!util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type())) {
    return;
  }
  constexpr size_t kLowMemThresholdBytes = static_cast<size_t>(4608) << 20;
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (musaMemGetInfo(&free_bytes, &total_bytes) == musaSuccess &&
      free_bytes < kLowMemThresholdBytes) {
    c10::musa::MUSACachingAllocator::emptyCache();
    size_t free_after_bytes = 0;
    musaMemGetInfo(&free_after_bytes, &total_bytes);
    LOG_FIRST_N(INFO, 16) << "V41_PREFILL_LOW_MEM_EMPTY_CACHE free_before_mb="
                          << (free_bytes >> 20)
                          << " free_after_mb=" << (free_after_bytes >> 20)
                          << " threshold_mb=4608";
  }
}

bool DSparkWorkerImpl::can_verify_tree(const ForwardInput& input) const {
  const bool python_tree_graph =
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type());
  if (!python_tree_graph || options_.num_speculative_tokens() != 5 ||
      (options_.enable_disagg_pd() &&
       options_.instance_role() != InstanceRole::DECODE) ||
      enable_schedule_overlap() || target_is_hybrid_recurrent_ ||
      options_.enable_probabilistic_draft() || draft_vocab_.has_mapping() ||
      !options_.synthetic_acceptance_rates().empty() ||
      options_.backend() != "vlm" || parallel_args_.dp_size() != 1 ||
      parallel_args_.cp_size() != 1 ||
      parallel_args_.kv_split_size_effective() != 1 ||
      input.input_params.meta.num_sequences <= 0 ||
      input.input_params.meta.num_sequences > 16 ||
      !input.json_object_states.empty() ||
      has_tree_incompatible_sampling(input.sampling_params)) {
    return false;
  }
  const CausalLM* target = impl_->get_causal_lm();
  return target != nullptr && target->supports_dsv41_tree_verify();
}

}  // namespace xllm
