/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "runtime/dspark_worker_impl.h"
#if defined(USE_MUSA)
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#endif

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <span>
#include <optional>
#include <utility>

#include "common/metrics.h"
#include "core/framework/model/model_sampling_input.h"
#include "core/framework/speculative/adaptive_speculative_controller.h"
#include "core/framework/speculative/dflash_async_input_builder.h"
#include "core/layers/musa/deepseek_v41/batch_metadata.h"
#include "framework/model_loader.h"
#include "framework/parallel_state/process_group.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/speculative_worker_utils.h"
#include "util/env_var.h"
#include "util/timer.h"

namespace xllm {

DSparkWorkerImpl::DSparkWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : DFlashWorkerImpl(parallel_args, device, options, worker_type),
      sampling_process_group_(speculative_worker::sampling_process_group(
          draft_impl_->get_parallel_args())) {
  const char* suf_env = std::getenv("XLLM_DSV41_W8M_LOCAL_SUFFIX");
  const char* seq_env = std::getenv("XLLM_DSV41_W8M_SEQ_LOOKUP");
  local_suffix_enabled_ = (suf_env != nullptr && suf_env[0] == '1' && suf_env[1] == '\0') ||
                          (seq_env != nullptr && seq_env[0] == '1' && seq_env[1] == '\0');
  if (const char* e = std::getenv("XLLM_DSV41_W8M_SUFFIX_MIN_MATCH"); e && e[0]) {
    local_suffix_min_match_ = std::max(1, std::atoi(e));
  }
  if (const char* e = std::getenv("XLLM_DSV41_W8M_SUFFIX_SKIP_DRAFT"); e && e[0]) {
    local_suffix_skip_draft_ = (e[0] != '0');
  }
  if (const char* e = std::getenv("XLLM_DSV41_W8M_SUFFIX_MAX_FACTOR"); e && e[0]) {
    local_suffix_max_factor_ = std::max(0.5f, static_cast<float>(std::atof(e)));
  }
  if (local_suffix_enabled_) {
    // STRICT max_cached_requests=0: ZERO cross-request global tree, strictly per-request local prompt+response!
    local_suffix_cache_ = std::make_unique<SuffixDecodingCache>(
        /*max_tree_depth=*/64, /*max_cached_requests=*/0);
    LOG(INFO) << "V41_W8M_LOCAL_SUFFIX_ENABLED max_cached_requests=0 min_match="
              << local_suffix_min_match_
              << " skip_draft=" << local_suffix_skip_draft_
              << " max_factor=" << local_suffix_max_factor_;
  }
  adaptive_greedy_q_.set_config(AdaptiveGreedyQConfig::from_env());
  if (adaptive_greedy_q_.config().enabled) {
    const auto& c = adaptive_greedy_q_.config();
    LOG(INFO) << "V41_W7_ADAPTIVE_GREEDY_Q_ENABLED window=" << c.window
              << " min_steps=" << c.min_steps
              << " q10_b1_min_acc_x100=" << c.q10_b1_min_acc_x100
              << " q10_b2_min_acc_x100=" << c.q10_b2_min_acc_x100
              << " q8_b24_min_acc_x100=" << c.q8_b24_min_acc_x100
              << " q10_max_b=" << c.q10_max_b
              << " q8_max_b=" << c.q8_max_b;
  }
}

DSparkWorkerImpl::~DSparkWorkerImpl() { retire_async_output(); }

bool DSparkWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
  bool result = DFlashWorkerImpl::init_model(
      model_weights_path, random_seed, master_status);

  // Reduced-vocabulary drafts ship a "d2t" table mapping each draft id to a
  // target id via diffs (target_id = d2t[i] + i). Precompute the full map so
  // sampled draft ids can be remapped to target space. Full-vocab drafts have
  // no "d2t"; hot_token_id_ stays undefined and no remapping is applied.
  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    CHECK_GT(options_.num_speculative_tokens(), 0)
        << "DSpark requires num_speculative_tokens > 0.";
    async_output_enabled_ = enable_schedule_overlap() &&
                            !options_.enable_adaptive_speculative_decode();
    const bool supports_device_inputs =
        draft_impl_->supports_device_only_decode_inputs();
    draft_prelaunch_enabled_for_init_ =
        can_prelaunch_draft_for_init(supports_device_inputs);
    draft_impl_->set_device_only_decode_inputs(
        draft_prelaunch_enabled_for_init_);
    LOG(INFO) << "DSpark async output enabled=" << async_output_enabled_;
    LOG(INFO) << "DSpark device-only decode inputs supported="
              << supports_device_inputs << ", draft prelaunch enabled="
              << draft_prelaunch_enabled_for_init_;
    auto model_loader = ModelLoader::create(model_weights_path);
    for (const auto& state_dict : model_loader->get_state_dicts()) {
      torch::Tensor d2t_tensor = state_dict->get_tensor("d2t");
      if (d2t_tensor.defined()) {
        torch::Tensor arange_tensor = torch::arange(d2t_tensor.size(0));
        hot_token_id_ = (d2t_tensor + arange_tensor).to(device_, torch::kLong);
        LOG(INFO) << "DSparkWorkerImpl: loaded d2t, draft vocab size "
                  << hot_token_id_.size(0);
        break;
      }
    }
  }

  return result;
}

bool DSparkWorkerImpl::can_prelaunch_draft_for_init(
    bool supports_device_inputs) const {
  const bool draft_prelaunch_pending_support_gate =
      parallel_args_.cp_size() == 1 &&
      parallel_args_.kv_split_size_effective() == 1;
  return async_output_enabled_ && draft_prelaunch_pending_support_gate &&
         draft_sampling_mode_ == DraftSamplingMode::GREEDY &&
         supports_device_inputs;
}

int32_t DSparkWorkerImpl::safe_row128_spec_k(int32_t batch_size,
                                             int32_t cand_k,
                                             bool guard_enabled) {
  if (!guard_enabled || batch_size <= 0 || cand_k <= 0) {
    return cand_k;
  }
  // Guarded path requires verify_rows = batch_size * (K + 1) <= 128 and
  // positive odd K (even Q = K + 1, avoiding 2^B odd-Q parity decode graphs).
  // For B > 64 even K=1 (Q=2) exceeds 128 rows; callers enforce the hard
  // B * (K + 1) <= 128 contract where required.
  const int32_t max_k = (128 / batch_size) - 1;
  int32_t eff_k = std::min<int32_t>(cand_k, max_k);
  if (eff_k > 1 && (eff_k % 2) == 0) {
    --eff_k;
  }
  return std::max<int32_t>(1, eff_k);
}

bool DSparkWorkerImpl::allow_fast_query_prep(
    const ForwardInput& input,
    const ForwardInput& query_input) const {
  const bool b32_row128_guard = layer::deepseek_v41_b32_row128_guard_enabled();
  if (!b32_row128_guard) {
    return true;
  }
  const bool want_confidence = draft_impl_->has_dspark_confidence_head() &&
                               adaptive_spec_controller_ != nullptr &&
                               adaptive_spec_controller_->enabled();
  if (parallel_args_.dp_size() != 1 ||
      draft_sampling_mode_ != DraftSamplingMode::GREEDY ||
      !input.sampling_params.all_greedy_sample ||
      want_confidence ||
      input.input_params.meta.is_graph_warmup ||
      query_input.token_ids.numel() > 128) {
    return false;
  }
  static const bool fused_draft_markov_graph =
      util::get_bool_env("XLLM_DSV41_DRAFT_FUSED_MARKOV_GRAPH", true);
  static const bool local_greedy_draft_top =
      util::get_bool_env("XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD", true);
  static const bool static_draft =
      util::get_bool_env("XLLM_DSV41_STATIC_DRAFT", false);
  static const bool full_draft_graph =
      util::get_bool_env("XLLM_DSV41_FULL_DRAFT_GRAPH", false);
  static const bool draft_custom_ar =
      util::get_bool_env("XLLM_DSV41_DRAFT_CUSTOM_AR", false);
  if (!fused_draft_markov_graph || !local_greedy_draft_top ||
      !static_draft || !full_draft_graph || !draft_custom_ar) {
    return false;
  }
  static const bool graph_only_pow2 =
      util::get_bool_env("XLLM_DSV41_GRAPH_ONLY_POW2", false);
  const int32_t bsz = input.input_params.meta.num_sequences;
  if (graph_only_pow2 && bsz > 0 && (bsz & (bsz - 1)) != 0) {
    return false;
  }
  static const int64_t w7h_dr_dyn_cap_max =
      util::get_int_env("XLLM_DSV41_W7H_DYNAMIC_CAPTURE_MAX_CAP", 32768);
  if (w7h_dr_dyn_cap_max > 0 &&
      query_input.input_params.meta.kv_max_seq_len > w7h_dr_dyn_cap_max) {
    return false;
  }
  return true;
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  ForwardInput input = raw_input;
  ForwardInput validate_input;
  // W8R_DSPARK_CLEAR_TREE_FLAG
  last_step_tree_2b_active_ = false;
  static const bool w8o_tree_2b_env = []() {
    const char* e = std::getenv("XLLM_DSV41_W8O_TREE_2B");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool async_tree_commit_on = []() {
    const char* e = std::getenv("XLLM_DSV41_ASYNC_TREE_COMMIT");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  // Wave 2 D5: finalize_validate_output_async() invokes GPU-side
  // commit_tree_branch_b_async() when XLLM_DSV41_ASYNC_TREE_COMMIT=1.
  const bool w8o_tree_2b_worker =
      w8o_tree_2b_env && (!async_output_enabled_ || async_tree_commit_on);
  std::vector<int64_t> pending_rows;
  if (!w8o_tree_2b_worker && can_prelaunch_draft_for_this_step(input)) {
    pending_rows = build_batch_to_pending_row_mapping(input);
  }

  static const bool vlm_prof = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  Timer prof_t, prof_tot;
  double prof_commit_ms = 0.0, prof_prep_ms = 0.0, prof_draft_ms = 0.0, prof_val_ms = 0.0;
  DraftBlock draft_block;
  if (!pending_rows.empty()) {
    draft_block = run_decode_draft_from_pending(input, pending_rows);
    commit_pending_context();
    prepare_decode_input(input);
    prepare_validate_inputs(input, validate_input);
  } else {
    if (vlm_prof) { compute_stream_->synchronize(); prof_t.reset(); }
    commit_pending_context();
    if (vlm_prof) { compute_stream_->synchronize(); prof_commit_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
    prepare_decode_input(input);
    if (vlm_prof) { prof_prep_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
    bool handled_by_local_suffix = false;
    last_step_suf_rows_.clear();
    const auto& seq_suf = input.input_params.embedding.local_suffix_draft_tokens;
    const int32_t bsz_s = input.input_params.meta.num_sequences;
    const int32_t k_spec_s = options_.num_speculative_tokens();
    static const bool d4_ng_tree_2b_on = []() {
      const char* e = std::getenv("XLLM_DSV41_NONGREEDY_TREE_2B");
      return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    static const bool d4_ng_w8m_suf_on = []() {
      const char* e = std::getenv("XLLM_DSV41_NONGREEDY_W8M_SUFFIX");
      return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    static const bool mk_ng_suffix_on = []() {
      const char* e = std::getenv("XLLM_DSV41_MK_NG_SUFFIX");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    static const bool mk_ng_t2l_on = []() {
      const char* e = std::getenv("XLLM_DSV41_MK_NG_TREE2L");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    static const bool d4_fast_topk_on = []() {
      const char* e = std::getenv("XLLM_DSV41_FAST_TOPK_SAMPLING");
      return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    static const bool d4_stoch_draft_on = []() {
      const char* e = std::getenv("XLLM_DSV41_STOCHASTIC_DRAFT");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    static const int32_t d4_ng_q8_max_b = []() {
      const char* e = std::getenv("XLLM_DSV41_NONGREEDY_Q8_MAX_B");
      return (e && e[0]) ? std::atoi(e) : 4;
    }();
    static const int32_t d4_ng_q10_max_b = []() {
      const char* e = std::getenv("XLLM_DSV41_NONGREEDY_Q10_MAX_B");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    static const bool d4_41216_only_q6 = []() {
      const char* e = std::getenv("XLLM_DSV41_W9Z_41216_ONLY_Q6");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    const bool d4_ng_eligible =
        d4_fast_topk_on && !d4_stoch_draft_on &&
        !input.sampling_params.all_greedy_sample &&
        !input.sampling_params.return_probs &&
        !input.sampling_params.logprobs &&
        !input.sampling_params.logprob_token_ids.defined() &&
        !input.sampling_params.filter_bitmask.defined() &&
        !input.sampling_params.filter_mask.defined() &&
        input.json_object_states.empty() &&
        input.sampling_params.top_k.defined() &&
        input.sampling_params.all_valid_small_topk &&
        input.sampling_params.max_top_k >= 1 &&
        input.sampling_params.max_top_k <= 256 &&
        input.sampling_params.do_sample.defined();
    const bool allow_ng_tree_2b_top = d4_ng_tree_2b_on && d4_ng_eligible;
    const bool allow_ng_suffix =
        (d4_ng_w8m_suf_on || (mk_ng_suffix_on && d4_ng_tree_2b_on)) && d4_ng_eligible;
    const int32_t kv_max_len_s = input.input_params.meta.kv_max_seq_len;
    const bool d4_long_ctx_force_q6 = d4_41216_only_q6 && kv_max_len_s > 32768;
    // D4xD5 boundary guard: under enable_schedule_overlap=true, scheduler
    // pre-allocates 2*(k_spec_s+1) lookahead tokens; clamp k_cand > k_spec_s
    // down to k_spec_s whenever any sequence is within 2*(k_cand+1) of a
    // block_size boundary so prepare_context_kv never indexes an unallocated block.
    auto async_overlap_safe_k = [&](int32_t k_cand) -> int32_t {
      if (!async_output_enabled_ || k_cand <= k_spec_s) {
        return k_cand;
      }
      const int32_t blk_sz = std::max<int32_t>(1, options_.block_size());
      const auto& kv_lens = input.input_params.attention.host.kv_seq_lens;
      if (static_cast<int32_t>(kv_lens.size()) < bsz_s) {
        return k_spec_s;
      }
      for (int32_t i = 0; i < bsz_s; ++i) {
        if ((kv_lens[i] % blk_sz) + 2 * (k_cand + 1) > blk_sz) {
          return k_spec_s;
        }
      }
      return k_cand;
    };
    if (local_suffix_enabled_ &&
        !input.input_params.meta.is_graph_warmup &&
        (input.sampling_params.all_greedy_sample || allow_ng_suffix) &&
        !input.sampling_params.return_probs &&
        bsz_s > 0 && k_spec_s > 0) {
      int32_t k_stride = k_spec_s;
      const bool have_seq_suf =
          !async_output_enabled_ &&
          !seq_suf.empty() &&
          (static_cast<int32_t>(seq_suf.size()) % bsz_s) == 0 &&
          (static_cast<int32_t>(seq_suf.size()) / bsz_s) >= k_spec_s &&
          (static_cast<int32_t>(seq_suf.size()) / bsz_s) <= 16;
      if (have_seq_suf) {
        k_stride = static_cast<int32_t>(seq_suf.size()) / bsz_s;
      }
      std::vector<int64_t> suf_flat(static_cast<size_t>(bsz_s) * k_stride, -1);
      last_step_suf_rows_.assign(static_cast<size_t>(bsz_s), 0);
      int32_t rows_with_hit = 0;
      int32_t rows_full_hit = 0;
      int32_t rows_suf_ge8 = 0;
      int32_t rows_suf_ge7 = 0;
      int32_t rows_suf_ge5 = 0;
      int32_t min_row_avail = k_stride;
      bool have_candidates = false;
      if (have_seq_suf) {
        // W8N-1/2: 100% own-prompt+response flat SequenceLocalLookup received via SHM identically on all ranks!
        have_candidates = true;
        for (int32_t i = 0; i < bsz_s; ++i) {
          int32_t take = 0;
          for (int32_t t = 0; t < k_stride; ++t) {
            const int32_t v = seq_suf[static_cast<size_t>(i) * k_stride + t];
            suf_flat[static_cast<size_t>(i) * k_stride + t] = static_cast<int64_t>(v);
            if (v >= 0) ++take;
          }
          last_step_suf_rows_[i] = take;
          if (take > 0) ++rows_with_hit;
          if (take >= k_spec_s) ++rows_full_hit;
          if (take >= 8) ++rows_suf_ge8;
          if (take >= 7) ++rows_suf_ge7;
          if (take >= 5) ++rows_suf_ge5;
          if (take < min_row_avail) min_row_avail = take;
        }
      } else if (local_suffix_cache_ != nullptr &&
                 input.token_ids_host.defined() &&
                 input.token_ids_host.scalar_type() == torch::kInt &&
                 static_cast<int32_t>(input.input_params.embedding.request_ids.size()) == bsz_s &&
                 input.token_ids_host.numel() >= bsz_s) {
        have_candidates = true;
        const auto& req_ids = input.input_params.embedding.request_ids;
        std::unordered_set<std::string> cur_ids;
        cur_ids.reserve(static_cast<size_t>(bsz_s));
        for (int32_t i = 0; i < bsz_s; ++i) {
          if (!req_ids[i].empty()) cur_ids.insert(req_ids[i]);
        }
        for (auto it = local_suffix_active_.begin(); it != local_suffix_active_.end(); ) {
          if (cur_ids.find(*it) == cur_ids.end()) {
            if (local_suffix_cache_->has_active_request(*it)) {
              local_suffix_cache_->stop_request(*it);
            }
            local_suffix_recent_.erase(*it);
            it = local_suffix_active_.erase(it);
          } else {
            ++it;
          }
        }
        const int32_t* anchor_ptr = input.token_ids_host.const_data_ptr<int32_t>();
        const size_t max_depth = static_cast<size_t>(local_suffix_cache_->max_tree_depth());
        for (int32_t i = 0; i < bsz_s; ++i) {
          const std::string& rid = req_ids[i];
          if (rid.empty()) continue;
          const int32_t anchor = anchor_ptr[i];
          if (!local_suffix_cache_->has_active_request(rid)) {
            local_suffix_cache_->start_request(rid, std::span<const int32_t>(&anchor, 1));
            local_suffix_recent_[rid] = {anchor};
            local_suffix_active_.insert(rid);
          } else {
            auto& rec = local_suffix_recent_[rid];
            if (rec.empty() || rec.back() != anchor) {
              local_suffix_cache_->add_active_response(rid, std::span<const int32_t>(&anchor, 1));
              rec.push_back(anchor);
              if (rec.size() > max_depth) {
                rec.erase(rec.begin(), rec.end() - max_depth);
              }
            }
            local_suffix_active_.insert(rid);
          }
          const auto& rec = local_suffix_recent_[rid];
          if (static_cast<int32_t>(rec.size()) >= local_suffix_min_match_) {
            const SuffixDecodingDraft sd = local_suffix_cache_->speculate(
                rid,
                std::span<const int32_t>(rec.data(), rec.size()),
                /*max_spec_tokens=*/k_spec_s,
                /*max_spec_factor=*/local_suffix_max_factor_,
                /*max_spec_offset=*/0.0f,
                /*min_token_prob=*/0.1f,
                /*use_tree_spec=*/false);
            if (sd.match_len >= local_suffix_min_match_ && !sd.token_ids.empty()) {
              const int32_t take = std::min<int32_t>(k_spec_s, static_cast<int32_t>(sd.token_ids.size()));
              for (int32_t t = 0; t < take; ++t) {
                suf_flat[static_cast<size_t>(i) * k_spec_s + t] = static_cast<int64_t>(sd.token_ids[t]);
              }
              last_step_suf_rows_[i] = take;
              ++rows_with_hit;
              if (take >= k_spec_s) ++rows_full_hit;
              if (take >= 5) ++rows_suf_ge5;
            }
          }
        }
      }
      if (have_candidates) {
        ++suf_stat_steps_;
        suf_stat_row_total_ += bsz_s;
        suf_stat_row_hits_ += rows_with_hit;
        const bool want_conf = draft_impl_->has_dspark_confidence_head() &&
                               adaptive_spec_controller_ != nullptr &&
                               adaptive_spec_controller_->enabled();
        auto upload_suf_pinned = [&](int32_t k_use) -> torch::Tensor {
          static thread_local torch::Tensor w8m_pin;
          const int64_t need = static_cast<int64_t>(bsz_s) * k_use;
          if (!w8m_pin.defined() || w8m_pin.numel() < need) {
            w8m_pin = torch::empty(
                {std::max<int64_t>(512, need)},
                torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
          }
          torch::Tensor view = w8m_pin.narrow(0, 0, need).view({bsz_s, k_use});
          int64_t* dst = view.data_ptr<int64_t>();
          if (k_use == k_stride) {
            std::memcpy(dst, suf_flat.data(), static_cast<size_t>(need) * sizeof(int64_t));
          } else {
            for (int32_t i = 0; i < bsz_s; ++i) {
              std::memcpy(dst + static_cast<size_t>(i) * k_use,
                          suf_flat.data() + static_cast<size_t>(i) * k_stride,
                          static_cast<size_t>(k_use) * sizeof(int64_t));
            }
          }
          return view.to(device_, /*non_blocking=*/true);
        };
        static const int32_t w8n_dyn_k_max = []() {
          const char* e = std::getenv("XLLM_DSV41_W8N_DYNAMIC_K_MAX");
          return (e && e[0]) ? std::clamp(std::atoi(e), 0, 15) : 0;
        }();
        static const int32_t w8n_dyn_k_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W8N_DYNAMIC_K_MAX_B");
          return (e && e[0]) ? std::max(1, std::atoi(e)) : 16;
        }();
        // W8R_DSPARK_ZERO_SYNC_ORCHESTRATION:
        // - B < q8_min_b: zero-overhead q=6 Adaptive Confidence Tree + Hybrid Suffix+DSpark Tree (+ skip_draft K=7!)
        // - B >= q8_min_b: Unified q=8 Full [a0..a4, b0, b1] Tree + Hybrid Suffix+DSpark Tree + Linear K=7!
        // - 100% GPU-side assembly (2 us, ZERO host sync, ZERO pageable H2D, overlapped prepare_validate_inputs!)
        static const int32_t w8r_q8_min_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 8;
        }();
        static const int32_t w8r_q8_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 16;
        }();
        static const bool w8o_hybrid_suf_tree = []() {
          const char* e = std::getenv("XLLM_DSV41_W8O_HYBRID_SUF_TREE");
          return e == nullptr || !(e[0] == '0' && e[1] == '\0');
        }();
        static const bool w8o_all_suf_hybrid = []() {
          const char* e = std::getenv("XLLM_DSV41_W8O_ALL_SUF_HYBRID_TREE");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const bool w8r_always_tree_q6 = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_ALWAYS_TREE_Q6");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        // W9E_1PASS_K_PER_BATCH: workload-agnostic batch-size K(B) in {5,6,7,8,9} (0=default)
        auto w9_1pass_k_for_b = [](int32_t b, int32_t def_k) -> int32_t {
          static const int32_t kb1 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B1"); return (e && e[0]) ? std::atoi(e) : 0; }();
          static const int32_t kb2 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B2"); return (e && e[0]) ? std::atoi(e) : 0; }();
          static const int32_t kb4 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B4"); return (e && e[0]) ? std::atoi(e) : 0; }();
          static const int32_t kb8 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B8"); return (e && e[0]) ? std::atoi(e) : 0; }();
          static const int32_t kb16 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B16"); return (e && e[0]) ? std::atoi(e) : 0; }();
          int32_t v = (b <= 1) ? kb1 : ((b <= 2) ? kb2 : ((b <= 4) ? kb4 : ((b <= 8) ? kb8 : kb16)));
          return (v >= 1 && v <= 12) ? v : def_k;
        };
        const int32_t w9_eff_k = w9_1pass_k_for_b(bsz_s, k_spec_s);
        // W8W_CHAINED_WORKER_ROUTE + W9Q_HYBRID_CHAINED_TREE:
        // Batch-size-selective K=9 for B in [min_b, max_b], Tree-2B for all other B!
        static const int32_t w8w_chained_k_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_K");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w9q_chained_min_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_CHAINED_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w8w_chained_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 4;
        }();
        const bool b32_row128_guard_chain_w =
            layer::deepseek_v41_b32_row128_guard_enabled();
        const bool can_w8w_chained =
            !b32_row128_guard_chain_w &&
            !want_conf && input.json_object_states.empty() &&
            k_spec_s == 5 && w8w_chained_k_w > 5 && w8w_chained_k_w <= 10 &&
            bsz_s >= w9q_chained_min_b_w && bsz_s <= w8w_chained_max_b_w;
        const bool can_w8r_tree =
            w8o_tree_2b_worker && !can_w8w_chained && !want_conf && input.json_object_states.empty() &&
            w9_eff_k == 5 && k_spec_s == 5 && bsz_s > 0 && bsz_s <= 16;
        // W8X_WORKER_K3_AND_SUF_K9
        static const int32_t w8x_k3_min_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_K3_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w8x_gated_k9_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_GATED_K9_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w8x_suf_upgrade_k9 = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_SUFFIX_UPGRADE_K9");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        const bool can_w8x_k3 =
            !b32_row128_guard_chain_w &&
            !w8o_tree_2b_worker && !can_w8w_chained && !want_conf &&
            input.json_object_states.empty() && k_spec_s == 5 &&
            w8x_k3_min_b_w > 0 && bsz_s >= w8x_k3_min_b_w;
        // W9R_WORKER_TREE3B_Q10
        static const bool w9r_tree3b_q10_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_TREE3B_Q10");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int32_t w9r_q10_min_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w9r_q10_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 4;
        }();
        static const int32_t w10a_q10_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W10A_HYBRID_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        // W10E_WORKER_TREE2L_MAIN
        static const bool w10e_t2l_en = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L");
          return e != nullptr && e[0] == '1';
        }();
        static const int32_t w10e_t2l_min_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w10e_t2l_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 16;
        }();
        static const int32_t w10e_t2l_q10_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w10e_always_t2l = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_ALWAYS_TREE_2L");
          return e != nullptr && e[0] == '1';
        }();
        static const int32_t w10d_lin_q9_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q9_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w10d_lin_q7_max_b_w = []() {
          const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q7_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const bool use_w10e_q10 = can_w8r_tree && w10e_t2l_en &&
            w10e_t2l_q10_max_b > 0 && bsz_s >= w10e_t2l_min_b &&
            bsz_s <= w10e_t2l_max_b && bsz_s <= w10e_t2l_q10_max_b &&
            (bsz_s * 10 <= 128);
        const bool use_w9r_q10 = can_w8r_tree &&
            (use_w10e_q10 ||
             (w10d_lin_q9_max_b_w > 0 && bsz_s <= w10d_lin_q9_max_b_w && (bsz_s * 10 <= 128)) ||
             (w10a_q10_max_b_w > 0 && bsz_s <= w10a_q10_max_b_w && (bsz_s * 10 <= 128)) ||
             (w9r_tree3b_q10_w && bsz_s >= w9r_q10_min_b_w && bsz_s <= w9r_q10_max_b_w &&
              (!b32_row128_guard_chain_w || (bsz_s * 10 <= 128))));
        static const int32_t w10b_suf_q10_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W10B_SUF_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w10b_suf_q10_min_rows = []() {
          const char* e = std::getenv("XLLM_DSV41_W10B_SUF_Q10_MIN_ROWS");
          return (e && e[0]) ? std::max(1, std::atoi(e)) : 1;
        }();
        static const int32_t w10b_suf_q8_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W10B_SUF_Q8_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w10b_suf_q8_min_rows = []() {
          const char* e = std::getenv("XLLM_DSV41_W10B_SUF_Q8_MIN_ROWS");
          return (e && e[0]) ? std::max(1, std::atoi(e)) : 3;
        }();
        // Wave 6D-1: Opt-in lossless non-greedy suffix dynamic Q=8/Q=10 & Q=6 linear option.
        static const bool ng_w10b_suf_dyn_q = []() {
          const char* e = std::getenv("XLLM_DSV41_NG_W10B_SUF_DYNAMIC_Q");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int32_t ng_suf_q10_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_NG_W10B_SUF_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        static const int32_t ng_suf_q8_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_NG_W10B_SUF_Q8_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 4;
        }();
        static const int32_t ng_suf_q6_lin_min_avail = []() {
          const char* e = std::getenv("XLLM_DSV41_NG_W8M_SUF_Q6_LINEAR_MIN_AVAIL");
          return (e && e[0]) ? std::max(0, std::atoi(e)) : 0;
        }();
        const int32_t base_k = (can_w8r_tree && bsz_s >= w8r_q8_min_b && bsz_s <= w8r_q8_max_b)
                                   ? 7
                                   : k_spec_s;
        const bool will_skip_base =
            local_suffix_skip_draft_ && !want_conf && rows_full_hit == bsz_s &&
            (base_k <= k_spec_s || min_row_avail >= base_k);
        const bool do_w10b_suf_q10 =
            can_w8r_tree && !can_w8w_chained && !can_w8x_k3 && !use_w9r_q10 &&
            !will_skip_base && have_seq_suf && input.json_object_states.empty() &&
            w10b_suf_q10_max_b > 0 && bsz_s <= w10b_suf_q10_max_b &&
            rows_suf_ge8 >= w10b_suf_q10_min_rows && k_stride >= 9 && (bsz_s * 10 <= 128);
        const bool do_w10b_suf_q8 =
            can_w8r_tree && !can_w8w_chained && !can_w8x_k3 && !use_w9r_q10 &&
            !do_w10b_suf_q10 && !will_skip_base && have_seq_suf && input.json_object_states.empty() &&
            w10b_suf_q8_max_b > 0 && bsz_s > w8r_q8_max_b && bsz_s <= w10b_suf_q8_max_b &&
            rows_suf_ge7 >= w10b_suf_q8_min_rows && k_stride >= 7 && (bsz_s * 8 <= 128);
        static const bool mk_ng_wide_on = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_WIDE_TREE");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        auto mk_can_fit_k = [&](int32_t cand_k) -> bool {
          const int32_t bs = std::max<int32_t>(1, options_.block_size());
          const auto& kv_lens = input.input_params.attention.host.kv_seq_lens;
          if (static_cast<int32_t>(kv_lens.size()) < bsz_s) return false;
          for (int32_t i = 0; i < bsz_s; ++i) {
            const int32_t kvl = (kv_lens.size() == static_cast<size_t>(bsz_s + 1))
                ? (kv_lens[i + 1] - kv_lens[i])
                : kv_lens[i];
            if (kvl <= 0) return false;
            if (((kvl - 1) % bs) + cand_k >= bs) return false;
          }
          return true;
        };
        const int32_t wide_cand_k = (bsz_s <= 2) ? 15 : 11;
        const bool ng_wide_top =
            allow_ng_tree_2b_top && mk_ng_wide_on && can_w8r_tree && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= 4 && mk_can_fit_k(wide_cand_k);
        static const bool mk_ng_w10c_q8_on = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_W10C_Q8");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int32_t mk_ng_t3b_q10_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_TREE3B_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t mk_ng_w10e_q10_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_W10E_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const bool ng_t3b_q10 =
            allow_ng_tree_2b_top && !ng_wide_top && mk_ng_t3b_q10_max_b > 0 &&
            can_w8r_tree && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= mk_ng_t3b_q10_max_b && (bsz_s * 10 <= 128);
        const bool ng_w10e_q10 =
            allow_ng_tree_2b_top && !ng_wide_top && !ng_t3b_q10 &&
            mk_ng_w10e_q10_max_b > 0 && can_w8r_tree && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= mk_ng_w10e_q10_max_b && (bsz_s * 10 <= 128);
        const bool ng_w10c_top =
            allow_ng_tree_2b_top && !ng_wide_top && !ng_t3b_q10 && !ng_w10e_q10 &&
            mk_ng_w10c_q8_on && can_w8r_tree && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= 4;
        const bool ng_t2l_q8 =
            allow_ng_tree_2b_top && !ng_wide_top && !ng_t3b_q10 && !ng_w10e_q10 &&
            (mk_ng_t2l_on || ng_w10c_top) && d4_ng_q8_max_b > 0 &&
            bsz_s <= d4_ng_q8_max_b && can_w8r_tree && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= 4;
        int32_t target_k_raw = k_spec_s;
        if (!input.sampling_params.all_greedy_sample) {
          if (d4_ng_tree_2b_on && can_w8r_tree && !d4_long_ctx_force_q6) {
            if (ng_wide_top) {
              target_k_raw = wide_cand_k;
            } else if ((d4_ng_q10_max_b > 0 && bsz_s <= d4_ng_q10_max_b &&
                        bsz_s * 10 <= 128) || ng_t3b_q10 || ng_w10e_q10) {
              target_k_raw = 9;
            } else if ((d4_ng_q8_max_b > 0 && bsz_s <= d4_ng_q8_max_b &&
                        bsz_s * 8 <= 128) || ng_w10c_top) {
              target_k_raw = 7;
            } else if (ng_w10b_suf_dyn_q && kv_max_len_s + 10 <= 41216 &&
                       have_seq_suf && !can_w8w_chained && !can_w8x_k3 &&
                       input.json_object_states.empty()) {
              // Wave 6D-1: Upgrade to Q=10 (B<=2, avail>=7) or Q=8 (B<=4, avail>=5)
              // ONLY on suffix hit within pre-captured <=41K buckets, preserving
              // both Tree-2L DSpark rescue leaves (w10c_draft_q=7, 100% lossless).
              if (use_w10e_q10 && ng_suf_q10_max_b > 0 &&
                  bsz_s <= ng_suf_q10_max_b && rows_suf_ge7 >= 1 &&
                  k_stride >= 9 && (bsz_s * 10 <= 128)) {
                target_k_raw = 9;
                LOG_FIRST_N(INFO, 4) << "V41_W6D_NG_SUF_DYN_Q_ACTIVE B=" << bsz_s
                                     << " target_k=9 ge5=" << rows_suf_ge5
                                     << " ge7=" << rows_suf_ge7;
              } else if (w10e_t2l_en && ng_suf_q8_max_b > 0 &&
                         bsz_s >= w10e_t2l_min_b && bsz_s <= w10e_t2l_max_b &&
                         bsz_s <= ng_suf_q8_max_b && rows_suf_ge5 >= 1 &&
                         k_stride >= 7 && (bsz_s * 8 <= 128)) {
                target_k_raw = 7;
                LOG_FIRST_N(INFO, 4) << "V41_W6D_NG_SUF_DYN_Q_ACTIVE B=" << bsz_s
                                     << " target_k=7 ge5=" << rows_suf_ge5
                                     << " ge7=" << rows_suf_ge7;
              }
            }
          }
          target_k_raw = async_overlap_safe_k(target_k_raw);
        } else {
          if (adaptive_greedy_q_.config().enabled && can_w8r_tree &&
              !can_w8w_chained && !can_w8x_k3 &&
              input.json_object_states.empty()) {
            const bool w7_allow_q10 =
                use_w10e_q10 && !d4_long_ctx_force_q6 &&
                (kv_max_len_s + 10 <= 41216) && (bsz_s * 10 <= 128);
            const bool w7_allow_q8 =
                w10e_t2l_en && bsz_s >= w10e_t2l_min_b &&
                bsz_s <= w10e_t2l_max_b && !d4_long_ctx_force_q6 &&
                (kv_max_len_s + 8 <= 41216) && (bsz_s * 8 <= 128);
            const AdaptiveQDecision w7_dec = adaptive_greedy_q_.select_k(
                bsz_s, k_spec_s, input.input_params.embedding.request_ids,
                have_seq_suf, rows_suf_ge5, rows_suf_ge7, k_stride,
                w7_allow_q10, w7_allow_q8);
            target_k_raw = w7_dec.target_k;
            const auto& w7_st = adaptive_greedy_q_.stats();
            if ((driver_ || dp_driver_) && w7_st.steps > 0 &&
                (w7_st.steps % 200) == 0) {
              LOG(INFO) << "V41_W7_ADAPTIVE_GREEDY_Q_STATS steps=" << w7_st.steps
                        << " q6=" << w7_st.q6 << " q8=" << w7_st.q8
                        << " q10=" << w7_st.q10
                        << " suf_q8=" << w7_st.suf_q8
                        << " suf_q10=" << w7_st.suf_q10
                        << " acc_q8=" << w7_st.acc_q8
                        << " acc_q10=" << w7_st.acc_q10
                        << " tracked=" << adaptive_greedy_q_.tracked_requests();
            }
          } else {
            target_k_raw = can_w8w_chained
                ? w8w_chained_k_w
                : (can_w8x_k3
                       ? 3
                       : ((use_w9r_q10 || do_w10b_suf_q10)
                              ? 9
                              : (do_w10b_suf_q8 ? 7 : base_k)));
          }
          target_k_raw = async_overlap_safe_k(target_k_raw);
        }
        const int32_t target_k = target_k_raw;
        if (local_suffix_skip_draft_ && input.sampling_params.all_greedy_sample &&
            !want_conf && rows_full_hit == bsz_s &&
            (target_k <= k_spec_s || min_row_avail >= target_k)) {
          // W8S_SKIP_DRAFT_MATCH_TARGET_K: avoid uncaptured q=8 eager fallback on B<q8_min_b!
          static const bool w8s_skip_draft_upgrade_k = []() {
            const char* e = std::getenv("XLLM_DSV41_W8S_SKIP_DRAFT_UPGRADE_K");
            return e != nullptr && e[0] == '1' && e[1] == '\0';
          }();
          static const int32_t w9_gated_k7_max_b_w = []() {
            const char* e = std::getenv("XLLM_DSV41_W9_GATED_K7_MAX_B");
            return (e && e[0]) ? std::atoi(e) : 0;
          }();
          static const int32_t w9k_skip_k9_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W9K_SKIP_DRAFT_K9_MAX_B");
            return (e && e[0]) ? std::atoi(e) : 0;
          }();
          const int32_t eff_skip_k9_b = std::max(w8x_gated_k9_max_b_w, w9k_skip_k9_max_b);
          int32_t k_use = (ng_wide_top && min_row_avail < target_k) ? ((min_row_avail >= 9 && bsz_s <= 2 && k_stride >= 9) ? 9 : 7) : target_k;
          if (w8x_suf_upgrade_k9 && have_seq_suf && input.json_object_states.empty() &&
              !can_w8x_k3 && eff_skip_k9_b > 0 && bsz_s <= eff_skip_k9_b &&
              min_row_avail >= 9 && k_stride >= 9) {
            k_use = 9;
          } else if (w8x_suf_upgrade_k9 && have_seq_suf && input.json_object_states.empty() &&
              !can_w8x_k3 && w9_gated_k7_max_b_w > 0 && bsz_s <= w9_gated_k7_max_b_w &&
              min_row_avail >= 7 && k_stride >= 7) {
            k_use = 7;
          } else if (w8s_skip_draft_upgrade_k && have_seq_suf && input.json_object_states.empty() &&
              w8n_dyn_k_max > k_use && bsz_s <= w8n_dyn_k_max_b) {
            if (w8n_dyn_k_max >= 15 && min_row_avail >= 15 && bsz_s == 1) {
              k_use = 15;
            } else if (w8n_dyn_k_max >= 11 && min_row_avail >= 11 && bsz_s == 1) {
              k_use = 11;
            } else if (w8n_dyn_k_max >= 7 && min_row_avail >= 7 && (bsz_s * 8) <= 128) {
              k_use = 7;
            }
          }
          if (!input.sampling_params.all_greedy_sample) {
            if (!ng_wide_top && k_use > 9) k_use = 9;
            if (k_use != 5 && k_use != 7 && k_use != 9 &&
                !(ng_wide_top && (k_use == 11 || k_use == 15))) {
              k_use = k_spec_s;
            }
            if (d4_long_ctx_force_q6) k_use = k_spec_s;
          }
          k_use = async_overlap_safe_k(k_use);
          const bool b32_row128_guard_suf =
              layer::deepseek_v41_b32_row128_guard_enabled();
          k_use = safe_row128_spec_k(bsz_s, k_use, b32_row128_guard_suf);
          if (b32_row128_guard_suf) {
            CHECK_LE(static_cast<int64_t>(bsz_s) *
                         (static_cast<int64_t>(k_use) + 1),
                     128)
                << "XLLM_DSV41_B32_ROW128_GUARD requires suffix-skip "
                << "B * (k_use + 1) <= 128 (got B=" << bsz_s
                << ", k_use=" << k_use << ")";
          }
          prepare_validate_inputs(input, validate_input, k_use);
          {
            c10::StreamGuard sg = compute_stream_->set_stream_guard();
            draft_block.proposal = DraftProposal(upload_suf_pinned(k_use));
          }
          last_step_tree_2b_active_ =
              allow_ng_tree_2b_top && (k_use == 5 || k_use == 7 || k_use == 9 || k_use == 11 || k_use == 15);
          handled_by_local_suffix = true;
          ++suf_stat_skip_draft_;
          if (k_use > k_spec_s) ++suf_stat_dyn_k_steps_;
        } else if (can_w8r_tree) {
          // Run DSpark draft overlapped with prepare_validate_inputs(target_k)!
          static const int32_t w10c_1pass_hyb_max_b_w = []() {
            const char* e = std::getenv("XLLM_DSV41_W10C_1PASS_HYB_Q8_MAX_B");
            return (e && e[0]) ? std::atoi(e) : 0;
          }();
          const int32_t w10c_draft_q =
              ((use_w10e_q10 && target_k == 9) || ng_w10c_top || ng_w10e_q10)
                  ? 7
                  : ((target_k == 9 && w10d_lin_q9_max_b_w > 0 && bsz_s <= w10d_lin_q9_max_b_w)
                         ? 9
                         : ((target_k == 7 &&
                             ((w10e_t2l_en && bsz_s >= w10e_t2l_min_b && bsz_s <= w10e_t2l_max_b) ||
                              (w10d_lin_q7_max_b_w > 0 && bsz_s <= w10d_lin_q7_max_b_w) ||
                              (w10c_1pass_hyb_max_b_w > 0 && bsz_s <= w10c_1pass_hyb_max_b_w)))
                                ? 7
                                : -1));
          ForwardInput query_input;
          prepare_query_inputs(input, query_input, w10c_draft_q);
          query_input.input_params.use_dflash_proposal_attention = true;
          // W9O-3: pass per-row own-context suffix availability into hybrid tree-gated draft!
          if (static_cast<int32_t>(last_step_suf_rows_.size()) >= bsz_s) {
            query_input.input_params.embedding.local_suffix_draft_tokens.assign(
                last_step_suf_rows_.begin(), last_step_suf_rows_.begin() + bsz_s);
          }
          kernel::musa::v13_mk_dspark_wide_variant_tls() =
              ng_wide_top ? ((bsz_s <= 2) ? 3 : 4)
                          : (ng_t3b_q10 ? 6 : (ng_w10e_q10 ? 7 : (ng_w10c_top ? 5 : 0)));
          draft_block = execute_draft_query(
              input, std::move(query_input), false, &validate_input, target_k);
          kernel::musa::v13_mk_dspark_wide_variant_tls() = 0;
          if (draft_block.proposal.token_ids().defined() &&
              (draft_block.proposal.token_ids().size(1) == 8 ||
               draft_block.proposal.token_ids().size(1) == 10 ||
               draft_block.proposal.token_ids().size(1) == 11 ||
               draft_block.proposal.token_ids().size(1) == 12 ||
               draft_block.proposal.token_ids().size(1) == 15) &&
              !draft_block.proposal.draft_probs().has_value()) {
            torch::Tensor orig = draft_block.proposal.token_ids();
            torch::Tensor suf_dev;
            torch::Tensor mode_dev;
            if (rows_with_hit > 0) {
              static thread_local torch::Tensor w8r_pin_suf;
              static thread_local torch::Tensor w8r_pin_mode;
              const int64_t need_s = static_cast<int64_t>(bsz_s) * target_k;
              if (!w8r_pin_suf.defined() || w8r_pin_suf.numel() < need_s) {
                w8r_pin_suf = torch::empty(
                    {std::max<int64_t>(256, need_s)},
                    torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
              }
              if (!w8r_pin_mode.defined() || w8r_pin_mode.numel() < bsz_s) {
                w8r_pin_mode = torch::empty(
                    {std::max<int64_t>(64, bsz_s)},
                    torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
              }
              torch::Tensor ps_v = w8r_pin_suf.narrow(0, 0, need_s).view({bsz_s, target_k});
              torch::Tensor pm_v = w8r_pin_mode.narrow(0, 0, bsz_s);
              int64_t* sp = ps_v.data_ptr<int64_t>();
              int32_t* mp = pm_v.data_ptr<int32_t>();
              for (int32_t i = 0; i < bsz_s; ++i) {
                const int32_t avail = last_step_suf_rows_[i];
                for (int32_t t = 0; t < target_k; ++t) {
                  sp[static_cast<size_t>(i) * target_k + t] =
                      (t < k_stride) ? suf_flat[static_cast<size_t>(i) * k_stride + t] : int64_t{-1};
                }
                if (avail <= 0) {
                  mp[i] = 0;  // pure DSpark
                } else if (input.sampling_params.all_greedy_sample &&
                           !w8o_all_suf_hybrid && avail >= target_k && k_stride >= target_k) {
                  mp[i] = 2;  // Linear high-conf suffix (target_k tokens)
                } else if (!input.sampling_params.all_greedy_sample &&
                           target_k == k_spec_s && ng_suf_q6_lin_min_avail > 0 &&
                           avail >= ng_suf_q6_lin_min_avail &&
                           avail >= target_k && k_stride >= target_k) {
                  mp[i] = 2;  // Wave 6D-1: opt-in linear 5-token suffix on Q=6
                  LOG_FIRST_N(INFO, 2) << "V41_W6D_NG_SUF_Q6_LINEAR_ACTIVE B=" << bsz_s
                                       << " avail=" << avail
                                       << " min_avail=" << ng_suf_q6_lin_min_avail;
                } else {
                  mp[i] = w8o_hybrid_suf_tree ? 1 : 2;  // Hybrid Suffix + DSpark Branch-B rescue!
                }
              }
              c10::StreamGuard sg = compute_stream_->set_stream_guard();
              suf_dev = ps_v.to(orig.device(), /*non_blocking=*/true);
              mode_dev = pm_v.to(orig.device(), /*non_blocking=*/true);
            }
            c10::StreamGuard sg = compute_stream_->set_stream_guard();
            if (validate_input.metadata_ready_event != nullptr) {
              speculative_worker::wait_metadata_ready_event(validate_input, *compute_stream_);
            }
            torch::Tensor out_draft = torch::empty({bsz_s, target_k}, orig.options());
            if (!validate_input.positions.is_contiguous()) {
              validate_input.positions = validate_input.positions.contiguous();
            }
            const bool always_tree_use = (ng_wide_top || ng_t2l_q8 || ng_t3b_q10 || ng_w10e_q10)
                ? true
                : ((w10e_t2l_en && bsz_s >= w10e_t2l_min_b && bsz_s <= w10e_t2l_max_b)
                       ? w10e_always_t2l
                       : w8r_always_tree_q6);
            kernel::musa::v13_w8r_assemble_tree_step(
                orig, suf_dev, mode_dev, out_draft, validate_input.positions,
                target_k, always_tree_use);
            draft_block.proposal = DraftProposal(std::move(out_draft));
            last_step_tree_2b_active_ = true;
            if (target_k > k_spec_s) ++suf_stat_dyn_k_steps_;
          } else if (draft_block.proposal.token_ids().defined() &&
                     draft_block.proposal.token_ids().size(1) != target_k &&
                     !draft_block.proposal.draft_probs().has_value()) {
            // W9M_HYBRID_TREE_GATED: Pass-2 Gated K=9 (cols=9) or K=7 (cols=7) fired!
            torch::Tensor orig = draft_block.proposal.token_ids();
            int32_t new_k = static_cast<int32_t>(orig.size(1));
            const int32_t safe_new_k = async_overlap_safe_k(new_k);
            if (safe_new_k < new_k) {
              orig = orig.narrow(1, 0, safe_new_k).contiguous();
              new_k = safe_new_k;
              draft_block.proposal = DraftProposal(orig);
            }
            validate_input = ForwardInput{};
            prepare_validate_inputs(input, validate_input, new_k);
            if (rows_with_hit > 0) {
              c10::StreamGuard sg = compute_stream_->set_stream_guard();
              const int32_t k_ov = std::min<int32_t>(new_k, k_stride);
              torch::Tensor suf_dev = upload_suf_pinned(k_ov);
              if (k_ov < new_k) {
                torch::Tensor pad_suf = torch::full(
                    {bsz_s, new_k - k_ov}, -1, suf_dev.options());
                suf_dev = torch::cat({suf_dev, pad_suf}, 1);
              }
              torch::Tensor merged = torch::where(
                  suf_dev >= 0, suf_dev.to(orig.scalar_type()), orig);
              draft_block.proposal = DraftProposal(std::move(merged));
            }
            last_step_tree_2b_active_ = false;
            if (new_k > k_spec_s) ++suf_stat_dyn_k_steps_;
          } else if (draft_block.proposal.token_ids().defined() &&
                     draft_block.proposal.token_ids().size(1) == target_k &&
                     !draft_block.proposal.draft_probs().has_value()) {
            // Wave 10D: Pure-Linear 1-Pass [B, target_k] (q=5/7/9) with optional suffix row overlay!
            if (rows_with_hit > 0) {
              c10::StreamGuard sg = compute_stream_->set_stream_guard();
              torch::Tensor orig = draft_block.proposal.token_ids();
              const int32_t k_ov = std::min<int32_t>(target_k, k_stride);
              torch::Tensor suf_dev = upload_suf_pinned(k_ov);
              if (k_ov < target_k) {
                torch::Tensor pad_suf = torch::full(
                    {bsz_s, target_k - k_ov}, -1, suf_dev.options());
                suf_dev = torch::cat({suf_dev, pad_suf}, 1);
              }
              torch::Tensor merged = torch::where(
                  suf_dev >= 0, suf_dev.to(orig.scalar_type()), orig);
              draft_block.proposal = DraftProposal(std::move(merged));
            }
            last_step_tree_2b_active_ = false;
            if (target_k > k_spec_s) ++suf_stat_dyn_k_steps_;
          }
          handled_by_local_suffix = true;
        } else if (can_w8w_chained) {
          ForwardInput query_input;
          prepare_query_inputs(input, query_input);
          query_input.input_params.use_dflash_proposal_attention = true;
          draft_block = execute_draft_query(
              input, std::move(query_input), false, &validate_input, target_k);
          if (rows_with_hit > 0 && draft_block.proposal.token_ids().defined() &&
              !draft_block.proposal.draft_probs().has_value()) {
            c10::StreamGuard sg = compute_stream_->set_stream_guard();
            torch::Tensor orig = draft_block.proposal.token_ids();
            const int32_t k_ov = std::min<int32_t>(
                static_cast<int32_t>(orig.size(1)), k_stride);
            torch::Tensor suf_dev = upload_suf_pinned(k_ov);
            if (k_ov < orig.size(1)) {
              torch::Tensor pad_suf = torch::full(
                  {bsz_s, orig.size(1) - k_ov}, -1, suf_dev.options());
              suf_dev = torch::cat({suf_dev, pad_suf}, 1);
            }
            torch::Tensor merged = torch::where(
                suf_dev >= 0, suf_dev.to(orig.scalar_type()), orig);
            draft_block.proposal = DraftProposal(std::move(merged));
          }
          handled_by_local_suffix = true;
        } else if (rows_with_hit > 0) {
          // W8X_PARTIAL_SUF_DYN_K: handle dynamic K in {3, 5, 9} safely!
          draft_block = run_decode_draft(input, validate_input);
          if (draft_block.proposal.token_ids().defined() &&
              !draft_block.proposal.draft_probs().has_value()) {
            c10::StreamGuard sg = compute_stream_->set_stream_guard();
            torch::Tensor orig = draft_block.proposal.token_ids();
            const int32_t k_ov = std::min<int32_t>(
                static_cast<int32_t>(orig.size(1)), k_stride);
            torch::Tensor suf_dev = upload_suf_pinned(k_ov);
            if (k_ov < orig.size(1)) {
              torch::Tensor pad_suf = torch::full(
                  {bsz_s, orig.size(1) - k_ov}, -1, suf_dev.options());
              suf_dev = torch::cat({suf_dev, pad_suf}, 1);
            }
            torch::Tensor merged = torch::where(suf_dev >= 0, suf_dev.to(orig.scalar_type()), orig);
            draft_block.proposal = DraftProposal(std::move(merged));
          }
          handled_by_local_suffix = true;
        }
      }
    }
    if (!handled_by_local_suffix) {
      // W9E_1PASS_K_FALLBACK_GATE
      auto w9_1pass_k_fb = [](int32_t b, int32_t def_k) -> int32_t {
        static const int32_t kb1 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B1"); return (e && e[0]) ? std::atoi(e) : 0; }();
        static const int32_t kb2 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B2"); return (e && e[0]) ? std::atoi(e) : 0; }();
        static const int32_t kb4 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B4"); return (e && e[0]) ? std::atoi(e) : 0; }();
        static const int32_t kb8 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B8"); return (e && e[0]) ? std::atoi(e) : 0; }();
        static const int32_t kb16 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B16"); return (e && e[0]) ? std::atoi(e) : 0; }();
        int32_t v = (b <= 1) ? kb1 : ((b <= 2) ? kb2 : ((b <= 4) ? kb4 : ((b <= 8) ? kb8 : kb16)));
        return (v >= 1 && v <= 12) ? v : def_k;
      };
      const int32_t w9_eff_k_fb = w9_1pass_k_fb(bsz_s, k_spec_s);
      static const int32_t w8w_chained_k_fb_chk = []() {
        const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_K");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const int32_t w9q_chained_min_b_fb_chk = []() {
        const char* e = std::getenv("XLLM_DSV41_W9Q_CHAINED_MIN_B");
        return (e && e[0]) ? std::atoi(e) : 1;
      }();
      static const int32_t w8w_chained_max_b_fb_chk = []() {
        const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_MAX_B");
        return (e && e[0]) ? std::atoi(e) : 4;
      }();
      const bool b32_row128_guard_chain_fb_chk =
          layer::deepseek_v41_b32_row128_guard_enabled();
      const bool can_w8w_chained_fb =
          !b32_row128_guard_chain_fb_chk &&
          w8w_chained_k_fb_chk > 5 && w8w_chained_k_fb_chk <= 10 &&
          bsz_s >= w9q_chained_min_b_fb_chk && bsz_s <= w8w_chained_max_b_fb_chk;
      static const bool ng_tree_2b_on = []() {
        const char* e = std::getenv("XLLM_DSV41_NONGREEDY_TREE_2B");
        return e == nullptr || std::strcmp(e, "0") != 0;
      }();
      static const bool fast_topk_on_fb = []() {
        const char* e = std::getenv("XLLM_DSV41_FAST_TOPK_SAMPLING");
        return e == nullptr || std::strcmp(e, "0") != 0;
      }();
      static const bool stoch_draft_on_fb = []() {
        const char* e = std::getenv("XLLM_DSV41_STOCHASTIC_DRAFT");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
      }();
      const bool allow_ng_tree_2b =
          ng_tree_2b_on && fast_topk_on_fb && !stoch_draft_on_fb &&
          !input.sampling_params.all_greedy_sample &&
          !input.sampling_params.return_probs &&
          !input.sampling_params.logprobs &&
          !input.sampling_params.logprob_token_ids.defined() &&
          !input.sampling_params.filter_bitmask.defined() &&
          !input.sampling_params.filter_mask.defined() &&
          input.json_object_states.empty() &&
          input.sampling_params.top_k.defined() &&
          input.sampling_params.all_valid_small_topk &&
          input.sampling_params.max_top_k >= 1 &&
          input.sampling_params.max_top_k <= 256 &&
          input.sampling_params.do_sample.defined();
      if (w8o_tree_2b_worker && !can_w8w_chained_fb && w9_eff_k_fb == 5 &&
          !input.input_params.meta.is_graph_warmup &&
          (input.sampling_params.all_greedy_sample || allow_ng_tree_2b) &&
          !input.sampling_params.return_probs &&
          input.json_object_states.empty() && k_spec_s == 5 && bsz_s > 0 && bsz_s <= 16) {
        static const bool w9r_tree3b_q10_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_TREE3B_Q10");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int32_t w9r_q10_min_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w9r_q10_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 4;
        }();
        static const int32_t w8r_q8_min_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 8;
        }();
        static const int32_t w8r_q8_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 16;
        }();
        static const bool w8r_always_tree_q6_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W8R_ALWAYS_TREE_Q6");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int32_t w10a_q10_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10A_HYBRID_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w10e_t2l_en_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L");
          return e != nullptr && e[0] == '1';
        }();
        static const int32_t w10e_t2l_min_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w10e_t2l_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 16;
        }();
        static const int32_t w10e_t2l_q10_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_Q10_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w10e_always_t2l_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10E_ALWAYS_TREE_2L");
          return e != nullptr && e[0] == '1';
        }();
        static const int32_t w10d_lin_q9_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q9_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w10d_lin_q7_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q7_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const bool use_w10e_q10_fb =
            w10e_t2l_en_fb && w10e_t2l_q10_max_b_fb > 0 &&
            bsz_s >= w10e_t2l_min_b_fb && bsz_s <= w10e_t2l_max_b_fb &&
            bsz_s <= w10e_t2l_q10_max_b_fb && (bsz_s * 10 <= 128);
        const bool use_q10_fb =
            use_w10e_q10_fb ||
            (w10d_lin_q9_max_b_fb > 0 && bsz_s <= w10d_lin_q9_max_b_fb && (bsz_s * 10 <= 128)) ||
            (w10a_q10_max_b_fb > 0 && bsz_s <= w10a_q10_max_b_fb && (bsz_s * 10 <= 128)) ||
            (w9r_tree3b_q10_fb && bsz_s >= w9r_q10_min_b_fb && bsz_s <= w9r_q10_max_b_fb &&
             (!b32_row128_guard_chain_fb_chk || (bsz_s * 10 <= 128)));
        static const bool mk_ng_wide_fb_on = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_WIDE_TREE");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        auto mk_can_fit_k_fb = [&](int32_t cand_k) -> bool {
          const int32_t bs = std::max<int32_t>(1, options_.block_size());
          const auto& kv_lens = input.input_params.attention.host.kv_seq_lens;
          if (static_cast<int32_t>(kv_lens.size()) < bsz_s) return false;
          for (int32_t i = 0; i < bsz_s; ++i) {
            const int32_t kvl = (kv_lens.size() == static_cast<size_t>(bsz_s + 1))
                ? (kv_lens[i + 1] - kv_lens[i])
                : kv_lens[i];
            if (kvl <= 0) return false;
            if (((kvl - 1) % bs) + cand_k >= bs) return false;
          }
          return true;
        };
        const int32_t wide_cand_k_fb = (bsz_s <= 2) ? 15 : 11;
        const bool ng_wide_fb =
            allow_ng_tree_2b && mk_ng_wide_fb_on && !d4_long_ctx_force_q6 &&
            bsz_s >= 1 && bsz_s <= 4 && mk_can_fit_k_fb(wide_cand_k_fb);
        static const bool mk_ng_w10c_q8_fb_on = []() {
          const char* e = std::getenv("XLLM_DSV41_MK_NG_W10C_Q8");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        const bool ng_w10c_fb =
            allow_ng_tree_2b && !ng_wide_fb && mk_ng_w10c_q8_fb_on &&
            !d4_long_ctx_force_q6 && bsz_s >= 1 && bsz_s <= 4;
        const bool ng_t2l_q8_fb =
            allow_ng_tree_2b && !ng_wide_fb && (mk_ng_t2l_on || ng_w10c_fb) &&
            d4_ng_q8_max_b > 0 && bsz_s <= d4_ng_q8_max_b &&
            !d4_long_ctx_force_q6 && bsz_s >= 1 && bsz_s <= 4;
        // Wave 2 D4b: Allow lossless non-greedy dynamic Q=8 (K=7) for B<=ng_q8_max_b
        // (and optional Q=10 for B<=ng_q10_max_b) when ctx <= 32768 and async-overlap safe.
        int32_t target_k_fb_raw = k_spec_s;
        if (allow_ng_tree_2b) {
          if (!d4_long_ctx_force_q6) {
            if (ng_wide_fb) {
              target_k_fb_raw = wide_cand_k_fb;
            } else if (d4_ng_q10_max_b > 0 && bsz_s <= d4_ng_q10_max_b &&
                       bsz_s * 10 <= 128) {
              target_k_fb_raw = 9;
            } else if ((d4_ng_q8_max_b > 0 && bsz_s <= d4_ng_q8_max_b &&
                        bsz_s * 8 <= 128) || ng_w10c_fb) {
              target_k_fb_raw = 7;
            }
          }
          target_k_fb_raw = async_overlap_safe_k(target_k_fb_raw);
        } else if (adaptive_greedy_q_.config().enabled &&
                   input.sampling_params.all_greedy_sample) {
          const bool w7_allow_q10_fb =
              use_w10e_q10_fb && !d4_long_ctx_force_q6 &&
              (kv_max_len_s + 10 <= 41216) && (bsz_s * 10 <= 128);
          const bool w7_allow_q8_fb =
              w10e_t2l_en_fb && bsz_s >= w10e_t2l_min_b_fb &&
              bsz_s <= w10e_t2l_max_b_fb && !d4_long_ctx_force_q6 &&
              (kv_max_len_s + 8 <= 41216) && (bsz_s * 8 <= 128);
          const AdaptiveQDecision w7_dec = adaptive_greedy_q_.select_k(
              bsz_s, k_spec_s, input.input_params.embedding.request_ids,
              /*have_seq_suf=*/false, /*rows_suf_ge5=*/0, /*rows_suf_ge7=*/0,
              k_spec_s, w7_allow_q10_fb, w7_allow_q8_fb);
          target_k_fb_raw = async_overlap_safe_k(w7_dec.target_k);
          const auto& w7_st = adaptive_greedy_q_.stats();
          if ((driver_ || dp_driver_) && w7_st.steps > 0 &&
              (w7_st.steps % 200) == 0) {
            LOG(INFO) << "V41_W7_ADAPTIVE_GREEDY_Q_STATS steps=" << w7_st.steps
                      << " q6=" << w7_st.q6 << " q8=" << w7_st.q8
                      << " q10=" << w7_st.q10
                      << " suf_q8=" << w7_st.suf_q8
                      << " suf_q10=" << w7_st.suf_q10
                      << " acc_q8=" << w7_st.acc_q8
                      << " acc_q10=" << w7_st.acc_q10
                      << " tracked=" << adaptive_greedy_q_.tracked_requests();
          }
        } else {
          target_k_fb_raw = use_q10_fb
              ? 9
              : ((bsz_s >= w8r_q8_min_b_fb && bsz_s <= w8r_q8_max_b_fb) ? 7 : k_spec_s);
          target_k_fb_raw = async_overlap_safe_k(target_k_fb_raw);
        }
        const int32_t target_k = target_k_fb_raw;
        static const int32_t w10c_1pass_hyb_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W10C_1PASS_HYB_Q8_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const int32_t w10c_draft_q_fb =
            (allow_ng_tree_2b && target_k == k_spec_s && !ng_w10c_fb)
                ? -1
                : ((use_w10e_q10_fb && target_k == 9)
                       ? 7
                       : ((target_k == 9 &&
                           (allow_ng_tree_2b ||
                            (w10d_lin_q9_max_b_fb > 0 && bsz_s <= w10d_lin_q9_max_b_fb)))
                              ? 9
                              : ((target_k == 7 &&
                                  (allow_ng_tree_2b ||
                                   (w10e_t2l_en_fb && bsz_s >= w10e_t2l_min_b_fb && bsz_s <= w10e_t2l_max_b_fb) ||
                                   (w10d_lin_q7_max_b_fb > 0 && bsz_s <= w10d_lin_q7_max_b_fb) ||
                                   (w10c_1pass_hyb_max_b_fb > 0 && bsz_s <= w10c_1pass_hyb_max_b_fb)))
                                     ? 7
                                     : -1)));
        ForwardInput query_input;
        prepare_query_inputs(input, query_input, w10c_draft_q_fb);
        query_input.input_params.use_dflash_proposal_attention = true;
        kernel::musa::v13_mk_dspark_wide_variant_tls() =
            ng_wide_fb ? ((bsz_s <= 2) ? 3 : 4) : (ng_w10c_fb ? 5 : 0);
        draft_block = execute_draft_query(
            input, std::move(query_input), false, &validate_input, target_k);
        kernel::musa::v13_mk_dspark_wide_variant_tls() = 0;
        if (draft_block.proposal.token_ids().defined() &&
            (draft_block.proposal.token_ids().size(1) == 8 ||
             draft_block.proposal.token_ids().size(1) == 10 ||
             draft_block.proposal.token_ids().size(1) == 11 ||
             draft_block.proposal.token_ids().size(1) == 12 ||
             draft_block.proposal.token_ids().size(1) == 15)) {
          c10::StreamGuard sg = compute_stream_->set_stream_guard();
          if (validate_input.metadata_ready_event != nullptr) {
            speculative_worker::wait_metadata_ready_event(validate_input, *compute_stream_);
          }
          torch::Tensor orig = draft_block.proposal.token_ids();
          torch::Tensor out_draft = torch::empty({bsz_s, target_k}, orig.options());
          if (!validate_input.positions.is_contiguous()) {
            validate_input.positions = validate_input.positions.contiguous();
          }
          const bool always_tree_fb = ng_t2l_q8_fb
              ? true
              : ((w10e_t2l_en_fb && bsz_s >= w10e_t2l_min_b_fb && bsz_s <= w10e_t2l_max_b_fb)
                     ? w10e_always_t2l_fb
                     : w8r_always_tree_q6_fb);
          kernel::musa::v13_w8r_assemble_tree_step(
              orig, torch::Tensor{}, torch::Tensor{}, out_draft,
              validate_input.positions, target_k, always_tree_fb);
          draft_block.proposal = DraftProposal(std::move(out_draft));
          last_step_tree_2b_active_ = true;
        } else if (draft_block.proposal.token_ids().defined() &&
                   draft_block.proposal.token_ids().size(1) != target_k) {
          const int32_t new_k = static_cast<int32_t>(draft_block.proposal.token_ids().size(1));
          validate_input = ForwardInput{};
          prepare_validate_inputs(input, validate_input, new_k);
          last_step_tree_2b_active_ = false;
        } else {
          last_step_tree_2b_active_ = false;
        }
      } else {
        static const int32_t w8w_chained_k_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_K");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int32_t w9q_chained_min_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_CHAINED_MIN_B");
          return (e && e[0]) ? std::atoi(e) : 1;
        }();
        static const int32_t w8w_chained_max_b_fb = []() {
          const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_MAX_B");
          return (e && e[0]) ? std::atoi(e) : 4;
        }();
        const bool b32_row128_guard_chain_fb =
            layer::deepseek_v41_b32_row128_guard_enabled();
        if (!b32_row128_guard_chain_fb &&
            !input.input_params.meta.is_graph_warmup &&
            input.sampling_params.all_greedy_sample && !input.sampling_params.return_probs &&
            input.json_object_states.empty() && k_spec_s == 5 &&
            w8w_chained_k_fb > 5 && w8w_chained_k_fb <= 10 &&
            bsz_s >= w9q_chained_min_b_fb && bsz_s <= w8w_chained_max_b_fb) {
          ForwardInput query_input;
          prepare_query_inputs(input, query_input);
          query_input.input_params.use_dflash_proposal_attention = true;
          draft_block = execute_draft_query(
              input, std::move(query_input), false, &validate_input, w8w_chained_k_fb);
        } else {
          draft_block = run_decode_draft(input, validate_input);
        }
      }
    }
    if (vlm_prof) { compute_stream_->synchronize(); prof_draft_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
  }

  const bool async_output =
      async_output_enabled_ && !input.input_params.meta.is_graph_warmup;
  auto output = run_validate(input, draft_block, validate_input, async_output);
  if (vlm_prof) {
    compute_stream_->synchronize();
    prof_val_ms = prof_t.elapsed_milliseconds();
    static const int64_t prof_min_reqs = []() {
      const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE_MIN_REQS");
      return (e && e[0]) ? std::stoll(e) : int64_t{1};
    }();
    static int prof_dec_cnt = 0;
    if (input.input_params.meta.num_sequences >= prof_min_reqs && prof_dec_cnt++ < 120)
      LOG(INFO) << "VLM_PROF_DECODE reqs=" << input.input_params.meta.num_sequences
                           << " commit_ms=" << prof_commit_ms
                           << " prep_ms=" << prof_prep_ms
                           << " draft_ms=" << prof_draft_ms
                           << " val_ms=" << prof_val_ms
                           << " total_ms=" << prof_tot.elapsed_milliseconds();
  }
  if (output.has_value()) {
    output->failed_request_ids.insert(output->failed_request_ids.end(),
                                      draft_block.failed_request_ids.begin(),
                                      draft_block.failed_request_ids.end());
    output->unsafe_request_ids.insert(output->unsafe_request_ids.end(),
                                      draft_block.unsafe_request_ids.begin(),
                                      draft_block.unsafe_request_ids.end());
  }
  return output;
}

DSparkWorkerImpl::DraftBlock DSparkWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input) {
  // W9E_RUN_DECODE_DRAFT_1PASS_K: batch-size-adaptive single-pass extended K!
  const int32_t bsz = input.input_params.meta.num_sequences;
  const int32_t def_k = options_.num_speculative_tokens();
  static const int32_t kb1 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B1"); return (e && e[0]) ? std::atoi(e) : 0; }();
  static const int32_t kb2 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B2"); return (e && e[0]) ? std::atoi(e) : 0; }();
  static const int32_t kb4 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B4"); return (e && e[0]) ? std::atoi(e) : 0; }();
  static const int32_t kb8 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B8"); return (e && e[0]) ? std::atoi(e) : 0; }();
  static const int32_t kb16 = []() { const char* e = std::getenv("XLLM_DSV41_W9_1PASS_K_B16"); return (e && e[0]) ? std::atoi(e) : 0; }();
  int32_t raw_k = (bsz <= 1) ? kb1 : ((bsz <= 2) ? kb2 : ((bsz <= 4) ? kb4 : ((bsz <= 8) ? kb8 : kb16)));
  const bool b32_row128_guard_rdd =
      layer::deepseek_v41_b32_row128_guard_enabled();
  int32_t eff_k =
      (!input.input_params.meta.is_graph_warmup && input.sampling_params.all_greedy_sample &&
       raw_k >= 1 && raw_k <= 12 && bsz * (raw_k + 1) <= 128 &&
       (input.json_object_states.empty() || raw_k <= def_k))
          ? raw_k
          : def_k;
  eff_k = safe_row128_spec_k(bsz, eff_k, b32_row128_guard_rdd);
  if (b32_row128_guard_rdd && bsz > 0) {
    CHECK_LE(static_cast<int64_t>(bsz) * (static_cast<int64_t>(eff_k) + 1), 128)
        << "XLLM_DSV41_B32_ROW128_GUARD requires B * (eff_k + 1) <= 128 "
        << "(got B=" << bsz << ", eff_k=" << eff_k << ")";
  }
  ForwardInput query_input;
  prepare_query_inputs(input, query_input, eff_k);
  query_input.input_params.use_dflash_proposal_attention = true;
  if (!last_step_suf_rows_.empty() &&
      static_cast<int32_t>(last_step_suf_rows_.size()) == bsz) {
    query_input.input_params.embedding.local_suffix_draft_tokens = last_step_suf_rows_;
  }

  // When XLLM_DSV41_W8O_TREE_2B=1, the fused greedy draft graph emits an
  // extended tree packet ([a0..a4, b0, b1, flags, ...], cols > eff_k) even
  // when run_decode_draft() is called for a linear-only path (e.g. non-greedy
  // sampling, constrained JSON, return_probs, bsz > 16, or warmup). Strip
  // tree-only trailing columns so linear verify keeps exact width eff_k (even
  // q = eff_k + 1, avoiding fake flag tokens and 2^B odd-q parity graph blowup).
  static const bool w8o_tree_2b_rdd = []() {
    const char* e = std::getenv("XLLM_DSV41_W8O_TREE_2B");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  const bool strip_tree_meta =
      (w8o_tree_2b_rdd && (eff_k == def_k)) ||
      (b32_row128_guard_rdd &&
       (eff_k != def_k || !input.json_object_states.empty()));
  DraftBlock draft_block = execute_draft_query(
      input, std::move(query_input), false, &validate_input,
      strip_tree_meta ? eff_k : ((eff_k != def_k) ? eff_k : -1));
  if (strip_tree_meta && draft_block.proposal.token_ids().defined() &&
      draft_block.proposal.token_ids().dim() == 2 &&
      draft_block.proposal.token_ids().size(1) > eff_k &&
      !draft_block.proposal.draft_probs().has_value()) {
    c10::StreamGuard sg = compute_stream_->set_stream_guard();
    draft_block.proposal = DraftProposal(
        draft_block.proposal.token_ids().narrow(1, 0, eff_k).contiguous());
  }
  return draft_block;
}

DSparkWorkerImpl::DraftBlock DSparkWorkerImpl::execute_draft_query(
    const ForwardInput& input,
    ForwardInput query_input,
    bool prepared,
    ForwardInput* validate_input,
    int32_t val_num_spec_override) {  // W8R_EXEC_DRAFT_SIG
  Timer timer;
  const int32_t batch_size = input.input_params.meta.num_sequences;
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  CHECK_GT(num_speculative_tokens, 0)
      << "DSpark requires num_speculative_tokens > 0.";
  const bool want_confidence = draft_impl_->has_dspark_confidence_head() &&
                               adaptive_spec_controller_ != nullptr &&
                               adaptive_spec_controller_->enabled();
  query_input.skip_sampling_for_logits_only = true;
  query_input.return_selected_hidden = want_confidence;

  ForwardInput processed_input;
  if (prepared) {
    processed_input = std::move(query_input);
  } else {
    static const bool w6s_single_stream =
        (std::getenv("XLLM_DSV41_W6S_SINGLE_STREAM_SPEC") != nullptr &&
         std::getenv("XLLM_DSV41_W6S_SINGLE_STREAM_SPEC")[0] == '1');
    if (w6s_single_stream) {
      draft_impl_->prepare_work_before_execute_on_stream(
          query_input,
          processed_input,
          *compute_stream_,
          /*record_ready_event=*/false,
          /*wait_for_compute=*/false);
    } else {
      draft_impl_->prepare_work_before_execute_on_stream(
          query_input, processed_input, *prepare_stream_);
    }
  }
  // Take the draft sampling params before any move: clear the sequence-level
  // constraint mask from input.sampling_params (it does not model the expanded
  // draft positions) while keeping every other setting.
  const SamplingParameters query_sampling_params =
      dflash_detail::make_draft_sampling_params(input.sampling_params);
  static const bool stochastic_draft_on = []() {
    const char* e = std::getenv("XLLM_DSV41_STOCHASTIC_DRAFT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool fast_topk_sampling_on = []() {
    const char* e = std::getenv("XLLM_DSV41_FAST_TOPK_SAMPLING");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  const bool can_stochastic_draft =
      stochastic_draft_on && fast_topk_sampling_on &&
      !want_confidence && !hot_token_id_.defined() &&
      !input.input_params.meta.is_graph_warmup &&
      !input.sampling_params.all_greedy_sample &&
      !input.sampling_params.return_probs &&
      !input.sampling_params.logprobs &&
      !input.sampling_params.logprob_token_ids.defined() &&
      !input.sampling_params.filter_bitmask.defined() &&
      !input.sampling_params.filter_mask.defined() &&
      input.json_object_states.empty() &&
      input.sampling_params.top_k.defined() &&
      input.sampling_params.all_valid_small_topk &&
      input.sampling_params.max_top_k >= 1 &&
      input.sampling_params.max_top_k <= 256 &&
      input.sampling_params.do_sample.defined();
  ModelSamplingInput sampling;
  if (can_stochastic_draft) {
    SamplingParameters draft_sp = query_sampling_params;
    draft_sp.selected_token_idxes = torch::Tensor();
    draft_sp.sample_idxes = torch::Tensor();
    {
      c10::StreamGuard sg = compute_stream_->set_stream_guard();
      sampling.parameters =
          draft_sp.to(draft_impl_->device(), torch::kBFloat16);
    }
    sampling.parameters.return_probs = false;
  } else {
    sampling.parameters = query_sampling_params;
    if (draft_sampling_mode_ == DraftSamplingMode::GREEDY) {
      force_greedy_draft_sampling(sampling.parameters);
    }
    sampling.parameters.return_probs = draft_probs_required(
        draft_sampling_mode_, sampling.parameters.all_greedy_sample);
  }
  sampling.return_confidence = want_confidence;
  processed_input.input_params.sampling = std::move(sampling);

  static const bool w8x_sub_prof =
      (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr &&
       std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  Timer w8x_et;
  std::optional<ForwardOutput> draft_output =
      draft_impl_->execute_no_sync_on_stream(processed_input,
                                             *compute_stream_,
                                             /*record_ready_event=*/false);
  const double w8x_exec_ms = w8x_sub_prof ? w8x_et.elapsed_milliseconds() : 0.0;
  CHECK(draft_output.has_value())
      << "DSpark draft forward must return an output.";
  // W8X_EXEC_DRAFT_DYNAMIC_K: match validate_input width to actual draft_proposal width (3, 5, or 9)!
  const bool b32_row128_guard_edq =
      layer::deepseek_v41_b32_row128_guard_enabled();
  int32_t eff_val_k = val_num_spec_override;
  if (draft_output->draft_proposal.has_value()) {
    if (eff_val_k <= 0 &&
        draft_output->draft_proposal->token_ids().defined() &&
        draft_output->draft_proposal->token_ids().dim() == 2) {
      const int32_t prop_k =
          static_cast<int32_t>(draft_output->draft_proposal->token_ids().size(1));
      if (prop_k > 0 && prop_k != num_speculative_tokens) {
        eff_val_k = prop_k;
      }
    }
  } else if (b32_row128_guard_edq) {
    // Logits fallback samples exactly query_k draft tokens per sequence;
    // align validate_input width before prepare_validate_inputs.
    eff_val_k =
        (batch_size > 0 && processed_input.token_ids.defined() &&
         processed_input.token_ids.numel() > 0 &&
         (processed_input.token_ids.numel() % batch_size) == 0)
            ? static_cast<int32_t>(processed_input.token_ids.numel() / batch_size)
            : num_speculative_tokens;
  }
  if (w8x_sub_prof) w8x_et.reset();
  if (validate_input != nullptr) {
    prepare_validate_inputs(input, *validate_input, eff_val_k);  // W8R_EXEC_DRAFT_PREP
  }
  if (w8x_sub_prof) {
    static int w8x_sp_cnt = 0;
    if (w8x_sp_cnt++ < 40) {
      LOG(INFO) << "VLM_PROF_DRAFT_SUB B=" << batch_size
                << " eff_k=" << (eff_val_k > 0 ? eff_val_k : num_speculative_tokens)
                << " total_before_vprep_ms=" << timer.elapsed_milliseconds()
                << " exec_call_ms=" << w8x_exec_ms
                << " vprep_ms=" << w8x_et.elapsed_milliseconds();
    }
  }

  DraftBlock draft_block;
  if (draft_output->draft_proposal.has_value()) {
    draft_block.proposal = std::move(*draft_output->draft_proposal);
    draft_block.confidence_probs =
        std::move(draft_output->draft_confidence_probs);
    draft_block.sparse_draft_ids = std::move(draft_output->sparse_target_ids);
    draft_block.sparse_draft_probs =
        std::move(draft_output->sparse_target_probs);
  } else {
    // Native fallback: the model returns logits, so sample the proposal here.
    CHECK(draft_output->logits.defined())
        << "DSpark draft forward must return logits.";
    const int64_t num_rows = draft_output->logits.size(/*dim=*/0);
    const int32_t query_k =
        (batch_size > 0 && processed_input.token_ids.defined() &&
         processed_input.token_ids.numel() > 0 &&
         (processed_input.token_ids.numel() % batch_size) == 0)
            ? static_cast<int32_t>(processed_input.token_ids.numel() / batch_size)
            : num_speculative_tokens;
    CHECK_EQ(num_rows % query_k, 0)
        << "DSpark draft logits rows must be divisible by query_k.";
    CHECK_EQ(num_rows / query_k, batch_size)
        << "DSpark draft logits batch must match the decode batch.";
    torch::Tensor base_logits = draft_output->logits.view(
        {batch_size, query_k, draft_output->logits.size(-1)});
    torch::Tensor last_hidden;
    if (want_confidence) {
      if (draft_output->selected_hidden.defined() &&
          draft_output->selected_hidden.size(0) == num_rows) {
        last_hidden = draft_output->selected_hidden.view(
            {batch_size,
             query_k,
             draft_output->selected_hidden.size(-1)});
      } else {
        LOG_FIRST_N(WARNING, 1)
            << "DSpark: draft did not expose selected_hidden; ConfidenceHead "
            << "disabled for adaptive pruning, using proposal probs.";
      }
    }

    // H2D the sampling params on prepare_stream_ (overlapping the draft
    // forward) instead of on compute_stream_ after the forward is submitted.
    // Prepared path: skip the prepare_stream_ H2D here (its prepare_stream
    // section has already been recorded and waited on by the caller); the
    // params stay host-side, but after the index-tensor clearing below the
    // .to() payload is scalars and empty tensors only, so the one
    // compute-stream conversion is negligible.
    StreamEventPtr sampling_params_ready;
    if (!prepared) {
      c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
      // Store the converted params on processed_input so they outlive
      // execute_draft_query: a local would be destroyed on return while
      // compute_stream_ is still consuming them (non_blocking H2D).
      processed_input.input_params.sampling->parameters =
          query_sampling_params.to(draft_impl_->device(), torch::kFloat32);
      // Record the H2D so compute_stream_ only consumes the params after the
      // copy has completed (ordering across the two streams).
      sampling_params_ready = prepare_stream_->record_event();
      CHECK(sampling_params_ready != nullptr);
    }

    BlockSample sampled = [&]() {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      // Wait for the prepare_stream_ H2D before consuming the params.
      if (sampling_params_ready != nullptr) {
        CHECK(compute_stream_->wait_event(sampling_params_ready));
      }
      torch::Tensor anchor_token_ids =
          processed_input.token_ids.view({batch_size, query_k})
              .select(1, 0)
              .to(device_, torch::kLong);
      // Drop the index tensors first: sample_block clears them in its own
      // local copy anyway, so converting them here would just waste a
      // blocking H2D on data that gets discarded.
      processed_input.input_params.sampling->parameters.selected_token_idxes =
          torch::Tensor();
      processed_input.input_params.sampling->parameters.sample_idxes =
          torch::Tensor();
      SamplingParameters typed_params =
          processed_input.input_params.sampling->parameters.to(
              base_logits.device(), base_logits.scalar_type());
      if (draft_sampling_mode_ == DraftSamplingMode::GREEDY) {
        force_greedy_draft_sampling(typed_params);
      }
      return sample_block(
          base_logits, last_hidden, anchor_token_ids, typed_params);
    }();
    draft_block.proposal = std::move(sampled.proposal);
    draft_block.confidence_probs = std::move(sampled.confidence_probs);
  }
  draft_block.failed_request_ids = std::move(draft_output->failed_request_ids);
  draft_block.unsafe_request_ids = std::move(draft_output->unsafe_request_ids);
  draft_block.retained_inputs = take_retained_inputs(*draft_output);
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              timer.elapsed_seconds());
  return draft_block;
}

bool DSparkWorkerImpl::can_prepare_without_compute_stream_wait(
    const ForwardInput& input) const {
  return can_prelaunch_draft_for_this_step(input);
}

bool DSparkWorkerImpl::can_prelaunch_draft_for_this_step(
    const ForwardInput& input) const {
  // Constraint masks never block prelaunch: the draft query clears the
  // constraint bitmask (drafts sample unconstrained) and the verify rows are
  // rebuilt from this step's fresh states, both inside prepare_query_inputs
  // and the validate path.
  const bool b32_row128_guard_pre =
      layer::deepseek_v41_b32_row128_guard_enabled();
  if (b32_row128_guard_pre) {
    const int32_t cfg_k = options_.num_speculative_tokens();
    if (cfg_k <= 0 || (cfg_k % 2) == 0 ||
        static_cast<int64_t>(input.input_params.meta.num_sequences) *
                (static_cast<int64_t>(cfg_k) + 1) >
            128) {
      return false;
    }
  }
  if (!draft_prelaunch_enabled_for_init_ ||
      input.input_params.meta.is_graph_warmup ||
      !input.input_params.meta.batch_forward_type.is_decode() ||
      input.input_params.meta.num_sequences <= 0 ||
      input.input_params.embedding.embedding_ids.empty() ||
      input.input_params.embedding.request_ids.size() !=
          input.input_params.embedding.embedding_ids.size() ||
      input.input_params.embedding.mtp_bootstrap_embeddings.defined()) {
    return false;
  }
  const auto& block_copy = input.input_params.block_copy;
  if (!block_copy.swap_blocks.empty() ||
      (block_copy.src_block_indices.defined() &&
       block_copy.src_block_indices.numel() > 0)) {
    return false;
  }
  const auto& sampling = input.sampling_params;
  return sampling.all_greedy_sample && !sampling.unique_token_ids.defined() &&
         !sampling.frequency_penalties.defined() &&
         !sampling.presence_penalties.defined() &&
         !sampling.repetition_penalties.defined();
}

DFlashWorkerImpl::DraftBlock DSparkWorkerImpl::run_decode_draft_from_pending(
    const ForwardInput& input,
    const std::vector<int64_t>& rows) {
  ForwardInput query;
  prepare_query_inputs(input, query);
  query.input_params.use_dflash_proposal_attention = true;
  query.skip_sampling_for_logits_only = true;
  query.return_selected_hidden = false;
  ForwardInput prepared;
  draft_impl_->prepare_work_before_execute_on_stream(
      query, prepared, *prepare_stream_, true, false);
  dflash_async::DraftCacheBlockTable block_table;
  torch::Tensor row_indices;
  torch::Tensor host_row_indices;
  const bool block_parallel_rows =
      draft_sas_mode_ == dflash_detail::DSparkSasMode::COMPATIBILITY;
  {
    c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
    // A block-parallel proposal exports one metadata row per query token.
    // Device preparation consumes one ring table per logical sequence.
    std::vector<torch::Tensor> tables =
        prepared.input_params.multi_block_tables;
    if (block_parallel_rows) {
      const int32_t width = options_.num_speculative_tokens();
      for (torch::Tensor& table : tables) {
        table = table.slice(/*dim=*/0, /*start=*/0, table.size(0), width);
      }
    }
    block_table = dflash_async::prepare_draft_cache_block_table(
        prepared.input_params.attention.device.block_tables,
        tables,
        input.input_params.meta.num_sequences,
        device_);
    if (block_parallel_rows) {
      // Reuse the staged SWA table for Python graph refresh. A CPU table
      // would introduce a blocking H2D copy on the compute stream while
      // submitting the proposal, serializing it behind the target verify.
      CHECK(!prepared.input_params.multi_block_tables.empty());
      prepared.input_params.multi_block_tables.front() =
          block_table.blocks.repeat_interleave(
              options_.num_speculative_tokens(),
              /*dim=*/0);
    }
    host_row_indices = torch::empty(
        {static_cast<int64_t>(rows.size())},
        torch::TensorOptions().dtype(torch::kLong).pinned_memory(true));
    std::copy(rows.begin(), rows.end(), host_row_indices.data_ptr<int64_t>());
    row_indices = host_row_indices.to(device_, torch::kLong, true);
    prepared.metadata_ready_event = prepare_stream_->record_event();
  }
  CHECK(prepared.metadata_ready_event != nullptr);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(prepared.metadata_ready_event));
  torch::Tensor accepted =
      pending_context_->accepted_device.index_select(0, row_indices);
  torch::Tensor base_positions =
      pending_context_->base_positions.index_select(0, row_indices);
  dflash_async::NextDraftInputs next =
      dflash_async::prepare_next_draft(accepted,
                                       base_positions,
                                       block_table,
                                       mask_token_id_,
                                       options_.block_size(),
                                       options_.num_speculative_tokens());
  prepared.token_ids.copy_(next.query_tokens);
  prepared.positions.copy_(next.query_positions);
  prepared.input_params.attention.device.new_cache_slots.copy_(
      next.query_slots);
  if (block_parallel_rows) {
    // Match build_query_rows: every query row sees the whole block.
    prepared.input_params.attention.device.kv_seq_lens.copy_(
        next.kv_lengths.repeat_interleave(options_.num_speculative_tokens()));
  } else {
    prepared.input_params.attention.device.kv_seq_lens.copy_(next.kv_lengths);
  }
  prepared.input_params.attn_metadata.reset();
  prepared.metadata_ready_event.reset();
  prepared.device_tensors_ready = true;
  DraftBlock block = execute_draft_query(input, std::move(prepared), true);
  block.retained_tensors.reserve(block.retained_tensors.size() + 8);
  block.retained_tensors.emplace_back(std::move(block_table.blocks));
  block.retained_tensors.emplace_back(std::move(row_indices));
  block.retained_tensors.emplace_back(std::move(host_row_indices));
  block.retained_tensors.emplace_back(std::move(accepted));
  block.retained_tensors.emplace_back(std::move(base_positions));
  block.retained_tensors.emplace_back(std::move(next.anchor_tokens));
  block.retained_tensors.emplace_back(pending_context_->accepted_device);
  block.retained_tensors.emplace_back(pending_context_->base_positions);
  VLOG(1) << "DSpark step-local draft submitted: batch_id="
          << input.input_params.meta.batch_id << ", sequences=" << rows.size();
  return block;
}

void DSparkWorkerImpl::update_local_suffix_prefill(const ForwardInput& input) {
  if (!local_suffix_enabled_ || local_suffix_cache_ == nullptr ||
      input.input_params.meta.is_graph_warmup ||
      !input.token_ids_host.defined() ||
      input.token_ids_host.scalar_type() != torch::kInt) {
    return;
  }
  const int32_t num_seq = input.input_params.meta.num_sequences;
  const auto& req_ids = input.input_params.embedding.request_ids;
  if (num_seq <= 0 || static_cast<int32_t>(req_ids.size()) != num_seq) {
    return;
  }
  const int32_t* tok_ptr = input.token_ids_host.const_data_ptr<int32_t>();
  const int32_t total_toks = static_cast<int32_t>(input.token_ids_host.numel());
  const size_t max_depth = static_cast<size_t>(local_suffix_cache_->max_tree_depth());
  int32_t off = 0;
  for (int32_t i = 0; i < num_seq; ++i) {
    int32_t qlen = input.input_params.get_q_seq_len(i);
    if (qlen <= 0 || off + qlen > total_toks) break;
    const std::string& rid = req_ids[i];
    if (!rid.empty()) {
      std::span<const int32_t> seg(tok_ptr + off, static_cast<size_t>(qlen));
      if (!local_suffix_cache_->has_active_request(rid)) {
        local_suffix_cache_->start_request(rid, seg);
        local_suffix_recent_[rid].clear();
      } else {
        local_suffix_cache_->add_active_prompt(rid, seg);
      }
      local_suffix_active_.insert(rid);
      auto& rec = local_suffix_recent_[rid];
      rec.insert(rec.end(), seg.begin(), seg.end());
      if (rec.size() > max_depth) {
        rec.erase(rec.begin(), rec.end() - max_depth);
      }
    }
    off += qlen;
  }
}

void DSparkWorkerImpl::on_decode_accepted_tokens(
    const ForwardInput& input,
    const torch::Tensor& accepted_tokens_cpu) {
  const bool run_local_suf =
      local_suffix_enabled_ && local_suffix_cache_ != nullptr;
  const bool run_w7_adap = adaptive_greedy_q_.config().enabled;
  if ((!run_local_suf && !run_w7_adap) ||
      input.input_params.meta.is_graph_warmup ||
      !accepted_tokens_cpu.defined() || accepted_tokens_cpu.dim() != 2) {
    return;
  }
  torch::Tensor acc_i64 = (accepted_tokens_cpu.scalar_type() == torch::kInt64)
                              ? accepted_tokens_cpu.contiguous()
                              : accepted_tokens_cpu.to(torch::kInt64).contiguous();
  const int32_t bsz = static_cast<int32_t>(acc_i64.size(0));
  const int32_t width = static_cast<int32_t>(acc_i64.size(1));
  const auto& req_ids = input.input_params.embedding.request_ids;
  if (static_cast<int32_t>(req_ids.size()) != bsz) {
    return;
  }
  const int64_t* acc_ptr = acc_i64.const_data_ptr<int64_t>();
  const size_t max_depth =
      run_local_suf ? static_cast<size_t>(local_suffix_cache_->max_tree_depth()) : 0;
  std::vector<int32_t> row_toks;
  row_toks.reserve(static_cast<size_t>(width));
  std::vector<int32_t> w7_acc_drafts;
  if (run_w7_adap) {
    w7_acc_drafts.resize(static_cast<size_t>(bsz), 0);
  }
  const bool using_seq_suf = !input.input_params.embedding.local_suffix_draft_tokens.empty();
  for (int32_t i = 0; i < bsz; ++i) {
    const std::string& rid = req_ids[i];
    row_toks.clear();
    int32_t n_valid = 0;
    for (int32_t j = 0; j < width; ++j) {
      const int64_t t = acc_ptr[static_cast<int64_t>(i) * width + j];
      if (t < 0) break;
      row_toks.push_back(static_cast<int32_t>(t));
      ++n_valid;
    }
    if (run_local_suf && !using_seq_suf && !rid.empty() &&
        local_suffix_cache_->has_active_request(rid) && !row_toks.empty()) {
      local_suffix_cache_->add_active_response(
          rid, std::span<const int32_t>(row_toks.data(), row_toks.size()));
      auto& rec = local_suffix_recent_[rid];
      rec.insert(rec.end(), row_toks.begin(), row_toks.end());
      if (rec.size() > max_depth) {
        rec.erase(rec.begin(), rec.end() - max_depth);
      }
    }
    const int32_t acc_draft = std::max(0, n_valid - 1);
    if (run_w7_adap) {
      w7_acc_drafts[static_cast<size_t>(i)] = acc_draft;
    }
    if (run_local_suf) {
      const int32_t k_spec = std::max(0, width - 1);
      if (static_cast<int32_t>(last_step_suf_rows_.size()) == bsz && last_step_suf_rows_[i] > 0) {
        suf_stat_suf_acc_ += acc_draft;
        suf_stat_suf_prop_ += k_spec;
      } else {
        suf_stat_dsp_acc_ += acc_draft;
        suf_stat_dsp_prop_ += k_spec;
      }
    }
  }
  if (run_w7_adap) {
    adaptive_greedy_q_.record_accepted(req_ids, w7_acc_drafts.data(), bsz);
  }
  if (run_local_suf && (driver_ || dp_driver_) && suf_stat_steps_ > 0 && (suf_stat_steps_ % 200) == 0) {
    const double suf_ar = suf_stat_suf_prop_ > 0 ? (100.0 * suf_stat_suf_acc_ / suf_stat_suf_prop_) : 0.0;
    const double dsp_ar = suf_stat_dsp_prop_ > 0 ? (100.0 * suf_stat_dsp_acc_ / suf_stat_dsp_prop_) : 0.0;
    LOG(INFO) << "V41_W8M_SUFFIX_STATS steps=" << suf_stat_steps_
              << " skip_draft=" << suf_stat_skip_draft_
              << " dyn_k=" << suf_stat_dyn_k_steps_
              << " row_hits=" << suf_stat_row_hits_ << "/" << suf_stat_row_total_
              << " suf_ar=" << suf_ar << "% (" << suf_stat_suf_acc_ << "/" << suf_stat_suf_prop_ << ")"
              << " dsp_ar=" << dsp_ar << "% (" << suf_stat_dsp_acc_ << "/" << suf_stat_dsp_prop_ << ")"
              << " tree_b_wins=" << tree_b_stat_wins_ << " tree_b_toks=" << tree_b_stat_toks_;  // W8O_LOG_TREE_B
  }
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_prefill(
    const ForwardInput& input) {
  commit_pending_context();
  update_local_suffix_prefill(input);
  std::optional<ForwardOutput> output = DFlashWorkerImpl::step_prefill(input);
#if defined(USE_MUSA)
  // Proactively reclaim unused MUSACachingAllocator segments after heavy
  // pure-MCCL prefills when driver-free VRAM drops below threshold, preventing
  // torch_musa 2.9.0 / MUSA 4.3.10 DeviceCachingAllocator::release_block()
  // fatal OOM on sticky musaErrorMemoryAllocation during long C=16 runs.
  {
    static const int64_t low_mem_mb = []() {
      const char* v = std::getenv("XLLM_DSV41_PREFILL_LOW_MEM_EMPTY_CACHE_MB");
      return (v && *v) ? std::max<int64_t>(0, std::atoll(v)) : 4608;
    }();
    if (low_mem_mb > 0) {
      c10::musa::MUSAGuard guard(device_);
      size_t free_b = 0, total_b = 0;
      if (musaMemGetInfo(&free_b, &total_b) == musaSuccess &&
          free_b < static_cast<size_t>(low_mem_mb) * 1024ULL * 1024ULL) {
        if (!consumed_context_tensors_.empty()) {
          compute_stream_->synchronize();
          consumed_context_tensors_.clear();
        }
        c10::musa::MUSACachingAllocator::emptyCache();
        size_t free_after = 0;
        musaMemGetInfo(&free_after, &total_b);
        LOG_FIRST_N(INFO, 16)
            << "V41_PREFILL_LOW_MEM_EMPTY_CACHE free_before_mb="
            << (free_b >> 20) << " free_after_mb=" << (free_after >> 20)
            << " threshold_mb=" << low_mem_mb;
      }
    }
  }
#endif
  return output;
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_empty(
    const ForwardInput& input) {
  commit_pending_context();
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    return DFlashWorkerImpl::step_empty(input);
  }
  ForwardInput empty_input = input;
  empty_input.input_params.use_dflash_proposal_attention = true;
  ModelSamplingInput sampling;
  force_greedy_draft_sampling(sampling.parameters);
  empty_input.input_params.sampling = std::move(sampling);
  return DFlashWorkerImpl::step_empty(empty_input);
}

DSparkWorkerImpl::BlockSample DSparkWorkerImpl::sample_block(
    const torch::Tensor& base_logits,
    const torch::Tensor& last_hidden,
    const torch::Tensor& anchor_token_ids,
    const SamplingParameters& sampling_params) const {
  CHECK_EQ(base_logits.dim(), 3)
      << "DSpark base_logits must be [num_reqs, n_spec, draft_vocab].";
  CHECK_EQ(anchor_token_ids.dim(), 1)
      << "DSpark anchor_token_ids must be [num_reqs].";
  CHECK_EQ(anchor_token_ids.size(0), base_logits.size(0))
      << "DSpark anchor token batch must match base_logits.";
  CHECK_EQ(anchor_token_ids.scalar_type(), torch::kLong)
      << "DSpark anchor_token_ids must use int64.";
  CHECK_EQ(anchor_token_ids.device(), base_logits.device())
      << "DSpark anchor_token_ids and base_logits must share a device.";

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  const int64_t num_speculative_tokens = base_logits.size(/*dim=*/1);
  const int64_t draft_vocab_size = base_logits.size(/*dim=*/2);
  const bool with_confidence =
      last_hidden.defined() && draft_impl_->has_dspark_confidence_head();
  if (with_confidence) {
    CHECK_EQ(last_hidden.dim(), 3)
        << "DSpark last_hidden must be [num_reqs, n_spec, hidden_size].";
    CHECK_EQ(last_hidden.size(0), num_reqs)
        << "DSpark last_hidden batch mismatch.";
    CHECK_EQ(last_hidden.size(1), num_speculative_tokens)
        << "DSpark last_hidden n_spec mismatch.";
  }
  const bool need_draft_probs = draft_probs_required(
      draft_sampling_mode_, sampling_params.all_greedy_sample);
  SamplingParameters step_sampling_params = sampling_params;
  const torch::TensorOptions index_options =
      torch::TensorOptions().dtype(torch::kInt).device(base_logits.device());
  step_sampling_params.selected_token_idxes = torch::empty({0}, index_options);
  step_sampling_params.sample_idxes = torch::empty({0}, index_options);
  step_sampling_params.return_probs = need_draft_probs;
  step_sampling_params.logprobs = false;
  step_sampling_params.max_top_logprobs = 0;
  step_sampling_params.use_beam_search = false;

  torch::Tensor token_ids = torch::empty(
      {num_reqs, num_speculative_tokens},
      torch::TensorOptions().dtype(torch::kLong).device(base_logits.device()));
  std::vector<torch::Tensor> probs_steps;
  if (need_draft_probs) {
    probs_steps.reserve(num_speculative_tokens);
  }
  // Filled after the sample loop by a single batched ConfidenceHead call; stays
  // undefined when confidence is disabled.
  torch::Tensor confidence_probs;

  using ISlice = torch::indexing::Slice;
  Sampler sampler;
  // Loop-invariant: only needed when remapping reduced-vocab draft ids.
  const int64_t target_vocab_size =
      hot_token_id_.defined() ? context_.get_model_args().vocab_size() : 0;
  // Wave 5B-6: fast TP-sharded fused Markov greedy block sampler!
  if (sampling_params.all_greedy_sample && !need_draft_probs &&
      !hot_token_id_.defined()) {
    torch::Tensor fast_ids =
        draft_impl_->dspark_sample_greedy_block(base_logits, anchor_token_ids);
    if (fast_ids.defined()) {
      token_ids = std::move(fast_ids);
      if (with_confidence) {
        torch::Tensor prev_matrix = torch::cat(
            {anchor_token_ids.view({num_reqs, 1}),
             token_ids.slice(/*dim=*/1, /*start=*/0, num_speculative_tokens - 1)},
            /*dim=*/1);
        confidence_probs =
            draft_impl_->dspark_confidence_probs(last_hidden, prev_matrix);
      }
      return {DraftProposal(std::move(token_ids)), std::move(confidence_probs)};
    }
  }
  torch::Tensor previous_token_ids = anchor_token_ids;
  for (int64_t token_idx = 0; token_idx < num_speculative_tokens; ++token_idx) {
    torch::Tensor markov_bias =
        draft_impl_->dspark_markov_bias(previous_token_ids);
    CHECK_EQ(markov_bias.dim(), 2)
        << "DSpark Markov bias must be [num_reqs, draft_vocab].";
    CHECK_EQ(markov_bias.size(0), num_reqs)
        << "DSpark Markov bias batch must match base_logits.";
    CHECK_EQ(markov_bias.size(1), draft_vocab_size)
        << "DSpark Markov bias width must equal the draft vocabulary.";

    torch::Tensor step_logits =
        base_logits.select(/*dim=*/1, /*index=*/token_idx) + markov_bias;
    SampleOutput sample_output =
        sampler.forward(step_logits, step_sampling_params);
    torch::Tensor sampled_token_ids = sample_output.next_tokens;
    synchronize_sampled_token_ids(sampled_token_ids, step_sampling_params);

    // Reduced-vocab draft: map draft ids to target ids before they reach the
    // proposal and the Markov feedback embedding, both indexed in target space.
    // Scatter the draft probs into the full target vocab so the verifier's
    // (p-q)+ rejection residual is computed in target space.
    if (hot_token_id_.defined()) {
      sampled_token_ids = hot_token_id_.index_select(0, sampled_token_ids);
      if (need_draft_probs && sample_output.probs.defined()) {
        torch::Tensor full_vocab_probs =
            torch::zeros({sample_output.probs.size(0), target_vocab_size},
                         sample_output.probs.options());
        full_vocab_probs.index_put_({ISlice(), hot_token_id_},
                                    sample_output.probs);
        sample_output.probs = full_vocab_probs;
      }
    }

    token_ids.index_put_({ISlice(), token_idx}, sampled_token_ids);
    if (need_draft_probs) {
      probs_steps.emplace_back(std::move(sample_output.probs));
    }
    previous_token_ids = sampled_token_ids;
  }

  // ConfidenceHead over the whole block, batched. Equivalent to computing it
  // per step inside the loop on (last_hidden[:, k], prev_k) — prev_k is the
  // anchor for step 0 and the draft token sampled at step k-1 otherwise — but
  // as a single linear+sigmoid instead of gamma small kernel launches. The
  // inputs don't depend on the sampling of the same step, so hoisting is exact.
  if (with_confidence) {
    torch::Tensor prev_matrix = torch::cat(
        {anchor_token_ids.view({num_reqs, 1}),
         token_ids.slice(/*dim=*/1, /*start=*/0, num_speculative_tokens - 1)},
        /*dim=*/1);  // [num_reqs, num_spec]
    confidence_probs =
        draft_impl_->dspark_confidence_probs(last_hidden, prev_matrix);
    CHECK_EQ(confidence_probs.dim(), 2)
        << "batched confidence probs must be [num_reqs, num_spec]";
    CHECK_EQ(confidence_probs.size(0), num_reqs)
        << "batched confidence probs batch mismatch";
    CHECK_EQ(confidence_probs.size(1), num_speculative_tokens)
        << "batched confidence probs n_spec mismatch";
  }

  return {need_draft_probs ? DraftProposal(std::move(token_ids),
                                           torch::stack(probs_steps, /*dim=*/1))
                           : DraftProposal(std::move(token_ids)),
          std::move(confidence_probs)};
}

void DSparkWorkerImpl::synchronize_sampled_token_ids(
    torch::Tensor& sampled_token_ids,
    const SamplingParameters& sampling_params) const {
  if (sampling_params.all_greedy_sample || sampling_process_group_ == nullptr ||
      sampling_process_group_->world_size() <= 1) {
    return;
  }
  sampled_token_ids = sampled_token_ids.contiguous();
  sampling_process_group_->broadcast(sampled_token_ids, /*root_rank=*/0);
}

}  // namespace xllm
