/* Copyright 2025-2026 The xLLM Authors.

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

#include "profile_manager.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <random>
#include <string_view>

#include "common/global_flags.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/mtp_utils.h"
#include "core/util/env_var.h"
#include "framework/batch/batch_factory.h"
#include "framework/request/request_state.h"
#include "platform/platform.h"
#include "runtime/acl_graph_bucket_policy.h"
#include "scheduler/profile/graph_warmup.h"
#include "util/utils.h"

namespace xllm {

namespace {

std::optional<int64_t> decode_warmup_token_bucket(
    const runtime::DecodeGraphWarmupConfig& warmup_config,
    int32_t global_batch_size,
    int32_t dp_size) {
  if (warmup_config.capture_size_unit ==
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK ||
      !warmup_config.global_warmup_batch_sizes.empty() ||
      global_batch_size == 0) {
    return std::nullopt;
  }
  CHECK_GT(global_batch_size, 0);
  CHECK_GT(dp_size, 0);
  const int32_t local_sequence_batch_size =
      1 + (global_batch_size - 1) / dp_size;
  const int64_t num_token_rows =
      static_cast<int64_t>(local_sequence_batch_size) *
      SpeculativeConfig::num_decode_tokens_per_req(
          warmup_config.num_speculative_tokens);
  return runtime::get_decode_graph_token_bucket(
      num_token_rows,
      warmup_config.enable_graph_mode_decode_no_padding,
      warmup_config.graph_capture_sizes);
}

}  // namespace

ProfileManager::ProfileManager(Engine* engine, const Options& options)
    : options_(options), engine_(engine) {
  CHECK(engine_ != nullptr);
  decode_graph_warmup_config_ = engine_->decode_graph_warmup_config();
  block_manager_pool_ = engine_->block_manager_pool();
  CHECK(block_manager_pool_ != nullptr);
  prefill_time_predictor_ = std::make_unique<TimePredictor>(
      options.enable_profile_kv_blocks(), true /*is_prefill*/);
  decode_time_predictor_ = std::make_unique<TimePredictor>(
      options.enable_profile_kv_blocks(), false /*is_prefill*/);
  if (options.enable_profile_step_time()) {
    LOG(INFO) << "Starting profiling step time.";
    profile_step_time();
  }
  if (options.enable_profile_token_budget()) {
    LOG(INFO) << "Starting profiling token budget.";
    profile_token_budget();
  }
  // more profile here, such as token_budget profile and decode length
  // prediction.

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MLU) || \
    defined(USE_MUSA)
  const auto& execution_config = ::xllm::ExecutionConfig::get_instance();
#if defined(USE_MUSA)
  const bool is_dsv41_python_v2 =
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v41_family_model_type(
          engine_->model_args().model_type());
  if (is_dsv41_python_v2) {
    if (options_.instance_role() == InstanceRole::DEFAULT ||
        options_.instance_role() == InstanceRole::DECODE) {
      if (execution_config.disable_graph_warmup()) {
        LOG(INFO) << "MUSA graph warmup disabled; decode will use eager "
                     "execution";
      } else {
        warmup_decode_for_graph();
      }
    }
    return;
  }
#endif
  const bool collect_only = execution_config.enable_static_kernel() &&
                            execution_config.enable_graph() &&
                            execution_config.disable_graph_warmup() &&
                            options_.instance_role() != InstanceRole::PREFILL;
  if (collect_only) {
    // Static Kernel still needs decode inputs when normal warmup is skipped.
    warmup_decode_for_graph();
  } else {
    if (execution_config.enable_graph()) {
      if (execution_config.disable_graph_warmup()) {
        LOG(INFO) << "Graph warmup disabled by execution config; graphs will "
                     "be captured lazily from real requests";
      } else {
        warmup_for_graph();
      }
#if defined(USE_NPU)
    } else if (options_.instance_role() == InstanceRole::DECODE) {
      LOG(INFO) << "Skipping eager warmup for decode-only instance";
    } else {
      warmup_for_eager();
#elif defined(USE_MUSA)
    } else if (!execution_config.disable_graph_warmup()) {
      warmup_for_graph();
#endif
    }
  }
#endif
}

void ProfileManager::profile_step_time() {
  // get the maximum prefill token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();

  // TODO: support length for decode request profile
  int32_t profile_max_prompt_length =
      std::min(max_context_len, options_.profile_max_prompt_length());
  const int32_t block_size = block_manager_pool_->block_size();

  // warm up
  run_request(profile_max_prompt_length, 0);

  // prefill time profile
  if (options_.enable_profile_kv_blocks()) {
    // starting from max_context_len, dividing the token length by 2 in
    // each loop iteration
    // consider to generate kv blocks for prompt
    std::vector<std::tuple<int32_t, int32_t, double>> time_profiling_data;
    for (int32_t token_length = profile_max_prompt_length; token_length > 1;
         token_length >>= 1) {
      // increase prefix length according to block size
      auto block_step = (profile_length_step_ + block_size - 1) / block_size;
      for (int32_t prefix_length = 0;
           prefix_length < token_length - 1 + (block_step * block_size);
           prefix_length += (block_step * block_size)) {
        if (prefix_length > token_length - 1) {
          // avoid kv_cache_token_num == token_length
          prefix_length = token_length - 1;
        }
        double latency_mean = 0;

        for (int32_t k = 0; k < profile_count_per_step_; k++) {
          latency_mean += run_request(token_length, prefix_length);
        }
        latency_mean /= profile_count_per_step_;
        // use token_length and prefix_length to predict
        time_profiling_data.emplace_back(
            token_length, prefix_length, latency_mean);
      }
    }
    prefill_time_predictor_->fit_for_prefill(time_profiling_data);
  } else {
    // not consider kv cache
    std::vector<std::pair<int32_t, double>> time_profiling_data;
    for (int32_t token_length = profile_max_prompt_length; token_length > 1;
         token_length *= 0.8) {
      double latency_mean = 0;
      for (int32_t k = 0; k < profile_count_per_step_; k++) {
        latency_mean += run_request(token_length, 0);
      }
      latency_mean /= profile_count_per_step_;
      time_profiling_data.emplace_back(token_length, latency_mean);
    }
    train_prefill_time_predictor(time_profiling_data);
  }
  if (::xllm::DisaggPDConfig::get_instance().enable_disagg_pd()) {
    LOG(INFO) << "Disagg PD enabled, skip decode time profile.";
    return;
  }
  std::vector<std::tuple<int32_t, int32_t, double>> time_profiling_data;
  constexpr int32_t kMaxProfileBatchSize = 23;
  const int32_t max_profile_batch_size =
      std::min(options_.max_seqs_per_batch(), kMaxProfileBatchSize);
  CHECK_GT(max_profile_batch_size, 0);
  std::vector<int32_t> profile_batch_sizes;
  profile_batch_sizes.reserve(max_profile_batch_size / 2 + 2);
  for (int32_t batch_size = 1; batch_size < max_profile_batch_size;
       batch_size += 2) {
    profile_batch_sizes.emplace_back(batch_size);
  }
  profile_batch_sizes.emplace_back(max_profile_batch_size);
  for (int32_t token_length = 2; token_length < profile_max_prompt_length;
       token_length += profile_length_step_) {
    for (int32_t batch_size : profile_batch_sizes) {
      double latency_mean = 0;
      for (int32_t k = 0; k < profile_count_per_step_; k++) {
        latency_mean += run_request(token_length, token_length - 1, batch_size);
      }
      latency_mean /= profile_count_per_step_;
      time_profiling_data.emplace_back(token_length, batch_size, latency_mean);
    }
  }
  decode_time_predictor_->fit_for_decode(time_profiling_data);
}

void ProfileManager::train_prefill_time_predictor(
    const std::vector<std::pair<int32_t, double>>& time_profiling_data) {
  prefill_time_predictor_->fit_for_prefill(time_profiling_data);
}

// ----------------------predict step time-----------------------
double ProfileManager::get_constant_overhead() {
  if (prefill_time_predictor_->is_trained() &&
      decode_time_predictor_->is_trained()) {
    return (prefill_time_predictor_->get_constant_overhead() +
            decode_time_predictor_->get_constant_overhead()) /
           2;
  } else if (prefill_time_predictor_->is_trained()) {
    return prefill_time_predictor_->get_constant_overhead();
  } else if (decode_time_predictor_->is_trained()) {
    return decode_time_predictor_->get_constant_overhead();
  }
  return 0.0;
}

// for single sequence
double ProfileManager::predict_step_time(int32_t length,
                                         int32_t prefix_length,
                                         bool if_need_add_constant_term,
                                         bool force_use_prefill_predictor) {
  CHECK(length > prefix_length)
      << "Token length (" << length << ") must be greater than prefix length "
      << " (" << prefix_length << ").";
  double ratio = 1.0;
  if (force_use_prefill_predictor) {
    return ratio * prefill_time_predictor_->predict_time(
                       length, prefix_length, if_need_add_constant_term);
  }
  if (length - 1 == prefix_length) {
    return ratio * decode_time_predictor_->predict_time(
                       length, prefix_length, if_need_add_constant_term);
  } else {
    return ratio * prefill_time_predictor_->predict_time(
                       length, prefix_length, if_need_add_constant_term);
  }
}

double ProfileManager::predict_step_time(Sequence* sequence,
                                         bool if_need_add_constant_term,
                                         bool force_use_prefill_predictor) {
  auto length = sequence->num_tokens();
  auto prefix_length = sequence->kv_cache_tokens_num();
  double latency = predict_step_time(length,
                                     prefix_length,
                                     if_need_add_constant_term,
                                     force_use_prefill_predictor);
  return latency;
}
// ---------------------------------------------
// ----------------------for profile token budget-----------------------
void ProfileManager::profile_token_budget() {
  // use token budget means defaultly ignoring prefix cache and decode request's
  // kv cache load overhead
  // warm up
  run_request(options_.profile_max_prompt_length(), /*prefix_length=*/0);
  const int32_t tpot_slo_ms = options_.max_global_tpot_ms();
  // Largest token count satisfying the TPOT SLO, searched over [left, right).
  int32_t left = 1;
  int32_t right = 4096;
  while (left < right) {
    const int32_t mid = left + (right - left) / 2;
    double batch_latency = 0;
    for (int32_t k = 0; k < profile_count_per_step_; ++k) {
      batch_latency += run_request(mid, /*prefix_length=*/0);
    }
    if (batch_latency / profile_count_per_step_ <= tpot_slo_ms) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  profile_token_budget_ = left - 1;
  LOG(INFO) << "Profile token budget: " << profile_token_budget_
            << " for TPOT SLO: " << tpot_slo_ms;
}

int32_t ProfileManager::get_token_budget() { return profile_token_budget_; }

void ProfileManager::prefill_profile_prefix(
    const std::shared_ptr<Request>& request,
    int32_t prefix_length) {
  // PLE checkpoints are produced by the model. Run the actual prefix on the
  // sequence and slot that the timed continuation will use.
  auto* sequence = request->sequences().front().get();
  int32_t chunk_limit = options_.max_tokens_per_batch();
  const auto& scheduler = SchedulerConfig::get_instance();
  if (scheduler.enable_chunked_prefill() &&
      scheduler.max_tokens_per_chunk_for_prefill() > 0) {
    chunk_limit =
        std::min(chunk_limit, scheduler.max_tokens_per_chunk_for_prefill());
  }
  CHECK_GT(chunk_limit, 0);
  for (int32_t offset = 0; offset < prefix_length;) {
    const int32_t count = std::min(prefix_length - offset, chunk_limit);
    auto batches = BatchFactory::get_instance(options_.dp_size())
                       ->create_batches(
                           {request}, {sequence}, {static_cast<size_t>(count)});
    engine_->step(batches);
    if (options_.enable_schedule_overlap()) {
      engine_->update_last_step_result(batches);
    }
    offset += count;
    CHECK_EQ(sequence->kv_state().kv_cache_tokens_num(), offset);
  }
}

std::shared_ptr<Request> ProfileManager::generate_single_request(
    int32_t token_length,
    int32_t prefix_length,
    std::optional<int32_t> dp_rank) {
  auto& model_args = engine_->model_args();
  int32_t vocab_size = model_args.vocab_size();
  int32_t eos_token_id = model_args.eos_token_id();

  std::random_device rd;
  std::mt19937_64 gen(rd());

  // If req_state does not initialize the stopchecker, default eos_token_id = 0,
  // need to skip it
  std::uniform_int_distribution<int32_t> dis(1, vocab_size - 2);

  std::vector<int32_t> token_ids(token_length);
  std::generate(token_ids.begin(), token_ids.end(), [&]() {
    int32_t token = dis(gen);
    return token == eos_token_id ? token + 1 : token;  // skip eos
  });

  RequestState req_state(token_ids);
  req_state.enable_schedule_overlap = options_.enable_schedule_overlap();
  req_state.is_graph_warmup = true;
  auto request = std::make_shared<Request>(
      /*request_id=*/next_warmup_request_id(),
      /*x_request_id=*/"",
      /*x_request_time=*/"",
      std::move(req_state));

  if (dp_rank.has_value()) {
    request->sequences().front()->set_dp_rank(*dp_rank);
  }

  const bool prefill_prefix =
      prefix_length > 0 && !model_args.ple_layer_ids().empty();
  if (prefix_length > 0 && !prefill_prefix) {
    if (!block_manager_pool_->BlockManagerPool::allocate(
            request->sequences()[0].get(), prefix_length)) {
      LOG(FATAL) << "Profiling time failed! Not enough blocks, prefix length : "
                 << prefix_length;
    }
    request->sequences()[0]->kv_state().incr_kv_cache_tokens_num(prefix_length);
  }

  if (!block_manager_pool_->BlockManagerPool::allocate(
          request->sequences()[0].get(), token_length)) {
    LOG(FATAL) << "Profiling time failed! Not enough blocks, token length : "
               << token_length;
  }

  if (prefill_prefix) {
    prefill_profile_prefix(request, prefix_length);
  }
  return request;
}

std::shared_ptr<Request> ProfileManager::generate_single_decode_request(
    int32_t total_length,
    std::optional<int32_t> dp_rank) {
  std::shared_ptr<Request> request =
      try_generate_single_decode_request(total_length, dp_rank);
  if (request == nullptr) {
    LOG(FATAL) << "Profiling decode step time failed! Not enough blocks, total "
                  "length: "
               << total_length;
  }
  return request;
}

std::shared_ptr<Request> ProfileManager::try_generate_single_decode_request(
    int32_t total_length,
    std::optional<int32_t> dp_rank) {
  CHECK_GT(total_length, 1) << "Decode profiling requires total_length > 1.";

  auto& model_args = engine_->model_args();
  int32_t vocab_size = model_args.vocab_size();
  int32_t eos_token_id = model_args.eos_token_id();

  std::random_device rd;
  std::mt19937_64 gen(rd());

  // If req_state does not initialize the stopchecker, default eos_token_id = 0,
  // need to skip it
  std::uniform_int_distribution<int32_t> dis(1, vocab_size - 2);

  const int32_t prompt_length = total_length - 1;
  std::vector<int32_t> prompt_token_ids(prompt_length);
  std::generate(prompt_token_ids.begin(), prompt_token_ids.end(), [&]() {
    int32_t token = dis(gen);
    return token == eos_token_id ? token + 1 : token;  // skip eos
  });

  RequestState req_state(prompt_token_ids);
  req_state.enable_schedule_overlap = options_.enable_schedule_overlap();
  req_state.is_graph_warmup = true;
  const int32_t num_speculative_tokens =
      decode_graph_warmup_config_.num_speculative_tokens;
  const size_t verify_width = static_cast<size_t>(num_speculative_tokens) + 1;
  size_t seq_capacity = static_cast<size_t>(total_length) + verify_width;
  if (options_.enable_schedule_overlap()) {
    seq_capacity += verify_width;
  }
  req_state.seq_capacity = seq_capacity;
  auto request = std::make_shared<Request>(
      /*request_id=*/next_warmup_request_id(),
      /*x_request_id=*/"",
      /*x_request_time=*/"",
      std::move(req_state));

  auto* sequence = request->sequences()[0].get();
  if (dp_rank.has_value()) {
    CHECK_GE(dp_rank.value(), 0);
    CHECK_LT(dp_rank.value(), options_.dp_size());
    sequence->set_dp_rank(dp_rank.value());
  }
  if (!block_manager_pool_->BlockManagerPool::allocate(sequence,
                                                       seq_capacity)) {
    return nullptr;
  }
  if (!model_args.ple_layer_ids().empty()) {
    // Completing the prompt samples the first decode token and primes MTP.
    prefill_profile_prefix(request, prompt_length);
  } else {
    sequence->kv_state().incr_kv_cache_tokens_num(prompt_length);

    int32_t generated_token = dis(gen);
    generated_token =
        generated_token == eos_token_id ? generated_token + 1 : generated_token;
    sequence->append_token(generated_token);

    // With MTP speculative decoding the worker's decode path requires a valid
    // decode state written via the MTP bootstrap channel before validating the
    // per-token decode state. Inject a placeholder bootstrap embedding so the
    // synthetic warmup/profile request takes the same bootstrap path as a real
    // disagg PD decode request instead of reading stale recycled decode state.
    const int64_t bootstrap_width = mtp_hidden_state_width(model_args);
    prepare_warmup_decode_sequence(
        sequence, bootstrap_width, num_speculative_tokens);
  }

  CHECK(sequence->stage() == SequenceStage::DECODE)
      << "Decode profiling request is not in DECODE stage. total_length: "
      << total_length << ", prompt_length: " << prompt_length
      << ", kv_cache_tokens_num: " << sequence->kv_state().kv_cache_tokens_num()
      << ", num_tokens: " << sequence->num_tokens();
  CHECK_EQ(sequence->num_generated_tokens(), 1)
      << "Decode profiling request should start with one generated token.";

  return request;
}

int32_t ProfileManager::measure_graph_decode_capacity(
    int32_t configured_max_seqs,
    int32_t total_length) {
  CHECK_GT(configured_max_seqs, 0);
  CHECK_GT(total_length, 1);
  CHECK_GT(options_.dp_size(), 0);

  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(static_cast<size_t>(configured_max_seqs));
  for (int32_t index = 0; index < configured_max_seqs; ++index) {
    const int32_t dp_rank = index % options_.dp_size();
    std::shared_ptr<Request> request =
        try_generate_single_decode_request(total_length, dp_rank);
    if (request == nullptr) {
      break;
    }
    requests.emplace_back(std::move(request));
  }

  const int32_t allocatable_sequences = static_cast<int32_t>(requests.size());
  for (const std::shared_ptr<Request>& request : requests) {
    request->sequences()[0]->reset();
  }
  return allocatable_sequences;
}

double ProfileManager::run_request(int32_t token_length,
                                   int32_t prefix_length,
                                   int32_t batch_size) {
  CHECK_GE(token_length, prefix_length);
  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(static_cast<size_t>(batch_size));
  // batch sequences with the same kv cache and token length
  for (int32_t i = 0; i < batch_size; ++i) {
    requests.emplace_back(generate_single_request(token_length, prefix_length));
  }
  return run_profile_batch(
      requests,
      /*max_tokens_per_sequence=*/token_length - prefix_length);
}

double ProfileManager::run_graph_decode_request(
    const std::vector<int32_t>& total_length_vec) {
  CHECK_GT(options_.dp_size(), 0);
  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(total_length_vec.size());
  for (size_t i = 0; i < total_length_vec.size(); ++i) {
    const auto dp_rank = static_cast<int32_t>(i % options_.dp_size());
    requests.emplace_back(
        generate_single_decode_request(total_length_vec[i], dp_rank));
  }
  return run_profile_batch(requests, /*max_tokens_per_sequence=*/1);
}

double ProfileManager::run_profile_batch(
    const std::vector<std::shared_ptr<Request>>& requests,
    size_t max_tokens_per_sequence) {
  std::vector<Sequence*> sequences;
  std::vector<size_t> sequences_budget;
  sequences.reserve(requests.size());
  sequences_budget.reserve(requests.size());
  for (const std::shared_ptr<Request>& request : requests) {
    sequences.emplace_back(request->sequences()[0].get());
    sequences_budget.emplace_back(max_tokens_per_sequence);
  }
  auto batches = BatchFactory::get_instance(options_.dp_size())
                     ->create_batches(requests, sequences, sequences_budget);

  absl::Time start_time = absl::Now();
  engine_->step(batches);
  if (options_.enable_schedule_overlap()) {
    engine_->update_last_step_result(batches);
  }
  double latency = absl::ToDoubleMilliseconds(absl::Now() - start_time);
  for (const std::shared_ptr<Request>& request : requests) {
    request->sequences()[0]->reset();
  }
  return latency;
}

// Generate a batch of decode requests in DECODE stage and execute one decode
// step, then return the step latency.
double ProfileManager::profile_decode_step_time(int32_t token_length,
                                                int32_t batch_size,
                                                int32_t min_context_len,
                                                int32_t max_context_len) {
  double total_latency = 0.0;
  for (int32_t i = 0; i < profile_count_per_step_; ++i) {
    std::vector<int32_t> token_length_vec;
    generate_random_decode_batch(batch_size * token_length,
                                 batch_size,
                                 min_context_len,
                                 max_context_len,
                                 token_length_vec);
    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(token_length_vec.size());
    for (int32_t total_length : token_length_vec) {
      requests.emplace_back(generate_single_decode_request(total_length));
    }
    total_latency += run_profile_batch(requests, /*max_tokens_per_sequence=*/1);
  }
  return total_latency / profile_count_per_step_;
}

// Generate a batch of random decode requests with an average total sequence
// length of token_length.
void ProfileManager::generate_random_decode_batch(
    int32_t total_length,
    int32_t batch_size,
    int32_t min_context_len,
    int32_t max_context_len,
    std::vector<int32_t>& token_length_vec) {
  CHECK(total_length >= batch_size * min_context_len);
  CHECK(total_length <= batch_size * max_context_len);

  token_length_vec.resize(batch_size, min_context_len);
  int remain = total_length - batch_size * min_context_len;

  std::random_device rd;
  std::mt19937_64 gen(rd());

  for (int i = 0; i < batch_size; ++i) {
    if (remain == 0) break;

    int max = remain > (max_context_len - min_context_len)
                  ? (max_context_len - min_context_len)
                  : remain;

    std::uniform_int_distribution<int> dis(0, max);
    int add = dis(gen);
    token_length_vec[i] += add;
    remain -= add;
  }

  int idx = 0;
  while (remain > 0) {
    if (token_length_vec[idx % batch_size] < max_context_len) {
      token_length_vec[idx % batch_size] += 1;
      --remain;
    }
    ++idx;
  }
}

void ProfileManager::warmup_for_eager() {
  constexpr int32_t kMaxEagerWarmupTokens = 256;
  const int32_t max_context_len =
      engine_->model_args().max_position_embeddings();
  const int32_t prefill_tokens = std::min({options_.max_tokens_per_batch(),
                                           max_context_len,
                                           kMaxEagerWarmupTokens});
  if (prefill_tokens <= 0 || engine_->model_args().vocab_size() <= 2) {
    LOG(INFO) << "Skipping eager warmup because model metadata is incomplete: "
              << "tokens=" << prefill_tokens
              << ", vocab_size=" << engine_->model_args().vocab_size();
    return;
  }
  const double prefill_latency =
      run_request(prefill_tokens, /*prefix_length=*/0);
  LOG(INFO) << "Eager warmup completed: tokens=" << prefill_tokens
            << ", latency=" << prefill_latency << " ms";
}

void ProfileManager::warmup_for_graph() {
  const auto& args = engine_->model_args();
  const bool supports_ple_warmup =
      (Platform::is_npu() || Platform::is_musa()) &&
      is_qwen4_moe_target_model_type(args.model_type()) &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl());
  if (!args.ple_layer_ids().empty() && !supports_ple_warmup) {
    // PLE checkpoints require real request state from prefill or PD handoff.
    // Warm up the eager path here and let the first real decode in each bucket
    // capture its graph.
    warmup_for_eager();
    return;
  }
  const GraphWarmupPlan plan = graph_warmup_plan(options_.instance_role());
  if (plan == GraphWarmupPlan::PREFILL_ONLY) {
    LOG(INFO) << "PREFILL graph warmup: prefill only";
    warmup_prefill_for_graph();
    return;
  }
  if (plan == GraphWarmupPlan::DECODE_ONLY) {
    LOG(INFO) << "DECODE graph warmup: decode buckets only";
    warmup_decode_for_graph();
    return;
  }

  warmup_unified_for_graph();
}

void ProfileManager::warmup_prefill_for_graph() {
  auto& model_args = engine_->model_args();
  const int32_t max_context_len = model_args.max_position_embeddings();
  const int32_t dp_size = options_.dp_size();
  const bool warmup_each_dp_rank =
      options_.instance_role() == InstanceRole::PREFILL && dp_size > 1;

  int32_t prefill_tokens =
      std::min(options_.max_tokens_per_batch(), max_context_len);
  const auto& scheduler = SchedulerConfig::get_instance();
  if (warmup_each_dp_rank && scheduler.enable_dp_fair_token_budget() &&
      scheduler.enable_chunked_prefill()) {
    const int32_t fair_dp_group_token_cap =
        util::ceil_div(options_.max_tokens_per_batch(), dp_size);
    prefill_tokens = std::min(prefill_tokens, fair_dp_group_token_cap);
  }
  const int32_t block_size = block_manager_pool_->block_size();
  CHECK_GT(block_size, 0);
  const auto available_blocks = block_manager_pool_->num_available_blocks();
  if (prefill_tokens <= 0 || model_args.vocab_size() <= 2) {
    LOG(INFO) << "Skipping prefill warmup because model metadata is incomplete";
    return;
  }
  if (!warmup_each_dp_rank) {
    const size_t capacity = available_blocks.empty()
                                ? 0
                                : *std::max_element(available_blocks.begin(),
                                                    available_blocks.end());
    if (capacity == 0) {
      LOG(INFO)
          << "Skipping prefill warmup because no cache blocks are available";
      return;
    }
    prefill_tokens = std::min<size_t>(
        prefill_tokens,
        std::min<size_t>(capacity, prefill_tokens) * block_size);
    const double latency = run_request(prefill_tokens, 0);
    LOG(INFO) << "Prefill warmup completed: tokens=" << prefill_tokens
              << ", latency=" << latency << " ms";
    return;
  }
  CHECK_EQ(available_blocks.size(), dp_size);
  const auto batches =
      plan_prefill_warmup_batches(available_blocks,
                                  block_size,
                                  prefill_tokens,
                                  options_.max_tokens_per_batch(),
                                  options_.max_seqs_per_batch());
  size_t warmed_ranks = 0;
  double prefill_latency = 0.0;
  for (const auto& batch : batches) {
    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(batch.ranks.size());
    for (int32_t rank : batch.ranks) {
      requests.emplace_back(
          generate_single_request(batch.tokens_per_rank, 0, rank));
    }
    prefill_latency += run_profile_batch(requests, batch.tokens_per_rank);
    warmed_ranks += batch.ranks.size();
    LOG(INFO) << "Prefill warmup batch completed: dp_ranks=["
              << absl::StrJoin(batch.ranks, ",")
              << "], tokens_per_rank=" << batch.tokens_per_rank;
  }
  LOG(INFO) << "Prefill warmup completed: warmed_ranks=" << warmed_ranks << "/"
            << dp_size << ", latency=" << prefill_latency << " ms";
}

void ProfileManager::warmup_unified_for_graph() {
  warmup_prefill_for_graph();
  warmup_decode_for_graph();
}

void ProfileManager::warmup_decode_for_graph() {
  auto& model_args = engine_->model_args();
#if defined(USE_MUSA)
  if (util::is_deepseek_v41_model_type(model_args.model_type()) &&
      SpeculativeConfig::is_dspark_algorithm(
          SpeculativeConfig::get_instance().speculative_algorithm()) &&
      decode_graph_warmup_config_.num_speculative_tokens == 5 &&
      options_.dp_size() == 1 &&
      (!DisaggPDConfig::get_instance().enable_disagg_pd() ||
       options_.instance_role() == InstanceRole::DECODE) &&
      !options_.enable_schedule_overlap() &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl())) {
    // The static graph uses a separate capacity from the synthetic requests.
    // Keep their combined page reservation within the startup allocator budget.
    constexpr int32_t kDefaultDsv41ContextLen = 500;
    constexpr int32_t kFallbackDsv41ContextLen = 16;
    // Dual-layer contract: max supported graph batch is 32, while default
    // startup warmup remains 16 unless XLLM_DSV41_PRECAPTURE_DP1_BUCKETS opts
    // into larger batches.
    constexpr int32_t kMaxGraphBatch = 32;
    const int32_t verify_width =
        decode_graph_warmup_config_.num_speculative_tokens + 1;
    // run_graph_decode_request uses lengths context_len + (request % 2), so
    // batch > 1 reaches context_len + 1 plus verify_width decode slots.
    const int32_t max_supported_context_len =
        model_args.max_position_embeddings() - verify_width - 1;
    if (max_supported_context_len < 2 || model_args.vocab_size() <= 2) {
      LOG(WARNING) << "Skipping DSV4.1 Q6 graph startup warmup: "
                   << "max_position_embeddings="
                   << model_args.max_position_embeddings()
                   << ", vocab_size=" << model_args.vocab_size();
      return;
    }
    const int32_t batch_limit =
        std::min(kMaxGraphBatch, options_.max_seqs_per_batch());
    if (batch_limit <= 0) {
      return;
    }
    std::vector<int32_t> warmup_batches;
    if (const auto buckets_env =
            util::get_optional_string_env("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS");
        buckets_env.has_value() && !buckets_env->empty()) {
      const char* p = buckets_env->c_str();
      while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') {
          ++p;
        }
        if (*p == '\0') {
          break;
        }
        char* end = nullptr;
        const long val = std::strtol(p, &end, 10);
        if (end == p) {
          break;
        }
        if (val >= 1 && val <= batch_limit) {
          warmup_batches.emplace_back(static_cast<int32_t>(val));
        }
        p = end;
      }
      // Capture largest batch first so the shared graph pool allocates its
      // high-water mark once without fragmentation.
      std::sort(warmup_batches.begin(),
                warmup_batches.end(),
                std::greater<int32_t>());
      warmup_batches.erase(
          std::unique(warmup_batches.begin(), warmup_batches.end()),
          warmup_batches.end());
    }
    if (warmup_batches.empty()) {
      const int32_t default_limit = std::min(int32_t{16}, batch_limit);
      warmup_batches.reserve(static_cast<size_t>(default_limit));
      for (int32_t batch = default_limit; batch >= 1; --batch) {
        warmup_batches.emplace_back(batch);
      }
    }
    int32_t context_len =
        std::min(kDefaultDsv41ContextLen, max_supported_context_len);
    const int32_t max_requested_batch = warmup_batches.front();
    auto probe_capacity = [&](int32_t len) -> int32_t {
      const int32_t probe_len = max_requested_batch > 1 ? len + 1 : len;
      const int32_t multi_cap =
          measure_graph_decode_capacity(max_requested_batch, probe_len);
      if (multi_cap > 0 || max_requested_batch == 1) {
        return multi_cap;
      }
      return measure_graph_decode_capacity(/*configured_max_seqs=*/1, len);
    };
    int32_t allocatable_sequences = probe_capacity(context_len);
    if (allocatable_sequences < max_requested_batch) {
      const int32_t fallback_len =
          std::min(kFallbackDsv41ContextLen, max_supported_context_len);
      if (fallback_len < context_len) {
        const int32_t fallback_cap = probe_capacity(fallback_len);
        if (fallback_cap > allocatable_sequences) {
          context_len = fallback_len;
          allocatable_sequences = fallback_cap;
        }
      }
    }
    const size_t requested_bucket_count = warmup_batches.size();
    warmup_batches.erase(std::remove_if(warmup_batches.begin(),
                                        warmup_batches.end(),
                                        [allocatable_sequences](int32_t batch) {
                                          return batch > allocatable_sequences;
                                        }),
                         warmup_batches.end());
    if (warmup_batches.size() < requested_bucket_count) {
      LOG(WARNING) << "DSV4.1 Q6 graph startup warmup capacity limited: "
                   << "context_len=" << context_len
                   << ", allocatable_sequences=" << allocatable_sequences
                   << ", requested_max_batch=" << max_requested_batch
                   << ", warming=" << warmup_batches.size() << "/"
                   << requested_bucket_count << " buckets.";
    }
    for (const int32_t batch : warmup_batches) {
      std::vector<int32_t> lengths;
      lengths.reserve(static_cast<size_t>(batch));
      for (int32_t request = 0; request < batch; ++request) {
        lengths.emplace_back(context_len + request % 2);
      }
      LOG(INFO) << "DSV4.1 Q6 graph startup warmup: batch=" << batch
                << ", context_len=" << context_len
                << ", latency_ms=" << run_graph_decode_request(lengths);
    }
    return;
  }
#endif
  int32_t max_context_len = model_args.max_position_embeddings();
  int32_t max_decode_batch_size = options_.max_seqs_per_batch();
  const int32_t max_concurrent_requests =
      ::xllm::ServiceConfig::get_instance().max_concurrent_requests();
  if (max_concurrent_requests > 0) {
    max_decode_batch_size =
        std::min(max_decode_batch_size, max_concurrent_requests);
  }
  if (Platform::is_npu() && ExecutionConfig::get_instance().enable_graph()) {
    max_decode_batch_size =
        static_cast<int32_t>(npu::acl_graph_max_global_batch_size(
            static_cast<uint32_t>(std::max<int32_t>(1, max_decode_batch_size)),
            static_cast<uint32_t>(
                std::max<int32_t>(1,
                                  ::xllm::ExecutionConfig::get_instance()
                                      .acl_graph_decode_batch_size_limit())),
            static_cast<uint32_t>(std::max<int32_t>(1, options_.dp_size()))));
  }
  if (!ExecutionConfig::get_instance().enable_graph()) {
    constexpr int32_t kMinDecodeSeqLen = 2;
    const int64_t required_context =
        static_cast<int64_t>(
            decode_graph_warmup_config_.num_speculative_tokens) +
        kMinDecodeSeqLen;
    if (max_context_len >= required_context && model_args.vocab_size() > 2 &&
        measure_graph_decode_capacity(/*configured_max_seqs=*/1,
                                      kMinDecodeSeqLen) > 0) {
      const double latency = run_graph_decode_request({kMinDecodeSeqLen});
      LOG(INFO) << "Eager decode warmup completed: latency=" << latency
                << " ms";
    }
    return;
  }
  const auto& warmup_config = decode_graph_warmup_config_;
  const auto& global_sizes = warmup_config.global_warmup_batch_sizes;
  if (!global_sizes.empty()) {
    max_decode_batch_size = static_cast<int32_t>(
        std::min<int64_t>(max_decode_batch_size, global_sizes.back()));
  }
  const bool fia_enabled =
      Platform::is_npu() && ExecutionConfig::get_instance().enable_fia_decode();
  constexpr int32_t kDefaultWarmupDecodeSeqLen = 16;
  constexpr int32_t kFiaWarmupDecodeSeqLen = 2048;
  const int32_t decode_seq_len = std::min(
      max_context_len,
      fia_enabled ? kFiaWarmupDecodeSeqLen : kDefaultWarmupDecodeSeqLen);

  const int32_t allocatable_sequences =
      measure_graph_decode_capacity(max_decode_batch_size, decode_seq_len);
  const int32_t warmup_capacity =
      std::min(max_decode_batch_size, allocatable_sequences);
  const auto decode_batch_sizes =
      build_decode_graph_warmup_plan(warmup_config,
                                     max_decode_batch_size,
                                     options_.dp_size(),
                                     allocatable_sequences);
  const int32_t decode_bucket_count =
      static_cast<int32_t>(decode_batch_sizes.size());
  LOG(INFO) << "Graph warmup started: batch_count=" << decode_bucket_count
            << ", configured_max_batch_size=" << max_decode_batch_size
            << ", allocatable_sequences=" << allocatable_sequences
            << ", decode_seq_len=" << decode_seq_len;
  const auto& capture_sizes = warmup_config.graph_capture_sizes;
  if (!capture_sizes.empty() &&
      decode_batch_sizes.size() < capture_sizes.size()) {
    LOG(WARNING) << "Some effective graph_capture_sizes=" << capture_sizes
                 << " are not reachable with warmup sequence capacity="
                 << warmup_capacity
                 << "; only reachable buckets are prewarmed. Other configured "
                    "shapes remain eligible for lazy capture by real requests.";
  }

  // Capture from the largest bucket down to the smallest so every smaller
  // bucket reuses the scratch blocks freed by the largest capture within the
  // shared graph mempool. Ascending capture forces each larger bucket to grab
  // fresh scratch (the freed smaller blocks cannot satisfy it), which makes the
  // pool grow linearly with the bucket count.
  // Native ACL replay alternates its persistent input slots. Capture each
  // bucket in both slots before any live request can use a padded batch.
  const auto& model_impl = ModelConfig::get_instance().model_impl();
  const bool warm_both_slots =
      Platform::is_npu() && !ModelConfig::is_python_model_impl(model_impl) &&
      ExecutionConfig::get_instance().enable_graph_double_buffer();
  double decode_total_latency = 0.0;
  CHECK_GT(options_.dp_size(), 0);
  for (int32_t bucket_index = decode_bucket_count - 1; bucket_index >= 0;
       --bucket_index) {
    const int32_t sequence_batch_size =
        decode_batch_sizes[static_cast<size_t>(bucket_index)];
    std::vector<int32_t> total_length_vec(sequence_batch_size, decode_seq_len);
    double decode_latency = run_graph_decode_request(total_length_vec);
    if (warm_both_slots) {
      decode_latency += run_graph_decode_request(total_length_vec);
    }
    decode_total_latency += decode_latency;
    const auto token_bucket = decode_warmup_token_bucket(
        warmup_config, sequence_batch_size, options_.dp_size());
    LOG(INFO) << graph_warmup_progress(
                     /*completed=*/decode_bucket_count - bucket_index,
                     /*total=*/decode_bucket_count,
                     /*token_bucket=*/token_bucket,
                     /*latency_ms=*/decode_latency)
              << ", sequence_batch=" << sequence_batch_size;
  }

  const int32_t max_sequence_batch_size =
      decode_batch_sizes.empty() ? 0 : decode_batch_sizes.back();

  const auto max_token_bucket = decode_warmup_token_bucket(
      warmup_config, max_sequence_batch_size, options_.dp_size());
  LOG(INFO) << "Decode warmup completed: batch_count=" << decode_bucket_count
            << (max_token_bucket ? absl::StrCat(", decode_max_token_bucket=",
                                                *max_token_bucket)
                                 : "")
            << ", decode_max_sequence_batch=" << max_sequence_batch_size
            << ", decode_seq_len=" << decode_seq_len
            << ", decode_total_latency=" << decode_total_latency << " ms";
}

}  // namespace xllm
