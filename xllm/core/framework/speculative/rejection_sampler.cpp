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

#include "core/framework/speculative/rejection_sampler.h"

#include <glog/logging.h>

#include <limits>
#include <tuple>
#include <utility>

#include "core/framework/sampling/logits_processor.h"
#include "core/framework/sampling/sampler.h"

#ifdef USE_MLU
#include "kernels/mlu/bangc/include/rejection_sample.h"
#elif defined(USE_MUSA)
#include "core/kernels/musa/sampling.h"
#elif defined(USE_NPU)
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#endif

namespace xllm {

namespace {

torch::Tensor first_rejected_indices(const torch::Tensor& accepted) {
  return torch::constant_pad_nd(accepted.to(/*dtype=*/torch::kInt32),
                                /*pad=*/{0, 1})
      .argmin(/*dim=*/1, /*keepdim=*/true);
}

torch::Tensor build_accepted_tokens(const torch::Tensor& draft_token_ids,
                                    const torch::Tensor& first_reject,
                                    const torch::Tensor& final_token) {
  const auto columns = torch::arange(draft_token_ids.size(/*dim=*/1) + 1,
                                     first_reject.options());
  auto committed = torch::cat({draft_token_ids, final_token}, /*dim=*/1);
  committed.masked_fill_(columns > first_reject, /*value=*/-1);
  return committed.scatter_(/*dim=*/1, first_reject, final_token);
}

torch::Tensor make_synthetic_acceptance(
    const torch::Tensor& draft_token_ids,
    const std::vector<double>& synthetic_acceptance_rates) {
  std::vector<double> conditional_rates;
  conditional_rates.reserve(synthetic_acceptance_rates.size());
  double previous = 1.0;
  for (double rate : synthetic_acceptance_rates) {
    conditional_rates.emplace_back(previous > 0 ? rate / previous : 0.0);
    previous = rate;
  }
  const auto options =
      draft_token_ids.options().dtype(/*dtype=*/torch::kFloat32);
  const auto rates = torch::tensor(conditional_rates, options);
  return torch::rand(draft_token_ids.sizes(), options)
      .lt(rates.unsqueeze(/*dim=*/0))
      .logical_and(draft_token_ids.ge(/*other=*/0));
}

torch::Tensor commit_random_prefix(const torch::Tensor& grouped_logits,
                                   const torch::Tensor& draft_token_ids,
                                   const torch::Tensor& draft_logits,
                                   const torch::Tensor& synthetic_accepted) {
  const int64_t num_draft_tokens = draft_token_ids.size(/*dim=*/1);
  const auto target_logits =
      grouped_logits.narrow(/*dim=*/1, /*start=*/0, num_draft_tokens);
  const auto draft_indices = draft_token_ids.clamp_min(/*min=*/0);
  const auto valid_draft = draft_token_ids.ge(/*other=*/0);
  const auto gather_logits = [&draft_indices](const torch::Tensor& logits) {
    return logits.gather(/*dim=*/-1, draft_indices.unsqueeze(/*dim=*/-1))
        .squeeze(/*dim=*/-1)
        .to(/*dtype=*/torch::kFloat32);
  };
  const auto target_normalizers =
      torch::logsumexp(target_logits.to(/*dtype=*/torch::kFloat32), /*dim=*/-1);
  auto log_acceptance = gather_logits(target_logits) - target_normalizers;
  torch::Tensor draft_normalizers;
  if (draft_logits.defined()) {
    draft_normalizers = torch::logsumexp(
        draft_logits.to(/*dtype=*/torch::kFloat32), /*dim=*/-1);
    log_acceptance.sub_(gather_logits(draft_logits) - draft_normalizers);
  }
  const auto accepted =
      synthetic_accepted.defined()
          ? synthetic_accepted
          : torch::rand(draft_token_ids.sizes(), log_acceptance.options())
                .log_()
                .lt(log_acceptance)
                .logical_and(valid_draft);

  const auto first_reject = first_rejected_indices(accepted);
  const auto index = first_reject.clamp_max(num_draft_tokens - 1);
  const auto valid_recovery =
      first_reject.lt(num_draft_tokens)
          .logical_and(valid_draft.gather(/*dim=*/1, index));
  const auto gather_recovery_logits = [](const torch::Tensor& logits,
                                         const torch::Tensor& rows) {
    return logits
        .gather(
            /*dim=*/1,
            rows.unsqueeze(/*dim=*/-1).expand({-1, 1, logits.size(/*dim=*/-1)}))
        .squeeze(/*dim=*/1)
        .to(/*dtype=*/torch::kFloat32);
  };
  auto recovery_logits = gather_recovery_logits(grouped_logits, first_reject);
  if (draft_logits.defined()) {
    recovery_logits.sub_(
        torch::where(valid_recovery,
                     target_normalizers.gather(/*dim=*/1, index),
                     /*other=*/0));
    auto recovery_draft = gather_recovery_logits(draft_logits, index)
                              .sub_(draft_normalizers.gather(/*dim=*/1, index));
    recovery_draft.sub_(recovery_logits)
        .nan_to_num_(/*nan=*/0.0)
        .clamp_max_(/*max=*/0)
        .exp_()
        .neg_()
        .log1p_();
    recovery_draft.masked_fill_(valid_recovery.logical_not(), /*value=*/0);
    recovery_logits.add_(recovery_draft);
  } else {
    auto rejected_token = draft_indices.gather(/*dim=*/1, index);
    auto rejected_logit = recovery_logits.gather(/*dim=*/1, rejected_token);
    rejected_logit.masked_fill_(valid_recovery,
                                -std::numeric_limits<float>::infinity());
    recovery_logits.scatter_(/*dim=*/1, rejected_token, rejected_logit);
  }
  return build_accepted_tokens(
      draft_token_ids,
      first_reject,
      gumbel_sample(recovery_logits).unsqueeze(/*dim=*/1));
}

torch::Tensor commit_greedy_prefix(const torch::Tensor& draft_token_ids,
                                   const torch::Tensor& target_token_ids,
                                   const torch::Tensor& synthetic_accepted) {
  const int64_t num_draft_tokens = draft_token_ids.size(/*dim=*/1);
  if (num_draft_tokens == 0) {
    return target_token_ids;
  }
  if (synthetic_accepted.defined()) {
    const auto first_reject = first_rejected_indices(synthetic_accepted);
    return build_accepted_tokens(
        draft_token_ids,
        first_reject,
        target_token_ids.gather(/*dim=*/1, first_reject));
  }
#if defined(USE_NPU)
  if (target_token_ids.device().is_privateuseone()) {
    return kernel::npu::tilelang::greedy_prefix_verify(draft_token_ids,
                                                       target_token_ids);
  }
#endif
  const auto accepted = draft_token_ids.eq(
      target_token_ids.narrow(/*dim=*/1, /*start=*/0, num_draft_tokens));
  const auto first_reject = first_rejected_indices(accepted);
  const auto columns =
      torch::arange(num_draft_tokens + 1, first_reject.options());
  return target_token_ids.masked_fill(columns > first_reject, /*value=*/-1);
}

torch::Tensor sample_committed_tokens(const SamplingParameters& params,
                                      const torch::Tensor& grouped_logits,
                                      const torch::Tensor& draft_token_ids,
                                      const torch::Tensor& draft_logits,
                                      const torch::Tensor& synthetic_accepted) {
  const int64_t num_draft_tokens = draft_token_ids.size(1);
  const auto greedy_ids =
      params.sampling_mode == SamplingMode::RANDOM
          ? torch::Tensor()
          : greedy_sample(grouped_logits).to(/*dtype=*/torch::kInt64);
  const auto draft_tokens = draft_token_ids.to(
      grouped_logits.options().dtype(/*dtype=*/torch::kInt64));

  torch::Tensor next_tokens;
  if (params.sampling_mode == SamplingMode::GREEDY) {
    next_tokens =
        commit_greedy_prefix(draft_tokens, greedy_ids, synthetic_accepted);
  } else {
    next_tokens = num_draft_tokens == 0
                      ? gumbel_sample(grouped_logits)
                      : commit_random_prefix(grouped_logits,
                                             draft_tokens,
                                             draft_logits,
                                             synthetic_accepted);
    if (params.sampling_mode != SamplingMode::RANDOM) {
      next_tokens = torch::where(
          params.do_sample.view(/*size=*/{-1, 1}),
          next_tokens,
          commit_greedy_prefix(draft_tokens, greedy_ids, synthetic_accepted));
    }
  }
  return next_tokens;
}

}  // namespace

SampleOutput rejection_sample(
    const SamplingParameters& params,
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& draft_logits,
    const torch::Tensor& target_logits,
    const torch::Tensor& target_hidden_states,
    const std::vector<double>& synthetic_acceptance_rates) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  const int64_t num_sequences = draft_token_ids.size(/*dim=*/0);
  const int64_t num_draft_tokens = draft_token_ids.size(/*dim=*/1);
  const int64_t verify_width = num_draft_tokens + 1;
  CHECK_EQ(target_logits.dim(), 2);
  CHECK_EQ(target_logits.size(/*dim=*/0), num_sequences * verify_width);
  const int64_t vocab_size = target_logits.size(/*dim=*/1);
  if (draft_logits.defined()) {
    CHECK_EQ(draft_logits.sizes(),
             torch::IntArrayRef({num_sequences, num_draft_tokens, vocab_size}));
  }

  CHECK(synthetic_acceptance_rates.empty() ||
        synthetic_acceptance_rates.size() ==
            static_cast<size_t>(num_draft_tokens));
  auto grouped_logits =
      target_logits.view({num_sequences, verify_width, vocab_size});
  if (params.frequency_penalties.defined() ||
      params.repetition_penalties.defined()) {
    SamplingPenalties history = params;
    auto first = grouped_logits.select(/*dim=*/1, /*index=*/0);
    apply_sampling_penalties(first, history);
    history.unique_token_ids =
        torch::constant_pad_nd(params.unique_token_ids, {0, num_draft_tokens});
    history.unique_token_counts = torch::constant_pad_nd(
        params.unique_token_counts, {0, num_draft_tokens});
    auto columns = torch::arange(history.unique_token_ids.size(/*dim=*/1),
                                 history.unique_token_ids.options());
    for (int64_t i = 0; i < num_draft_tokens; ++i) {
      auto token = draft_token_ids.narrow(/*dim=*/1, i, /*length=*/1);
      auto valid = token.ge(/*other=*/0);
      auto lengths = history.unique_token_ids_lens.unsqueeze(/*dim=*/1);
      auto index = history.unique_token_ids.eq(token)
                       .logical_or(columns.eq(lengths))
                       .to(/*dtype=*/torch::kInt32)
                       .argmax(/*dim=*/1, /*keepdim=*/true);
      history.unique_token_ids.scatter_(
          /*dim=*/1,
          index,
          token.clamp_min(/*min=*/0).to(/*dtype=*/torch::kLong));
      history.unique_token_counts.scatter_add_(
          /*dim=*/1,
          index,
          valid.to(history.unique_token_counts.scalar_type()));
      history.unique_token_ids_lens =
          history.unique_token_ids_lens + valid.logical_and(index.eq(lengths))
                                              .squeeze(/*dim=*/1)
                                              .to(lengths.scalar_type());
      auto row = grouped_logits.select(/*dim=*/1, i + 1);
      apply_sampling_penalties(row, history);
    }
  }
  auto flat_logits = apply_sampling_mask(
      target_logits, params.filter_mask, params.filter_bitmask);
  if (params.sampling_mode != SamplingMode::GREEDY) {
    if (params.temperatures.defined()) {
      auto grouped =
          flat_logits.view({num_sequences, verify_width, vocab_size});
      apply_temperatures(grouped, params.temperatures);
    }
    auto expand = [verify_width](const torch::Tensor& values) {
      return values.defined()
                 ? values.repeat_interleave(verify_width, /*dim=*/0)
                 : values;
    };
    apply_top_k_top_p(flat_logits,
                      expand(params.top_k),
                      expand(params.top_p),
                      params.use_top_p_gather);
  }
  grouped_logits = flat_logits.view({num_sequences, verify_width, vocab_size});
  const auto synthetic_accepted =
      synthetic_acceptance_rates.empty()
          ? torch::Tensor()
          : make_synthetic_acceptance(draft_token_ids,
                                      synthetic_acceptance_rates);

  SampleOutput output;
#ifdef USE_MLU
  if (synthetic_acceptance_rates.empty() &&
      flat_logits.device().is_privateuseone()) {
    output.next_tokens = kernel::mlu::bangc::rejection_sample(
        flat_logits,
        draft_token_ids,
        draft_logits,
        params.sampling_mode,
        params.sampling_mode == SamplingMode::MIXED ? params.do_sample
                                                    : torch::Tensor());
  }
#elif defined(USE_MUSA)
  if (synthetic_acceptance_rates.empty() &&
      flat_logits.device().is_privateuseone()) {
    output.next_tokens = kernel::musa::rejection_sample(
        flat_logits,
        draft_token_ids,
        draft_logits,
        params.sampling_mode,
        params.sampling_mode == SamplingMode::MIXED ? params.do_sample
                                                    : torch::Tensor());
  }
#endif
  if (!output.next_tokens.defined()) {
    output.next_tokens = sample_committed_tokens(params,
                                                 grouped_logits,
                                                 draft_token_ids,
                                                 draft_logits,
                                                 synthetic_accepted);
  }
  if (params.logprobs) {
    auto logprobs = torch::log_softmax(grouped_logits,
                                       /*dim=*/-1,
                                       /*dtype=*/torch::kFloat32);
    const auto token_indices = output.next_tokens.clamp_min(/*min=*/0);
    output.logprobs =
        logprobs.gather(/*dim=*/-1, token_indices.unsqueeze(/*dim=*/-1))
            .squeeze(/*dim=*/-1)
            .masked_fill(output.next_tokens.lt(/*other=*/0), /*value=*/0);
    if (params.max_top_logprobs > 0) {
      std::tie(output.top_logprobs, output.top_tokens) =
          logprobs.topk(params.max_top_logprobs, /*dim=*/-1);
    }
  }
  if (target_hidden_states.defined()) {
    output.embeddings = target_hidden_states.view(
        {num_sequences, verify_width, target_hidden_states.size(/*dim=*/-1)});
  }
  return output;
}

SampleOutput rejection_sample_greedy_tokens(
    const SamplingParameters& params,
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& target_token_ids,
    const torch::Tensor& target_hidden_states,
    const std::vector<double>& synthetic_acceptance_rates) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK(params.sampling_mode == SamplingMode::GREEDY);
  CHECK(!params.logprobs);
  const int64_t num_sequences = draft_token_ids.size(/*dim=*/0);
  const int64_t num_draft_tokens = draft_token_ids.size(/*dim=*/1);
  const int64_t verify_width = num_draft_tokens + 1;
  CHECK_EQ(target_token_ids.numel(), num_sequences * verify_width);
  CHECK(synthetic_acceptance_rates.empty() ||
        synthetic_acceptance_rates.size() ==
            static_cast<size_t>(num_draft_tokens));
  const auto grouped_target_tokens =
      target_token_ids.to(/*dtype=*/torch::kInt64)
          .view({num_sequences, verify_width});
  const auto draft_tokens = draft_token_ids.to(grouped_target_tokens.options());
  const auto synthetic_accepted =
      synthetic_acceptance_rates.empty()
          ? torch::Tensor()
          : make_synthetic_acceptance(draft_token_ids,
                                      synthetic_acceptance_rates);
  SampleOutput output;
  output.next_tokens = commit_greedy_prefix(
      draft_tokens, grouped_target_tokens, synthetic_accepted);
  if (target_hidden_states.defined()) {
    output.embeddings = target_hidden_states.view(
        {num_sequences, verify_width, target_hidden_states.size(/*dim=*/-1)});
  }
  return output;
}

}  // namespace xllm
