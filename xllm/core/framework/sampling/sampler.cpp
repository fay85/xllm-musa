/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "framework/sampling/sampler.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>

#include "common/global_flags.h"
#include "core/framework/config/model_config.h"
#include "core/framework/sampling/json_object_grammar.h"
#include "framework/sampling/logits_utils.h"
#if defined(USE_MUSA)
#include <limits>
#include <utility>
#include "core/kernels/musa/musa_ops_api.h"
namespace xllm::kernel::musa {
std::pair<torch::Tensor, int64_t> lookup_compact_vocab_metadata(
    const torch::Tensor& logits);
}  // namespace xllm::kernel::musa
#endif
#include "framework/sampling/sampling_params.h"

namespace xllm {

torch::Tensor Sampler::apply_logits_processors(
    torch::Tensor& logits,
    const SamplingParameters& params,
    const torch::Tensor& filter_mask) {
  const torch::Tensor& effective_filter_mask =
      filter_mask.defined() ? filter_mask : params.filter_mask;
  bool penalties_applied = false;
#if defined(USE_MUSA)
  if (params.frequency_penalties.defined() ||
      params.repetition_penalties.defined()) {
    penalties_applied = xllm::kernel::musa::apply_penalties_fused_musa(
        logits,
        params.unique_token_ids,
        params.unique_token_counts,
        params.unique_token_ids_lens,
        params.frequency_penalties,
        params.presence_penalties,
        params.repetition_penalties);
  }
#endif
  if (!penalties_applied) {
    // apply frequency and presence penalties
    if (params.frequency_penalties.defined()) {
      apply_frequency_presence_penalties(logits,
                                         params.unique_token_ids,
                                         params.unique_token_counts,
                                         params.frequency_penalties,
                                         params.presence_penalties);
    }

    // apply repetition penalties
    if (params.repetition_penalties.defined()) {
      apply_repetition_penalties(
          logits, params.unique_token_ids, params.repetition_penalties);
    }
  }

  torch::Tensor sample_logits = logits;
  torch::Tensor sample_filter_bitmask = params.filter_bitmask;
  const bool use_sample_indices =
      params.selected_token_idxes.numel() != params.sample_idxes.numel();
  if (use_sample_indices) {
    sample_logits = logits.index_select(/*dim=*/0, params.sample_idxes);
    if (sample_filter_bitmask.defined()) {
      sample_filter_bitmask =
          sample_filter_bitmask.index_select(/*dim=*/0, params.sample_idxes);
    }
  }

  if (sample_filter_bitmask.defined()) {
#if defined(USE_MUSA)
    if (!xllm::kernel::musa::apply_token_bitmask_inplace_musa(
            sample_logits,
            sample_filter_bitmask,
            /*disallowed_mask=*/-1.0e9F)) {
      apply_token_bitmask_inplace(sample_logits, sample_filter_bitmask);
    }
#else
    apply_token_bitmask_inplace(sample_logits, sample_filter_bitmask);
#endif
  } else if (effective_filter_mask.defined()) {
    CHECK_EQ(effective_filter_mask.dim(), 2)
        << "filter_mask must be 2-D, dim=" << effective_filter_mask.dim();
    CHECK_EQ(effective_filter_mask.size(0), sample_logits.size(0))
        << "filter_mask batch mismatch, filter_mask.size(0)="
        << effective_filter_mask.size(0)
        << ", sample_logits.size(0)=" << sample_logits.size(0);
    CHECK_EQ(effective_filter_mask.size(1), sample_logits.size(1))
        << "filter_mask vocab mismatch, filter_mask.size(1)="
        << effective_filter_mask.size(1)
        << ", sample_logits.size(1)=" << sample_logits.size(1);
    sample_logits = sample_logits + effective_filter_mask;
  }
  return sample_logits;
}

SampleOutput Sampler::forward(torch::Tensor& logits,
                              const SamplingParameters& params,
                              const torch::Tensor& filter_mask) const {
  SampleOutput output;
#if defined(USE_MUSA)
  auto [compact_column_ids, compact_full_vocab_size] =
      xllm::kernel::musa::lookup_compact_vocab_metadata(logits);
  if (compact_column_ids.defined()) {
    const bool use_sample_indices_compact =
        params.selected_token_idxes.numel() != params.sample_idxes.numel();
    const bool needs_full_vocab_logits =
        params.logprobs || params.use_beam_search || filter_mask.defined() ||
        params.filter_mask.defined() || params.filter_bitmask.defined() ||
        params.frequency_penalties.defined() ||
        params.presence_penalties.defined() ||
        params.repetition_penalties.defined() || compact_full_vocab_size <= 0;
    if (needs_full_vocab_logits) {
      if (compact_full_vocab_size > logits.size(1)) {
        torch::Tensor full_logits =
            torch::full({logits.size(0), compact_full_vocab_size},
                        -std::numeric_limits<float>::infinity(),
                        logits.options());
        full_logits.index_copy_(/*dim=*/1, compact_column_ids, logits);
        logits = full_logits;
      }
    } else {
      torch::Tensor compact_logits =
          use_sample_indices_compact
              ? logits.index_select(/*dim=*/0, params.sample_idxes)
              : logits;
      if (params.all_greedy_sample && !params.return_probs) {
        if (xllm::kernel::musa::row_argmax_supported(compact_logits)) {
          output.next_tokens = xllm::kernel::musa::row_argmax(
              compact_logits, compact_column_ids);
        } else {
          output.next_tokens =
              compact_column_ids
                  .index_select(/*dim=*/0,
                                compact_logits.argmax(/*dim=*/-1).reshape({-1}))
                  .view({compact_logits.size(0)});
        }
        return output;
      }

      torch::Tensor sample_temperatures = params.temperatures;
      torch::Tensor sample_top_k = params.top_k;
      torch::Tensor sample_top_p = params.top_p;
      if (use_sample_indices_compact) {
        if (params.temperatures.defined()) {
          sample_temperatures =
              params.temperatures.index_select(/*dim=*/0, params.sample_idxes);
        }
        if (params.top_k.defined()) {
          sample_top_k =
              params.top_k.index_select(/*dim=*/0, params.sample_idxes);
        }
        if (params.top_p.defined()) {
          sample_top_p =
              params.top_p.index_select(/*dim=*/0, params.sample_idxes);
        }
      } else if (sample_temperatures.defined() || sample_top_k.defined() ||
                 sample_top_p.defined()) {
        compact_logits = compact_logits.clone();
      }

      TopKSampleWindow topk_window;
      apply_top_k_top_p(compact_logits,
                        sample_temperatures,
                        sample_top_k,
                        sample_top_p,
                        &topk_window);
      if (topk_window.values.defined() && params.all_random_sample) {
        auto window_probs = torch::softmax(
            topk_window.values, /*dim=*/-1, /*dtype=*/torch::kFloat32);
        auto picks = random_sample(window_probs);
        auto compact_picks =
            topk_window.indices.gather(/*dim=*/-1, picks.view({-1, 1}))
                .view({-1});
        auto selected_probs =
            window_probs.gather(/*dim=*/-1, picks.view({-1, 1}));
        auto compact_probs =
            torch::zeros({compact_logits.size(0), compact_logits.size(1)},
                         window_probs.options());
        compact_probs.scatter_(
            /*dim=*/-1, /*index=*/topk_window.indices, /*src=*/window_probs);
        output.next_tokens = compact_column_ids.index_select(
            /*dim=*/0, compact_picks.to(torch::kLong));
        if (params.return_probs) {
          output.probs =
              torch::cat({selected_probs, compact_probs}, /*dim=*/-1);
        }
        return output;
      }

      CHECK(params.do_sample.defined()) << "params.do_sample must be defined";
      CHECK_EQ(compact_logits.size(0), params.do_sample.size(0));
      auto compact_probs = torch::softmax(
          compact_logits, /*dim=*/-1, /*dtype=*/torch::kFloat32);
      torch::Tensor compact_picks;
      if (params.all_random_sample) {
        compact_picks = random_sample(compact_probs);
      } else if (params.all_greedy_sample) {
        compact_picks = compact_probs.argmax(/*dim=*/-1);
      } else {
        auto rnd = random_sample(compact_probs);
        auto grd = compact_probs.argmax(/*dim=*/-1);
        compact_picks = torch::where(params.do_sample, rnd, grd);
      }
      auto compact_picks_long = compact_picks.to(torch::kLong);
      output.next_tokens =
          compact_column_ids.index_select(/*dim=*/0, compact_picks_long);
      if (params.return_probs) {
        auto selected_probs = compact_probs.gather(
            /*dim=*/-1, compact_picks_long.view({-1, 1}));
        output.probs = torch::cat({selected_probs, compact_probs}, /*dim=*/-1);
      }
      return output;
    }
  }
#endif
  torch::Tensor sample_logits =
      apply_logits_processors(logits, params, filter_mask);

  torch::Tensor sample_temperatures = params.temperatures;
  torch::Tensor sample_top_k = params.top_k;
  torch::Tensor sample_top_p = params.top_p;
  const bool use_sample_indices =
      params.selected_token_idxes.numel() != params.sample_idxes.numel();
  if (use_sample_indices) {
    if (params.temperatures.defined()) {
      sample_temperatures =
          params.temperatures.index_select(/*dim=*/0, params.sample_idxes);
    }
    if (params.top_k.defined()) {
      sample_top_k = params.top_k.index_select(/*dim=*/0, params.sample_idxes);
    }
    if (params.top_p.defined()) {
      sample_top_p = params.top_p.index_select(/*dim=*/0, params.sample_idxes);
    }
  }

  if (params.all_greedy_sample && !params.logprobs && !params.return_probs &&
      !filter_mask.defined()) {
    output.next_tokens = greedy_sample(sample_logits).to(torch::kLong);
    return output;
  }

  if (params.all_greedy_sample && !params.logprobs && params.return_probs &&
      !use_sample_indices && !filter_mask.defined()) {
    torch::Tensor sample_indices =
        greedy_sample(sample_logits).to(torch::kLong);
    torch::Tensor selected_logits =
        sample_logits.gather(/*dim=*/-1, sample_indices.view({-1, 1}))
            .to(torch::kFloat32);
    torch::Tensor log_probs =
        selected_logits - torch::logsumexp(sample_logits,
                                           /*dim=*/-1,
                                           /*keepdim=*/true);
    output.next_tokens = sample_indices;
    output.probs = log_probs.exp().view({-1}).to(logits.dtype());
    return output;
  }

  static const bool fast_sampling_musa = []() {
    const char* env = std::getenv("XLLM_MUSA_FAST_SAMPLING");
    return env == nullptr || env[0] != '0';
  }();
  // apply temperatures, top-k and top-p
  TopKSampleWindow topk_window;
  topk_window.skip_logits_scatter =
      !params.logprobs && !params.return_probs && !use_sample_indices &&
      !filter_mask.defined() && !params.filter_mask.defined() &&
      (params.all_random_sample || fast_sampling_musa);
  apply_top_k_top_p(sample_logits,
                    sample_temperatures,
                    sample_top_k,
                    sample_top_p,
                    &topk_window);
  if (use_sample_indices) {
    logits.index_copy_(/*dim=*/0, params.sample_idxes, sample_logits);
  }

  // top_k<=64: sample inside the window. Full-vocab softmax and cumsum only
  // renormalize k finite logits. Skip dense fill_/scatter_ when caller uses
  // sparse topk_values/topk_indices and does not need return_probs.
  if (topk_window.values.defined() && !params.logprobs &&
      (params.all_random_sample || fast_sampling_musa)) {
    auto window_probs =
        topk_window.probs.defined()
            ? topk_window.probs
            : torch::softmax(
                  topk_window.values, /*dim=*/-1, /*dtype=*/torch::kFloat32);
    torch::Tensor next_tokens;
    if (params.all_random_sample) {
      auto picks = random_sample(window_probs);
      next_tokens =
          topk_window.indices.gather(/*dim=*/-1, picks.view({-1, 1})).view({-1});
    } else if (params.all_greedy_sample) {
      auto picks = topk_window.values.argmax(/*dim=*/-1, /*keepdim=*/true);
      next_tokens = topk_window.indices.gather(/*dim=*/-1, picks).view({-1});
    } else {
      auto r_picks = random_sample(window_probs);
      auto g_picks = topk_window.values.argmax(/*dim=*/-1);
      auto r_tok =
          topk_window.indices.gather(/*dim=*/-1, r_picks.view({-1, 1}))
              .view({-1});
      auto g_tok =
          topk_window.indices.gather(/*dim=*/-1, g_picks.view({-1, 1}))
              .view({-1});
      next_tokens = torch::where(params.do_sample, r_tok, g_tok);
    }
    if (params.return_probs) {
      auto probs = torch::zeros({sample_logits.size(0), sample_logits.size(1)},
                                torch::TensorOptions()
                                    .dtype(torch::kFloat32)
                                    .device(sample_logits.device()));
      probs.scatter_(
          /*dim=*/-1, /*index=*/topk_window.indices, /*src=*/window_probs);
      output.probs = probs;
    }
    if (fast_sampling_musa && !use_sample_indices) {
      output.topk_values = topk_window.values;
      output.topk_indices = topk_window.indices;
    }
    output.next_tokens = next_tokens.to(torch::kLong);
    return output;
  }

  CHECK(params.do_sample.defined()) << "params.do_sample must be defined";
  CHECK_EQ(params.do_sample.dim(), 1)
      << "params.do_sample must be 1D [num_seqs], got "
      << params.do_sample.sizes();
  // same batch size
  CHECK_EQ(sample_logits.size(0), params.do_sample.size(0));

  auto probs =
      torch::softmax(sample_logits, /*dim=*/-1, /*dtype=*/torch::kFloat32);
  torch::Tensor samples;
  if (params.all_random_sample) {
    samples = random_sample(probs);
  } else if (params.all_greedy_sample) {
    samples = greedy_sample(probs);
  } else {
    // mixed sample, sample both then choose based on do_sample
    auto random = random_sample(probs);
    auto greedy = greedy_sample(probs);
    samples = torch::where(params.do_sample, random, greedy);
  }
  auto sample_indices = samples.to(torch::kLong);
  // Softmax is already FP32, which random_sample and MTP rejection both read.
  // Casting the full vocabulary back to the logit dtype only adds a CastOp.
  output.probs = probs;
  output.next_tokens = sample_indices;

  if (params.logprobs) {
    if (::xllm::ModelConfig::get_instance().enable_qwen3_reranker()) {
      int32_t false_id = 2152;  // "no"
      int32_t true_id = 9693;   // "yes"
      auto indices =
          torch::tensor({false_id, true_id}, torch::kLong).to(samples.device());
      sample_logits = sample_logits.index_select(/*dim=*/1, indices);
      auto logprobs = torch::log_softmax(
          sample_logits, /*dim=*/1, /*dtype=*/torch::kFloat32);
      logprobs = logprobs.index({torch::indexing::Slice(), 1});
      output.logprobs = logprobs.view({-1}).exp();
      return output;
    }
    // log_softmax is equivalent to log(softmax) but more numerically stable
    const auto logprobs = torch::log_softmax(
        sample_logits, /*dim=*/-1, /*dtype=*/torch::kFloat32);
    // select the logprobs for each sequence
    auto selected_logprobs =
        logprobs.gather(/*dim=*/-1, sample_indices.view({-1, 1}));
    output.logprobs = selected_logprobs.view({-1});

    if (params.max_top_logprobs > 0) {
      // max_top_logprobs is the batch-wide max, so one request asking for more
      // than the vocabulary would make topk throw and fail every request in the
      // batch. The factories reject such requests up front
      // (RequestSamplingParam::top_logprobs_vocab_error); clamp here as the
      // last line of defense so the sampler can never be the failure point.
      // Every consumer sizes by the returned row width, so a shorter row is
      // safe.
      const int64_t k =
          std::min<int64_t>(params.max_top_logprobs, logprobs.size(-1));
      auto [values, indices] = logprobs.topk(k, /*dim=*/-1);
      output.top_logprobs = values;
      output.top_tokens = indices;
    }
  }

  return output;
}

torch::Tensor Sampler::greedy_sample(const torch::Tensor& probs) {
#if defined(USE_MUSA)
  const torch::Tensor column_ids =
      xllm::kernel::musa::lookup_compact_vocab_column_ids(probs);
  if (xllm::kernel::musa::row_argmax_supported(probs)) {
    return xllm::kernel::musa::row_argmax(probs, column_ids);
  }
  if (column_ids.defined()) {
    return column_ids.index_select(/*dim=*/0, probs.argmax(/*dim=*/-1));
  }
#endif
  return probs.argmax(/*dim=*/-1);
}

torch::Tensor Sampler::random_sample(const torch::Tensor& probs) {
#if defined(USE_MUSA)
  return xllm::kernel::musa::random_sample(probs);
#elif defined(USE_MLU) || defined(USE_CUDA) || defined(USE_DCU)
  xllm::kernel::RandomSampleParams params;
  params.logits = probs;
  return xllm::kernel::random_sample(params);
#endif
  if (probs.dim() == 3) {
    auto batch_size = probs.size(0);
    auto seq_len = probs.size(1);
    auto vocab_size = probs.size(2);
    auto flat_probs = probs.reshape({-1, vocab_size});
    auto sampled =
        flat_probs.multinomial(/*num_samples=*/1, /*replacement=*/false);
    return sampled.reshape({batch_size, seq_len});
  } else {
    return probs.multinomial(/*num_samples=*/1, /*replacement=*/false)
        .flatten();
  }
}

}  // namespace xllm
