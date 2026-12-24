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

#include "framework/sampling/logits_utils.h"
#if defined(USE_MUSA)
#include "core/kernels/musa/musa_ops_api.h"
#endif

#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>

namespace xllm {

namespace {
std::mutex& top_k_hint_mutex() {
  static std::mutex mu;
  return mu;
}
struct TopKHintEntry {
  const void* storage = nullptr;
  int64_t max_k = -1;
};
TopKHintEntry g_top_k_hints[256];
size_t g_top_k_hint_cursor = 0;
}  // namespace

void register_top_k_max_hint(const torch::Tensor& t, int64_t max_k) {
  if (!t.defined()) return;
  const void* key = t.data_ptr();
  std::lock_guard<std::mutex> lk(top_k_hint_mutex());
  for (auto& e : g_top_k_hints) {
    if (e.storage == key) {
      e.max_k = max_k;
      return;
    }
  }
  g_top_k_hints[g_top_k_hint_cursor & 255] = {key, max_k};
  ++g_top_k_hint_cursor;
}

int64_t lookup_top_k_max_hint(const torch::Tensor& t) {
  if (!t.defined()) return -1;
  const void* key = t.data_ptr();
  std::lock_guard<std::mutex> lk(top_k_hint_mutex());
  for (const auto& e : g_top_k_hints) {
    if (e.storage == key) {
      return e.max_k;
    }
  }
  return -1;
}

void apply_frequency_presence_penalties(
    torch::Tensor& logits,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& frequency_penalties,
    const torch::Tensor& presence_penalties) {
  auto score = logits.gather(/*dim=*/1, /*index=*/unique_token_ids);
  score.sub_(unique_token_counts * frequency_penalties.unsqueeze(1));
  score.sub_((unique_token_counts > 0) * presence_penalties.unsqueeze(1));

  logits.scatter_(/*dim=*/1,
                  /*index=*/unique_token_ids,
                  /*core=*/score.to(logits.scalar_type()));
}

void apply_repetition_penalties(torch::Tensor& logits,
                                const torch::Tensor& unique_token_ids,
                                const torch::Tensor& penalties) {
  auto unsqueezed_penalties = penalties.unsqueeze(1);
  auto score = logits.gather(/*dim=*/1, /*index=*/unique_token_ids);
  logits.scatter_(
      /*dim=*/1,
      /*index=*/unique_token_ids,
      /*core=*/
      torch::where(
          score < 0, score * unsqueezed_penalties, score / unsqueezed_penalties)
          .to(logits.scalar_type()));
}

void apply_temperatures(torch::Tensor& logits,
                        const torch::Tensor& temperatures) {
  auto unsqueezed_temperatures = temperatures.unsqueeze(1);
  // Cache device-side scalar to avoid synchronous H2D copy that forces
  // aclrtSynchronizeStream per forward.
  static thread_local torch::Tensor one_scalar;
  const torch::Device& target_device = unsqueezed_temperatures.device();
  if (!one_scalar.defined() || one_scalar.device() != target_device) {
    one_scalar =
        torch::full({}, 1.0, torch::TensorOptions().device(target_device));
  }
  unsqueezed_temperatures = torch::where(
      unsqueezed_temperatures == 0, one_scalar, unsqueezed_temperatures);

  logits.div_(unsqueezed_temperatures);
}

void apply_top_k_top_p_torch_impl(torch::Tensor& logits,
                                  const torch::Tensor& top_k,
                                  const torch::Tensor& top_p) {
  const int64_t vocab = logits.size(-1);
  const float inf = -std::numeric_limits<float>::infinity();

  auto [sorted, idx] = logits.sort(-1, /*descending=*/true);

  // top-k
  auto k = top_k.unsqueeze(-1).clamp(1, vocab).to(torch::kLong);
  auto k_mask = torch::arange(vocab, logits.device()).expand_as(sorted) >= k;
  sorted.masked_fill_(k_mask, inf);

  // top-p
  auto p = top_p.unsqueeze(-1);
  auto probs = sorted.softmax(-1);
  auto cum = probs.cumsum(-1);
  auto p_mask = cum > p;
  // at least one
  p_mask.index_put_({torch::indexing::Ellipsis, 0}, false);
  sorted.masked_fill_(p_mask, inf);

  logits.scatter_(-1, idx, sorted.to(logits.scalar_type()));
}

void apply_top_k_top_p(torch::Tensor& logits,
                       const torch::Tensor& temperatures,
                       const torch::Tensor& top_k,
                       const torch::Tensor& top_p,
                       TopKSampleWindow* sample_window) {
  static const bool fast_sampling_musa = []() {
    const char* env = std::getenv("XLLM_MUSA_FAST_SAMPLING");
    return env == nullptr || env[0] != '0';
  }();
  bool defer_temperatures = false;
#if defined(USE_MUSA)
  if (fast_sampling_musa && temperatures.defined() && top_k.defined() &&
      logits.scalar_type() == torch::kBFloat16) {
    const int64_t hint = lookup_top_k_max_hint(top_k);
    if (hint >= 1 && hint <= 64) {
      defer_temperatures = true;
    }
  }
#endif
  // apply temperatures (deferred to the top-k window when T >= 0 preserves order)
  if (temperatures.defined() && !defer_temperatures) {
    apply_temperatures(logits, temperatures);
  }
  if (!top_k.defined() && !top_p.defined()) {
    return;
  }

#if defined(USE_MLU)
  if (top_k.defined() || top_p.defined()) {
    xllm::kernel::TopKPParams params;
    params.logits = logits;
    params.top_k = top_k;
    params.top_p = top_p;
    logits = xllm::kernel::apply_top_k_top_p(params);
    return;
  }
#endif

#if defined(USE_MUSA)
  // MUSA: when both top_k and top_p are set, the NPU/MLU-only branch below
  // would otherwise no-op and leave logits unfiltered. MTP rejection sampling
  // reuses these logits; unfiltered full-vocab probs crush acceptance (~16%).
  // Port of feihu-1016-dev USE_MUSA path (topk window + mask + scatter).
  if (top_k.defined() || top_p.defined()) {
    const int64_t vocab = logits.size(-1);
    const float ninf = -std::numeric_limits<float>::infinity();
    int64_t k;
    if (top_k.defined()) {
      int64_t hint = lookup_top_k_max_hint(top_k);
      if (hint >= 0) {
        k = hint;
      } else {
        // Fallback: one host sync to size the topk window.
        k = top_k.max().item<int64_t>();
      }
      if (k <= 0) {
        k = std::min<int64_t>(vocab, 1000);
      }
    } else {
      k = std::min<int64_t>(vocab, 1000);
    }
    k = std::clamp(k, static_cast<int64_t>(1), vocab);

    torch::Tensor sorted;
    torch::Tensor idx;
    std::tie(sorted, idx) = xllm::kernel::musa::bf16_top_k_musa(logits, k);
    if (!sorted.defined()) {
      std::tie(sorted, idx) =
          logits.topk(k, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
    }
    if (k <= 64 && fast_sampling_musa) {
      auto [fused_vals, fused_probs] =
          xllm::kernel::musa::apply_topk_temp_topp_window_musa(
              sorted,
              defer_temperatures ? temperatures : torch::Tensor(),
              top_k,
              top_p);
      if (fused_vals.defined()) {
        if (sample_window != nullptr && top_k.defined()) {
          sample_window->values = fused_vals;
          sample_window->indices = idx.to(torch::kLong);
          sample_window->probs = fused_probs;
          if (sample_window->skip_logits_scatter) {
            return;
          }
        }
        logits.fill_(ninf);
        logits.scatter_(/*dim=*/-1,
                        /*index=*/idx,
                        /*src=*/fused_vals.to(logits.scalar_type()));
        return;
      }
    }
    if (defer_temperatures) {
      auto t = temperatures.unsqueeze(1).to(torch::kFloat32);
      static thread_local torch::Tensor one_scalar_fp32;
      if (!one_scalar_fp32.defined() ||
          one_scalar_fp32.device() != t.device()) {
        one_scalar_fp32 = torch::full(
            {},
            1.0f,
            torch::TensorOptions().dtype(torch::kFloat32).device(t.device()));
      }
      t = torch::where(t == 0.0f, one_scalar_fp32, t);
      sorted = sorted.to(torch::kFloat32).div(t);
    }
    if (top_k.defined()) {
      auto k_vals = top_k.clamp(1, vocab).unsqueeze(-1).to(torch::kLong);
      static thread_local torch::Tensor cached_k_arange;
      if (!cached_k_arange.defined() ||
          cached_k_arange.device() != sorted.device() ||
          cached_k_arange.numel() < k) {
        cached_k_arange = torch::arange(
            std::max<int64_t>(k, 64),
            torch::TensorOptions().dtype(torch::kLong).device(sorted.device()));
      }
      auto k_mask = cached_k_arange.narrow(0, 0, k).expand_as(sorted) >= k_vals;
      sorted.masked_fill_(k_mask, ninf);
    }
    if (top_p.defined()) {
      auto p = top_p.unsqueeze(-1);
      auto probs = sorted.softmax(-1).to(torch::kFloat32);
      auto cum = probs.cumsum(-1);
      // Keep the token that crosses the cumulative probability threshold.
      auto p_mask = (cum - probs) > p;
      p_mask.index_put_({torch::indexing::Ellipsis, 0}, false);
      sorted.masked_fill_(p_mask, ninf);
    }
    // k=5 still softmaxes the whole vocabulary after scatter. Keep the window
    // so the sampler can draw from these k logits instead.
    if (sample_window != nullptr && top_k.defined() && k <= 64) {
      sample_window->values = sorted;
      sample_window->indices = idx.to(torch::kLong);
      if (sample_window->skip_logits_scatter) {
        return;
      }
    }
    logits.fill_(ninf);
    logits.scatter_(/*dim=*/-1,
                    /*index=*/idx,
                    /*src=*/sorted.to(logits.scalar_type()));
    return;
  }
  return;
#endif

  if (top_k.defined() && top_p.defined()) {
#if defined(USE_NPU)
    constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
    static thread_local torch::Tensor max_value_scalar;
    const torch::Device& top_k_device = top_k.device();
    if (!max_value_scalar.defined() ||
        max_value_scalar.device() != top_k_device) {
      max_value_scalar = torch::full(
          {}, kMaxInt64, torch::TensorOptions().device(top_k_device));
    }

    auto processed_top_k =
        torch::where(top_k <= 0, max_value_scalar, top_k).to(torch::kInt32);
    xllm::kernel::npu::top_k_top_p(logits, processed_top_k, top_p);
#elif defined(USE_MLU)
    apply_top_k_top_p_torch_impl(logits, top_k, top_p);
#endif
  } else {
    auto [sorted_logits, logits_idx] =
        logits.sort(/*dim=*/-1, /*descending=*/true);

    float filter_value = -std::numeric_limits<float>::infinity();

    if (top_k.defined()) {
      auto processed_top_k = top_k.unsqueeze(1);
      constexpr int64_t kMaxInt64Else = std::numeric_limits<int64_t>::max();
      static thread_local torch::Tensor max_value_scalar_else;
      const torch::Device& top_k_device = processed_top_k.device();
      if (!max_value_scalar_else.defined() ||
          max_value_scalar_else.device() != top_k_device) {
        max_value_scalar_else = torch::full(
            {}, kMaxInt64Else, torch::TensorOptions().device(top_k_device));
      }

      processed_top_k = torch::where(
          processed_top_k <= 0, max_value_scalar_else, processed_top_k);

      auto vocab_size = logits.size(-1);
      auto top_k_mask = torch::arange(vocab_size, sorted_logits.device())
                            .expand_as(sorted_logits);
      top_k_mask = top_k_mask >= processed_top_k;
      sorted_logits.masked_fill_(top_k_mask, filter_value);
    }

    if (top_p.defined()) {
      auto processed_top_p = top_p.unsqueeze(1);

      auto probs = sorted_logits.softmax(/*dim=*/-1).to(torch::kFloat32);
      auto probs_sum = probs.cumsum(/*dim=*/-1);
      auto mask = (probs_sum - probs) > processed_top_p;

      sorted_logits.masked_fill_(mask, filter_value);
    }
    logits = torch::empty_like(sorted_logits)
                 .scatter_(/*dim=*/-1,
                           /*index=*/logits_idx,
                           /*core=*/sorted_logits.to(logits.scalar_type()));
  }
}

}  // namespace xllm
