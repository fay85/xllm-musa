/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace xllm {

// Wave 7: Strictly per-request, pure-integer adaptive greedy verify width
// selector (Q=6 base -> dynamic Q=8 / Q=10 on suffix hits or high per-request
// sliding-window acceptance).
//
// Guarantees:
// 1. 100% TP8 lockstep: consumes only SHM-replicated request_ids, suffix hit
//    counts, and TP8-identical accepted tokens using exact integer arithmetic.
// 2. 100% w5q_dual deterministic: keyed strictly by unique request_id with zero
//    cross-request state; each new request starts at steps=0.
// 3. 100% lossless: only selects among pre-captured lossless Tree-2L widths
//    Q in {6, 8, 10} (K in {5, 7, 9}).
struct AdaptiveGreedyQConfig {
  bool enabled = false;
  int32_t window = 8;
  int32_t min_steps = 4;
  int32_t q10_b1_min_acc_x100 = 220;   // 3.20 tok/step (acc_draft >= 2.20)
  int32_t q10_b2_min_acc_x100 = 300;   // 4.00 tok/step (B=2 pays ~+21% step)
  int32_t q8_b24_min_acc_x100 = 260;   // 3.60 tok/step (B=2..4 pays ~+20% step)
  int32_t q10_max_b = 2;
  int32_t q8_max_b = 4;

  static AdaptiveGreedyQConfig from_env() {
    AdaptiveGreedyQConfig cfg;
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAPTIVE_GREEDY_Q");
        e != nullptr && e[0] == '1' && e[1] == '\0') {
      cfg.enabled = true;
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_WINDOW");
        e != nullptr && e[0] != '\0') {
      cfg.window = std::clamp(std::atoi(e), 1, 32);
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_MIN_STEPS");
        e != nullptr && e[0] != '\0') {
      cfg.min_steps = std::clamp(std::atoi(e), 1, 32);
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_Q10_B1_MIN_ACC_X100");
        e != nullptr && e[0] != '\0') {
      cfg.q10_b1_min_acc_x100 = std::max(0, std::atoi(e));
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_Q10_B2_MIN_ACC_X100");
        e != nullptr && e[0] != '\0') {
      cfg.q10_b2_min_acc_x100 = std::max(0, std::atoi(e));
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_Q8_B24_MIN_ACC_X100");
        e != nullptr && e[0] != '\0') {
      cfg.q8_b24_min_acc_x100 = std::max(0, std::atoi(e));
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_Q10_MAX_B");
        e != nullptr && e[0] != '\0') {
      cfg.q10_max_b = std::clamp(std::atoi(e), 0, 16);
    }
    if (const char* e = std::getenv("XLLM_DSV41_W7_ADAP_Q8_MAX_B");
        e != nullptr && e[0] != '\0') {
      cfg.q8_max_b = std::clamp(std::atoi(e), 0, 16);
    }
    return cfg;
  }
};

enum class AdaptiveQReason : int32_t {
  BASE_Q6 = 0,
  SUF_Q8 = 1,
  SUF_Q10 = 2,
  ACC_Q8 = 3,
  ACC_Q10 = 4,
};

struct AdaptiveQDecision {
  int32_t target_k = 5;
  AdaptiveQReason reason = AdaptiveQReason::BASE_Q6;
};

struct AdaptiveQStats {
  int64_t steps = 0;
  int64_t q6 = 0;
  int64_t q8 = 0;
  int64_t q10 = 0;
  int64_t suf_q8 = 0;
  int64_t suf_q10 = 0;
  int64_t acc_q8 = 0;
  int64_t acc_q10 = 0;
};

class AdaptiveGreedyQTracker {
 public:
  static constexpr size_t kMaxWindow = 32;
  static constexpr size_t kMaxTrackedReqs = 256;
  static constexpr uint64_t kStaleSteps = 16;

  explicit AdaptiveGreedyQTracker(
      const AdaptiveGreedyQConfig& cfg = AdaptiveGreedyQConfig{})
      : cfg_(cfg) {}

  void set_config(const AdaptiveGreedyQConfig& cfg) { cfg_ = cfg; }
  const AdaptiveGreedyQConfig& config() const { return cfg_; }
  const AdaptiveQStats& stats() const { return stats_; }
  size_t tracked_requests() const { return hist_.size(); }

  void reset() {
    hist_.clear();
    step_seq_ = 0;
    stats_ = AdaptiveQStats{};
  }

  AdaptiveQDecision select_k(int32_t bsz,
                             int32_t base_k_spec,
                             const std::vector<std::string>& req_ids,
                             bool have_seq_suf,
                             int32_t rows_suf_ge5,
                             int32_t rows_suf_ge7,
                             int32_t k_stride,
                             bool allow_q10,
                             bool allow_q8) {
    AdaptiveQDecision dec{base_k_spec, AdaptiveQReason::BASE_Q6};
    if (!cfg_.enabled || bsz <= 0) {
      return dec;
    }
    const int32_t max_b = std::max(cfg_.q8_max_b, cfg_.q10_max_b);
    if (bsz <= max_b) {
      // Trigger #1: Suffix hit (mirrors Wave 6D dynamic Q pattern).
      if (allow_q10 && have_seq_suf && cfg_.q10_max_b > 0 &&
          bsz <= cfg_.q10_max_b && rows_suf_ge7 >= 1 && k_stride >= 9) {
        dec = {9, AdaptiveQReason::SUF_Q10};
      } else if (allow_q8 && have_seq_suf && cfg_.q8_max_b > 0 &&
                 bsz <= cfg_.q8_max_b && rows_suf_ge5 >= 1 && k_stride >= 7) {
        dec = {7, AdaptiveQReason::SUF_Q8};
      } else if (static_cast<int32_t>(req_ids.size()) == bsz) {
        // Trigger #2: Strictly per-request sliding-window accepted draft tokens
        // (exact integer arithmetic; requires every row in batch >= min_steps).
        int64_t total_sum = 0;
        int64_t total_cnt = 0;
        int32_t ready_rows = 0;
        for (int32_t i = 0; i < bsz; ++i) {
          const std::string& rid = req_ids[static_cast<size_t>(i)];
          if (rid.empty()) break;
          auto it = hist_.find(rid);
          if (it == hist_.end()) break;
          const PerReqHist& h = it->second;
          if (h.total_steps < cfg_.min_steps || h.count <= 0) break;
          total_sum += h.sum;
          total_cnt += h.count;
          ++ready_rows;
        }
        if (ready_rows == bsz && total_cnt > 0) {
          if (bsz == 1) {
            if (allow_q10 && cfg_.q10_max_b >= 1 &&
                total_sum * 100 >=
                    static_cast<int64_t>(cfg_.q10_b1_min_acc_x100) * total_cnt) {
              dec = {9, AdaptiveQReason::ACC_Q10};
            } else if (allow_q8 && cfg_.q8_max_b >= 1 &&
                       total_sum * 100 >=
                           static_cast<int64_t>(cfg_.q8_b24_min_acc_x100) *
                               total_cnt) {
              dec = {7, AdaptiveQReason::ACC_Q8};
            }
          } else if (bsz == 2) {
            if (allow_q10 && cfg_.q10_max_b >= 2 &&
                total_sum * 100 >=
                    static_cast<int64_t>(cfg_.q10_b2_min_acc_x100) * total_cnt) {
              dec = {9, AdaptiveQReason::ACC_Q10};
            } else if (allow_q8 && cfg_.q8_max_b >= 2 &&
                       total_sum * 100 >=
                           static_cast<int64_t>(cfg_.q8_b24_min_acc_x100) *
                               total_cnt) {
              dec = {7, AdaptiveQReason::ACC_Q8};
            }
          } else {
            if (allow_q8 && cfg_.q8_max_b >= bsz &&
                total_sum * 100 >=
                    static_cast<int64_t>(cfg_.q8_b24_min_acc_x100) * total_cnt) {
              dec = {7, AdaptiveQReason::ACC_Q8};
            }
          }
        }
      }
    }
    ++stats_.steps;
    if (dec.target_k == 9) {
      ++stats_.q10;
      if (dec.reason == AdaptiveQReason::SUF_Q10) ++stats_.suf_q10;
      else if (dec.reason == AdaptiveQReason::ACC_Q10) ++stats_.acc_q10;
    } else if (dec.target_k == 7) {
      ++stats_.q8;
      if (dec.reason == AdaptiveQReason::SUF_Q8) ++stats_.suf_q8;
      else if (dec.reason == AdaptiveQReason::ACC_Q8) ++stats_.acc_q8;
    } else {
      ++stats_.q6;
    }
    return dec;
  }

  void record_accepted(const std::vector<std::string>& req_ids,
                       const int32_t* acc_drafts,
                       int32_t bsz) {
    if (!cfg_.enabled || bsz <= 0 || acc_drafts == nullptr ||
        static_cast<int32_t>(req_ids.size()) != bsz) {
      return;
    }
    ++step_seq_;
    const int32_t win = std::clamp(cfg_.window, 1, static_cast<int32_t>(kMaxWindow));
    for (int32_t i = 0; i < bsz; ++i) {
      const std::string& rid = req_ids[static_cast<size_t>(i)];
      if (rid.empty()) continue;
      const int32_t acc = std::max<int32_t>(0, acc_drafts[i]);
      PerReqHist& h = hist_[rid];
      if (h.count < win) {
        h.ring[static_cast<size_t>(h.head)] = static_cast<int16_t>(acc);
        h.sum += acc;
        ++h.count;
      } else {
        h.sum -= static_cast<int32_t>(h.ring[static_cast<size_t>(h.head)]);
        h.ring[static_cast<size_t>(h.head)] = static_cast<int16_t>(acc);
        h.sum += acc;
      }
      h.head = (h.head + 1) % win;
      ++h.total_steps;
      h.last_seen_step = step_seq_;
    }
    prune_stale();
  }

 private:
  struct PerReqHist {
    std::array<int16_t, kMaxWindow> ring{};
    int32_t sum = 0;
    int32_t count = 0;
    int32_t head = 0;
    int32_t total_steps = 0;
    uint64_t last_seen_step = 0;
  };

  void prune_stale() {
    for (auto it = hist_.begin(); it != hist_.end();) {
      if (step_seq_ > it->second.last_seen_step &&
          (step_seq_ - it->second.last_seen_step) > kStaleSteps) {
        it = hist_.erase(it);
      } else {
        ++it;
      }
    }
    while (hist_.size() > kMaxTrackedReqs) {
      auto oldest = hist_.begin();
      for (auto it = hist_.begin(); it != hist_.end(); ++it) {
        if (it->second.last_seen_step < oldest->second.last_seen_step ||
            (it->second.last_seen_step == oldest->second.last_seen_step &&
             it->first < oldest->first)) {
          oldest = it;
        }
      }
      hist_.erase(oldest);
    }
  }

  AdaptiveGreedyQConfig cfg_;
  std::unordered_map<std::string, PerReqHist> hist_;
  uint64_t step_seq_ = 0;
  AdaptiveQStats stats_;
};

}  // namespace xllm
