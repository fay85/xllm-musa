/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "core/framework/parallel_state/parallel_args.h"

namespace xllm::layer {

struct DeepseekV41DpStepContext {
  const ParallelArgs* parallel_args = nullptr;
  const std::vector<int32_t>* dp_token_nums = nullptr;
  bool uniform_rows = false;
};

class DeepseekV41DpStepGuard final {
 public:
  explicit DeepseekV41DpStepGuard(DeepseekV41DpStepContext context)
      : context_(context), previous_(slot()) {
    slot() = &context_;
  }

  ~DeepseekV41DpStepGuard() { slot() = previous_; }

  DeepseekV41DpStepGuard(const DeepseekV41DpStepGuard&) = delete;
  DeepseekV41DpStepGuard& operator=(const DeepseekV41DpStepGuard&) = delete;

  static const DeepseekV41DpStepContext* current() { return slot(); }

 private:
  static const DeepseekV41DpStepContext*& slot() {
    thread_local const DeepseekV41DpStepContext* active = nullptr;
    return active;
  }

  DeepseekV41DpStepContext context_;
  const DeepseekV41DpStepContext* previous_;
};

}  // namespace xllm::layer
