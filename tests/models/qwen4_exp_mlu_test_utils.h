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

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <fstream>
#include <string>

namespace xllm::mlu::model {

enum class Scenario : int8_t { FORWARD = 0, SPEC_VERIFY = 1, MTP_DRAFT = 2 };

// History-boundary runs also alternate padded batch sizes and assert replay.
void run_forked(Scenario scenario,
                int32_t tp,
                bool history_boundary = false,
                bool pd_state = false,
                bool expanded_replay = false);
void run_dp_forked(Scenario scenario, int32_t tp, bool ep);
void run_cp_forked(int32_t tp,
                   int32_t cp,
                   bool ep,
                   bool speculative = false,
                   bool frozen_baseline = false,
                   bool pd_state = false);
void run_pd_state_handoff_forked(bool graph,
                                 bool corrupt_length = false,
                                 bool speculative = false);

class CpTensorBaseline final {
 public:
  CpTensorBaseline(std::string directory, bool record, int32_t rank);
  bool check(const torch::Tensor& tensor, const std::string& label);
  bool finish();

 private:
  std::string directory_;
  bool record_ = false;
  int64_t count_ = 0;
  std::ifstream manifest_input_;
  std::ofstream manifest_output_;
};

}  // namespace xllm::mlu::model
