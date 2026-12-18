/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>
#include <string_view>

namespace xllm {

inline bool musa_graph_tp_bf16_two_shot_shape(std::string_view group,
                                              int32_t world_size,
                                              bool is_bf16,
                                              int64_t rows,
                                              int64_t width) {
  return group == "tp_group" && world_size == 8 && is_bf16 && width == 4096 &&
         rows >= 56 && rows <= 112 && rows % 7 == 0;
}

template <typename Setter, typename Operation>
inline void musa_with_tp_two_shot(bool enabled,
                                  Setter set_algorithm,
                                  Operation operation) {
  if (!enabled) {
    operation();
    return;
  }
  set_algorithm(int64_t{2});
  try {
    operation();
  } catch (...) {
    set_algorithm(int64_t{1});
    throw;
  }
  set_algorithm(int64_t{1});
}

}  // namespace xllm
