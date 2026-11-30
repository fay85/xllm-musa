/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <functional>

namespace xllm::runtime::musa {

// Lightweight facade for MUSA layers that need an eager break in a piecewise
// graph. CUDA/MUSA graph types stay private to the graph runtime target.
bool is_piecewise_capture_active();
// Narrow DeepSeek-V4 EP piecewise capture to the MegaMoE collective only.
// Attention, custom all-reduce, Gate and HC stay in graph segments.
bool piecewise_moe_only_enabled();
// Keep Gate/TopK in the preceding graph segment, but execute the complete MoE
// (routed + shared + combine) as one eager runner.  This permits internal
// routed/shared stream overlap without creating a graph dependency on an
// uncaptured stream.
bool piecewise_whole_moe_runner_enabled();
void end_piecewise_capture_segment();
void begin_piecewise_capture_segment();
// Capture-only fence after eager communication and before capture_begin().
// Replay intentionally does not call this helper.
void synchronize_piecewise_capture_eager_work();
void register_piecewise_eager_runner(std::function<void()>&& runner);

}  // namespace xllm::runtime::musa
