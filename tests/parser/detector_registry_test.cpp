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

#include "parser/detector_registry.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

namespace xllm {
namespace {

TEST(DetectorRegistryTest, ThinkEndTokenMatchesDetectorConstruction) {
  auto& registry = DetectorRegistry::get_instance();
  // The read-only marker must agree with a constructed detector for every
  // registered parser: grammar composition reads the registry directly, so a
  // mismatch would silently wrap the wrong thinking boundary.
  for (const std::string& parser : {"qwen3",
                                    "qwen35",
                                    "deepseek-r1",
                                    "glm45",
                                    "kimi",
                                    "kimi_k3",
                                    "step3"}) {
    SCOPED_TRACE(parser);
    const std::string* marker = registry.think_end_token(parser);
    ASSERT_NE(marker, nullptr);
    std::unique_ptr<ReasoningDetector> detector =
        registry.get_detector(parser,
                              /*stream_reasoning=*/false,
                              /*force_reasoning=*/false);
    ASSERT_NE(detector, nullptr);
    EXPECT_EQ(*marker, detector->think_end_token());
  }
}

TEST(DetectorRegistryTest, ThinkEndTokenUnknownParserIsNullptr) {
  const std::string* marker =
      DetectorRegistry::get_instance().think_end_token("no-such-parser");
  EXPECT_EQ(marker, nullptr);
}

}  // namespace
}  // namespace xllm
