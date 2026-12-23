/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xllm-ai/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "core/common/types.h"
#include "core/util/slice.h"
#include "nlohmann/json.hpp"

namespace xllm::qwen4_tools {

// Qwen4 embeds names verbatim in its function and parameter tags. Do not
// silently drop a declaration that cannot be represented by the matcher.
inline bool valid_name(std::string_view name, bool function) {
  return !name.empty() && name.front() != ' ' && name.back() != ' ' &&
         std::none_of(name.begin(), name.end(), [function](unsigned char c) {
           return c < 0x20 || c == 0x7f || c == '<' || c == '>' ||
                  (function && c == ' ');
         });
}

// Only the declaration list is authoritative. A rendered prompt may include
// unrelated <tools> examples in user messages or previous model responses.
inline std::optional<std::string> encode_declarations(
    const std::vector<JsonTool>& tools) {
  nlohmann::ordered_json names = nlohmann::ordered_json::object();
  for (const auto& tool : tools) {
    const auto& fn = tool.function;
    if (tool.type != "function" || !valid_name(fn.name, /*function=*/true) ||
        names.contains(fn.name) || !fn.parameters.is_object()) {
      return std::nullopt;
    }
    const auto type = fn.parameters.find("type");
    if (type != fn.parameters.end() && *type != "object") {
      return std::nullopt;
    }
    auto& args = names[fn.name];
    args = nlohmann::ordered_json::array();
    const auto props = fn.parameters.find("properties");
    if (props == fn.parameters.end()) {
      continue;
    }
    if (!props->is_object()) {
      return std::nullopt;
    }
    for (auto it = props->begin(); it != props->end(); ++it) {
      if (!valid_name(it.key(), /*function=*/false)) {
        return std::nullopt;
      }
      args.push_back(it.key());
    }
  }
  return names.empty() ? std::string() : names.dump();
}

// Validate once at PD admission, before the declaration reaches any worker.
// Empty rows are represented by the absence of the wire field.
inline bool valid_declarations(const std::string& encoded) {
  const auto names = nlohmann::ordered_json::parse(
      encoded, nullptr, /*allow_exceptions=*/false);
  if (!names.is_object() || names.empty()) {
    return false;
  }
  for (auto it = names.begin(); it != names.end(); ++it) {
    if (!valid_name(it.key(), /*function=*/true) || !it->is_array()) {
      return false;
    }
    std::unordered_set<std::string_view> seen;
    seen.reserve(it->size());
    for (const auto& arg : *it) {
      if (!arg.is_string()) {
        return false;
      }
      const auto& name = arg.get_ref<const std::string&>();
      if (!valid_name(name, /*function=*/false) || !seen.emplace(name).second) {
        return false;
      }
    }
  }
  return true;
}

// Omit the entire descriptor for plain batches. For mixed batches retain
// empty rows so worker indices still match the sequence order.
inline bool has_tool_rows(const std::vector<std::string>& rows) {
  return std::any_of(rows.begin(), rows.end(), [](const std::string& names) {
    return !names.empty();
  });
}

// Qwen4 emits these markers as individual tokens. A pending overlap row is
// negative until the previous step publishes its accepted tokens. Never
// replay that placeholder, or any tool-like text from the prompt, into a
// worker's constraint state.
inline std::vector<int32_t> open_tool_suffix(Slice<int32_t> ids,
                                             size_t committed) {
  constexpr int32_t kToolOpen = 248058;
  constexpr int32_t kToolClose = 248059;
  CHECK_LE(committed, ids.size());
  for (size_t i = committed; i > 0; --i) {
    const int32_t token = ids[i - 1];
    if (token == kToolClose || token < 0) {
      break;
    }
    if (token == kToolOpen) {
      return std::vector<int32_t>(ids.data() + i - 1, ids.data() + committed);
    }
  }
  return {};
}

}  // namespace xllm::qwen4_tools
