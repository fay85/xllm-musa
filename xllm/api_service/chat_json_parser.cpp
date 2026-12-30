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

#include "api_service/chat_json_parser.h"

#include <glog/logging.h>

#include <cstdint>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <string_view>
#include <vector>

#include "core/framework/chat_template/tool_call_arguments.h"

namespace xllm {
namespace {

Status normalize_reasoning_effort(nlohmann::json* json, bool* modified) {
  const auto kwargs = json->find("chat_template_kwargs");
  if (kwargs != json->end() && !kwargs->is_null() && !kwargs->is_object()) {
    return Status::invalid_parameter(
        "chat_template_kwargs must be an object or null.",
        "chat_template_kwargs");
  }
  const auto effort = json->find("reasoning_effort");
  if (effort == json->end() || !effort->is_string()) {
    return Status();
  }
  // An explicit string in the template context takes precedence.
  if (kwargs != json->end() && kwargs->contains("reasoning_effort") &&
      kwargs->at("reasoning_effort").is_string()) {
    return Status();
  }
  (*json)["chat_template_kwargs"]["reasoning_effort"] = *effort;
  *modified = true;
  return Status();
}

Status normalize_tool_choice(nlohmann::json* json, bool* modified) {
  Status arguments_status = validate_wire_tool_call_arguments(*json);
  if (!arguments_status.ok()) {
    return arguments_status;
  }
  if (!json->contains("tool_choice")) {
    return Status();
  }

  nlohmann::json& tool_choice = (*json)["tool_choice"];
  if (tool_choice.is_string()) {
    return Status();
  }
  if (!tool_choice.is_object()) {
    return Status::invalid_parameter(
        "tool_choice must be a string or an object.", "tool_choice");
  }

  if (!tool_choice.contains("type") || !tool_choice["type"].is_string()) {
    return Status::invalid_parameter(
        "Object tool_choice must contain a string 'type' field.",
        "tool_choice.type");
  }

  const std::string type = tool_choice["type"].get<std::string>();
  if (type != "function") {
    return Status::invalid_parameter(
        "Unsupported object tool_choice type: " + type, "tool_choice.type");
  }

  if (!tool_choice.contains("function") ||
      !tool_choice["function"].is_object()) {
    return Status::invalid_parameter(
        "Function tool_choice must contain a function object.",
        "tool_choice.function");
  }

  const nlohmann::json& function = tool_choice["function"];
  if (!function.contains("name") || !function["name"].is_string() ||
      function["name"].get_ref<const std::string&>().empty()) {
    return Status::invalid_parameter(
        "Function tool_choice must contain a non-empty function.name string.",
        "tool_choice.function.name");
  }

  nlohmann::json normalized_tool_choice = {
      {"type", "function"},
      {"function", {{"name", function["name"].get<std::string>()}}}};
  tool_choice = normalized_tool_choice.dump();
  *modified = true;
  return Status();
}

}  // namespace

namespace {

void skip_ascii_whitespace(std::string_view s, size_t& pos) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' ||
                            s[pos] == '\n')) {
    ++pos;
  }
}

int hex_value(unsigned char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool scan_json_string(std::string_view s,
                      size_t& pos,
                      bool* has_escape = nullptr) {
  if (pos >= s.size() || s[pos] != '"') {
    return false;
  }
  ++pos;
  while (pos < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c >= 0x20 && c < 0x80 && c != '"' && c != '\\') {
      ++pos;
      continue;
    }
    if (c == '"') {
      ++pos;
      return true;
    }
    if (c < 0x20) {
      return false;
    }
    if (c == '\\') {
      if (has_escape != nullptr) {
        *has_escape = true;
      }
      if (pos + 1 >= s.size()) {
        return false;
      }
      const char esc = s[pos + 1];
      switch (esc) {
        case '"':
        case '\\':
        case '/':
        case 'b':
        case 'f':
        case 'n':
        case 'r':
        case 't':
          pos += 2;
          continue;
        case 'u': {
          if (pos + 5 >= s.size()) {
            return false;
          }
          uint16_t code = 0;
          for (size_t i = 0; i < 4; ++i) {
            const int hv =
                hex_value(static_cast<unsigned char>(s[pos + 2 + i]));
            if (hv < 0) {
              return false;
            }
            code = static_cast<uint16_t>((code << 4) | hv);
          }
          // Defer UTF-16 surrogate pairs to nlohmann::json for full validation.
          if (code >= 0xD800 && code <= 0xDFFF) {
            return false;
          }
          pos += 6;
          continue;
        }
        default:
          return false;
      }
    }
    // Validate UTF-8 multi-byte sequences so malformed UTF-8 falls back cleanly.
    if (c >= 0xC2 && c <= 0xDF) {
      if (pos + 1 >= s.size() ||
          (static_cast<unsigned char>(s[pos + 1]) & 0xC0) != 0x80) {
        return false;
      }
      pos += 2;
      continue;
    }
    if (c >= 0xE0 && c <= 0xEF) {
      if (pos + 2 >= s.size()) {
        return false;
      }
      const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
      if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) {
        return false;
      }
      if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) {
        return false;
      }
      pos += 3;
      continue;
    }
    if (c >= 0xF0 && c <= 0xF4) {
      if (pos + 3 >= s.size()) {
        return false;
      }
      const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
      if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) {
        return false;
      }
      if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) {
        return false;
      }
      pos += 4;
      continue;
    }
    return false;
  }
  return false;
}

bool scan_json_number(std::string_view s, size_t& pos) {
  if (pos < s.size() && s[pos] == '-') {
    ++pos;
  }
  if (pos >= s.size()) {
    return false;
  }
  if (s[pos] == '0') {
    ++pos;
  } else if (s[pos] >= '1' && s[pos] <= '9') {
    ++pos;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
      ++pos;
    }
  } else {
    return false;
  }
  if (pos < s.size() && s[pos] == '.') {
    ++pos;
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
      return false;
    }
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
      ++pos;
    }
  }
  if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
    ++pos;
    if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
      ++pos;
    }
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
      return false;
    }
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
      ++pos;
    }
  }
  return true;
}

bool skip_json_value(std::string_view s, size_t& pos, int depth) {
  if (depth > 64) {
    return false;
  }
  skip_ascii_whitespace(s, pos);
  if (pos >= s.size()) {
    return false;
  }
  const char c = s[pos];
  if (c == '"') {
    return scan_json_string(s, pos);
  }
  if (c == '{') {
    ++pos;
    skip_ascii_whitespace(s, pos);
    if (pos < s.size() && s[pos] == '}') {
      ++pos;
      return true;
    }
    while (true) {
      skip_ascii_whitespace(s, pos);
      if (!scan_json_string(s, pos)) {
        return false;
      }
      skip_ascii_whitespace(s, pos);
      if (pos >= s.size() || s[pos] != ':') {
        return false;
      }
      ++pos;
      if (!skip_json_value(s, pos, depth + 1)) {
        return false;
      }
      skip_ascii_whitespace(s, pos);
      if (pos >= s.size()) {
        return false;
      }
      if (s[pos] == ',') {
        ++pos;
        continue;
      }
      if (s[pos] == '}') {
        ++pos;
        return true;
      }
      return false;
    }
  }
  if (c == '[') {
    ++pos;
    skip_ascii_whitespace(s, pos);
    if (pos < s.size() && s[pos] == ']') {
      ++pos;
      return true;
    }
    while (true) {
      if (!skip_json_value(s, pos, depth + 1)) {
        return false;
      }
      skip_ascii_whitespace(s, pos);
      if (pos >= s.size()) {
        return false;
      }
      if (s[pos] == ',') {
        ++pos;
        continue;
      }
      if (s[pos] == ']') {
        ++pos;
        return true;
      }
      return false;
    }
  }
  if (c == 't') {
    if (s.compare(pos, 4, "true") == 0) {
      pos += 4;
      return true;
    }
    return false;
  }
  if (c == 'f') {
    if (s.compare(pos, 5, "false") == 0) {
      pos += 5;
      return true;
    }
    return false;
  }
  if (c == 'n') {
    if (s.compare(pos, 4, "null") == 0) {
      pos += 4;
      return true;
    }
    return false;
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    return scan_json_number(s, pos);
  }
  return false;
}

bool validate_fast_tool_calls_slice(std::string_view slice) {
  auto tc_json = nlohmann::json::parse(
      slice.data(), slice.data() + slice.size(), nullptr, false);
  if (tc_json.is_discarded()) {
    return false;
  }
  if (!tc_json.is_array()) {
    return true;
  }
  for (const auto& call : tc_json) {
    if (!call.is_object() || !call.contains("function") ||
        !call["function"].is_object() ||
        !call["function"].contains("arguments") ||
        !call["function"]["arguments"].is_string() ||
        !parse_tool_call_arguments(
             call["function"]["arguments"].get_ref<const std::string&>())
             .is_object()) {
      return false;
    }
  }
  return true;
}

enum class FastVlmPreprocessResult : uint8_t {
  kUnmodified = 0,
  kRewritten = 1,
  kFallback = 2,
};

// Single-pass zero-DOM scanner/rewriter for OpenAI VLM chat JSON.
// Rewrites string message "content" fields to [{"type":"text","text":...}]
// while copying multimodal content arrays (e.g. large base64 images) verbatim,
// validating small "tool_calls" slices inline without DOM-parsing image payloads,
// and falling back to nlohmann::json on escaped keys, object tool_choice,
// reasoning_effort forwarding, invalid tool_calls, or any edge-case syntax.
FastVlmPreprocessResult try_fast_vlm_preprocess(std::string_view s,
                                                bool forward_effort,
                                                std::string* out) {
  size_t pos = 0;
  skip_ascii_whitespace(s, pos);
  if (pos >= s.size() || s[pos] != '{') {
    return FastVlmPreprocessResult::kFallback;
  }
  ++pos;
  skip_ascii_whitespace(s, pos);

  std::vector<std::pair<size_t, size_t>> content_string_spans;
  bool seen_messages = false;
  bool seen_tool_choice = false;

  if (pos < s.size() && s[pos] == '}') {
    ++pos;
  } else {
    while (true) {
      skip_ascii_whitespace(s, pos);
      const size_t key_start = pos;
      bool key_has_escape = false;
      if (!scan_json_string(s, pos, &key_has_escape) || key_has_escape) {
        return FastVlmPreprocessResult::kFallback;
      }
      const std::string_view key =
          s.substr(key_start + 1, pos - key_start - 2);
      skip_ascii_whitespace(s, pos);
      if (pos >= s.size() || s[pos] != ':') {
        return FastVlmPreprocessResult::kFallback;
      }
      ++pos;
      skip_ascii_whitespace(s, pos);

      if (forward_effort && key == "reasoning_effort") {
        return FastVlmPreprocessResult::kFallback;
      }

      if (key == "tool_choice") {
        if (seen_tool_choice || pos >= s.size() || s[pos] != '"') {
          return FastVlmPreprocessResult::kFallback;
        }
        seen_tool_choice = true;
        if (!scan_json_string(s, pos)) {
          return FastVlmPreprocessResult::kFallback;
        }
      } else if (key == "messages") {
        if (seen_messages) {
          return FastVlmPreprocessResult::kFallback;
        }
        seen_messages = true;
        if (pos < s.size() && s[pos] == '[') {
          ++pos;
          skip_ascii_whitespace(s, pos);
          if (pos < s.size() && s[pos] == ']') {
            ++pos;
          } else {
            while (true) {
              skip_ascii_whitespace(s, pos);
              if (pos >= s.size() || s[pos] != '{') {
                return FastVlmPreprocessResult::kFallback;
              }
              ++pos;
              skip_ascii_whitespace(s, pos);
              bool seen_content = false;
              bool seen_tool_calls = false;
              if (pos < s.size() && s[pos] == '}') {
                ++pos;
              } else {
                while (true) {
                  skip_ascii_whitespace(s, pos);
                  const size_t mkey_start = pos;
                  bool mkey_has_escape = false;
                  if (!scan_json_string(s, pos, &mkey_has_escape) ||
                      mkey_has_escape) {
                    return FastVlmPreprocessResult::kFallback;
                  }
                  const std::string_view mkey =
                      s.substr(mkey_start + 1, pos - mkey_start - 2);
                  skip_ascii_whitespace(s, pos);
                  if (pos >= s.size() || s[pos] != ':') {
                    return FastVlmPreprocessResult::kFallback;
                  }
                  ++pos;
                  skip_ascii_whitespace(s, pos);
                  if (mkey == "tool_calls") {
                    if (seen_tool_calls) {
                      return FastVlmPreprocessResult::kFallback;
                    }
                    seen_tool_calls = true;
                    const size_t tc_start = pos;
                    if (!skip_json_value(s, pos, 3) ||
                        !validate_fast_tool_calls_slice(
                            s.substr(tc_start, pos - tc_start))) {
                      return FastVlmPreprocessResult::kFallback;
                    }
                  } else if (mkey == "content") {
                    if (seen_content) {
                      return FastVlmPreprocessResult::kFallback;
                    }
                    seen_content = true;
                    if (pos < s.size() && s[pos] == '"') {
                      const size_t val_start = pos;
                      if (!scan_json_string(s, pos)) {
                        return FastVlmPreprocessResult::kFallback;
                      }
                      content_string_spans.emplace_back(val_start, pos);
                    } else if (!skip_json_value(s, pos, 3)) {
                      return FastVlmPreprocessResult::kFallback;
                    }
                  } else if (!skip_json_value(s, pos, 3)) {
                    return FastVlmPreprocessResult::kFallback;
                  }
                  skip_ascii_whitespace(s, pos);
                  if (pos >= s.size()) {
                    return FastVlmPreprocessResult::kFallback;
                  }
                  if (s[pos] == ',') {
                    ++pos;
                    continue;
                  }
                  if (s[pos] == '}') {
                    ++pos;
                    break;
                  }
                  return FastVlmPreprocessResult::kFallback;
                }
              }
              skip_ascii_whitespace(s, pos);
              if (pos >= s.size()) {
                return FastVlmPreprocessResult::kFallback;
              }
              if (s[pos] == ',') {
                ++pos;
                continue;
              }
              if (s[pos] == ']') {
                ++pos;
                break;
              }
              return FastVlmPreprocessResult::kFallback;
            }
          }
        } else if (!skip_json_value(s, pos, 1)) {
          return FastVlmPreprocessResult::kFallback;
        }
      } else if (!skip_json_value(s, pos, 1)) {
        return FastVlmPreprocessResult::kFallback;
      }

      skip_ascii_whitespace(s, pos);
      if (pos >= s.size()) {
        return FastVlmPreprocessResult::kFallback;
      }
      if (s[pos] == ',') {
        ++pos;
        continue;
      }
      if (s[pos] == '}') {
        ++pos;
        break;
      }
      return FastVlmPreprocessResult::kFallback;
    }
  }

  skip_ascii_whitespace(s, pos);
  if (pos != s.size()) {
    return FastVlmPreprocessResult::kFallback;
  }
  if (content_string_spans.empty()) {
    return FastVlmPreprocessResult::kUnmodified;
  }

  constexpr std::string_view kPrefix = R"([{"type":"text","text":)";
  constexpr std::string_view kSuffix = "}]";
  out->clear();
  out->reserve(s.size() +
               content_string_spans.size() * (kPrefix.size() + kSuffix.size()));
  size_t cursor = 0;
  for (const auto& [start, end] : content_string_spans) {
    out->append(s.data() + cursor, start - cursor);
    out->append(kPrefix);
    out->append(s.data() + start, end - start);
    out->append(kSuffix);
    cursor = end;
  }
  out->append(s.data() + cursor, s.size() - cursor);
  return FastVlmPreprocessResult::kRewritten;
}

}  // namespace

const ChatJsonParser& ChatJsonParser::get(ServingMode mode) {
  if (mode == ServingMode::VLM) {
    static const VlmChatJsonParser k_vlm_parser;
    return k_vlm_parser;
  }
  static const LlmChatJsonParser k_llm_parser;
  return k_llm_parser;
}

const ChatJsonParser& ChatJsonParser::anthropic() {
  static const AnthropicChatJsonParser k_anthropic_parser;
  return k_anthropic_parser;
}

std::pair<Status, std::string> VlmChatJsonParser::preprocess(
    std::string json_str) const {
  static const bool fast_bypass = []() {
    const char* v = std::getenv("XLLM_VLM_FAST_JSON_BYPASS");
    return v == nullptr || std::string_view(v) != "0";
  }();
  const bool forward_effort = forward_reasoning_effort_;
  if (fast_bypass) {
    std::string rewritten;
    const FastVlmPreprocessResult fast_res =
        try_fast_vlm_preprocess(json_str, forward_effort, &rewritten);
    if (fast_res == FastVlmPreprocessResult::kUnmodified) {
      return {Status(), std::move(json_str)};
    }
    if (fast_res == FastVlmPreprocessResult::kRewritten) {
      return {Status(), std::move(rewritten)};
    }
  }
  try {
    auto json = nlohmann::json::parse(json_str);
    bool modified = false;
    Status status = normalize_tool_choice(&json, &modified);
    if (!status.ok()) {
      return {status, ""};
    }

    if (forward_effort && json.contains("reasoning_effort")) {
      status = normalize_reasoning_effort(&json, &modified);
      if (!status.ok()) {
        return {status, ""};
      }
    }

    if (!json.contains("messages") || !json["messages"].is_array()) {
      return modified ? std::make_pair(Status(), json.dump())
                      : std::make_pair(Status(), std::move(json_str));
    }

    for (auto& msg : json["messages"]) {
      if (!msg.is_object()) {
        return {
            Status::invalid_parameter(
                "Message in 'messages' array must be an object.", "messages"),
            ""};
      }
      if (msg.contains("content") && msg["content"].is_string()) {
        nlohmann::json content = nlohmann::json::array();
        content.push_back(
            {{"type", "text"},
             {"text", msg["content"].get_ref<const std::string&>()}});
        msg["content"] = std::move(content);
        modified = true;
      }
    }

    return modified ? std::make_pair(Status(), json.dump())
                    : std::make_pair(Status(), std::move(json_str));
  } catch (const nlohmann::json::exception& e) {
    return {Status(StatusCode::INVALID_ARGUMENT,
                   "Invalid JSON format: " + std::string(e.what())),
            ""};
  } catch (const std::exception& e) {
    LOG(ERROR) << "Exception during VLM JSON preprocessing: " << e.what();
    return {Status(StatusCode::UNKNOWN,
                   "Internal server error during JSON processing."),
            ""};
  }
}

std::pair<Status, std::string> LlmChatJsonParser::preprocess(
    std::string json_str) const {
  try {
    auto json = nlohmann::json::parse(json_str);
    bool modified = false;
    Status status = normalize_tool_choice(&json, &modified);
    if (!status.ok()) {
      return {status, ""};
    }

    status = normalize_reasoning_effort(&json, &modified);
    if (!status.ok()) {
      return {status, ""};
    }

    if (!json.contains("messages") || !json["messages"].is_array()) {
      return modified ? std::make_pair(Status(), json.dump())
                      : std::make_pair(Status(), std::move(json_str));
    }

    for (auto& msg : json["messages"]) {
      if (!msg.is_object()) {
        return {
            Status::invalid_parameter(
                "Message in 'messages' array must be an object.", "messages"),
            ""};
      }
      if (msg.contains("content") && msg["content"].is_array()) {
        size_t total_size =
            msg["content"].empty() ? 0 : msg["content"].size() - 1;
        for (const auto& item : msg["content"]) {
          if (!item.is_object()) {
            return {Status::invalid_parameter(
                        "Content array item must be an object.",
                        "messages.content"),
                    ""};
          }
          if (!item.contains("type") || item["type"] != "text") {
            return {Status::invalid_parameter(
                        "Non-text content (e.g., image_url) requires "
                        "multimodal backend (-backend vlm)",
                        "messages.content.type"),
                    ""};
          }
          if (!item.contains("text") || !item["text"].is_string()) {
            return {Status::invalid_parameter(
                        "Missing or invalid 'text' field in content item.",
                        "messages.content.text"),
                    ""};
          }
          total_size += item["text"].get_ref<const std::string&>().size();
        }

        std::string combined_text;
        combined_text.reserve(total_size);
        const auto& content = msg["content"];
        for (size_t i = 0; i < content.size(); ++i) {
          if (i != 0) {
            combined_text += '\n';
          }
          combined_text += content[i]["text"].get_ref<const std::string&>();
        }
        msg["content"] = combined_text;
        modified = true;
      }
    }
    return modified ? std::make_pair(Status(), json.dump())
                    : std::make_pair(Status(), std::move(json_str));
  } catch (const nlohmann::json::exception& e) {
    return {Status(StatusCode::INVALID_ARGUMENT,
                   "Invalid JSON format: " + std::string(e.what())),
            ""};
  } catch (const std::exception& e) {
    LOG(ERROR) << "Exception during JSON preprocessing: " << e.what();
    return {Status(StatusCode::UNKNOWN,
                   "Internal server error during JSON processing."),
            ""};
  }
}

std::pair<Status, std::string> AnthropicChatJsonParser::preprocess(
    std::string json_str) const {
  try {
    auto j = nlohmann::json::parse(json_str);

    if (j.contains("messages") && j["messages"].is_array()) {
      for (auto& msg : j["messages"]) {
        if (!msg.contains("content")) {
          continue;
        }
        auto& content = msg["content"];
        if (content.is_string()) {
          msg["content_string"] = content.get<std::string>();
          msg.erase("content");
        } else if (content.is_array()) {
          for (auto& block : content) {
            if (!block.is_object() ||
                block.value("type", "") != "tool_result") {
              continue;
            }
            if (block.contains("tool_use_id") && !block.contains("id")) {
              block["id"] = block["tool_use_id"];
            }
            block.erase("tool_use_id");
            if (!block.contains("content")) {
              continue;
            }
            auto& tool_content = block["content"];
            if (tool_content.is_string()) {
              block["content_string"] = tool_content.get<std::string>();
              block.erase("content");
            } else if (tool_content.is_array()) {
              block["content_list"] = {{"items", tool_content}};
              block.erase("content");
            }
          }
          nlohmann::json content_blocks;
          content_blocks["blocks"] = content;
          msg["content_blocks"] = content_blocks;
          msg.erase("content");
        }
      }
    }

    if (j.contains("system")) {
      auto& system = j["system"];
      if (system.is_string()) {
        j["system_string"] = system.get<std::string>();
        j.erase("system");
      } else if (system.is_array()) {
        nlohmann::json system_blocks;
        system_blocks["blocks"] = system;
        j["system_blocks"] = system_blocks;
        j.erase("system");
      }
    }

    return {Status(), j.dump()};
  } catch (const nlohmann::json::exception& e) {
    return {Status(StatusCode::INVALID_ARGUMENT,
                   "Invalid JSON format: " + std::string(e.what())),
            ""};
  } catch (const std::exception& e) {
    LOG(ERROR) << "Exception during Anthropic JSON preprocessing: " << e.what();
    return {Status(StatusCode::UNKNOWN,
                   "Internal server error during JSON processing."),
            ""};
  }
}

}  // namespace xllm
