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

#include <nlohmann/json.hpp>
#include <string_view>

#include "core/framework/chat_template/thinking_mode_resolver.h"
#include "core/framework/chat_template/tool_call_arguments.h"
#include "core/framework/config/model_config.h"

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
size_t skip_ascii_whitespace(std::string_view s, size_t pos) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' ||
                            s[pos] == '\n')) {
    ++pos;
  }
  return pos;
}

bool vlm_json_needs_preprocess(std::string_view s, bool forward_effort) {
  constexpr std::string_view kAsciiWhitespace = " \t\r\n";
  const size_t first = s.find_first_not_of(kAsciiWhitespace);
  if (first == std::string_view::npos) {
    return true;
  }
  s.remove_prefix(first);
  const size_t last = s.find_last_not_of(kAsciiWhitespace);
  s.remove_suffix(s.size() - last - 1);
  if (s.front() != '{' || s.back() != '}') {
    return true;
  }

  if ((forward_effort &&
       s.find("\"reasoning_effort\"") != std::string_view::npos) ||
      s.find("\"tool_calls\"") != std::string_view::npos ||
      s.find("\"tool_choice\"") != std::string_view::npos ||
      s.find("<img>") != std::string_view::npos ||
      s.find("\\u") != std::string_view::npos) {
    return true;
  }

  constexpr std::string_view kMessagesKey = "\"messages\"";
  size_t pos = 0;
  while ((pos = s.find(kMessagesKey, pos)) != std::string_view::npos) {
    pos += kMessagesKey.size();
    size_t value_pos = skip_ascii_whitespace(s, pos);
    if (value_pos >= s.size() || s[value_pos] != ':') {
      continue;
    }
    value_pos = skip_ascii_whitespace(s, value_pos + 1);
    if (value_pos >= s.size() || s[value_pos] != '[') {
      return true;
    }
    value_pos = skip_ascii_whitespace(s, value_pos + 1);
    if (value_pos >= s.size() || (s[value_pos] != ']' && s[value_pos] != '{')) {
      return true;
    }
  }

  constexpr std::string_view kContentKey = "\"content\"";
  pos = 0;
  while ((pos = s.find(kContentKey, pos)) != std::string_view::npos) {
    pos += kContentKey.size();
    size_t value_pos = skip_ascii_whitespace(s, pos);
    if (value_pos >= s.size() || s[value_pos] != ':') {
      continue;
    }
    value_pos = skip_ascii_whitespace(s, value_pos + 1);
    if (value_pos >= s.size() || s[value_pos] != '[') {
      return true;
    }
  }
  return false;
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
  const bool forward_effort = ModelConfig::get_instance().reasoning_parser() ==
                              thinking_mode::kQwen4ReasoningParser;
  if (!vlm_json_needs_preprocess(json_str, forward_effort)) {
    return {Status(), std::move(json_str)};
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
