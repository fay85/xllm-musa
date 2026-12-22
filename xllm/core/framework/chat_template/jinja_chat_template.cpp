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

#include "jinja_chat_template.h"

#include <glog/logging.h>
#include <unistd.h>

#include <algorithm>
#include <optional>
#include <string>

#include "core/framework/chat_template/tool_call_arguments.h"
#include "core/framework/chat_template/tool_schema_context.h"

namespace xllm {

namespace {
const std::unordered_map<std::string, std::string> type_to_modality = {
    {"video_url", "video"},
    {"image_url", "image"},
    {"audio_url", "audio"},
    {"image_embedding", "image"},
    {"video_embedding", "video"},
    {"audio_embedding", "audio"}};

void replace_undefined_tests(std::string& block) {
  char quote = '\0';
  for (size_t pos = 0; pos < block.size(); ++pos) {
    const char current = block[pos];
    if (quote != '\0') {
      if (current == '\\') {
        ++pos;
      } else if (current == quote) {
        quote = '\0';
      }
      continue;
    }
    if (current == '\'' || current == '"') {
      quote = current;
      continue;
    }

    static constexpr char kIsNotUndefined[] = " is not undefined";
    static constexpr char kIsNotNone[] = " is not none";
    static constexpr char kIsUndefined[] = " is undefined";
    static constexpr char kIsNone[] = " is none";
    if (block.compare(pos, sizeof(kIsNotUndefined) - 1, kIsNotUndefined) == 0) {
      block.replace(pos, sizeof(kIsNotUndefined) - 1, kIsNotNone);
    } else if (block.compare(pos, sizeof(kIsUndefined) - 1, kIsUndefined) ==
               0) {
      block.replace(pos, sizeof(kIsUndefined) - 1, kIsNone);
    }
  }
}

std::string normalize_minja_tests(std::string chat_template) {
  size_t search_pos = 0;
  while (search_pos < chat_template.size()) {
    const size_t expression_pos = chat_template.find("{{", search_pos);
    const size_t statement_pos = chat_template.find("{%", search_pos);
    const size_t block_pos = std::min(expression_pos, statement_pos);
    if (block_pos == std::string::npos) {
      break;
    }

    const std::string close = block_pos == expression_pos ? "}}" : "%}";
    const size_t close_pos = chat_template.find(close, block_pos + 2);
    if (close_pos == std::string::npos) {
      break;
    }

    std::string block =
        chat_template.substr(block_pos, close_pos + close.size() - block_pos);
    // Qwen3.8's official template uses Jinja's `is undefined` test for optional
    // arguments. Minja represents missing arguments as null and only supports
    // `is none`, so normalize the test before Minja parses the template.
    replace_undefined_tests(block);

    // Guard this exact if block in any template. When m.content is a string,
    // Minja returns null for m.content[0], so accessing .output throws.
    if (block == "{%- if m.content and m.content[0].output is defined -%}") {
      block =
          "{%- if m.content and m.content is not string and "
          "m.content[0].output is defined -%}";
    }
    if (block ==
        "{%- set order.pending = order.pending | sort(attribute='position') "
        "-%}") {
      block =
          "{%- if order.pending -%}"
          "{%- set _xllm_sorted = namespace(items=[], pos=0) -%}"
          "{%- for _xllm_item in order.pending -%}"
          "{%- set _xllm_sorted.pos = 0 -%}"
          "{%- for _xllm_prev in _xllm_sorted.items -%}"
          "{%- if _xllm_prev.position <= _xllm_item.position -%}"
          "{%- set _xllm_sorted.pos = loop.index -%}"
          "{%- endif -%}"
          "{%- endfor -%}"
          "{%- set _ = _xllm_sorted.items.insert(_xllm_sorted.pos, "
          "_xllm_item) -%}"
          "{%- endfor -%}"
          "{%- set order.pending = _xllm_sorted.items -%}"
          "{%- endif -%}";
    }
    chat_template.replace(
        block_pos, close_pos + close.size() - block_pos, block);
    search_pos = block_pos + block.size();
  }
  return chat_template;
}
}  // namespace

JinjaChatTemplate::JinjaChatTemplate(const TokenizerArgs& args) : args_(args) {
  try {
    template_ = std::make_unique<minja::chat_template>(
        normalize_minja_tests(args_.chat_template()),
        args_.bos_token(),
        args_.eos_token());
    LOG(INFO) << "Jinja chat template init succeed.";

  } catch (const std::exception& e) {
    LOG(FATAL) << "Failed to parse jinja chat template, TokenizerArgs: "
               << args_ << std::endl
               << "Error message: " << e.what();
  }
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages) const {
  const std::vector<xllm::JsonTool> empty_tools;
  const nlohmann::ordered_json chat_template_kwargs;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  const std::vector<xllm::JsonTool> empty_tools;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages) const {
  // Call the overloaded method with empty tools
  nlohmann::ordered_json empty_tools = nlohmann::json::array();
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  // convert the messages to json object
  nlohmann::ordered_json messages_json = nlohmann::json::array();
  const bool template_has_reasoning_content =
      template_->source().find("reasoning_content") != std::string::npos;
  for (const auto& message : messages) {
    nlohmann::ordered_json message_json;
    message_json["role"] = message.role;

    if (std::holds_alternative<std::string>(message.content)) {
      message_json["content"] = std::get<std::string>(message.content);
    } else if (std::holds_alternative<MMContentVec>(message.content)) {
      message_json["content"] =
          get_mm_content(std::get<MMContentVec>(message.content));
    }

    if (message.tool_call_id.has_value()) {
      message_json["tool_call_id"] = *message.tool_call_id;
    }

    if (message.reasoning_content.has_value()) {
      message_json["reasoning_content"] = *message.reasoning_content;
    }

    if (message_json["content"].is_array()) {
      const auto& content = message_json["content"];
      const bool text_only =
          std::all_of(content.begin(), content.end(), [](const auto& item) {
            return item.value("type", "") == "text";
          });
      if (text_only) {
        std::string text;
        bool first = true;
        for (const auto& item : content) {
          if (!first) {
            text += '\n';
          }
          text += item.value("text", "");
          first = false;
        }
        message_json["content"] = std::move(text);
      }
    }
    if (message.reasoning_content.has_value() &&
        !message.reasoning_content->empty() &&
        !template_has_reasoning_content &&
        message_json["content"].is_string()) {
      const std::string& text =
          message_json["content"].get_ref<const std::string&>();
      message_json["content"] = "<think>" + *message.reasoning_content +
                                "</think>" + (text.empty() ? "" : "\n" + text);
    }

    if (message.tool_calls.has_value()) {
      nlohmann::ordered_json tool_calls_json = nlohmann::json::array();
      const auto& tool_calls = *message.tool_calls;

      for (const auto& tool_call : tool_calls) {
        tool_calls_json.emplace_back(nlohmann::ordered_json{
            {"id", tool_call.id},
            {"type", tool_call.type},
            {"function",
             nlohmann::ordered_json{
                 {"name", tool_call.function.name},
                 {"arguments", tool_call.function.arguments}}}});
      }
      message_json["tool_calls"] = std::move(tool_calls_json);
    }

    messages_json.emplace_back(std::move(message_json));
  }

  nlohmann::ordered_json tools_json = nlohmann::json::array();

  auto template_kwargs = chat_template_kwargs;
  nlohmann::ordered_json raw_schemas;
  const auto raw = template_kwargs.find(kRawHttpToolSchemas);
  if (raw != template_kwargs.end() && raw->is_binary()) {
    const auto& bytes = raw->get_binary();
    raw_schemas = nlohmann::ordered_json::parse(bytes.begin(), bytes.end());
    template_kwargs.erase(raw);
  }
  const bool has_raw_schemas =
      raw_schemas.is_array() && raw_schemas.size() == json_tools.size();

  for (const auto& json_tool : json_tools) {
    const size_t index = tools_json.size();
    nlohmann::ordered_json parameters = json_tool.function.parameters;
    if (has_raw_schemas && raw_schemas[index].is_object()) {
      parameters = std::move(raw_schemas[index]);
    }
    tools_json.emplace_back(nlohmann::ordered_json{
        {"type", json_tool.type},
        {"function",
         nlohmann::ordered_json{{"name", json_tool.function.name},
                                {"description", json_tool.function.description},
                                {"parameters", std::move(parameters)}}}});
  }
  return apply(messages_json, tools_json, template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  try {
    minja::chat_template_inputs input;
    input.messages = messages;
    if (!normalize_template_tool_call_arguments(&input.messages)) {
      return std::nullopt;
    }
    input.tools = tools;
    input.add_generation_prompt = true;
    input.extra_context = chat_template_kwargs;
    minja::chat_template_options options;

    return template_->apply(input, options);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to apply chat template: " << e.what();
    return std::nullopt;
  }
}

nlohmann::ordered_json JinjaChatTemplate::get_mm_content(
    const MMContentVec& vec) const {
  nlohmann::ordered_json content_json = nlohmann::json::array();

  for (const auto& item : vec) {
    nlohmann::ordered_json item_json;
    item_json["type"] = item.type;
    if (item.type == "text") {
      item_json["text"] = item.text;
    } else if (auto it = type_to_modality.find(item.type);
               it != type_to_modality.end()) {
      const std::string& modality = it->second;
      item_json[modality] = "mm place holder";
      item_json[item.type] = "mm place holder";
    } else {
      item_json[item.type] = "mm place holder";
    }

    content_json.emplace_back(item_json);
  }

  return content_json;
}

}  // namespace xllm
