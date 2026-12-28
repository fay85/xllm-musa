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

#pragma once

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"
#include "framework/chat_template/chat_template.h"

namespace xllm {
namespace qwen4_detail {

inline bool is_qwen4_chat_template(std::string_view tmpl) {
  if (tmpl.find("Qwen4 Jinja chat template") != std::string_view::npos) {
    return true;
  }
  return tmpl.find("Reasoning effort is set to ") != std::string_view::npos &&
         tmpl.find("<function={function-name}>") != std::string_view::npos &&
         tmpl.find("<think>") != std::string_view::npos &&
         tmpl.find("<|im_start|>") != std::string_view::npos;
}

inline void canonicalize_schema_numbers(nlohmann::ordered_json& value) {
  if (value.is_structured()) {
    for (auto& item : value) {
      canonicalize_schema_numbers(item);
    }
  } else if (value.is_number_float()) {
    const double n = value.get<double>();
    if (std::abs(n) < 0x1p53 && std::trunc(n) == n &&
        !(n == 0.0 && std::signbit(n))) {
      value = static_cast<int64_t>(n);
    }
  }
}

inline void dump_json_py(const nlohmann::ordered_json& value,
                         std::string* out) {
  if (value.is_object()) {
    out->push_back('{');
    bool first = true;
    for (auto it = value.begin(); it != value.end(); ++it) {
      if (!first) {
        out->append(", ");
      }
      first = false;
      out->append(nlohmann::ordered_json(it.key()).dump());
      out->append(": ");
      dump_json_py(it.value(), out);
    }
    out->push_back('}');
    return;
  }
  if (value.is_array()) {
    out->push_back('[');
    for (size_t i = 0; i < value.size(); ++i) {
      if (i > 0) {
        out->append(", ");
      }
      dump_json_py(value[i], out);
    }
    out->push_back(']');
    return;
  }
  out->append(value.dump());
}

inline std::string json_dumps_py(const nlohmann::ordered_json& value) {
  std::string out;
  dump_json_py(value, &out);
  return out;
}

inline bool is_ascii_ws(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
         c == '\f';
}

inline size_t leading_ws_len(std::string_view s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (is_ascii_ws(c)) {
      ++i;
    } else if (i + 1 < s.size() && c == 0xC2 &&
               static_cast<unsigned char>(s[i + 1]) == 0xA0) {
      i += 2;
    } else if (i + 2 < s.size() && c == 0xE3 &&
               static_cast<unsigned char>(s[i + 1]) == 0x80 &&
               static_cast<unsigned char>(s[i + 2]) == 0x80) {
      i += 3;
    } else {
      break;
    }
  }
  return i;
}

inline size_t trailing_ws_start(std::string_view s) {
  size_t end = s.size();
  while (end > 0) {
    const unsigned char c = static_cast<unsigned char>(s[end - 1]);
    if (is_ascii_ws(c)) {
      --end;
    } else if (end >= 2 && static_cast<unsigned char>(s[end - 2]) == 0xC2 &&
               c == 0xA0) {
      end -= 2;
    } else if (end >= 3 && static_cast<unsigned char>(s[end - 3]) == 0xE3 &&
               static_cast<unsigned char>(s[end - 2]) == 0x80 && c == 0x80) {
      end -= 3;
    } else {
      break;
    }
  }
  return end;
}

inline void ltrim_in_place(std::string* s) {
  const size_t n = leading_ws_len(*s);
  if (n > 0) {
    s->erase(0, n);
  }
}

inline void rtrim_in_place(std::string* s) {
  const size_t n = trailing_ws_start(*s);
  if (n < s->size()) {
    s->resize(n);
  }
}

inline std::string trim_copy(std::string_view s) {
  const size_t start = leading_ws_len(s);
  if (start >= s.size()) {
    return std::string();
  }
  const size_t end = trailing_ws_start(s.substr(start));
  return std::string(s.substr(start, end));
}

inline void append_seg(std::vector<ChatSegment>* segs, std::string text,
                       bool allow_special) {
  if (!text.empty()) {
    segs->push_back(ChatSegment{std::move(text), allow_special});
  }
}

inline void append_sp(std::vector<ChatSegment>* segs, std::string text) {
  append_seg(segs, std::move(text), true);
}

inline void append_dt(std::vector<ChatSegment>* segs, std::string text) {
  append_seg(segs, std::move(text), false);
}

inline bool is_valid_effort(std::string_view effort) {
  return effort == "xhigh" || effort == "high" || effort == "low" ||
         effort == "off";
}

// Detect a patched default reasoning effort in Qwen4's chat_template.jinja
// (e.g. `set enable_thinking = ... default(false)`,
// `set reasoning_effort = ... default('off')`, or `else 'off'`).
inline std::string detect_default_reasoning_effort(std::string_view tmpl) {
  auto parse_quoted_effort = [](std::string_view s) -> std::optional<std::string> {
    size_t i = 0;
    while (i < s.size() && is_ascii_ws(static_cast<unsigned char>(s[i]))) {
      ++i;
    }
    if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) {
      return std::nullopt;
    }
    const char q = s[i++];
    const size_t start = i;
    while (i < s.size() && s[i] != q) {
      ++i;
    }
    if (i >= s.size()) {
      return std::nullopt;
    }
    std::string_view val = s.substr(start, i - start);
    if (is_valid_effort(val)) {
      return std::string(val);
    }
    return std::nullopt;
  };

  if (const size_t pos = tmpl.find("set enable_thinking");
      pos != std::string_view::npos) {
    const size_t line_end = tmpl.find('\n', pos);
    const std::string_view line = tmpl.substr(
        pos, line_end == std::string_view::npos ? std::string_view::npos
                                                : line_end - pos);
    if (const size_t def = line.find("default(");
        def != std::string_view::npos) {
      std::string_view arg = line.substr(def + 8);
      size_t i = 0;
      while (i < arg.size() && is_ascii_ws(static_cast<unsigned char>(arg[i]))) {
        ++i;
      }
      arg.remove_prefix(i);
      if (arg.starts_with("false") || arg.starts_with("False")) {
        return "off";
      }
    }
  }

  if (const size_t pos = tmpl.find("set reasoning_effort");
      pos != std::string_view::npos) {
    const size_t line_end = tmpl.find('\n', pos);
    const std::string_view line = tmpl.substr(
        pos, line_end == std::string_view::npos ? std::string_view::npos
                                                : line_end - pos);
    if (const size_t def = line.find("default(");
        def != std::string_view::npos) {
      if (auto val = parse_quoted_effort(line.substr(def + 8));
          val.has_value()) {
        return *val;
      }
    }
  }

  size_t search_from = 0;
  if (const size_t none_branch = tmpl.find("enable_thinking is none");
      none_branch != std::string_view::npos) {
    search_from = none_branch;
  }
  if (const size_t else_pos = tmpl.find("else ", search_from);
      else_pos != std::string_view::npos) {
    if (auto val = parse_quoted_effort(tmpl.substr(else_pos + 5));
        val.has_value()) {
      return *val;
    }
  }
  return "high";
}

inline bool normalize_thinking_controls(const nlohmann::ordered_json& kwargs,
                                        std::string* effective_effort,
                                        bool* preserve_thinking,
                                        std::string_view default_effort = "high") {
  std::optional<bool> enable_thinking;
  if (kwargs.is_object() && kwargs.contains("enable_thinking") &&
      !kwargs["enable_thinking"].is_null()) {
    if (!kwargs["enable_thinking"].is_boolean()) {
      LOG(ERROR) << "Unsupported enable_thinking value in Qwen4 chat kwargs";
      return false;
    }
    enable_thinking = kwargs["enable_thinking"].get<bool>();
  }

  std::optional<std::string> reasoning_effort;
  if (kwargs.is_object() && kwargs.contains("reasoning_effort") &&
      !kwargs["reasoning_effort"].is_null()) {
    if (!kwargs["reasoning_effort"].is_string()) {
      LOG(ERROR) << "Unsupported reasoning_effort type in Qwen4 chat kwargs";
      return false;
    }
    const std::string val = kwargs["reasoning_effort"].get<std::string>();
    if (!is_valid_effort(val)) {
      LOG(ERROR) << "Unsupported reasoning_effort value: " << val;
      return false;
    }
    reasoning_effort = val;
  }

  const std::string resolved_default =
      is_valid_effort(default_effort) ? std::string(default_effort)
                                      : std::string("high");
  if (!enable_thinking.has_value()) {
    *effective_effort = reasoning_effort.value_or(resolved_default);
  } else if (*enable_thinking) {
    if (reasoning_effort.has_value() && *reasoning_effort == "off") {
      LOG(ERROR) << "Conflicting thinking settings: enable_thinking=true with "
                    "reasoning_effort=off";
      return false;
    }
    *effective_effort = reasoning_effort.value_or(
        resolved_default == "off" ? std::string("high") : resolved_default);
  } else {
    if (reasoning_effort.has_value() && *reasoning_effort != "off") {
      LOG(ERROR) << "Conflicting thinking settings: enable_thinking=false with "
                    "reasoning_effort="
                 << *reasoning_effort;
      return false;
    }
    *effective_effort = "off";
  }

  *preserve_thinking = true;
  if (kwargs.is_object() && kwargs.contains("preserve_thinking") &&
      !kwargs["preserve_thinking"].is_null()) {
    if (!kwargs["preserve_thinking"].is_boolean()) {
      LOG(ERROR) << "Unsupported preserve_thinking value in Qwen4 chat kwargs";
      return false;
    }
    *preserve_thinking = kwargs["preserve_thinking"].get<bool>();
  }
  return true;
}

inline bool message_has_non_text_media(const Message& msg) {
  if (!std::holds_alternative<MMContentVec>(msg.content)) {
    return false;
  }
  for (const auto& part : std::get<MMContentVec>(msg.content)) {
    if (part.type != "text") {
      return true;
    }
  }
  return false;
}

inline bool render_content_segments(const Message& msg,
                                    std::vector<ChatSegment>* out) {
  if (std::holds_alternative<std::string>(msg.content)) {
    append_dt(out, std::get<std::string>(msg.content));
    return true;
  }
  if (std::holds_alternative<MMContentVec>(msg.content)) {
    for (const auto& part : std::get<MMContentVec>(msg.content)) {
      if (part.type == "text") {
        append_dt(out, part.text);
      } else if (part.type == "image" || part.type == "image_url") {
        append_sp(out, "<|vision_start|><|image_pad|><|vision_end|>");
      } else if (part.type == "video" || part.type == "video_url") {
        append_sp(out, "<|vision_start|><|video_pad|><|vision_end|>");
      } else if (part.type == "audio" || part.type == "audio_url") {
        append_sp(out, "<|audio_start|><|audio_pad|><|audio_end|>");

      } else {
        LOG(ERROR) << "Unsupported Qwen4 content part type: " << part.type;
        return false;
      }
    }
  }
  return true;
}

inline void append_tool_arg_pairs(const nlohmann::ordered_json& obj,
                                  std::string* body) {
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    body->append("<parameter=");
    body->append(it.key());
    body->append(">\n");
    if (it.value().is_string()) {
      body->append(it.value().get<std::string>());
    } else {
      dump_json_py(it.value(), body);
    }
    body->append("\n</parameter>\n");
  }
}

inline void render_tool_call_segments(const Message::ToolCall& tc,
                                      std::vector<ChatSegment>* segs) {
  append_sp(segs, "<tool_call>\n");
  std::string body;
  body.reserve(64 + tc.function.name.size() + tc.function.arguments.size());
  body.append("<function=");
  body.append(tc.function.name);
  body.append(">\n");
  const std::string trimmed_args = trim_copy(tc.function.arguments);
  if (!trimmed_args.empty()) {
    try {
      const nlohmann::ordered_json parsed =
          nlohmann::ordered_json::parse(trimmed_args);
      if (parsed.is_object()) {
        append_tool_arg_pairs(parsed, &body);
      } else if (parsed.is_array()) {
        for (const auto& elem : parsed) {
          if (elem.is_object()) {
            append_tool_arg_pairs(elem, &body);
          }
        }
      } else {
        LOG(WARNING) << "Tool-call arguments are not a JSON object, rendering "
                        "empty args: "
                     << tc.function.arguments;
      }
    } catch (const nlohmann::json::exception& e) {
      LOG(WARNING) << "Failed to parse tool-call arguments, rendering empty "
                      "args: "
                   << e.what();
    }
  }
  body.append("</function>\n");
  // Keep the entire inner XML-ish call body as one data segment so BPE merges
  // across `=`, name, and `>` match encoding_qwen4.py exactly.
  append_dt(segs, std::move(body));
  append_sp(segs, "</tool_call>");
}

inline void render_tools_block(const std::vector<JsonTool>& tools,
                               std::vector<ChatSegment>* segs) {
  append_sp(segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user "
            "query.\n\n"
            "You are provided with function signatures within "
            "<tools></tools> XML tags:\n"
            "<tools>\n");
  for (const auto& tool : tools) {
    nlohmann::ordered_json tool_json;
    tool_json["type"] = tool.type.empty() ? "function" : tool.type;
    nlohmann::ordered_json function_json;
    function_json["name"] = tool.function.name;
    function_json["description"] = tool.function.description;
    function_json["parameters"] = tool.function.parameters;
    canonicalize_schema_numbers(function_json["parameters"]);
    tool_json["function"] = std::move(function_json);
    append_dt(segs, json_dumps_py(tool_json));
    append_sp(segs, "\n");
  }
  append_sp(segs,
            "</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n");
  append_sp(segs, "<tool_call>\n");
  append_dt(segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n");
  append_sp(segs, "</tool_call>");
}

inline std::vector<const Message*> reorder_tool_results(
    const ChatMessages& messages) {
  static const std::string kEmpty;
  std::vector<const Message*> ordered;
  ordered.reserve(messages.size());
  std::vector<std::string> call_ids;
  struct PendingTool {
    size_t pos = 0;
    size_t orig = 0;
    const Message* msg = nullptr;
  };
  std::vector<PendingTool> pending;
  bool unresolved = false;

  auto flush_pending = [&]() {
    if (pending.empty()) {
      return;
    }
    if (!unresolved) {
      std::stable_sort(pending.begin(), pending.end(),
                       [](const PendingTool& a, const PendingTool& b) {
                         if (a.pos != b.pos) {
                           return a.pos < b.pos;
                         }
                         return a.orig < b.orig;
                       });
    }
    for (const auto& item : pending) {
      ordered.push_back(item.msg);
    }
    pending.clear();
    unresolved = false;
  };

  for (size_t i = 0; i < messages.size(); ++i) {
    const Message& msg = messages[i];
    if (msg.role != "tool") {
      flush_pending();
      if (msg.role == "assistant") {
        call_ids.clear();
        if (msg.tool_calls.has_value()) {
          for (const auto& tc : *msg.tool_calls) {
            if (!tc.id.empty()) {
              call_ids.push_back(tc.id);
            }
          }
        }
      }
      ordered.push_back(&msg);
      continue;
    }
    if (message_has_non_text_media(msg)) {
      unresolved = true;
    }
    const std::string& cid =
        msg.tool_call_id.has_value() ? *msg.tool_call_id : kEmpty;
    std::optional<size_t> matched_pos;
    if (!cid.empty()) {
      for (size_t j = 0; j < call_ids.size(); ++j) {
        if (call_ids[j] == cid) {
          matched_pos = j;
          break;
        }
      }
    }
    if (!matched_pos.has_value()) {
      unresolved = true;
    }
    pending.push_back(
        PendingTool{matched_pos.value_or(0), pending.size(), &msg});
  }
  flush_pending();
  return ordered;
}

inline std::optional<std::vector<ChatSegment>> build_qwen4_segments(
    const ChatMessages& messages, const std::vector<JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs,
    bool add_generation_prompt = true,
    std::string_view default_effort = "high") {
  std::string effort;
  bool preserve_thinking = true;
  if (!normalize_thinking_controls(chat_template_kwargs, &effort,
                                   &preserve_thinking, default_effort)) {
    return std::nullopt;
  }

  const std::vector<const Message*> ordered = reorder_tool_results(messages);
  int64_t last_user = -1;
  if (!preserve_thinking) {
    for (size_t i = 0; i < ordered.size(); ++i) {
      if (ordered[i]->role == "user") {
        last_user = static_cast<int64_t>(i);
      }
    }
  }

  std::vector<ChatSegment> segs;
  segs.reserve(ordered.size() * 4 + json_tools.size() * 2 + 12);

  // Synthetic system message carrying reasoning effort and optional tool specs.
  append_sp(&segs, "<|im_start|>system\n");
  append_dt(&segs, "Reasoning effort is set to " + effort + ".");
  if (!json_tools.empty()) {
    append_sp(&segs, "\n\n");
    render_tools_block(json_tools, &segs);
  }
  append_sp(&segs, "<|im_end|>\n");

  for (size_t i = 0; i < ordered.size(); ++i) {
    const Message& msg = *ordered[i];
    const std::string role =
        msg.role == "developer" ? std::string("system") : msg.role;
    if (role == "system" || role == "user") {
      append_sp(&segs, "<|im_start|>" + role + "\n");
      if (!render_content_segments(msg, &segs)) {
        return std::nullopt;
      }
      append_sp(&segs, "<|im_end|>\n");
    } else if (role == "tool") {
      append_sp(&segs, "<|im_start|>tool\n");
      if (!render_content_segments(msg, &segs)) {
        return std::nullopt;
      }
      append_sp(&segs, "\n<|im_end|>\n");
    } else if (role == "assistant") {
      append_sp(&segs, "<|im_start|>assistant\n");
      std::string reasoning;
      if (!(!preserve_thinking && static_cast<int64_t>(i) < last_user) &&
          msg.reasoning_content.has_value()) {
        reasoning = trim_copy(*msg.reasoning_content);
      }
      append_sp(&segs, "<think>");
      append_dt(&segs, std::move(reasoning));
      append_sp(&segs, "</think>");

      std::vector<ChatSegment> content_segs;
      if (!render_content_segments(msg, &content_segs)) {
        return std::nullopt;
      }
      for (auto& seg : content_segs) {
        if (seg.text.empty()) {
          continue;
        }
        if (seg.allow_special) {
          break;
        }
        ltrim_in_place(&seg.text);
        if (!seg.text.empty()) {
          break;
        }
      }
      for (auto it = content_segs.rbegin(); it != content_segs.rend(); ++it) {
        if (it->text.empty()) {
          continue;
        }
        if (it->allow_special) {
          break;
        }
        rtrim_in_place(&it->text);
        if (!it->text.empty()) {
          break;
        }
      }
      for (auto& seg : content_segs) {
        if (!seg.text.empty()) {
          segs.push_back(std::move(seg));
        }
      }
      if (msg.tool_calls.has_value()) {
        for (const auto& tc : *msg.tool_calls) {
          render_tool_call_segments(tc, &segs);
        }
      }
      append_sp(&segs, "<|im_end|>");
      append_sp(&segs, "\n");
    } else {
      LOG(ERROR) << "Unexpected message role for Qwen4 template: " << msg.role;
      return std::nullopt;
    }
  }

  if (add_generation_prompt) {
    append_sp(&segs, "<|im_start|>assistant\n");
    append_sp(&segs, "<think>");
    if (effort == "off") {
      append_sp(&segs, "</think>");
    }
  }
  return segs;
}

inline std::string join_segments_text(const std::vector<ChatSegment>& segs) {
  size_t total = 0;
  for (const auto& seg : segs) {
    total += seg.text.size();
  }
  std::string out;
  out.reserve(total);
  for (const auto& seg : segs) {
    out.append(seg.text);
  }
  return out;
}

inline void append_segments_cache_key(const std::vector<ChatSegment>& segs,
                                      std::string* key) {
  for (const auto& seg : segs) {
    key->push_back(seg.allow_special ? '\x01' : '\x02');
    key->append(std::to_string(seg.text.size()));
    key->push_back(':');
    key->append(seg.text);
  }
}

}  // namespace qwen4_detail
}  // namespace xllm
