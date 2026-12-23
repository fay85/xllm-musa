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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xllm {

// CPU matcher for the Qwen4 tool wrapper in generated tokens only. Copies
// share the encoded rules, but keep separate cursors for speculative branches.
class Qwen4ToolGrammar final {
 public:
  using Tokens = std::vector<int32_t>;
  using Tools = std::vector<std::pair<std::string, std::vector<std::string>>>;
  using Encode = std::function<Tokens(const std::string&)>;

  // Read once per worker. The same byte string can have many valid BPE
  // segmentations. Neither the API parser nor the template sees token IDs.
  struct Vocabulary {
    std::vector<std::string> pieces;
    Tokens greater, equal;

    explicit Vocabulary(std::vector<std::string> decoded)
        : pieces(std::move(decoded)) {
      for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].empty()) continue;
        if (pieces[i][0] == '>') greater.push_back(i);
        if (pieces[i][0] == '=') equal.push_back(i);
      }
    }
  };

  Qwen4ToolGrammar() = default;

  // Encode without BOS/EOS. The callback is used only during construction.
  Qwen4ToolGrammar(const Tools& tools,
                   const Encode& encode,
                   std::shared_ptr<const Vocabulary> vocab) {
    if (tools.empty() || !encode || !vocab) return;
    auto rules = std::make_shared<Rules>();
    rules->vocab = std::move(vocab);
    const auto root = rules->add_node();
    const auto finish = rules->add_node();
    rules->add_edge(finish, {kClose}, Action::Done);
    // At a structural boundary whitespace is optional. Also encode complete
    // tags with adjoining whitespace, since a BPE can merge across either end.
    for (const auto* ws : {" ", "\n", "\t", "\r", "\r\n", "\n\n", "  "}) {
      auto ids = encode(ws);
      if (ids.size() == 1) unique_push(rules->space, ids[0]);
    }
    const auto ws_space = encode(" ");
    const auto ws_newline = encode("\n");
    auto add_tag =
        [&](int start, const std::string& tag, Action action, int index = -1) {
          const auto ids = encode(tag);
          if (ids.empty()) return;
          rules->add_edge(start, ids, action, index);
          // Do not insert a newline child after a completed tag. The next state
          // already handles that case. Only alternative BPE segmentations
          // matter.
          auto with_nl = encode(tag + "\n");
          if (!starts_with(with_nl, ids))
            rules->add_edge(start, with_nl, action, index);
          for (const auto* ws : {" ", "\n"}) {
            auto prefixed = encode(ws + tag);
            if (starts_with(prefixed, ws[0] == ' ' ? ws_space : ws_newline))
              continue;
            rules->add_edge(start, prefixed, action, index);
          }
        };
    std::vector<std::string> names;
    for (const auto& [name, parameters] : tools) {
      if (name.empty() ||
          std::any_of(name.begin(),
                      name.end(),
                      [](unsigned char c) {
                        return c <= 0x20 || c == 0x7f || c == '<' || c == '>';
                      }) ||
          !unique_push(names, name))
        continue;
      const auto body = rules->add_node();
      // Encode the entire header, not the name in isolation: "=e" and
      // "=name" can each be a single Qwen4 token.
      add_tag(root, "<function=" + name + ">", Action::Function, body);
      add_tag(body, "</function>", Action::EndFunction, finish);
      std::vector<std::string> params;
      for (const auto& key : parameters) {
        if (key.empty() || key.find_first_of("<>") != std::string::npos ||
            !unique_push(params, key))
          continue;
        add_tag(body,
                "<parameter=" + key + ">",
                Action::Parameter,
                static_cast<int>(params.size() - 1));
      }
    }
    if (rules->nodes[root].edges.empty()) return;
    // Adjacent tags can encode "><" or "></" as ONE generated token. Check
    // the two structural transitions as a unit, including duplicate pruning.
    const auto end = encode(">");
    for (const auto* open : {"<", "</"}) {
      auto joint = encode(std::string(">") + open);
      auto begin = encode(open);
      if (joint.size() == 1 && !end.empty() && !begin.empty()) {
        Tokens pieces = end;
        pieces.insert(pieces.end(), begin.begin(), begin.end());
        rules->adjacent.emplace(joint.front(), std::move(pieces));
      }
    }
    rules_ = std::move(rules);
  }

  // A partial opener never selects tool mode. Only mask tokens which
  // would finish the marker AND append an invalid suffix in the same BPE.
  bool active() const { return node_ != kIdle || marker_ == kOpenPrefix; }

  // A nonempty list means allow only these ids. Empty means unconstrained
  // except for blocked_tokens(), e.g. free text inside a parameter.
  Tokens allowed_tokens() const {
    Tokens out;
    if (node_ < 0) return out;
    if (boundary()) out = rules_->space;
    for (auto [id, next] : rules_->nodes[node_].edges) {
      if (available(next)) unique_push(out, id);
    }
    for (const auto& [id, parts] : rules_->adjacent) {
      if (contains(out, parts.front()) && can_accept_token(id))
        unique_push(out, id);
    }
    return out;
  }

  Tokens blocked_tokens() const {
    Tokens out;
    if (node_ == kValue) {
      for (int32_t id = 248044; id <= 248076; ++id) out.push_back(id);
    }
    if (!active()) return out;
    // With the Qwen4 vocabulary the final '>' or '=' of each delimiter
    // starts a new piece, possibly merged with following punctuation.
    if (marker_ == kOpenPrefix || marker_ == kParamEnd ||
        marker_ == "</function") {
      for (auto id : rules_->vocab->greater)
        if (!can_accept_token(id)) out.push_back(id);
    }
    if (marker_ == "<parameter" || marker_ == "<function") {
      const auto& ids = rules_->vocab->equal;
      out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
  }

  bool can_accept_token(int32_t token) const {
    if (token < 0) return false;
    if (!active()) return true;
    auto it = rules_->adjacent.find(token);
    if (it == rules_->adjacent.end()) return can_accept_part(token);
    auto trial = *this;
    return trial.accept_parts(it->second);
  }

  // A rejected token never mutates the cursor. Commit actual sampled tokens
  // only; speculative prefixes should use independent copies.
  bool accept_token(int32_t token) {
    if (!active()) return accept_part(token);
    auto it = rules_->adjacent.find(token);
    if (it == rules_->adjacent.end()) return accept_part(token);
    auto trial = *this;
    if (!trial.accept_parts(it->second)) return false;
    *this = std::move(trial);
    return true;
  }

 private:
  bool accept_parts(const Tokens& parts) {
    for (auto id : parts) {
      if (!accept_part(id)) return false;
    }
    return true;
  }

  static constexpr std::string_view kOpenPrefix = "<tool_call";
  static constexpr std::string_view kParamEnd = "</parameter";

  std::string_view piece(int32_t id) const {
    if (id == kOpen) return "<tool_call>";
    if (id == kClose) return "</tool_call>";
    const auto& pieces = rules_->vocab->pieces;
    if (static_cast<size_t>(id) >= pieces.size()) return {};
    return pieces[id];
  }

  // Match the gateway's equal-length backtick delimiters across delta
  // boundaries. A tool example inside inline or fenced code is just text.
  bool in_code(char c) {
    if (c == 96) {
      ++ticks_;
      return true;
    }
    if (ticks_) {
      if (!code_)
        code_ = ticks_;
      else if (ticks_ == code_)
        code_ = 0;
      ticks_ = 0;
    }
    return code_ != 0;
  }

  void consume_text(std::string_view bytes) {
    for (char c : bytes) {
      if (node_ == kIdle && in_code(c)) {
        marker_.clear();
        continue;
      }
      if (c == '<') {
        marker_ = "<";
      } else if (!marker_.empty()) {
        if (c == '>' && (marker_ == kOpenPrefix || marker_ == kParamEnd)) {
          node_ = node_ == kIdle ? 0 : body_;
          marker_.clear();
          return;
        }
        marker_ += c;
        auto matches = [&](std::string_view prefix) {
          return prefix.substr(0, marker_.size()) == marker_;
        };
        if (node_ == kIdle ? !matches(kOpenPrefix)
                           : !(matches(kParamEnd) || matches("<parameter") ||
                               matches("<function") || matches("</function")))
          marker_.clear();
      }
    }
  }

  bool can_accept_part(int32_t token) const {
    if (token < 0) return false;
    if (node_ == kIdle || node_ == kValue) {
      if (!rules_) return true;
      if (node_ == kValue && token >= 248044 && token <= 248076) return false;
      if (marker_.empty()) return true;
      const auto bytes = piece(token);
      if (bytes.empty()) return true;
      if (bytes.front() == '=')
        return marker_ != "<parameter" && marker_ != "<function";
      if (bytes.front() != '>') return true;
      if (marker_ == "</function") return false;
      if (marker_ != kOpenPrefix && marker_ != kParamEnd) return true;
      // Adjacent tags are checked atomically by accept_parts().
      return bytes.find_first_not_of(" \t\n\r", 1) == std::string_view::npos;
    }
    if (boundary() && contains(rules_->space, token)) return true;
    const auto& edges = rules_->nodes[node_].edges;
    const auto it = edges.find(token);
    return it != edges.end() && available(it->second);
  }

  bool accept_part(int32_t token) {
    if (!can_accept_part(token)) return false;
    if (node_ == kIdle || node_ == kValue) {
      if (rules_) consume_text(piece(token));
      return true;
    }
    if (boundary() && contains(rules_->space, token)) return true;
    node_ = rules_->nodes[node_].edges.at(token);
    const auto& n = rules_->nodes[node_];
    switch (n.action) {
      case Action::Continue:
        break;
      case Action::Function:
        body_ = node_ = n.index;
        break;
      case Action::Parameter:
        used_.push_back(n.index);
        node_ = kValue;
        break;
      case Action::EndFunction:
        node_ = n.index;
        break;
      case Action::Done:
        body_ = node_ = kIdle;
        used_.clear();
        break;
    }
    return true;
  }

  static constexpr int32_t kOpen = 248058;
  static constexpr int32_t kClose = 248059;
  static constexpr int kIdle = -1;
  static constexpr int kValue = -2;

  enum class Action { Continue, Function, Parameter, EndFunction, Done };

  struct Node {
    std::unordered_map<int32_t, int> edges;
    Action action = Action::Continue;
    int index = -1;
    // Prune branches leading exclusively to already emitted parameters.
    bool unconditional = false;
    std::vector<int> parameters;
  };

  struct Rules {
    std::vector<Node> nodes;
    Tokens space;
    std::shared_ptr<const Vocabulary> vocab;
    std::unordered_map<int32_t, Tokens> adjacent;

    int add_node() {
      nodes.emplace_back();
      return static_cast<int>(nodes.size() - 1);
    }

    void add_edge(int start, const Tokens& ids, Action action, int index = -1) {
      if (ids.empty()) return;
      int cur = start;
      for (auto id : ids) {
        auto it = nodes[cur].edges.find(id);
        if (it == nodes[cur].edges.end()) {
          const auto next = add_node();
          nodes[cur].edges.emplace(id, next);
          cur = next;
        } else {
          cur = it->second;
        }
        if (action == Action::Parameter) {
          unique_push(nodes[cur].parameters, index);
        } else {
          nodes[cur].unconditional = true;
        }
      }
      nodes[cur].action = action;
      nodes[cur].index = index;
    }
  };

  bool boundary() const { return node_ == 0 || node_ == 1 || node_ == body_; }

  bool available(int next) const {
    const auto& n = rules_->nodes[next];
    return n.unconditional ||
           std::any_of(n.parameters.begin(),
                       n.parameters.end(),
                       [&](int index) { return !contains(used_, index); });
  }

  template <typename T>
  static bool contains(const std::vector<T>& v, const T& item) {
    return std::find(v.begin(), v.end(), item) != v.end();
  }

  template <typename T>
  static bool unique_push(std::vector<T>& v, const T& item) {
    if (contains(v, item)) return false;
    v.push_back(item);
    return true;
  }

  static bool starts_with(const Tokens& v, const Tokens& prefix) {
    return v.size() >= prefix.size() &&
           std::equal(prefix.begin(), prefix.end(), v.begin());
  }

  std::shared_ptr<const Rules> rules_;
  int node_ = kIdle;
  int body_ = kIdle;
  std::vector<int> used_;
  std::string marker_;
  size_t ticks_ = 0;
  size_t code_ = 0;
};

}  // namespace xllm
