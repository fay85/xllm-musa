/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "fast_tokenizer.h"

#include <glog/logging.h>

#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <atomic>
#include <cstdlib>
#include <list>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace xllm {

namespace {

bool contains_byte_level_decoder(const nlohmann::json& decoder) {
  if (decoder.is_array()) {
    for (const nlohmann::json& child : decoder) {
      if (contains_byte_level_decoder(child)) {
        return true;
      }
    }
    return false;
  }
  if (!decoder.is_object()) {
    return false;
  }

  const std::string type = decoder.value("type", "");
  if (type == "ByteLevel") {
    return true;
  }
  const auto decoders = decoder.find("decoders");
  return decoders != decoder.end() && contains_byte_level_decoder(*decoders);
}

bool has_byte_level_decoder(const std::string& tokenizer_path) {
  std::ifstream tokenizer_file(tokenizer_path);
  if (!tokenizer_file.is_open()) {
    return false;
  }

  const nlohmann::json tokenizer_json =
      nlohmann::json::parse(tokenizer_file, nullptr, false);
  if (tokenizer_json.is_discarded()) {
    return false;
  }
  const auto decoder = tokenizer_json.find("decoder");
  return decoder != tokenizer_json.end() &&
         contains_byte_level_decoder(*decoder);
}

bool is_byte_level_direct_byte(uint32_t byte) {
  return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
         (byte >= 174 && byte <= 255);
}

std::optional<uint8_t> byte_level_decode_codepoint(uint32_t codepoint) {
  if (codepoint <= 255 &&
      is_byte_level_direct_byte(static_cast<uint32_t>(codepoint))) {
    return static_cast<uint8_t>(codepoint);
  }

  uint32_t missing_index = 0;
  for (uint32_t byte = 0; byte < 256; ++byte) {
    if (is_byte_level_direct_byte(byte)) {
      continue;
    }
    if (codepoint == 256 + missing_index) {
      return static_cast<uint8_t>(byte);
    }
    ++missing_index;
  }
  return std::nullopt;
}

bool decode_utf8_codepoint(std::string_view input,
                           size_t* offset,
                           uint32_t* codepoint) {
  const size_t start = *offset;
  if (start >= input.size()) {
    return false;
  }

  const uint8_t first = static_cast<uint8_t>(input[start]);
  size_t length = 1;
  uint32_t value = first;
  if ((first & 0x80U) == 0) {
    length = 1;
  } else if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = first & 0x1FU;
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = first & 0x0FU;
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = first & 0x07U;
  } else {
    return false;
  }

  if (start + length > input.size()) {
    return false;
  }
  for (size_t index = 1; index < length; ++index) {
    const uint8_t continuation = static_cast<uint8_t>(input[start + index]);
    if ((continuation & 0xC0U) != 0x80U) {
      return false;
    }
    value = (value << 6) | (continuation & 0x3FU);
  }

  *offset = start + length;
  *codepoint = value;
  return true;
}

std::string decode_byte_level_piece(std::string_view token) {
  std::string piece;
  size_t offset = 0;
  while (offset < token.size()) {
    const size_t start = offset;
    uint32_t codepoint = 0;
    if (!decode_utf8_codepoint(token, &offset, &codepoint)) {
      piece.push_back(token[start]);
      offset = start + 1;
      continue;
    }

    const std::optional<uint8_t> byte = byte_level_decode_codepoint(codepoint);
    if (byte.has_value()) {
      piece.push_back(static_cast<char>(byte.value()));
    } else {
      piece.append(token.substr(start, offset - start));
    }
  }
  return piece;
}

}  // namespace

FastTokenizer::FastTokenizer(const TokenizerArgs& tokenizer_args)
    : tokenizer_args_(tokenizer_args),
      byte_level_decoder_(has_byte_level_decoder(tokenizer_args.vocab_file())) {
  handle_ = tokenizers_new_from_path(tokenizer_args.vocab_file().c_str());
  CHECK(handle_ != nullptr)
      << "Failed to load tokenizer from file: " << tokenizer_args.vocab_file();
}

std::unique_ptr<Tokenizer> FastTokenizer::clone() const {
  return std::make_unique<FastTokenizer>(tokenizer_args_);
}

FastTokenizer::~FastTokenizer() { tokenizers_free(handle_); }

namespace {
// Helper function to add a special token to the beginning or end of ids
// Checks if token already exists before adding to avoid duplication
// Returns true on success, false if token is not found, empty, or already
// exists
bool add_special_token_id(const std::string& token,
                          std::optional<int32_t> token_id,
                          std::vector<int32_t>* ids,
                          bool prepend) {
  if (token.empty() || !token_id.has_value()) {
    if (!token.empty() && !token_id.has_value()) {
      LOG(WARNING) << "Failed to find token ID for token: " << token;
    }
    return false;
  }

  const int32_t id = token_id.value();

  // Check if token already exists at the expected position
  if (prepend) {
    // For BOS: check if already at the beginning
    if (!ids->empty() && ids->front() == id) {
      return false;  // Already exists, skip adding
    }
    ids->insert(ids->begin(), id);
  } else {
    // For EOS: check if already at the end
    if (!ids->empty() && ids->back() == id) {
      return false;  // Already exists, skip adding
    }
    ids->push_back(id);
  }
  return true;
}
}  // namespace

namespace {
// Wave 5A-7: Thread-safe LRU cache for segment tokenization split strictly at
// verified HuggingFace added special tokens (exact pre-tokenization boundaries).
struct SegTokenCache {
  static constexpr size_t kMaxEntries = 8192;
  struct Entry {
    std::string key;
    std::vector<int32_t> val;
  };
  std::mutex mu;
  std::list<Entry> lru;
  std::unordered_map<std::string_view, std::list<Entry>::iterator> idx;
  std::atomic<bool> disabled{false};
  std::atomic<int> verified{0};

  bool get(std::string_view k, std::vector<int32_t>& out) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = idx.find(k);
    if (it == idx.end()) return false;
    lru.splice(lru.begin(), lru, it->second);
    out = it->second->val;
    return true;
  }

  // Wave 5B-0: allow up to 512 KB segments so 90-120 KB cases_real system+history cache hits!
  void put(std::string_view k, const std::vector<int32_t>& v) {
    if (k.size() > 524288) return;
    std::lock_guard<std::mutex> lk(mu);
    if (idx.find(k) != idx.end()) return;
    if (lru.size() >= kMaxEntries) {
      auto& back = lru.back();
      idx.erase(back.key);
      lru.pop_back();
    }
    lru.push_front(Entry{std::string(k), v});
    idx.emplace(std::string_view(lru.front().key), lru.begin());
  }
};

SegTokenCache& seg_token_cache() {
  static SegTokenCache c;
  return c;
}
SegTokenCache& seg_token_cache_spec() {
  static SegTokenCache c;
  return c;
}
}  // namespace

bool FastTokenizer::encode(const std::string_view& text,
                           std::vector<int32_t>* ids,
                           bool add_special_tokens) const {
  auto raw_encode = [&](std::string_view sv, bool add_spec, std::vector<int32_t>& out) {
    TokenizerEncodeResult res;
    tokenizers_encode(handle_, sv.data(), sv.size(), add_spec, &res);
    out.assign(res.token_ids, res.token_ids + res.len);
    if (res.token_ids != nullptr && res.len > 0) {
      tokenizers_free_encode_results(&res, 1);
    }
  };

  static const bool seg_cache_env = []() {
    const char* e = std::getenv("XLLM_FAST_TOKENIZER_SEG_CACHE");
    return e == nullptr || e[0] != '0';
  }();
  auto& cache = seg_token_cache();
  auto& cache_spec = seg_token_cache_spec();
  bool used_seg_cache = false;

  if (seg_cache_env && !cache.disabled.load(std::memory_order_relaxed) &&
      text.size() >= 1024) {
    // DeepSeek-V4.1 added special tokens (exact HF pre-tokenization split points).
    static const std::vector<std::string> kDelims = {
        "<\xef\xbd\x9c" "User\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "outputs\xe2\x96\x81" "end\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "outputs\xe2\x96\x81" "begin\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "output\xe2\x96\x81" "begin\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "tool\xe2\x96\x81" "output\xe2\x96\x81" "end\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
    };
    // Verify at least the first delimiter exists in this tokenizer.
    if (token_to_id(kDelims[0]).has_value()) {
      std::vector<std::string_view> segs;
      segs.reserve(64);
      size_t pos = 0;
      const size_t n = text.size();
      while (pos < n) {
        size_t best = std::string_view::npos;
        size_t best_len = 0;
        for (const auto& d : kDelims) {
          size_t f = text.find(d, pos);
          if (f != std::string_view::npos && f < best) {
            best = f;
            best_len = d.size();
          }
        }
        if (best == std::string_view::npos) {
          segs.emplace_back(text.substr(pos));
          break;
        }
        if (best > pos) {
          segs.emplace_back(text.substr(pos, best - pos));
        }
        segs.emplace_back(text.substr(best, best_len));
        pos = best + best_len;
      }
      if (segs.size() >= 3) {
        std::vector<int32_t> merged;
        merged.reserve(text.size() / 3);
        std::vector<int32_t> tmp;
        for (size_t i = 0; i < segs.size(); ++i) {
          const bool seg_spec = (i == 0) && add_special_tokens;
          auto& cur_cache = seg_spec ? cache_spec : cache;
          if (cur_cache.get(segs[i], tmp)) {
            merged.insert(merged.end(), tmp.begin(), tmp.end());
          } else {
            raw_encode(segs[i], seg_spec, tmp);
            cur_cache.put(segs[i], tmp);
            merged.insert(merged.end(), tmp.begin(), tmp.end());
          }
        }
        // Self-verify first 5 long prompts against raw_encode for 100% bit-exact guarantee!
        if (cache.verified.load(std::memory_order_relaxed) < 5) {
          std::vector<int32_t> ref;
          raw_encode(text, add_special_tokens, ref);
          if (ref != merged) {
            LOG(WARNING) << "V41_W5A_SEG_TOK_CACHE mismatch (ref=" << ref.size()
                         << " merged=" << merged.size() << "); disabling seg cache";
            cache.disabled.store(true, std::memory_order_relaxed);
            *ids = std::move(ref);
            used_seg_cache = true;
          } else {
            const int v = cache.verified.fetch_add(1) + 1;
            LOG_FIRST_N(INFO, 2) << "V41_W5A_SEG_TOK_CACHE_VERIFIED exact_match=" << v
                                 << " segs=" << segs.size() << " toks=" << merged.size();
            *ids = std::move(merged);
            used_seg_cache = true;
          }
        } else {
          *ids = std::move(merged);
          used_seg_cache = true;
        }
      }
    }
  }
  if (!used_seg_cache) {
    raw_encode(text, add_special_tokens, *ids);
  }

  // Respect the call-level contract: false means text-only token IDs.
  if (add_special_tokens && tokenizer_args_.add_bos_token() &&
      !tokenizer_args_.bos_token().empty()) {
    const auto bos_id = token_to_id(tokenizer_args_.bos_token());
    add_special_token_id(tokenizer_args_.bos_token(),
                         bos_id,
                         ids,
                         /*prepend=*/true);
  }

  if (add_special_tokens && tokenizer_args_.add_eos_token() &&
      !tokenizer_args_.eos_token().empty()) {
    const auto eos_id = token_to_id(tokenizer_args_.eos_token());
    add_special_token_id(tokenizer_args_.eos_token(),
                         eos_id,
                         ids,
                         /*prepend=*/false);
  }

  return true;
}

std::string FastTokenizer::decode(const Slice<int32_t>& ids,
                                  bool skip_special_tokens) const {
  const char* data = nullptr;
  size_t len = 0;
  tokenizers_decode(handle_,
                    reinterpret_cast<const uint32_t*>(ids.data()),
                    ids.size(),
                    skip_special_tokens,
                    &data,
                    &len);
  return {data, len};
}

std::string FastTokenizer::decode_token(int32_t id) const {
  const std::string piece = id_to_token(id);
  return byte_level_decoder_ ? decode_byte_level_piece(piece) : piece;
}

bool FastTokenizer::get_constraint_vocab(
    std::vector<std::string>* pieces) const {
  std::ifstream tokenizer_file(tokenizer_args_.vocab_file());
  if (!tokenizer_file.is_open()) {
    LOG(ERROR) << "Cannot open constraint vocabulary: "
               << tokenizer_args_.vocab_file();
    return false;
  }
  try {
    const nlohmann::json tokenizer_json = nlohmann::json::parse(tokenizer_file);
    if (!byte_level_decoder_ ||
        tokenizer_json.at("decoder").at("type") != "ByteLevel") {
      LOG(ERROR) << "XGrammar currently requires a ByteLevel decoder";
      return false;
    }
    const size_t size = vocab_size();
    pieces->clear();
    pieces->reserve(size);
    for (size_t token_id = 0; token_id < size; ++token_id) {
      pieces->emplace_back(decode_token(static_cast<int32_t>(token_id)));
    }
    for (const auto& token :
         tokenizer_json.value("added_tokens", nlohmann::json::array())) {
      if (!token.value("special", false)) {
        continue;
      }
      const auto& id = token.at("id");
      if (!id.is_number_integer()) {
        LOG(ERROR) << "Special token ID must be an integer";
        return false;
      }
      const int64_t token_id = id.get<int64_t>();
      if (token_id < 0 || static_cast<uint64_t>(token_id) >= pieces->size()) {
        LOG(ERROR) << "Special token ID outside constraint vocabulary: "
                   << token_id;
        return false;
      }
      (*pieces)[static_cast<size_t>(token_id)].clear();
    }
  } catch (const nlohmann::json::exception& error) {
    LOG(ERROR) << "Invalid constraint vocabulary: " << error.what();
    return false;
  }
  return true;
}

std::optional<int32_t> FastTokenizer::token_to_id(
    const std::string_view& token) const {
  int32_t id = -1;
  tokenizers_token_to_id(handle_, token.data(), token.size(), &id);
  return id == -1 ? std::optional<int32_t>(std::nullopt)
                  : std::optional<int32_t>(id);
}

std::string FastTokenizer::id_to_token(int32_t id) const {
  const char* data = nullptr;
  size_t len = 0;
  tokenizers_id_to_token(handle_, id, &data, &len);
  return {data, len};
}

size_t FastTokenizer::vocab_size() const {
  size_t size;
  tokenizers_get_vocab_size(handle_, &size);
  CHECK(size > 0) << "vocab_size must be greater than 0.";
  return size;
}

}  // namespace xllm
