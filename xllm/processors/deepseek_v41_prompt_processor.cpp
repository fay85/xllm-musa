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

#include "processors/deepseek_v41_prompt_processor.h"

#include <absl/strings/str_replace.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/framework/tokenizer/tokenizer.h"
#include "core/util/utils.h"

namespace xllm {

namespace {

// Role codes matching vllm mm_preprocess.py (IMAGE_START..IMAGE_END).
enum class ImageBlockRole : char {
  START = 0,
  PAD = 1,
  IMAGE = 2,
  NEWLINE = 3,
  END = 4,
};

// Undo the chat template's protection of escaped `\<image>` text. This must
// happen after the image-placeholder scan, otherwise the restored alias would
// be expanded as a real image marker.
void restore_image_literals(std::string& prompt) {
  prompt = absl::StrReplaceAll(
      prompt, {{kDeepseekV41ImageLiteralSentinel, kDeepseekV41ImageAlias}});
}

int64_t reading_order_token_count(int64_t n_vit_h,
                                  int64_t n_vit_w,
                                  int64_t downsample_ratio) {
  const int64_t n_llm_h = util::ceil_div(n_vit_h, downsample_ratio);
  const int64_t n_llm_w = util::ceil_div(n_vit_w, downsample_ratio);
  return 2 + n_llm_h * (n_llm_w + 1);
}

}  // namespace

// `process` locates both placeholders with `std::string::find`. An empty needle
// matches at `begin` on every iteration (pos == begin, matched_len == 0), so
// `begin` never advances and the loop spins forever; a shorter-than-begin match
// would also make `pos - begin` underflow. Both placeholders are non-empty
// literals in `core/common/constants.h`, so pin that invariant at compile time
// rather than relying on the find loop to detect it at request time.
static_assert(sizeof(kDeepseekV41ImagePlaceholder) > 1,
              "DeepSeek-V4.1 image placeholder must be non-empty");
static_assert(
    sizeof(kDeepseekV41ReadingOrderImagePlaceholder) > 1,
    "DeepSeek-V4.1 reading-order image placeholder must be non-empty");
static_assert(sizeof(kDeepseekV41ImageAlias) > 1,
              "DeepSeek-V4.1 image alias must be non-empty");
static_assert(sizeof(kDeepseekV41ImageLiteralSentinel) > 1,
              "DeepSeek-V4.1 image literal sentinel must be non-empty");

std::string resolve_deepseek_v41_image_token(const Tokenizer& tokenizer,
                                             int32_t image_token_id) {
  if (image_token_id < 0) {
    return "";
  }
  const std::string by_id = tokenizer.id_to_token(image_token_id);
  if (!by_id.empty()) {
    const std::optional<int32_t> roundtrip = tokenizer.token_to_id(by_id);
    if (roundtrip.has_value() && *roundtrip == image_token_id) {
      return by_id;
    }
  }
  const std::string decoded = tokenizer.decode_token(image_token_id);
  if (!decoded.empty()) {
    const std::optional<int32_t> roundtrip = tokenizer.token_to_id(decoded);
    if (roundtrip.has_value() && *roundtrip == image_token_id) {
      return decoded;
    }
  }
  const std::optional<int32_t> legacy_id =
      tokenizer.token_to_id(kDeepseekV41ImagePlaceholder);
  if (legacy_id.has_value() && *legacy_id == image_token_id) {
    return kDeepseekV41ImagePlaceholder;
  }
  const std::optional<int32_t> reading_order_id =
      tokenizer.token_to_id(kDeepseekV41ReadingOrderImagePlaceholder);
  if (reading_order_id.has_value() && *reading_order_id == image_token_id) {
    return kDeepseekV41ReadingOrderImagePlaceholder;
  }
  return "";
}

bool uses_deepseek_v41_compress_pad_layout(const Tokenizer& tokenizer,
                                           int32_t image_token_id) {
  if (image_token_id < 0) {
    return false;
  }
  const std::optional<int32_t> pad_id =
      tokenizer.token_to_id(kDeepseekV41ImagePadPlaceholder);
  return pad_id.has_value() && *pad_id == image_token_id + 1;
}

bool uses_deepseek_v41_reading_order_layout(const Tokenizer& tokenizer,
                                            int32_t image_token_id) {
#if defined(USE_MUSA)
  if (image_token_id < 0 ||
      uses_deepseek_v41_compress_pad_layout(tokenizer, image_token_id)) {
    return false;
  }
  const std::optional<int32_t> reading_order_id =
      tokenizer.token_to_id(kDeepseekV41ReadingOrderImagePlaceholder);
  return reading_order_id.has_value() && *reading_order_id == image_token_id &&
         resolve_deepseek_v41_image_token(tokenizer, image_token_id) ==
             kDeepseekV41ReadingOrderImagePlaceholder;
#else
  (void)tokenizer;
  (void)image_token_id;
  return false;
#endif
}

bool validate_deepseek_v41_tokenizer_binding(const Tokenizer& tokenizer,
                                             int32_t image_token_id) {
  if (image_token_id < 0) {
    return true;
  }
  const std::optional<int32_t> native_id =
      tokenizer.token_to_id(kDeepseekV41ImagePlaceholder);
  if (native_id.has_value() && *native_id == image_token_id &&
      uses_deepseek_v41_compress_pad_layout(tokenizer, image_token_id)) {
    return true;
  }
#if defined(USE_MUSA)
  return uses_deepseek_v41_reading_order_layout(tokenizer, image_token_id);
#else
  return false;
#endif
}

DeepseekV41PromptProcessor::DeepseekV41PromptProcessor(const ModelArgs& args)
    : DeepseekV41PromptProcessor(args, /*tokenizer=*/nullptr) {}

DeepseekV41PromptProcessor::DeepseekV41PromptProcessor(
    const ModelArgs& args,
    [[maybe_unused]] const Tokenizer* tokenizer) {
  image_token_id_ = args.image_token_id();
  image_pad_id_ = image_token_id_ >= 0 ? image_token_id_ + 1 : -1;
  if (args.mm_downsample_ratio() > 0) {
    downsample_ratio_ = args.mm_downsample_ratio();
  }
#if defined(USE_MUSA)
  if (tokenizer != nullptr &&
      uses_deepseek_v41_reading_order_layout(*tokenizer, image_token_id_)) {
    emit_image_token_ = kDeepseekV41ReadingOrderImagePlaceholder;
    use_compress_pad_layout_ = false;
    image_pad_id_ = -1;
    LOG(INFO) << "DeepseekV41PromptProcessor: image_token_id="
              << image_token_id_ << ", emit_token='" << emit_image_token_
              << "', layout=reading_order";
  }
#endif
}

std::vector<char> DeepseekV41PromptProcessor::image_block_roles(
    int64_t n_vit_h,
    int64_t n_vit_w) const {
  const int64_t r = downsample_ratio_;
  const int64_t n_llm_h = util::ceil_div(n_vit_h, r);
  const int64_t n_llm_w = util::ceil_div(n_vit_w, r);
  const int64_t pad_h = n_llm_h % 2;
  const int64_t rows = n_llm_h + pad_h;
  const int64_t row_len = n_llm_w + 1;
  const int64_t pad_last = (((rows / 2) * row_len) % 2) * 2;

  // Pre-reorder types (row-major over the padded rows).
  std::vector<char> pre;
  pre.reserve(rows * row_len);
  for (int64_t i = 0; i < n_llm_h; ++i) {
    for (int64_t j = 0; j < n_llm_w; ++j) {
      pre.push_back(static_cast<char>(ImageBlockRole::IMAGE));
    }
    pre.push_back(static_cast<char>(ImageBlockRole::NEWLINE));
  }
  for (int64_t i = 0; i < row_len * pad_h; ++i) {
    pre.push_back(static_cast<char>(ImageBlockRole::PAD));
  }

  // Row-pair interleave: arange(rows*row_len).view(rows/2, 2, row_len)
  // .transpose(1, 2).reshape(-1).
  std::vector<int64_t> order;
  order.reserve(rows * row_len);
  for (int64_t a = 0; a < rows / 2; ++a) {
    for (int64_t c = 0; c < row_len; ++c) {
      for (int64_t b = 0; b < 2; ++b) {
        order.push_back((a * 2 + b) * row_len + c);
      }
    }
  }

  std::vector<char> roles;
  roles.reserve(rows * row_len + 2);
  roles.push_back(static_cast<char>(ImageBlockRole::START));
  for (int64_t o : order) {
    roles.push_back(pre[o]);
  }
  for (int64_t i = 0; i < pad_last; ++i) {
    roles.push_back(static_cast<char>(ImageBlockRole::PAD));
  }
  roles.push_back(static_cast<char>(ImageBlockRole::END));
  return roles;
}

int32_t DeepseekV41PromptProcessor::block_sentinel_count(
    const torch::Tensor& grid_thw) const {
  if (!grid_thw.defined() || grid_thw.numel() < 2) {
    return -1;
  }
  auto grid = grid_thw.to(torch::kCPU).to(torch::kLong).contiguous();
  const int64_t* g = grid.data_ptr<int64_t>();
  const int64_t n_vit_h = g[grid.numel() - 2];
  const int64_t n_vit_w = g[grid.numel() - 1];
  if (!use_compress_pad_layout_) {
    return static_cast<int32_t>(
        reading_order_token_count(n_vit_h, n_vit_w, downsample_ratio_));
  }
  int32_t cnt = 0;
  for (char role : image_block_roles(n_vit_h, n_vit_w)) {
    if (role != static_cast<char>(ImageBlockRole::PAD)) {
      ++cnt;
    }
  }
  return cnt;
}

bool DeepseekV41PromptProcessor::process(std::string& prompt,
                                         const MMData& mm_data) {
  torch::Tensor image_grid;
  if (auto res = mm_data.get<torch::Tensor>("image_grid_thw")) {
    image_grid = res.value();
  }
  if (!image_grid.defined()) {
    restore_image_literals(prompt);
    return true;
  }
  auto grid = image_grid.cpu().to(torch::kLong);
  if (grid.dim() == 1) {
    grid = grid.reshape({1, -1});
  }
  const int64_t grid_cols = grid.size(1);
  if (grid_cols < 2) {
    LOG(ERROR) << "DeepSeek-V4.1 image_grid_thw needs at least 2 columns "
                  "[n_vit_h, n_vit_w], got "
               << grid_cols;
    return false;
  }

  const int64_t num_images = grid.size(0);
  const std::vector<std::string_view> placeholders =
      deepseek_v41_image_placeholders(use_compress_pad_layout_);
  auto find_next_placeholder = [&](size_t from, size_t& matched_len) -> size_t {
    size_t best_pos = std::string::npos;
    matched_len = 0;
    for (const std::string_view placeholder : placeholders) {
      const size_t candidate = prompt.find(placeholder, from);
      if (candidate < best_pos) {
        best_pos = candidate;
        matched_len = placeholder.size();
      }
    }
    return best_pos;
  };
  std::string data;
  data.reserve(prompt.size() * 2);
  int64_t image_index = 0;
  size_t begin = 0;
  while (image_index < num_images) {
    size_t matched_len = 0;
    const size_t pos = find_next_placeholder(begin, matched_len);
    if (pos == std::string::npos) {
      break;
    }
    data.append(prompt, begin, pos - begin);
    // Read the trailing two columns (n_vit_h, n_vit_w) so the layout stays
    // consistent with block_sentinel_count and the Python `encode` side even
    // if the grid later grows a leading THW column.
    const int64_t n_vit_h = grid[image_index][grid_cols - 2].item<int64_t>();
    const int64_t n_vit_w = grid[image_index][grid_cols - 1].item<int64_t>();
    if (use_compress_pad_layout_) {
      for (char role : image_block_roles(n_vit_h, n_vit_w)) {
        data.append(role == static_cast<char>(ImageBlockRole::PAD)
                        ? image_pad_token_
                        : emit_image_token_);
      }
    } else {
      const int64_t n_tokens =
          reading_order_token_count(n_vit_h, n_vit_w, downsample_ratio_);
      for (int64_t token_idx = 0; token_idx < n_tokens; ++token_idx) {
        data.append(emit_image_token_);
      }
    }
    ++image_index;
    begin = pos + matched_len;
  }
  if (begin < prompt.size()) {
    size_t dummy_len = 0;
    const size_t leftover = find_next_placeholder(begin, dummy_len);
    if (leftover == std::string::npos) {
      data.append(prompt, begin, std::string::npos);
    } else {
      // Surplus placeholders: the prompt carries more markers than images. This
      // happens when a caller puts a marker in the text and the chat template
      // also injects one per image_url. A leftover native placeholder would
      // tokenize to the image sentinel id with no matching embed row, so strip
      // every unmatched placeholder from the tail instead of crashing later.
      std::string tail = prompt.substr(begin);
      size_t stripped_native = 0;
      size_t stripped_alias = 0;
      for (const std::string_view placeholder : placeholders) {
        for (size_t pos = 0;
             (pos = tail.find(placeholder, pos)) != std::string::npos;) {
          tail.erase(pos, placeholder.size());
          if (placeholder == kDeepseekV41ImageAlias) {
            ++stripped_alias;
          } else {
            ++stripped_native;
          }
        }
      }
      LOG(WARNING) << "DeepSeek-V4.1 prompt carries more image placeholders "
                      "than the "
                   << num_images << " image(s) in the request; stripped "
                   << (stripped_native + stripped_alias)
                   << " surplus placeholder(s) from the tail ("
                   << stripped_native << " native, " << stripped_alias
                   << " alias). A stripped placeholder would tokenize to the "
                      "image sentinel id with no matching embed row, so the "
                      "prompt is silently corrected; edit it if that is "
                      "unintended.";
      data += tail;
    }
  }
  // Every image must consume exactly one placeholder: a shortfall would leave
  // the surplus images without any span and silently drop their embeddings.
  if (image_index != num_images) {
    LOG(ERROR) << "DeepSeek-V4.1 prompt carries " << num_images
               << " image(s) but only " << image_index
               << " image placeholder(s); each image needs one '"
               << image_alias_ << "' or '" << emit_image_token_
               << "' placeholder. Rejecting the request instead of silently "
                  "dropping images.";
    return false;
  }
  prompt = std::move(data);
  restore_image_literals(prompt);
  return true;
}

namespace {

uint64_t hash_prompt_segment(const std::string& text, bool add_special) {
  uint64_t hash = add_special ? 0x9e3779b97f4a7c15ULL : 0xc2b2ae3d27d4eb4fULL;
  const auto* data = reinterpret_cast<const unsigned char*>(text.data());
  size_t remaining = text.size();
  hash ^= static_cast<uint64_t>(remaining) * 0xbf58476d1ce4e5b9ULL;
  while (remaining >= 8) {
    uint64_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    hash ^= value;
    hash *= 0x94d049bb133111ebULL;
    hash ^= hash >> 31;
    data += 8;
    remaining -= 8;
  }
  uint64_t tail = 0;
  for (size_t i = 0; i < remaining; ++i) {
    tail |= static_cast<uint64_t>(data[i]) << (i * 8);
  }
  hash ^= tail;
  hash *= 0xbf58476d1ce4e5b9ULL;
  return hash ^ (hash >> 27);
}

size_t find_prompt_placeholder(
    const std::string& prompt,
    const std::vector<std::string_view>& placeholders,
    size_t from,
    size_t& matched_len) {
  size_t best = std::string::npos;
  matched_len = 0;
  for (const std::string_view placeholder : placeholders) {
    const size_t pos = prompt.find(placeholder, from);
    if (pos < best) {
      best = pos;
      matched_len = placeholder.size();
    }
  }
  return best;
}

}  // namespace

std::vector<std::string_view> DeepseekV41PromptProcessor::image_placeholders()
    const {
  auto placeholders = deepseek_v41_image_placeholders(use_compress_pad_layout_);
  if (!emit_image_token_.empty() &&
      std::find(placeholders.begin(), placeholders.end(), emit_image_token_) ==
          placeholders.end()) {
    placeholders.emplace_back(emit_image_token_);
  }
  return placeholders;
}

void DeepseekV41PromptProcessor::bind_segment_cache(
    const Tokenizer* tokenizer) const {
  std::lock_guard<std::mutex> lock(seg_cache_mu_);
  if (tokenizer != seg_cache_tokenizer_) {
    seg_cache_.clear();
    seg_cache_lru_.clear();
    seg_cache_bytes_ = 0;
    seg_cache_tokenizer_ = tokenizer;
    seg_cache_delim_probed_ = false;
    seg_cache_delim_mask_ = 0;
  }
}

bool DeepseekV41PromptProcessor::encode_atom_cached(
    std::string atom,
    bool add_special,
    const Tokenizer* tokenizer,
    std::vector<int32_t>* output) const {
  if (atom.empty() && !add_special) {
    return true;
  }
  const uint64_t key = hash_prompt_segment(atom, add_special);
  {
    std::lock_guard<std::mutex> lock(seg_cache_mu_);
    if (tokenizer != seg_cache_tokenizer_) {
      seg_cache_.clear();
      seg_cache_lru_.clear();
      seg_cache_bytes_ = 0;
      seg_cache_tokenizer_ = tokenizer;
      seg_cache_delim_probed_ = false;
      seg_cache_delim_mask_ = 0;
    }
    const auto it = seg_cache_.find(key);
    if (it != seg_cache_.end() && it->second->text == atom &&
        it->second->add_special == add_special) {
      seg_cache_lru_.splice(seg_cache_lru_.begin(), seg_cache_lru_, it->second);
      if (output != nullptr) {
        output->insert(
            output->end(), it->second->ids.begin(), it->second->ids.end());
      }
      return true;
    }
  }
  std::vector<int32_t> ids;
  if (!tokenizer->encode(atom, &ids, add_special)) {
    return false;
  }
  if (output != nullptr) {
    output->insert(output->end(), ids.begin(), ids.end());
  }
  constexpr size_t kMaxSegCacheAtomBytes = 512 * 1024;
  constexpr size_t kMaxSegCacheEntries = 4096;
  constexpr size_t kMaxSegCacheBytes = 64 * 1024 * 1024;
  const size_t entry_bytes = atom.size() + ids.size() * sizeof(int32_t);
  if (atom.size() <= kMaxSegCacheAtomBytes &&
      entry_bytes <= kMaxSegCacheBytes) {
    std::lock_guard<std::mutex> lock(seg_cache_mu_);
    // Another call may have switched tokenizers while encode ran unlocked.
    if (seg_cache_tokenizer_ == tokenizer) {
      const auto existing = seg_cache_.find(key);
      if (existing != seg_cache_.end()) {
        seg_cache_bytes_ -= existing->second->approx_bytes;
        seg_cache_lru_.erase(existing->second);
        seg_cache_.erase(existing);
      }
      while (!seg_cache_lru_.empty() &&
             (seg_cache_.size() >= kMaxSegCacheEntries ||
              seg_cache_bytes_ + entry_bytes > kMaxSegCacheBytes)) {
        const auto& victim = seg_cache_lru_.back();
        seg_cache_bytes_ -= victim.approx_bytes;
        seg_cache_.erase(victim.key);
        seg_cache_lru_.pop_back();
      }
      seg_cache_lru_.push_front(Dsv41SegCacheEntry{
          std::move(atom), std::move(ids), add_special, key, entry_bytes});
      seg_cache_.emplace(key, seg_cache_lru_.begin());
      seg_cache_bytes_ += entry_bytes;
    }
  }
  return true;
}

namespace {
constexpr std::array<std::string_view, 6> kPromptSplitDelimiters = {
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁calls▁end｜>",
    "</think>",
};

bool delimiter_splits_atomically(const Tokenizer* tokenizer,
                                 std::string_view delim) {
  std::vector<int32_t> delim_ids;
  if (!tokenizer->encode(std::string(delim), &delim_ids, false) ||
      delim_ids.size() != 1) {
    return false;
  }
  constexpr std::array<std::pair<std::string_view, std::string_view>, 3>
      kBoundaries = {{{"a", "b"}, {" ", "\n"}, {"\n", " "}}};
  for (const auto& [lhs, rhs] : kBoundaries) {
    std::vector<int32_t> lhs_ids;
    std::vector<int32_t> rhs_ids;
    std::vector<int32_t> merged_ids;
    std::string combined;
    combined.reserve(lhs.size() + delim.size() + rhs.size());
    combined.append(lhs).append(delim).append(rhs);
    if (!tokenizer->encode(std::string(lhs), &lhs_ids, false) ||
        lhs_ids.empty() ||
        !tokenizer->encode(std::string(rhs), &rhs_ids, false) ||
        rhs_ids.empty() || !tokenizer->encode(combined, &merged_ids, false)) {
      return false;
    }
    if (merged_ids.size() !=
        lhs_ids.size() + delim_ids.size() + rhs_ids.size()) {
      return false;
    }
    auto it = merged_ids.begin();
    if (!std::equal(lhs_ids.begin(), lhs_ids.end(), it)) {
      return false;
    }
    it += static_cast<std::ptrdiff_t>(lhs_ids.size());
    if (!std::equal(delim_ids.begin(), delim_ids.end(), it)) {
      return false;
    }
    it += static_cast<std::ptrdiff_t>(delim_ids.size());
    if (!std::equal(rhs_ids.begin(), rhs_ids.end(), it)) {
      return false;
    }
  }
  std::string doubled;
  doubled.reserve(delim.size() * 2);
  doubled.append(delim).append(delim);
  std::vector<int32_t> doubled_ids;
  if (!tokenizer->encode(doubled, &doubled_ids, false) ||
      doubled_ids.size() != 2 || doubled_ids[0] != delim_ids[0] ||
      doubled_ids[1] != delim_ids[0]) {
    return false;
  }
  return true;
}
}  // namespace

uint8_t DeepseekV41PromptProcessor::get_split_delimiter_mask(
    const Tokenizer* tokenizer) const {
  if (tokenizer == nullptr) {
    return 0;
  }
  {
    std::lock_guard<std::mutex> lock(seg_cache_mu_);
    if (seg_cache_tokenizer_ == tokenizer && seg_cache_delim_probed_) {
      return seg_cache_delim_mask_;
    }
  }
  uint8_t mask = 0;
  for (size_t i = 0; i < kPromptSplitDelimiters.size(); ++i) {
    if (delimiter_splits_atomically(tokenizer, kPromptSplitDelimiters[i])) {
      mask |= static_cast<uint8_t>(1u << i);
    }
  }
  {
    std::lock_guard<std::mutex> lock(seg_cache_mu_);
    if (seg_cache_tokenizer_ == tokenizer) {
      seg_cache_delim_mask_ = mask;
      seg_cache_delim_probed_ = true;
    }
  }
  return mask;
}

bool DeepseekV41PromptProcessor::encode_segment_cached(
    std::string segment,
    bool add_special,
    const Tokenizer* tokenizer,
    std::vector<int32_t>* output) const {
  restore_image_literals(segment);
  if (segment.size() <= 2048) {
    return encode_atom_cached(
        std::move(segment), add_special, tokenizer, output);
  }
  const uint8_t delim_mask = get_split_delimiter_mask(tokenizer);
  if (delim_mask == 0) {
    return encode_atom_cached(
        std::move(segment), add_special, tokenizer, output);
  }
  std::array<size_t, kPromptSplitDelimiters.size()> next_pos;
  for (size_t i = 0; i < kPromptSplitDelimiters.size(); ++i) {
    next_pos[i] = ((delim_mask & (1u << i)) != 0)
                      ? segment.find(kPromptSplitDelimiters[i], 1)
                      : std::string::npos;
  }
  size_t begin = 0;
  bool first = add_special;
  while (begin < segment.size()) {
    size_t end = std::string::npos;
    for (const size_t pos : next_pos) {
      end = std::min(end, pos);
    }
    if (end == std::string::npos) {
      end = segment.size();
    }
    if (!encode_atom_cached(
            segment.substr(begin, end - begin), first, tokenizer, output)) {
      return false;
    }
    first = false;
    begin = end;
    if (begin < segment.size()) {
      for (size_t i = 0; i < kPromptSplitDelimiters.size(); ++i) {
        if (next_pos[i] != std::string::npos && next_pos[i] <= begin) {
          next_pos[i] = segment.find(kPromptSplitDelimiters[i], begin + 1);
        }
      }
    }
  }
  return true;
}

void DeepseekV41PromptProcessor::prewarm_prompt_segments(
    const std::string& prompt,
    const Tokenizer* tokenizer) const {
  bind_segment_cache(tokenizer);
  if (tokenizer == nullptr || prompt.empty()) {
    return;
  }
  const auto placeholders = image_placeholders();
  size_t begin = 0;
  bool first = true;
  while (begin < prompt.size()) {
    size_t matched_len = 0;
    const size_t pos =
        find_prompt_placeholder(prompt, placeholders, begin, matched_len);
    const size_t end = pos == std::string::npos ? prompt.size() : pos;
    if (!encode_segment_cached(
            prompt.substr(begin, end - begin), first, tokenizer, nullptr)) {
      return;
    }
    first = false;
    if (pos == std::string::npos) {
      return;
    }
    begin = pos + matched_len;
  }
}

int32_t DeepseekV41PromptProcessor::process_and_tokenize(
    std::string& prompt,
    const MMData& mm_data,
    const Tokenizer* tokenizer,
    std::vector<int32_t>& token_ids) {
  bind_segment_cache(tokenizer);
  if (tokenizer == nullptr || image_token_id_ < 0 ||
      (use_compress_pad_layout_ && image_pad_id_ < 0)) {
    return 0;
  }
  // A tokenizer that appends a special token (such as EOS) would place it
  // inside the prompt if only the first segment used add_special_tokens.
  // Select the existing full-prompt path for that tokenizer configuration.
  std::vector<int32_t> probe_special;
  std::vector<int32_t> probe_plain;
  if (!encode_atom_cached(
          "x", /*add_special=*/true, tokenizer, &probe_special) ||
      !encode_atom_cached(
          "x", /*add_special=*/false, tokenizer, &probe_plain) ||
      probe_plain.empty() || probe_special.size() < probe_plain.size() ||
      !std::equal(
          probe_plain.rbegin(), probe_plain.rend(), probe_special.rbegin())) {
    return 0;
  }
  const auto placeholders = image_placeholders();
  torch::Tensor image_grid;
  if (auto result = mm_data.get<torch::Tensor>("image_grid_thw")) {
    image_grid = result.value();
  }
  if (!image_grid.defined()) {
    size_t matched_len = 0;
    if (prompt.size() <= 2048 ||
        find_prompt_placeholder(prompt, placeholders, 0, matched_len) !=
            std::string::npos) {
      return 0;
    }
    std::vector<int32_t> ids;
    if (!encode_segment_cached(prompt, /*add_special=*/true, tokenizer, &ids)) {
      return -1;
    }
    restore_image_literals(prompt);
    token_ids = std::move(ids);
    return 1;
  }
  auto grid = image_grid.cpu().to(torch::kLong);
  if (grid.dim() == 1) {
    grid = grid.reshape({1, -1});
  }
  const int64_t grid_cols = grid.size(1);
  if (grid_cols < 2) {
    LOG(ERROR) << "DeepSeek-V4.1 image_grid_thw needs at least 2 columns, got "
               << grid_cols;
    return -1;
  }
  const int64_t num_images = grid.size(0);
  std::vector<int32_t> ids;
  ids.reserve(prompt.size() / 3 + static_cast<size_t>(num_images) * 512);
  size_t begin = 0;
  int64_t image_index = 0;
  bool first = true;
  while (image_index < num_images) {
    size_t matched_len = 0;
    const size_t pos =
        find_prompt_placeholder(prompt, placeholders, begin, matched_len);
    if (pos == std::string::npos) {
      break;
    }
    if (!encode_segment_cached(
            prompt.substr(begin, pos - begin), first, tokenizer, &ids)) {
      return -1;
    }
    first = false;
    const int64_t height = grid[image_index][grid_cols - 2].item<int64_t>();
    const int64_t width = grid[image_index][grid_cols - 1].item<int64_t>();
    if (use_compress_pad_layout_) {
      for (const char role : image_block_roles(height, width)) {
        ids.emplace_back(role == static_cast<char>(ImageBlockRole::PAD)
                             ? image_pad_id_
                             : image_token_id_);
      }
    } else {
      const int64_t count =
          reading_order_token_count(height, width, downsample_ratio_);
      ids.insert(ids.end(), static_cast<size_t>(count), image_token_id_);
    }
    ++image_index;
    begin = pos + matched_len;
  }
  if (image_index != num_images) {
    LOG(ERROR) << "DeepSeek-V4.1 prompt carries " << num_images
               << " image(s) but only " << image_index
               << " image placeholder(s); rejecting request.";
    return -1;
  }
  std::string tail = prompt.substr(begin);
  for (const std::string_view placeholder : placeholders) {
    size_t pos = 0;
    while ((pos = tail.find(placeholder, pos)) != std::string::npos) {
      tail.erase(pos, placeholder.size());
    }
  }
  if (!encode_segment_cached(std::move(tail), first, tokenizer, &ids)) {
    return -1;
  }
  // Preserve the expanded prompt contract and the existing surplus warning.
  if (!process(prompt, mm_data)) {
    return -1;
  }
  token_ids = std::move(ids);
  return 1;
}

bool DeepseekV41PromptProcessor::adjust_token_layout(
    std::vector<int32_t>& token_ids,
    const MMData& mm_data) {
  if (image_token_id_ < 0 || !use_compress_pad_layout_) {
    return true;
  }
  const int32_t image_id = image_token_id_;
  const int32_t pad_id = image_pad_id_;
  const auto in_block = [&](int32_t t) { return t == image_id || t == pad_id; };

  // Expected sentinel count per image, so adjacent blocks (no text between
  // images) are aligned independently instead of collapsing onto one run.
  std::vector<int32_t> expected;
  if (mm_data.hold<MMItemVec>()) {
    const auto& items = mm_data.items<MMItemVec>();
    expected.reserve(items.size());
    for (const auto& item : items) {
      if (item.type() != MMType::IMAGE) {
        // Only images contribute a sentinel block; video/audio tokens are not
        // aligned here and must not consume an entry in `expected`.
        continue;
      }
      int32_t cnt = -1;
      if (auto grid_opt = item.get<torch::Tensor>("image_grid_thw")) {
        cnt = block_sentinel_count(grid_opt.value());
      } else {
        LOG(WARNING) << "DeepseekV41PromptProcessor: multimodal item carries "
                        "no usable image_grid_thw; adjacent image blocks may "
                        "collapse onto one run during layout adjustment.";
      }
      expected.emplace_back(cnt);
    }
  }

  // Emit into a fresh buffer instead of inserting in place: every
  // `token_ids.insert(begin() + i, ...)` shifts the whole tail, so a prompt
  // with many image blocks costs O(n^2). One pre-reserved pass moves each token
  // at most once.
  std::vector<int32_t> out;
  out.reserve(token_ids.size() +
              static_cast<size_t>(expected.size()) *
                  static_cast<size_t>(kDeepseekV41CompressPadTo));

  size_t i = 0;
  size_t item_idx = 0;
  size_t copied = 0;
  while (i < token_ids.size() && item_idx < expected.size()) {
    if (!in_block(token_ids[i])) {
      ++i;
      continue;
    }
    out.insert(out.end(), token_ids.begin() + copied, token_ids.begin() + i);
    // The compressor consumes the sequence in runs of
    // `kDeepseekV41CompressPadTo` (= 4). `out.size()` is this block's absolute
    // start index (everything before it is already emitted), so inserting
    // `kDeepseekV41CompressPadTo - 1 - start % kDeepseekV41CompressPadTo` pads
    // lands the block's first token at index
    // `start + pads == kDeepseekV41CompressPadTo - 1 (mod
    // kDeepseekV41CompressPadTo)` -- the boundary the reference splice pins it
    // to (`mm_preprocess.py:_apply_token_matches_with_placeholders`). The
    // equivalent in-place algorithm read the same index as `i %
    // kDeepseekV41CompressPadTo`, so the target is unchanged; keep this exact
    // formula (not a generic `(-n) % m`) to stay bit-identical to the golden
    // layout.
    const size_t block_start = out.size();
    const int32_t compress_pad =
        kDeepseekV41CompressPadTo - 1 -
        static_cast<int32_t>(block_start % kDeepseekV41CompressPadTo);
    if (compress_pad > 0) {
      out.insert(out.end(), static_cast<size_t>(compress_pad), pad_id);
    }
    // Advance past this block over the source vector: its sentinel count when
    // the grid is usable, otherwise the whole consecutive in-block run. The
    // pads just emitted live only in `out`, so they are never re-examined.
    const int32_t want = expected[item_idx];
    size_t j = i;
    int32_t seen = 0;
    if (want > 0) {
      while (j < token_ids.size() && seen < want && in_block(token_ids[j])) {
        if (token_ids[j] == image_id) {
          ++seen;
        }
        ++j;
      }
    } else {
      while (j < token_ids.size() && in_block(token_ids[j])) {
        ++j;
      }
    }
    out.insert(out.end(), token_ids.begin() + i, token_ids.begin() + j);
    i = j;
    copied = j;
    ++item_idx;
  }
  // Each image item consumes exactly one sentinel block above, so a sentinel or
  // pad token still present past the last consumed block means the token stream
  // carries more image blocks than `expected` has items. Emitting that tail
  // verbatim would leave the extra block unaligned and unbound to any embed
  // row, so fail loudly instead of producing a silently misaligned layout. A
  // shortfall (fewer blocks than items) is intentionally tolerated: `process`
  // strips surplus placeholders and `find_mm_spans` rejects a missing block, so
  // this stays a pure alignment pass. Only check when alignment was attempted.
  if (!expected.empty()) {
    for (size_t k = i; k < token_ids.size(); ++k) {
      if (in_block(token_ids[k])) {
        LOG(ERROR)
            << "DeepSeek-V4.1 token layout carries more image sentinel "
               "blocks than the "
            << expected.size()
            << " image item(s) in the request; refusing to continue with "
               "an ambiguous block-to-image mapping.";
        return false;
      }
    }
  }
  out.insert(out.end(), token_ids.begin() + copied, token_ids.end());
  token_ids = std::move(out);
  return true;
}

bool DeepseekV41PromptProcessor::find_mm_spans(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) {
  auto& mm_items = mm_data.items<MMItemVec>();
  const int32_t num_items = static_cast<int32_t>(mm_items.size());
  int32_t num_image_items = 0;
  for (const auto& item : mm_items) {
    if (item.type() == MMType::IMAGE) {
      ++num_image_items;
    }
  }
  int32_t global_mm_index = 0;
  int32_t assigned = 0;
  size_t i = 0;
  const size_t n = token_ids.size();
  const auto in_block = [&](int32_t t) {
    return t == image_token_id_ || (image_pad_id_ >= 0 && t == image_pad_id_);
  };
  while (i < n && global_mm_index < num_items) {
    auto& item = mm_items[global_mm_index];
    if (item.type() != MMType::IMAGE) {
      // Non-image items (video/audio) carry no image sentinel block; skip them
      // without consuming token positions so a following image keeps its span.
      ++global_mm_index;
      continue;
    }
    if (!in_block(token_ids[i])) {
      ++i;
      continue;
    }
    // Adjacent blocks (no text between images) form one contiguous run of
    // sentinel/pad tokens. Segment the run per image using the expected
    // sentinel count derived from each image's grid, so every item gets its
    // own span instead of the whole run collapsing onto the first item.
    int32_t expected = -1;
    if (auto grid_opt = item.get<torch::Tensor>("image_grid_thw")) {
      expected = block_sentinel_count(grid_opt.value());
    }
    if (expected <= 0) {
      // No usable per-image grid (absent, or too short to read
      // n_vit_h/n_vit_w): fall back to taking the whole contiguous sentinel run
      // as this item's span. That is exact for a lone or text-separated block;
      // for adjacent images it under-serves the later items, which the
      // `assigned != num_image_items` check below turns into a hard failure, so
      // a bad grid can never silently mis-assign spans. Still logged: the image
      // processor always attaches the grid, so reaching here means the
      // multimodal item was built inconsistently.
      LOG(WARNING)
          << "DeepseekV41PromptProcessor: image item #" << global_mm_index
          << " has no usable image_grid_thw; falling back to "
             "assigning its whole contiguous sentinel run as one span.";
    }
    const size_t start = i;
    int32_t sentinel_count = 0;
    if (expected > 0) {
      while (i < n && in_block(token_ids[i]) && sentinel_count < expected) {
        if (token_ids[i] == image_token_id_) {
          ++sentinel_count;
        }
        ++i;
      }
    } else {
      while (i < n && in_block(token_ids[i])) {
        if (token_ids[i] == image_token_id_) {
          ++sentinel_count;
        }
        ++i;
      }
    }
    if (expected > 0 && sentinel_count != expected) {
      LOG(ERROR) << "DeepSeek-V4.1 image block #" << global_mm_index
                 << " expected " << expected << " image sentinel(s), got "
                 << sentinel_count;
      return false;
    }
    const int32_t length = static_cast<int32_t>(i - start);
    item.mutable_state().mutable_token_pos() = {static_cast<int32_t>(start),
                                                length};
    std::vector<uint8_t> mask_data(length);
    for (int32_t k = 0; k < length; ++k) {
      mask_data[k] = token_ids[start + k] == image_token_id_ ? 1 : 0;
    }
    item.mutable_state().mutable_mm_token_mask() =
        torch::from_blob(mask_data.data(),
                         {length},
                         torch::TensorOptions().dtype(torch::kBool))
            .clone();
    item.mutable_state().mutable_mm_token_num() = sentinel_count;
    ++assigned;
    ++global_mm_index;
  }
  // Defense in depth: if `process` admitted the request, every image item must
  // have found its block above. A shortfall here means a layout mismatch, so
  // fail loudly instead of leaving images without a token span.
  if (assigned != num_image_items) {
    LOG(ERROR) << "DeepSeek-V4.1 prompt processor assigned a span to only "
               << assigned << " of " << num_image_items
               << " image item(s); refusing to continue with unassigned image "
                  "embeddings.";
    return false;
  }
  if (num_image_items > 0 && image_token_id_ >= 0) {
    for (size_t trailing = i; trailing < n; ++trailing) {
      if (token_ids[trailing] == image_token_id_) {
        LOG(ERROR) << "DeepSeek-V4.1 found trailing image token at index "
                   << trailing << " for image_token_id=" << image_token_id_;
        return false;
      }
    }
  }
  return true;
}

}  // namespace xllm
