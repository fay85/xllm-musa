/* Copyright 2026 The xLLM Authors.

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

#include "framework/block/musa/gdn_prefix_transfer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "framework/model/model_input_params.h"

namespace xllm::musa {

namespace {

constexpr uint32_t kPrivateTransferMarker = 0x40000000u;
constexpr uint32_t kPrivateTransferTagShift = 27u;
constexpr uint32_t kPrivateTransferIdMask = 0x07ffffffu;
constexpr uint32_t kGdnHostDemoteTag = 4u;
constexpr uint32_t kGdnSinglepassCkptTag = 6u;
constexpr uint32_t kMaxPrivateTransferTag = 7u;
constexpr uint32_t kGdnSinglepassSlotMask = 0xffu;
constexpr uint32_t kGdnSinglepassEndFlagBit = (1u << 8);
constexpr uint32_t kGdnSinglepassOffsetShift = 9u;
constexpr uint32_t kGdnSinglepassMaxOffsetBlocks = 0x3ffffu;

bool encode_source(uint32_t tag, int32_t block_id, int32_t* encoded_source) {
  if (encoded_source == nullptr || tag > kMaxPrivateTransferTag ||
      block_id < 0 ||
      static_cast<uint32_t>(block_id) > kPrivateTransferIdMask) {
    return false;
  }
  const uint32_t payload = kPrivateTransferMarker |
                           (tag << kPrivateTransferTagShift) |
                           static_cast<uint32_t>(block_id);
  *encoded_source = -static_cast<int32_t>(payload);
  return true;
}

bool decode_source(int32_t encoded_source, uint32_t* tag, int32_t* block_id) {
  if (tag == nullptr || block_id == nullptr || encoded_source >= 0) {
    return false;
  }
  const int64_t positive_payload = -static_cast<int64_t>(encoded_source);
  if (positive_payload > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const uint32_t payload = static_cast<uint32_t>(positive_payload);
  if ((payload & kPrivateTransferMarker) == 0u) {
    return false;
  }
  *tag = (payload >> kPrivateTransferTagShift) & kMaxPrivateTransferTag;
  *block_id = static_cast<int32_t>(payload & kPrivateTransferIdMask);
  return true;
}

bool is_prefix_block_type(BlockType block_type) {
  return block_type == BlockType::SWA || block_type == BlockType::LINEAR;
}

// Default Qwen3.5 / Qwen3.8 chat template delimiter token IDs (<|im_end|>,
// <|im_start|>).
constexpr std::array<int32_t, 2> kDefaultChatEndTokens = {248046, 151645};
constexpr std::array<int32_t, 2> kDefaultChatStartTokens = {248045, 151644};

std::vector<int32_t> load_chat_boundary_tokens(
    const char* env_name,
    std::array<int32_t, 2> defaults) {
  const char* env = std::getenv(env_name);
  if (env != nullptr && env[0] != '\0') {
    std::vector<int32_t> parsed;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) {
        continue;
      }
      char* endptr = nullptr;
      const long val = std::strtol(item.c_str(), &endptr, 10);
      if (endptr != item.c_str()) {
        parsed.push_back(static_cast<int32_t>(val));
      }
    }
    if (!parsed.empty()) {
      return parsed;
    }
  }
  return {defaults.begin(), defaults.end()};
}

const std::vector<int32_t>& chat_end_tokens() {
  static const std::vector<int32_t> tokens = load_chat_boundary_tokens(
      "XLLM_MUSA_GDN_CHAT_IM_END_TOKENS", kDefaultChatEndTokens);
  return tokens;
}

const std::vector<int32_t>& chat_start_tokens() {
  static const std::vector<int32_t> tokens = load_chat_boundary_tokens(
      "XLLM_MUSA_GDN_CHAT_IM_START_TOKENS", kDefaultChatStartTokens);
  return tokens;
}

bool contains_token(const std::vector<int32_t>& list, int32_t token_id) {
  return std::find(list.begin(), list.end(), token_id) != list.end();
}

}  // namespace

bool encode_gdn_prefix_block_copy(BlockType block_type,
                                  int32_t src_block_id,
                                  int32_t dst_block_id,
                                  BlockTransferInfo* transfer) {
  if (transfer == nullptr || !is_prefix_block_type(block_type) ||
      dst_block_id < 0) {
    return false;
  }
  int32_t encoded_source = -1;
  if (!encode_source(
          static_cast<uint32_t>(block_type), src_block_id, &encoded_source)) {
    return false;
  }
  *transfer = BlockTransferInfo(encoded_source, dst_block_id);
  return true;
}

bool encode_gdn_singlepass_checkpoint(int32_t live_slot_id,
                                      int32_t ckpt_block_id,
                                      int32_t offset_tokens,
                                      bool is_end_of_step,
                                      BlockTransferInfo* transfer) {
  if (transfer == nullptr || live_slot_id <= 0 ||
      static_cast<uint32_t>(live_slot_id) > kGdnSinglepassSlotMask ||
      ckpt_block_id < 0 || offset_tokens <= 0 || (offset_tokens % 64) != 0) {
    return false;
  }
  const uint32_t offset_blocks = static_cast<uint32_t>(offset_tokens / 64);
  if (offset_blocks == 0u || offset_blocks > kGdnSinglepassMaxOffsetBlocks) {
    return false;
  }
  const uint32_t packed =
      (offset_blocks << kGdnSinglepassOffsetShift) |
      (is_end_of_step ? kGdnSinglepassEndFlagBit : 0u) |
      (static_cast<uint32_t>(live_slot_id) & kGdnSinglepassSlotMask);
  int32_t encoded_source = -1;
  if (!encode_source(kGdnSinglepassCkptTag,
                     static_cast<int32_t>(packed),
                     &encoded_source)) {
    return false;
  }
  *transfer = BlockTransferInfo(encoded_source, ckpt_block_id);
  return true;
}

bool encode_gdn_host_demote(int32_t src_hbm_ckpt_id,
                            int32_t dst_host_ckpt_id,
                            BlockTransferInfo* transfer) {
  if (transfer == nullptr || src_hbm_ckpt_id < 0 || dst_host_ckpt_id < 0) {
    return false;
  }
  int32_t encoded_source = -1;
  if (!encode_source(kGdnHostDemoteTag, src_hbm_ckpt_id, &encoded_source)) {
    return false;
  }
  *transfer = BlockTransferInfo(encoded_source, dst_host_ckpt_id);
  return true;
}

uint32_t resolve_gdn_host_ckpt_slots(uint32_t num_hbm_ckpt_slots) {
  if (num_hbm_ckpt_slots == 0u) {
    return 0u;
  }
  // Auto-size from /proc/meminfo so 650 GiB Cloud VMs stay safely within RAM
  // (~95 GiB max across 6 GPUs at 384 slots, allocated lazily in 64-slot slabs)
  // while >=900 GiB bare-metal hosts scale to 1024 Host L2 slots per Prefill.
  uint64_t mem_total_kib = 0;
  std::ifstream meminfo("/proc/meminfo");
  std::string key;
  uint64_t val = 0;
  std::string unit;
  while (meminfo >> key >> val) {
    std::getline(meminfo, unit);
    if (key == "MemTotal:") {
      mem_total_kib = val;
      break;
    }
  }
  const uint64_t mem_total_gib = mem_total_kib / (1024ull * 1024ull);
  return mem_total_gib >= 900ull ? 1024u : 384u;
}

GdnPrefixTransfer decode_gdn_prefix_transfer(
    const BlockTransferInfo& transfer) {
  GdnPrefixTransfer decoded;
  uint32_t tag = 0;
  int32_t block_id = -1;
  if (!decode_source(transfer.src_block_id, &tag, &block_id)) {
    return decoded;
  }
  if (tag == kGdnHostDemoteTag && transfer.dst_block_id >= 0) {
    decoded.kind = GdnPrefixTransferKind::GDN_HOST_DEMOTE;
    decoded.block_type = BlockType::LINEAR;
    decoded.src_block_id = block_id;
    decoded.dst_block_id = transfer.dst_block_id;
    return decoded;
  }
  if (tag == kGdnSinglepassCkptTag && transfer.dst_block_id >= 0) {
    const uint32_t packed = static_cast<uint32_t>(block_id);
    const uint32_t offset_blocks = packed >> kGdnSinglepassOffsetShift;
    const int32_t live_slot_id =
        static_cast<int32_t>(packed & kGdnSinglepassSlotMask);
    if (offset_blocks > 0u && live_slot_id > 0) {
      decoded.kind = GdnPrefixTransferKind::GDN_SINGLEPASS_CHECKPOINT;
      decoded.block_type = BlockType::LINEAR;
      decoded.src_block_id = live_slot_id;
      decoded.dst_block_id = transfer.dst_block_id;
      decoded.gdn_ckpt_offset_tokens =
          static_cast<int32_t>(offset_blocks * 64u);
      decoded.gdn_ckpt_is_end_of_step =
          (packed & kGdnSinglepassEndFlagBit) != 0u;
      return decoded;
    }
    return decoded;
  }
  const BlockType block_type = static_cast<BlockType>(tag);
  if (!is_prefix_block_type(block_type) || transfer.dst_block_id < 0) {
    return decoded;
  }
  decoded.kind = GdnPrefixTransferKind::BLOCK_COPY;
  decoded.block_type = block_type;
  decoded.src_block_id = block_id;
  decoded.dst_block_id = transfer.dst_block_id;
  return decoded;
}

GdnChatCheckpointBounds find_gdn_chat_checkpoint_bounds(
    const Slice<int32_t>& tokens,
    size_t total_tokens,
    size_t align_stride) {
  GdnChatCheckpointBounds out;
  if (total_tokens < 4 || align_stride == 0 || tokens.size() < total_tokens) {
    return out;
  }
  const auto& end_tokens = chat_end_tokens();
  const auto& start_tokens = chat_start_tokens();
  size_t last_im_end = 0;
  bool found_im_end = false;
  for (size_t i = total_tokens; i > 0; --i) {
    const size_t idx = i - 1;
    if (contains_token(end_tokens, tokens[idx])) {
      last_im_end = idx;
      found_im_end = true;
      break;
    }
  }
  if (!found_im_end) {
    return out;
  }
  out.has_chat_boundaries = true;
  const size_t safe_end_limit =
      std::min<size_t>(total_tokens - 1, last_im_end + 3);
  if (safe_end_limit >= align_stride) {
    out.end_ckpt = (safe_end_limit / align_stride) * align_stride;
  }
  for (size_t i = last_im_end; i > 0; --i) {
    const size_t idx = i - 1;
    if (!contains_token(start_tokens, tokens[idx])) {
      continue;
    }
    bool preceded_by_im_end = false;
    for (size_t j = idx; j > 0 && idx - j <= 3; --j) {
      if (contains_token(end_tokens, tokens[j - 1])) {
        preceded_by_im_end = true;
        break;
      }
    }
    if (preceded_by_im_end) {
      if (idx >= align_stride) {
        out.hist_ckpt = (idx / align_stride) * align_stride;
      }
      break;
    }
  }
  return out;
}

}  // namespace xllm::musa
