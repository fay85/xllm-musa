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

#include "kernels/mlu/bangc/include/joyai_mla.h"

#include <ATen/DeviceGuard.h>
#include <cnrt.h>
#include <glog/logging.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/joyai_mla/launcher.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kQkvADim = 2112;
constexpr int64_t kQLoraRank = 1536;
constexpr int64_t kKvLoraRank = 512;
constexpr int64_t kQkNopeDim = 128;
constexpr int64_t kQkRopeDim = 64;
constexpr int64_t kQkHeadDim = 192;
constexpr int64_t kVHeadDim = 128;
constexpr int64_t kLatentDim = 576;
constexpr int64_t kFullHeads = 32;
constexpr int64_t kMaxDecodeU8Tokens = 64;
constexpr int64_t kMaxWramTileElems = 64 * 1536;
constexpr int64_t kKpePartMinElems = 2 * 64 * 64;
constexpr int64_t kPartSsMinElems = 32 * 64;

cnrtQueue_t current_queue(const torch::Device& device) {
  return torch_mlu::getCurrentMLUStream(device.index()).stream();
}

void check_cnrt_launch(const char* op_name) {
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess) << op_name << " launch failed";
}

int32_t checked_int32(int64_t value, const char* name) {
  CHECK_GE(value, 0) << name << " must be non-negative";
  CHECK_LE(value, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
      << name << " exceeds int32 range";
  return static_cast<int32_t>(value);
}

void check_decode_pre_attn_tensors(const torch::Tensor& x,
                                   const torch::Tensor& in_norm_w,
                                   const torch::Tensor& w_qkv_p,
                                   const torch::Tensor& q_a_w,
                                   const torch::Tensor& kv_a_w,
                                   const torch::Tensor& w_qb_p,
                                   const torch::Tensor& w_kc_p,
                                   const torch::Tensor& cos_cache,
                                   const torch::Tensor& sin_cache,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& slot_mapping,
                                   const torch::Tensor& qkv_a_scratch,
                                   const torch::Tensor& kpe_part_scratch,
                                   const torch::Tensor& q_norm_scratch,
                                   const torch::Tensor& k_cache,
                                   const torch::Tensor& q_input_out,
                                   int64_t num_heads,
                                   const torch::Device& device) {
  CHECK(detail::supports_mtp592_union8(device))
      << "JoyAI MLA decode U8 requires MTP 592 with >= 8 clusters";
  CHECK(detail::check_tensor(x, torch::kBFloat16, device));
  CHECK_EQ(x.dim(), 2);
  CHECK_EQ(x.size(1), kJoyaiMlaHiddenSize);
  const int64_t tokens = x.size(0);
  CHECK_GE(tokens, 0);
  CHECK_LE(tokens, kMaxDecodeU8Tokens);

  CHECK(detail::check_tensor(in_norm_w, torch::kBFloat16, device));
  CHECK_EQ(in_norm_w.numel(), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(w_qkv_p, torch::kBFloat16, device));
  CHECK_EQ(w_qkv_p.numel(), kQkvADim * kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(q_a_w, torch::kBFloat16, device));
  CHECK_EQ(q_a_w.numel(), kQLoraRank);
  CHECK(detail::check_tensor(kv_a_w, torch::kBFloat16, device));
  CHECK_EQ(kv_a_w.numel(), kKvLoraRank);
  CHECK(detail::check_tensor(w_qb_p, torch::kBFloat16, device));
  CHECK_EQ(w_qb_p.numel(), num_heads * kQkHeadDim * kQLoraRank);
  CHECK(detail::check_tensor(w_kc_p, torch::kBFloat16, device));
  CHECK_EQ(w_kc_p.numel(), num_heads * kKvLoraRank * kQkNopeDim);
  CHECK(detail::check_tensor(cos_cache, torch::kBFloat16, device));
  CHECK_GE(cos_cache.dim(), 2);
  CHECK_EQ(cos_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(sin_cache, torch::kBFloat16, device));
  CHECK_GE(sin_cache.dim(), 2);
  CHECK_EQ(sin_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(positions, torch::kInt32, device));
  CHECK_GE(positions.numel(), tokens);
  CHECK(detail::check_tensor(slot_mapping, torch::kInt32, device));
  CHECK_GE(slot_mapping.numel(), tokens);
  CHECK(detail::check_tensor(qkv_a_scratch, torch::kBFloat16, device));
  CHECK_GE(qkv_a_scratch.numel(), tokens * kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(kpe_part_scratch, torch::kFloat32, device));
  CHECK_GE(kpe_part_scratch.numel(), kKpePartMinElems);
  CHECK(detail::check_tensor(q_norm_scratch, torch::kBFloat16, device));
  CHECK_GE(q_norm_scratch.numel(), tokens * kQLoraRank);
  CHECK(detail::check_tensor(k_cache, torch::kBFloat16, device));
  CHECK_GE(k_cache.dim(), 2);
  CHECK_EQ(k_cache.size(-1), kLatentDim);
  CHECK(detail::check_tensor(q_input_out, torch::kBFloat16, device));
  CHECK_GE(q_input_out.numel(), tokens * num_heads * kLatentDim);
}

}  // namespace

bool supports_joyai_mla(torch::Device device) {
  return detail::supports_mtp592_union8(device);
}

bool supports_joyai_mla_router(torch::Device device) {
  return detail::supports_mtp592_union8(device);
}

void joyai_mla_prepack_wram_tiles(const torch::Tensor& src,
                                  torch::Tensor& dst,
                                  int32_t num_tiles,
                                  int32_t n_dim,
                                  int32_t k_dim) {
  CHECK(detail::check_tensor(src, torch::kBFloat16, std::nullopt));
  const torch::Device device = src.device();
  CHECK(detail::supports_mtp592_union8(device));
  CHECK(detail::check_tensor(dst, torch::kBFloat16, device));
  CHECK_GT(num_tiles, 0);
  CHECK_GT(n_dim, 0);
  CHECK_GT(k_dim, 0);
  const int64_t tile_elems = static_cast<int64_t>(n_dim) * k_dim;
  CHECK_LE(tile_elems, kMaxWramTileElems)
      << "WRAM prepack tile exceeds 192 KiB WRAM tile buffer";
  const int64_t total_elems = static_cast<int64_t>(num_tiles) * tile_elems;
  CHECK_GE(src.numel(), total_elems);
  CHECK_GE(dst.numel(), total_elems);
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_prepack_wram_tiles(current_queue(device),
                                      src.data_ptr(),
                                      dst.data_ptr(),
                                      num_tiles,
                                      n_dim,
                                      k_dim);
  check_cnrt_launch("joyai_mla_prepack_wram_tiles");
}

void joyai_mla_prepack_wram_kchunk(const torch::Tensor& src,
                                   torch::Tensor& dst,
                                   int32_t total_n,
                                   int32_t k_dim) {
  CHECK(detail::check_tensor(src, torch::kBFloat16, std::nullopt));
  const torch::Device device = src.device();
  CHECK(detail::supports_mtp592_union8(device));
  CHECK(detail::check_tensor(dst, torch::kBFloat16, device));
  CHECK_GT(total_n, 0);
  CHECK_GT(k_dim, 0);
  CHECK_EQ(total_n % 64, 0);
  CHECK_EQ(k_dim % 1024, 0);
  const int64_t total_elems = static_cast<int64_t>(total_n) * k_dim;
  CHECK_GE(src.numel(), total_elems);
  CHECK_GE(dst.numel(), total_elems);
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_prepack_wram_kchunk(
      current_queue(device), src.data_ptr(), dst.data_ptr(), total_n, k_dim);
  check_cnrt_launch("joyai_mla_prepack_wram_kchunk");
}

void joyai_mla_rmsnorm_2048(const torch::Tensor& x,
                            const torch::Tensor& weight,
                            torch::Tensor& out,
                            float eps) {
  CHECK(detail::check_tensor(x, torch::kBFloat16, std::nullopt));
  const torch::Device device = x.device();
  CHECK_EQ(x.dim(), 2);
  CHECK_EQ(x.size(1), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(weight, torch::kBFloat16, device));
  CHECK_EQ(weight.numel(), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(out, torch::kBFloat16, device));
  CHECK_EQ(out.sizes(), x.sizes());
  const int32_t tokens = checked_int32(x.size(0), "tokens");
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_rmsnorm_2048(current_queue(device),
                                x.data_ptr(),
                                weight.data_ptr(),
                                out.data_ptr(),
                                tokens,
                                eps);
  check_cnrt_launch("joyai_mla_rmsnorm_2048");
}

void joyai_mla_qkv_norm_rope_cache(const torch::Tensor& qkv_a,
                                   const torch::Tensor& q_a_w,
                                   const torch::Tensor& kv_a_w,
                                   const torch::Tensor& cos_cache,
                                   const torch::Tensor& sin_cache,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& slot_mapping,
                                   torch::Tensor& q_norm_out,
                                   torch::Tensor& k_cache,
                                   const std::optional<torch::Tensor>& c_kv_out,
                                   const std::optional<torch::Tensor>& k_pe_out,
                                   bool write_k_cache,
                                   float eps) {
  CHECK(detail::check_tensor(qkv_a, torch::kBFloat16, std::nullopt));
  const torch::Device device = qkv_a.device();
  CHECK_EQ(qkv_a.dim(), 2);
  CHECK_EQ(qkv_a.size(1), kQkvADim);
  const int32_t tokens = checked_int32(qkv_a.size(0), "tokens");
  CHECK(detail::check_tensor(q_a_w, torch::kBFloat16, device));
  CHECK_EQ(q_a_w.numel(), kQLoraRank);
  CHECK(detail::check_tensor(kv_a_w, torch::kBFloat16, device));
  CHECK_EQ(kv_a_w.numel(), kKvLoraRank);
  CHECK(detail::check_tensor(cos_cache, torch::kBFloat16, device));
  CHECK_GE(cos_cache.dim(), 2);
  CHECK_EQ(cos_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(sin_cache, torch::kBFloat16, device));
  CHECK_GE(sin_cache.dim(), 2);
  CHECK_EQ(sin_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(positions, torch::kInt32, device));
  CHECK_GE(positions.numel(), tokens);
  CHECK(detail::check_tensor(slot_mapping, torch::kInt32, device));
  CHECK_GE(slot_mapping.numel(), tokens);
  CHECK(detail::check_tensor(q_norm_out, torch::kBFloat16, device));
  CHECK_EQ(q_norm_out.dim(), 2);
  CHECK_EQ(q_norm_out.size(0), tokens);
  CHECK_EQ(q_norm_out.size(1), kQLoraRank);
  CHECK(detail::check_tensor(k_cache, torch::kBFloat16, device));
  CHECK_GE(k_cache.dim(), 2);
  CHECK_EQ(k_cache.size(-1), kLatentDim);
  CHECK_EQ(c_kv_out.has_value(), k_pe_out.has_value())
      << "c_kv_out and k_pe_out must be provided together";
  void* c_kv_ptr = nullptr;
  void* k_pe_ptr = nullptr;
  if (c_kv_out.has_value()) {
    CHECK(detail::check_tensor(*c_kv_out, torch::kBFloat16, device));
    CHECK_EQ(c_kv_out->dim(), 2);
    CHECK_EQ(c_kv_out->size(0), tokens);
    CHECK_EQ(c_kv_out->size(1), kKvLoraRank);
    c_kv_ptr = c_kv_out->data_ptr();
  }
  if (k_pe_out.has_value()) {
    CHECK(detail::check_tensor(*k_pe_out, torch::kBFloat16, device));
    CHECK_EQ(k_pe_out->dim(), 2);
    CHECK_EQ(k_pe_out->size(0), tokens);
    CHECK_EQ(k_pe_out->size(1), kQkRopeDim);
    k_pe_ptr = k_pe_out->data_ptr();
  }
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_qkv_norm_rope_cache(current_queue(device),
                                       qkv_a.data_ptr(),
                                       q_a_w.data_ptr(),
                                       kv_a_w.data_ptr(),
                                       cos_cache.data_ptr(),
                                       sin_cache.data_ptr(),
                                       positions.data_ptr<int32_t>(),
                                       slot_mapping.data_ptr<int32_t>(),
                                       q_norm_out.data_ptr(),
                                       k_cache.data_ptr(),
                                       c_kv_ptr,
                                       k_pe_ptr,
                                       tokens,
                                       write_k_cache ? 1 : 0,
                                       eps);
  check_cnrt_launch("joyai_mla_qkv_norm_rope_cache");
}

void joyai_mla_q_rope_inplace_prefill(torch::Tensor& q,
                                      const torch::Tensor& cos_cache,
                                      const torch::Tensor& sin_cache,
                                      const torch::Tensor& positions) {
  CHECK(detail::check_tensor(q, torch::kBFloat16, std::nullopt));
  const torch::Device device = q.device();
  CHECK_EQ(q.dim(), 3);
  CHECK_EQ(q.size(2), kQkHeadDim);
  const int32_t tokens = checked_int32(q.size(0), "tokens");
  CHECK(detail::check_tensor(cos_cache, torch::kBFloat16, device));
  CHECK_GE(cos_cache.dim(), 2);
  CHECK_EQ(cos_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(sin_cache, torch::kBFloat16, device));
  CHECK_GE(sin_cache.dim(), 2);
  CHECK_EQ(sin_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(positions, torch::kInt32, device));
  CHECK_GE(positions.numel(), tokens);
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  const int64_t num_heads = q.size(1);
  if (num_heads == 32) {
    joyai_mla_launch_q_rope_inplace_prefill(current_queue(device),
                                            q.data_ptr(),
                                            cos_cache.data_ptr(),
                                            sin_cache.data_ptr(),
                                            positions.data_ptr<int32_t>(),
                                            tokens);
  } else if (num_heads == 16) {
    joyai_mla_launch_q_rope_inplace_prefill_h16(current_queue(device),
                                                q.data_ptr(),
                                                cos_cache.data_ptr(),
                                                sin_cache.data_ptr(),
                                                positions.data_ptr<int32_t>(),
                                                tokens);
  } else if (num_heads == 8) {
    joyai_mla_launch_q_rope_inplace_prefill_h8(current_queue(device),
                                               q.data_ptr(),
                                               cos_cache.data_ptr(),
                                               sin_cache.data_ptr(),
                                               positions.data_ptr<int32_t>(),
                                               tokens);
  } else {
    CHECK_EQ(num_heads, 4);
    joyai_mla_launch_q_rope_inplace_prefill_h4(current_queue(device),
                                               q.data_ptr(),
                                               cos_cache.data_ptr(),
                                               sin_cache.data_ptr(),
                                               positions.data_ptr<int32_t>(),
                                               tokens);
  }
  check_cnrt_launch("joyai_mla_q_rope_inplace_prefill");
}

void joyai_mla_q_rope_pack_decode(const torch::Tensor& q,
                                  const torch::Tensor& cos_cache,
                                  const torch::Tensor& sin_cache,
                                  const torch::Tensor& positions,
                                  torch::Tensor& q_input) {
  CHECK(detail::check_tensor(q, torch::kBFloat16, std::nullopt));
  const torch::Device device = q.device();
  CHECK_EQ(q.dim(), 3);
  CHECK_EQ(q.size(2), kQkHeadDim);
  const int32_t tokens = checked_int32(q.size(0), "tokens");
  const int64_t num_heads = q.size(1);
  CHECK(detail::check_tensor(cos_cache, torch::kBFloat16, device));
  CHECK_GE(cos_cache.dim(), 2);
  CHECK_EQ(cos_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(sin_cache, torch::kBFloat16, device));
  CHECK_GE(sin_cache.dim(), 2);
  CHECK_EQ(sin_cache.size(-1), kQkRopeDim);
  CHECK(detail::check_tensor(positions, torch::kInt32, device));
  CHECK_GE(positions.numel(), tokens);
  CHECK(detail::check_tensor(q_input, torch::kBFloat16, device));
  CHECK_EQ(q_input.dim(), 3);
  CHECK_EQ(q_input.size(0), tokens);
  CHECK_EQ(q_input.size(1), num_heads);
  CHECK_EQ(q_input.size(2), kLatentDim);
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  if (num_heads == 32) {
    joyai_mla_launch_q_rope_pack_decode(current_queue(device),
                                        q.data_ptr(),
                                        cos_cache.data_ptr(),
                                        sin_cache.data_ptr(),
                                        positions.data_ptr<int32_t>(),
                                        q_input.data_ptr(),
                                        tokens);
  } else if (num_heads == 16) {
    joyai_mla_launch_q_rope_pack_decode_h16(current_queue(device),
                                            q.data_ptr(),
                                            cos_cache.data_ptr(),
                                            sin_cache.data_ptr(),
                                            positions.data_ptr<int32_t>(),
                                            q_input.data_ptr(),
                                            tokens);
  } else if (num_heads == 8) {
    joyai_mla_launch_q_rope_pack_decode_h8(current_queue(device),
                                           q.data_ptr(),
                                           cos_cache.data_ptr(),
                                           sin_cache.data_ptr(),
                                           positions.data_ptr<int32_t>(),
                                           q_input.data_ptr(),
                                           tokens);
  } else {
    CHECK_EQ(num_heads, 4);
    joyai_mla_launch_q_rope_pack_decode_h4(current_queue(device),
                                           q.data_ptr(),
                                           cos_cache.data_ptr(),
                                           sin_cache.data_ptr(),
                                           positions.data_ptr<int32_t>(),
                                           q_input.data_ptr(),
                                           tokens);
  }
  check_cnrt_launch("joyai_mla_q_rope_pack_decode");
}

void joyai_mla_gather_latent_split(const torch::Tensor& k_cache,
                                   const torch::Tensor& block_table,
                                   const torch::Tensor& kv_seq_lens,
                                   const torch::Tensor& kv_cu_seq_lens,
                                   torch::Tensor& c_kv_out,
                                   torch::Tensor& k_pe_out,
                                   int32_t block_size) {
  CHECK(detail::check_tensor(k_cache, torch::kBFloat16, std::nullopt));
  const torch::Device device = k_cache.device();
  CHECK_GE(k_cache.dim(), 2);
  CHECK_EQ(k_cache.size(-1), kLatentDim);
  CHECK(detail::check_tensor(block_table, torch::kInt32, device));
  CHECK_EQ(block_table.dim(), 2);
  CHECK(detail::check_tensor(kv_seq_lens, torch::kInt32, device));
  CHECK_EQ(kv_seq_lens.dim(), 1);
  const int32_t batch_size = checked_int32(kv_seq_lens.size(0), "batch_size");
  CHECK_GE(block_table.size(0), batch_size);
  CHECK(detail::check_tensor(kv_cu_seq_lens, torch::kInt32, device));
  CHECK_GE(kv_cu_seq_lens.numel(), static_cast<int64_t>(batch_size) + 1);
  CHECK(detail::check_tensor(c_kv_out, torch::kBFloat16, device));
  CHECK_EQ(c_kv_out.dim(), 2);
  CHECK_EQ(c_kv_out.size(1), kKvLoraRank);
  const int32_t total_kv_len = checked_int32(c_kv_out.size(0), "total_kv_len");
  CHECK(detail::check_tensor(k_pe_out, torch::kBFloat16, device));
  CHECK_EQ(k_pe_out.dim(), 2);
  CHECK_EQ(k_pe_out.size(0), total_kv_len);
  CHECK_EQ(k_pe_out.size(1), kQkRopeDim);
  CHECK_GT(block_size, 0);
  CHECK_LE(block_size, 128);
  const int32_t max_blocks = checked_int32(block_table.size(1), "max_blocks");
  if (batch_size == 0 || total_kv_len == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_gather_latent_split(current_queue(device),
                                       k_cache.data_ptr(),
                                       block_table.data_ptr<int32_t>(),
                                       kv_seq_lens.data_ptr<int32_t>(),
                                       kv_cu_seq_lens.data_ptr<int32_t>(),
                                       c_kv_out.data_ptr(),
                                       k_pe_out.data_ptr(),
                                       batch_size,
                                       max_blocks,
                                       block_size,
                                       total_kv_len);
  check_cnrt_launch("joyai_mla_gather_latent_split");
}

void joyai_mla_pack_k_nope_rope(const torch::Tensor& key_nope,
                                const torch::Tensor& k_pe,
                                torch::Tensor& key_out) {
  CHECK(detail::check_tensor(key_nope, torch::kBFloat16, std::nullopt));
  const torch::Device device = key_nope.device();
  CHECK(detail::check_tensor(k_pe, torch::kBFloat16, device));
  CHECK(detail::check_tensor(key_out, torch::kBFloat16, device));
  CHECK_EQ(key_out.dim(), 3);
  CHECK_EQ(key_out.size(2), kQkHeadDim);
  const int32_t total_kv_len = checked_int32(key_out.size(0), "total_kv_len");
  const int64_t num_heads = key_out.size(1);
  CHECK_EQ(key_nope.size(0), total_kv_len);
  CHECK_EQ(key_nope.numel(),
           static_cast<int64_t>(total_kv_len) * num_heads * kQkNopeDim);
  CHECK_EQ(k_pe.dim(), 2);
  CHECK_EQ(k_pe.size(0), total_kv_len);
  CHECK_EQ(k_pe.size(1), kQkRopeDim);
  if (total_kv_len == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  if (num_heads == 32) {
    joyai_mla_launch_pack_k_nope_rope(current_queue(device),
                                      key_nope.data_ptr(),
                                      k_pe.data_ptr(),
                                      key_out.data_ptr(),
                                      total_kv_len);
  } else if (num_heads == 16) {
    joyai_mla_launch_pack_k_nope_rope_h16(current_queue(device),
                                          key_nope.data_ptr(),
                                          k_pe.data_ptr(),
                                          key_out.data_ptr(),
                                          total_kv_len);
  } else if (num_heads == 8) {
    joyai_mla_launch_pack_k_nope_rope_h8(current_queue(device),
                                         key_nope.data_ptr(),
                                         k_pe.data_ptr(),
                                         key_out.data_ptr(),
                                         total_kv_len);
  } else {
    CHECK_EQ(num_heads, 4);
    joyai_mla_launch_pack_k_nope_rope_h4(current_queue(device),
                                         key_nope.data_ptr(),
                                         k_pe.data_ptr(),
                                         key_out.data_ptr(),
                                         total_kv_len);
  }
  check_cnrt_launch("joyai_mla_pack_k_nope_rope");
}

void joyai_mla_decode_pre_attn_u8(const torch::Tensor& x,
                                  const torch::Tensor& in_norm_w,
                                  const torch::Tensor& w_qkv_p,
                                  const torch::Tensor& q_a_w,
                                  const torch::Tensor& kv_a_w,
                                  const torch::Tensor& w_qb_p,
                                  const torch::Tensor& w_kc_p,
                                  const torch::Tensor& cos_cache,
                                  const torch::Tensor& sin_cache,
                                  const torch::Tensor& positions,
                                  const torch::Tensor& slot_mapping,
                                  torch::Tensor& qkv_a_scratch,
                                  torch::Tensor& kpe_part_scratch,
                                  torch::Tensor& q_norm_scratch,
                                  torch::Tensor& k_cache,
                                  torch::Tensor& q_input_out,
                                  bool write_k_cache,
                                  float eps) {
  CHECK(detail::check_tensor(x, torch::kBFloat16, std::nullopt));
  const torch::Device device = x.device();
  check_decode_pre_attn_tensors(x,
                                in_norm_w,
                                w_qkv_p,
                                q_a_w,
                                kv_a_w,
                                w_qb_p,
                                w_kc_p,
                                cos_cache,
                                sin_cache,
                                positions,
                                slot_mapping,
                                qkv_a_scratch,
                                kpe_part_scratch,
                                q_norm_scratch,
                                k_cache,
                                q_input_out,
                                kFullHeads,
                                device);
  const int32_t tokens = static_cast<int32_t>(x.size(0));
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_decode_pre_attn_u8(current_queue(device),
                                      x.data_ptr(),
                                      in_norm_w.data_ptr(),
                                      w_qkv_p.data_ptr(),
                                      q_a_w.data_ptr(),
                                      kv_a_w.data_ptr(),
                                      w_qb_p.data_ptr(),
                                      w_kc_p.data_ptr(),
                                      cos_cache.data_ptr(),
                                      sin_cache.data_ptr(),
                                      positions.data_ptr<int32_t>(),
                                      slot_mapping.data_ptr<int32_t>(),
                                      qkv_a_scratch.data_ptr(),
                                      kpe_part_scratch.data_ptr(),
                                      q_norm_scratch.data_ptr(),
                                      k_cache.data_ptr(),
                                      q_input_out.data_ptr(),
                                      tokens,
                                      write_k_cache ? 1 : 0,
                                      eps);
  check_cnrt_launch("joyai_mla_decode_pre_attn_u8");
}

void joyai_mla_decode_post_attn_u8(const torch::Tensor& attn_latent,
                                   const torch::Tensor& w_vc_p,
                                   const torch::Tensor& w_o_p,
                                   const torch::Tensor& x_residual,
                                   const torch::Tensor& post_norm_w,
                                   torch::Tensor& attn_bmm_scratch,
                                   torch::Tensor& part_ss_scratch,
                                   torch::Tensor& residual_out,
                                   torch::Tensor& ffn_in_out,
                                   float eps) {
  CHECK(detail::check_tensor(x_residual, torch::kBFloat16, std::nullopt));
  const torch::Device device = x_residual.device();
  CHECK(detail::supports_mtp592_union8(device))
      << "JoyAI MLA decode U8 requires MTP 592 with >= 8 clusters";
  CHECK_EQ(x_residual.dim(), 2);
  CHECK_EQ(x_residual.size(1), kJoyaiMlaHiddenSize);
  const int64_t tokens = x_residual.size(0);
  CHECK_GE(tokens, 0);
  CHECK_LE(tokens, kMaxDecodeU8Tokens);

  CHECK(detail::check_tensor(attn_latent, torch::kBFloat16, device));
  CHECK_GE(attn_latent.numel(), tokens * kFullHeads * kKvLoraRank);
  CHECK(detail::check_tensor(w_vc_p, torch::kBFloat16, device));
  CHECK_EQ(w_vc_p.numel(), kFullHeads * kVHeadDim * kKvLoraRank);
  CHECK(detail::check_tensor(w_o_p, torch::kBFloat16, device));
  CHECK_EQ(w_o_p.numel(), kJoyaiMlaHiddenSize * kFullHeads * kVHeadDim);
  CHECK(detail::check_tensor(post_norm_w, torch::kBFloat16, device));
  CHECK_EQ(post_norm_w.numel(), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(attn_bmm_scratch, torch::kBFloat16, device));
  CHECK_GE(attn_bmm_scratch.numel(), tokens * kFullHeads * kVHeadDim);
  CHECK(detail::check_tensor(part_ss_scratch, torch::kFloat32, device));
  CHECK_GE(part_ss_scratch.numel(), kPartSsMinElems);
  CHECK(detail::check_tensor(residual_out, torch::kBFloat16, device));
  CHECK_EQ(residual_out.sizes(), x_residual.sizes());
  CHECK(detail::check_tensor(ffn_in_out, torch::kBFloat16, device));
  CHECK_EQ(ffn_in_out.sizes(), x_residual.sizes());
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_decode_post_attn_u8(current_queue(device),
                                       attn_latent.data_ptr(),
                                       w_vc_p.data_ptr(),
                                       w_o_p.data_ptr(),
                                       x_residual.data_ptr(),
                                       post_norm_w.data_ptr(),
                                       attn_bmm_scratch.data_ptr(),
                                       part_ss_scratch.data_ptr(),
                                       residual_out.data_ptr(),
                                       ffn_in_out.data_ptr(),
                                       static_cast<int32_t>(tokens),
                                       eps);
  check_cnrt_launch("joyai_mla_decode_post_attn_u8");
}

void joyai_mla_add3_2048(const torch::Tensor& a,
                         const torch::Tensor& b,
                         const torch::Tensor& c,
                         torch::Tensor& out) {
  CHECK(detail::check_tensor(a, torch::kBFloat16, std::nullopt));
  const torch::Device device = a.device();
  CHECK_EQ(a.dim(), 2);
  CHECK_EQ(a.size(1), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(b, torch::kBFloat16, device));
  CHECK_EQ(b.sizes(), a.sizes());
  CHECK(detail::check_tensor(c, torch::kBFloat16, device));
  CHECK_EQ(c.sizes(), a.sizes());
  CHECK(detail::check_tensor(out, torch::kBFloat16, device));
  CHECK_EQ(out.sizes(), a.sizes());
  const int32_t tokens = checked_int32(a.size(0), "tokens");
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_add3_2048(current_queue(device),
                             a.data_ptr(),
                             b.data_ptr(),
                             c.data_ptr(),
                             out.data_ptr(),
                             tokens);
  check_cnrt_launch("joyai_mla_add3_2048");
}

void joyai_mla_add_rmsnorm_2048(const torch::Tensor& a,
                                const torch::Tensor& b,
                                const torch::Tensor& weight,
                                torch::Tensor& res_out,
                                torch::Tensor& norm_out,
                                float eps) {
  CHECK(detail::check_tensor(a, torch::kBFloat16, std::nullopt));
  const torch::Device device = a.device();
  CHECK_EQ(a.dim(), 2);
  CHECK_EQ(a.size(1), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(b, torch::kBFloat16, device));
  CHECK_EQ(b.sizes(), a.sizes());
  CHECK(detail::check_tensor(weight, torch::kBFloat16, device));
  CHECK_EQ(weight.numel(), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(res_out, torch::kBFloat16, device));
  CHECK_EQ(res_out.sizes(), a.sizes());
  CHECK(detail::check_tensor(norm_out, torch::kBFloat16, device));
  CHECK_EQ(norm_out.sizes(), a.sizes());
  const int32_t tokens = checked_int32(a.size(0), "tokens");
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  joyai_mla_launch_add_rmsnorm_2048(current_queue(device),
                                    a.data_ptr(),
                                    b.data_ptr(),
                                    weight.data_ptr(),
                                    res_out.data_ptr(),
                                    norm_out.data_ptr(),
                                    tokens,
                                    eps);
  check_cnrt_launch("joyai_mla_add_rmsnorm_2048");
}

void joyai_mla_decode_pre_attn_u8_tp(const torch::Tensor& x,
                                     const torch::Tensor& in_norm_w,
                                     const torch::Tensor& w_qkv_p,
                                     const torch::Tensor& q_a_w,
                                     const torch::Tensor& kv_a_w,
                                     const torch::Tensor& w_qb_p,
                                     const torch::Tensor& w_kc_p,
                                     const torch::Tensor& cos_cache,
                                     const torch::Tensor& sin_cache,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& slot_mapping,
                                     torch::Tensor& qkv_a_scratch,
                                     torch::Tensor& kpe_part_scratch,
                                     torch::Tensor& q_norm_scratch,
                                     torch::Tensor& k_cache,
                                     torch::Tensor& q_input_out,
                                     int64_t num_heads,
                                     bool write_k_cache,
                                     float eps) {
  CHECK(num_heads == 16 || num_heads == 8 || num_heads == 4)
      << "Unsupported TP num_heads: " << num_heads;
  CHECK(detail::check_tensor(x, torch::kBFloat16, std::nullopt));
  const torch::Device device = x.device();
  check_decode_pre_attn_tensors(x,
                                in_norm_w,
                                w_qkv_p,
                                q_a_w,
                                kv_a_w,
                                w_qb_p,
                                w_kc_p,
                                cos_cache,
                                sin_cache,
                                positions,
                                slot_mapping,
                                qkv_a_scratch,
                                kpe_part_scratch,
                                q_norm_scratch,
                                k_cache,
                                q_input_out,
                                num_heads,
                                device);
  const int32_t tokens = static_cast<int32_t>(x.size(0));
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  const cnrtQueue_t queue = current_queue(device);
  const int32_t write_cache_flag = write_k_cache ? 1 : 0;
  if (num_heads == 16) {
    joyai_mla_launch_decode_pre_attn_u8_h16(queue,
                                            x.data_ptr(),
                                            in_norm_w.data_ptr(),
                                            w_qkv_p.data_ptr(),
                                            q_a_w.data_ptr(),
                                            kv_a_w.data_ptr(),
                                            w_qb_p.data_ptr(),
                                            w_kc_p.data_ptr(),
                                            cos_cache.data_ptr(),
                                            sin_cache.data_ptr(),
                                            positions.data_ptr<int32_t>(),
                                            slot_mapping.data_ptr<int32_t>(),
                                            qkv_a_scratch.data_ptr(),
                                            kpe_part_scratch.data_ptr(),
                                            q_norm_scratch.data_ptr(),
                                            k_cache.data_ptr(),
                                            q_input_out.data_ptr(),
                                            tokens,
                                            write_cache_flag,
                                            eps);
  } else if (num_heads == 8) {
    joyai_mla_launch_decode_pre_attn_u8_h8(queue,
                                           x.data_ptr(),
                                           in_norm_w.data_ptr(),
                                           w_qkv_p.data_ptr(),
                                           q_a_w.data_ptr(),
                                           kv_a_w.data_ptr(),
                                           w_qb_p.data_ptr(),
                                           w_kc_p.data_ptr(),
                                           cos_cache.data_ptr(),
                                           sin_cache.data_ptr(),
                                           positions.data_ptr<int32_t>(),
                                           slot_mapping.data_ptr<int32_t>(),
                                           qkv_a_scratch.data_ptr(),
                                           kpe_part_scratch.data_ptr(),
                                           q_norm_scratch.data_ptr(),
                                           k_cache.data_ptr(),
                                           q_input_out.data_ptr(),
                                           tokens,
                                           write_cache_flag,
                                           eps);
  } else {
    joyai_mla_launch_decode_pre_attn_u8_h4(queue,
                                           x.data_ptr(),
                                           in_norm_w.data_ptr(),
                                           w_qkv_p.data_ptr(),
                                           q_a_w.data_ptr(),
                                           kv_a_w.data_ptr(),
                                           w_qb_p.data_ptr(),
                                           w_kc_p.data_ptr(),
                                           cos_cache.data_ptr(),
                                           sin_cache.data_ptr(),
                                           positions.data_ptr<int32_t>(),
                                           slot_mapping.data_ptr<int32_t>(),
                                           qkv_a_scratch.data_ptr(),
                                           kpe_part_scratch.data_ptr(),
                                           q_norm_scratch.data_ptr(),
                                           k_cache.data_ptr(),
                                           q_input_out.data_ptr(),
                                           tokens,
                                           write_cache_flag,
                                           eps);
  }
  check_cnrt_launch("joyai_mla_decode_pre_attn_u8_tp");
}

void joyai_mla_decode_post_attn_u8_tp(const torch::Tensor& attn_latent,
                                      const torch::Tensor& w_vc_p,
                                      const torch::Tensor& w_o_p,
                                      torch::Tensor& attn_bmm_scratch,
                                      torch::Tensor& o_partial_out,
                                      int64_t num_heads) {
  CHECK(num_heads == 16 || num_heads == 8 || num_heads == 4)
      << "Unsupported TP num_heads: " << num_heads;
  CHECK(detail::check_tensor(o_partial_out, torch::kBFloat16, std::nullopt));
  const torch::Device device = o_partial_out.device();
  CHECK(detail::supports_mtp592_union8(device))
      << "JoyAI MLA decode U8 requires MTP 592 with >= 8 clusters";
  CHECK_EQ(o_partial_out.dim(), 2);
  CHECK_EQ(o_partial_out.size(1), kJoyaiMlaHiddenSize);
  const int64_t tokens = o_partial_out.size(0);
  CHECK_GE(tokens, 0);
  CHECK_LE(tokens, kMaxDecodeU8Tokens);

  CHECK(detail::check_tensor(attn_latent, torch::kBFloat16, device));
  CHECK_GE(attn_latent.numel(), tokens * num_heads * kKvLoraRank);
  CHECK(detail::check_tensor(w_vc_p, torch::kBFloat16, device));
  CHECK_EQ(w_vc_p.numel(), num_heads * kVHeadDim * kKvLoraRank);
  CHECK(detail::check_tensor(w_o_p, torch::kBFloat16, device));
  CHECK_EQ(w_o_p.numel(), kJoyaiMlaHiddenSize * num_heads * kVHeadDim);
  CHECK(detail::check_tensor(attn_bmm_scratch, torch::kBFloat16, device));
  CHECK_GE(attn_bmm_scratch.numel(), tokens * num_heads * kVHeadDim);
  if (tokens == 0) {
    return;
  }
  const torch::DeviceGuard guard(device);
  const cnrtQueue_t queue = current_queue(device);
  const int32_t tokens_i32 = static_cast<int32_t>(tokens);
  if (num_heads == 16) {
    joyai_mla_launch_decode_post_attn_u8_h16(queue,
                                             attn_latent.data_ptr(),
                                             w_vc_p.data_ptr(),
                                             w_o_p.data_ptr(),
                                             attn_bmm_scratch.data_ptr(),
                                             o_partial_out.data_ptr(),
                                             tokens_i32);
  } else if (num_heads == 8) {
    joyai_mla_launch_decode_post_attn_u8_h8(queue,
                                            attn_latent.data_ptr(),
                                            w_vc_p.data_ptr(),
                                            w_o_p.data_ptr(),
                                            attn_bmm_scratch.data_ptr(),
                                            o_partial_out.data_ptr(),
                                            tokens_i32);
  } else {
    joyai_mla_launch_decode_post_attn_u8_h4(queue,
                                            attn_latent.data_ptr(),
                                            w_vc_p.data_ptr(),
                                            w_o_p.data_ptr(),
                                            attn_bmm_scratch.data_ptr(),
                                            o_partial_out.data_ptr(),
                                            tokens_i32);
  }
  check_cnrt_launch("joyai_mla_decode_post_attn_u8_tp");
}

std::tuple<torch::Tensor, torch::Tensor> joyai_mla_bf16_moe_router(
    const torch::Tensor& hidden_states,
    const torch::Tensor& weight,
    const torch::Tensor& bias_f32,
    double route_scale) {
  CHECK(detail::check_tensor(hidden_states, torch::kBFloat16, std::nullopt));
  const torch::Device dev = hidden_states.device();
  CHECK(supports_joyai_mla_router(dev))
      << "JoyAI BF16 MoE router requires MTP 592";
  CHECK_EQ(hidden_states.dim(), 2);
  CHECK_EQ(hidden_states.size(1), kJoyaiMlaHiddenSize);
  CHECK(detail::check_tensor(weight, torch::kBFloat16, dev));
  CHECK(weight.sizes() ==
        torch::IntArrayRef({kJoyaiMoeNumExperts, kJoyaiMlaHiddenSize}));
  CHECK(detail::check_tensor(bias_f32, torch::kFloat32, dev));
  CHECK(bias_f32.sizes() == torch::IntArrayRef({kJoyaiMoeNumExperts}));
  CHECK(std::isfinite(route_scale)) << "route_scale must be finite";

  const int64_t rows = hidden_states.size(0);
  CHECK_LE(rows, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2)
      << "rows exceeds router int32 pair limit";
  const torch::DeviceGuard guard(dev);
  torch::Tensor out_weights = torch::empty(
      {rows, kJoyaiMoeTopk}, hidden_states.options().dtype(torch::kFloat32));
  torch::Tensor out_ids = torch::empty(
      {rows, kJoyaiMoeTopk}, hidden_states.options().dtype(torch::kInt32));
  if (rows > 0) {
    const cnrtRet_t ret =
        joyai_mla_launch_bf16_moe_router(current_queue(dev),
                                         hidden_states.data_ptr(),
                                         weight.data_ptr(),
                                         bias_f32.data_ptr<float>(),
                                         out_weights.data_ptr<float>(),
                                         out_ids.data_ptr<int32_t>(),
                                         static_cast<int32_t>(rows),
                                         static_cast<float>(route_scale));
    CHECK_EQ(ret, cnrtSuccess) << "joyai_mla_bf16_moe_router launch failed";
  }
  return {std::move(out_weights), std::move(out_ids)};
}

}  // namespace xllm::kernel::mlu::bangc
