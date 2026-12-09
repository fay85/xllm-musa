/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <sys/mman.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>
#include "core/util/env_var.h"
#include <torch/utils.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_engram_gather.h"

namespace xllm::layer {

// Original FP8-E4M3 table bytes and UE8M0 per-32 scales remain device resident
// and row-sharded by whole Engram heads, as in the current original model.
// Lookup decodes only requested rows, never the complete table into BF16.
class DeepseekV41EngramEmbedding final {
 public:
  DeepseekV41EngramEmbedding(torch::Tensor weight,
                             torch::Tensor scales,
                             int64_t vocab_start,
                             int64_t head_start,
                             int64_t local_heads,
                             ProcessGroup* group = nullptr,
                             std::string aot_directory = {})
      : weight_(std::move(weight)),
        scales_(std::move(scales)),
        vocab_start_(vocab_start),
        head_start_(head_start),
        local_heads_(local_heads),
        group_(group),
        aot_directory_(std::move(aot_directory)) {
    CHECK(weight_.defined() && scales_.defined());
    CHECK(weight_.device().type() == torch::kPrivateUse1 || weight_.is_cpu());
    CHECK_EQ(scales_.device(), weight_.device());
    CHECK_EQ(weight_.scalar_type(), torch::kUInt8);
    CHECK_EQ(scales_.scalar_type(), torch::kUInt8);
    CHECK_EQ(weight_.dim(), 2);
    CHECK_EQ(scales_.dim(), 2);
    CHECK_GT(weight_.size(0), 0);
    CHECK_GT(weight_.size(1), 0);
    CHECK_EQ(weight_.size(1) % 32, 0);
    CHECK_EQ(scales_.sizes(),
             torch::IntArrayRef({weight_.size(0), weight_.size(1) / 32}));
    CHECK_GE(vocab_start_, 0);
    CHECK_GE(head_start_, 0);
    CHECK_GT(local_heads_, 0);
    if (weight_.is_cpu()) {
      weight_ = weight_.contiguous();
      scales_ = scales_.contiguous();
      static const bool hugepage =
          util::get_bool_env("XLLM_DSV41_ENGRAM_MADV_HUGEPAGE", true);
      if (hugepage) {
        (void)::madvise(weight_.data_ptr(), weight_.nbytes(), MADV_HUGEPAGE);
        (void)::madvise(scales_.data_ptr(), scales_.nbytes(), MADV_HUGEPAGE);
      }
    }
  }

  torch::Tensor local(const torch::Tensor& hash_ids) const {
    CHECK(hash_ids.defined());
    CHECK(hash_ids.device().type() == torch::kPrivateUse1);
    CHECK(weight_.is_cpu() || hash_ids.device() == weight_.device());
    CHECK(hash_ids.scalar_type() == torch::kInt32 ||
          hash_ids.scalar_type() == torch::kInt64);
    CHECK_EQ(hash_ids.dim(), 2);
    CHECK_GE(hash_ids.size(1), head_start_ + local_heads_);
    torch::DeviceGuard guard(hash_ids.device());
    torch::Tensor owned;
    torch::Tensor payload;
    torch::Tensor raw_scale;
    if (weight_.is_cpu()) {
      const torch::Tensor columns_cpu =
          hash_ids.narrow(1, head_start_, local_heads_)
              .to(torch::kCPU, torch::kInt64)
              .contiguous();
      if (!aot_directory_.empty() && weight_.size(1) == 256) {
        const int64_t total_rows = columns_cpu.numel();
        if (total_rows == 0) {
          return torch::empty({hash_ids.size(0), local_heads_, weight_.size(1)},
                              hash_ids.options().dtype(torch::kBFloat16));
        }
        const int64_t vocab_rows = weight_.size(0);
        const int64_t cols = weight_.size(1);
        const int64_t scale_cols = scales_.size(1);
        const int64_t* col_ptr = columns_cpu.data_ptr<int64_t>();
        const uint8_t* w_src = weight_.data_ptr<uint8_t>();
        const uint8_t* s_src = scales_.data_ptr<uint8_t>();
        // Synchronous D2H on columns_cpu above guarantees all prior async H2D
        // DMA copies from our pinned staging buffers on this stream have
        // finished before we refill them.
        std::lock_guard<std::mutex> lock(pin_mu_);
        if (!idx_pin_.defined() || idx_pin_.size(0) < total_rows) {
          const int64_t cap = std::max<int64_t>(total_rows, 512);
          const auto pin_u8 = torch::TensorOptions()
                                  .device(torch::kCPU)
                                  .dtype(torch::kUInt8)
                                  .pinned_memory(true);
          const auto pin_i64 = torch::TensorOptions()
                                   .device(torch::kCPU)
                                   .dtype(torch::kInt64)
                                   .pinned_memory(true);
          w_pin_ = torch::empty({cap, cols}, pin_u8);
          s_pin_ = torch::empty({cap, scale_cols}, pin_u8);
          idx_pin_ = torch::empty({cap}, pin_i64);
        }
        uint8_t* w_dst = w_pin_.data_ptr<uint8_t>();
        uint8_t* s_dst = s_pin_.data_ptr<uint8_t>();
        int64_t* local_ptr = idx_pin_.data_ptr<int64_t>();
        int64_t n_owned = 0;
        int64_t xfer_rows = 0;
        static const bool engram_parallel =
            util::get_bool_env("XLLM_DSV41_ENGRAM_CPU_PARALLEL", true);
        if (engram_parallel && total_rows >= 1024) {
          constexpr int64_t kChunks = 16;
          const int64_t chunk_sz = (total_rows + kChunks - 1) / kChunks;
          int64_t counts[kChunks] = {};
          int64_t offsets[kChunks] = {};
          at::parallel_for(0, kChunks, 1, [&](int64_t cb, int64_t ce) {
            for (int64_t c = cb; c < ce; ++c) {
              const int64_t b = c * chunk_sz;
              const int64_t e = std::min<int64_t>(total_rows, b + chunk_sz);
              int64_t cnt = 0;
              for (int64_t i = b; i < e; ++i) {
                const int64_t rel = col_ptr[i] - vocab_start_;
                if (rel >= 0 && rel < vocab_rows) ++cnt;
              }
              counts[c] = cnt;
            }
          });
          int64_t total_owned = 0;
          for (int64_t c = 0; c < kChunks; ++c) {
            offsets[c] = total_owned;
            total_owned += counts[c];
          }
          at::parallel_for(0, kChunks, 1, [&](int64_t cb, int64_t ce) {
            for (int64_t c = cb; c < ce; ++c) {
              const int64_t b = c * chunk_sz;
              const int64_t e = std::min<int64_t>(total_rows, b + chunk_sz);
              int64_t out_idx = offsets[c];
              for (int64_t i = b; i < e; ++i) {
                const int64_t rel = col_ptr[i] - vocab_start_;
                if (rel >= 0 && rel < vocab_rows) {
                  std::memcpy(w_dst + out_idx * cols, w_src + rel * cols, cols);
                  std::memcpy(s_dst + out_idx * scale_cols,
                              s_src + rel * scale_cols,
                              scale_cols);
                  local_ptr[i] = out_idx++;
                } else {
                  local_ptr[i] = -1;
                }
              }
            }
          });
          n_owned = total_owned;
          xfer_rows = n_owned;
          if (xfer_rows == 0) {
            std::memset(w_dst, 0, cols);
            std::memset(s_dst, 0, scale_cols);
            xfer_rows = 1;
          }
        } else {
          for (int64_t i = 0; i < total_rows; ++i) {
            const int64_t rel = col_ptr[i] - vocab_start_;
            if (rel >= 0 && rel < vocab_rows) {
              std::memcpy(w_dst + n_owned * cols, w_src + rel * cols, cols);
              std::memcpy(s_dst + n_owned * scale_cols,
                          s_src + rel * scale_cols,
                          scale_cols);
              local_ptr[i] = n_owned++;
            } else {
              local_ptr[i] = -1;
            }
          }
          xfer_rows = n_owned;
          if (xfer_rows == 0) {
            std::memset(w_dst, 0, cols);
            std::memset(s_dst, 0, scale_cols);
            xfer_rows = 1;
          }
        }
        const torch::Tensor w_gpu =
            w_pin_.narrow(0, 0, xfer_rows)
                .to(hash_ids.device(), /*non_blocking=*/false);
        const torch::Tensor s_gpu =
            s_pin_.narrow(0, 0, xfer_rows)
                .to(hash_ids.device(), /*non_blocking=*/false);
        const torch::Tensor idx_gpu =
            idx_pin_.narrow(0, 0, total_rows)
                .to(hash_ids.device(), /*non_blocking=*/false);
        LOG_FIRST_N(INFO, 2)
            << "Native V4.1 Engram CPU pinned compact AOT gather: total_rows="
            << total_rows << " owned_rows=" << n_owned;
        return kernel::musa::deepseek_v41_engram_gather(
                   w_gpu, s_gpu, idx_gpu, /*row_lo=*/0, aot_directory_)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
      }
      const torch::Tensor owned_cpu =
          columns_cpu.ge(vocab_start_)
              .logical_and(columns_cpu.lt(vocab_start_ + weight_.size(0)));
      const torch::Tensor ids_cpu =
          (columns_cpu - vocab_start_).clamp(0, weight_.size(0) - 1).flatten();
      payload = weight_.index_select(0, ids_cpu)
                    .to(hash_ids.device())
                    .to(torch::kInt32);
      raw_scale = scales_.index_select(0, ids_cpu)
                      .to(hash_ids.device())
                      .to(torch::kInt32);
      owned = owned_cpu.to(hash_ids.device());
    } else {
      const torch::Tensor columns =
          hash_ids.narrow(1, head_start_, local_heads_).to(torch::kInt64);
      if (!aot_directory_.empty()) {
        return kernel::musa::deepseek_v41_engram_gather(weight_,
                                                        scales_,
                                                        columns.contiguous(),
                                                        vocab_start_,
                                                        aot_directory_)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
      }
      owned = columns.ge(vocab_start_)
                  .logical_and(columns.lt(vocab_start_ + weight_.size(0)));
      const torch::Tensor ids =
          (columns - vocab_start_).clamp(0, weight_.size(0) - 1).flatten();
      payload = weight_.index_select(0, ids).to(torch::kInt32);
      raw_scale = scales_.index_select(0, ids).to(torch::kInt32);
    }
    const torch::Tensor magnitude = torch::bitwise_and(payload, 127);
    const torch::Tensor exponent =
        torch::bitwise_and(torch::bitwise_right_shift(magnitude, 3), 15);
    const torch::Tensor mantissa =
        torch::bitwise_and(magnitude, 7).to(torch::kFloat32);
    const torch::Tensor normal =
        (1.0 + mantissa / 8.0) *
        torch::exp2(exponent.to(torch::kFloat32) - 7.0);
    const torch::Tensor subnormal = mantissa * (1.0 / 512.0);
    torch::Tensor decoded = torch::where(exponent.gt(0), normal, subnormal);
    decoded = torch::where(
        magnitude.eq(127), std::numeric_limits<float>::quiet_NaN(), decoded);
    decoded = decoded * torch::where(payload.ge(128), -1.0, 1.0);
    torch::Tensor bits = torch::where(
        raw_scale.eq(0), 0x00400000, torch::bitwise_left_shift(raw_scale, 23));
    bits = torch::where(raw_scale.eq(255), 0x7fc00000, bits);
    const torch::Tensor scale =
        bits.contiguous().view(torch::kFloat32).repeat_interleave(32, -1);
    const torch::Tensor rows =
        (decoded * scale)
            .to(torch::kBFloat16)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
    return torch::where(owned.unsqueeze(-1), rows, 0);
  }

  bool is_cpu_offload_aot() const {
    return weight_.is_cpu() && weight_.size(1) == 256;
  }
  int64_t head_start() const { return head_start_; }
  int64_t local_heads() const { return local_heads_; }
  int64_t dim() const { return weight_.size(1); }
  ProcessGroup* group() const { return group_; }

  // Wave 5N-2: Bit-exact CPU FP8-E4M3 + UE8M0 LUT dequantization into caller's pinned BF16 buffer!
  // Matches lines 242-264 bit-for-bit; eliminates 6 blocking H2D copies + 2 AOT gather launches!
  void dequant_cpu_columns_into(const torch::Tensor& columns_cpu,
                                c10::BFloat16* dst_bf16) const {
    CHECK(weight_.is_cpu());
    CHECK_EQ(columns_cpu.dim(), 2);
    CHECK(columns_cpu.is_cpu() && columns_cpu.is_contiguous());
    static const struct LutInit {
      float fp8[256];
      float scale[256];
      LutInit() {
        for (int b = 0; b < 256; ++b) {
          const int mag = b & 127;
          const int exp = (mag >> 3) & 15;
          const float mant = static_cast<float>(mag & 7);
          float v = (exp > 0) ? ((1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7))
                              : (mant * (1.0f / 512.0f));
          if (mag == 127) v = std::numeric_limits<float>::quiet_NaN();
          if (b >= 128) v = -v;
          fp8[b] = v;
        }
        for (int s = 0; s < 256; ++s) {
          const uint32_t bits = (s == 0) ? 0x00400000u
                              : ((s == 255) ? 0x7fc00000u
                                            : (static_cast<uint32_t>(s) << 23));
          float sc;
          std::memcpy(&sc, &bits, 4);
          scale[s] = sc;
        }
      }
    } lut;
    const int64_t total_rows = columns_cpu.numel();
    const int64_t vocab_rows = weight_.size(0);
    const int64_t cols = weight_.size(1);
    const int64_t scale_cols = scales_.size(1);
    const int64_t* col_ptr = columns_cpu.data_ptr<int64_t>();
    const uint8_t* w_src = weight_.data_ptr<uint8_t>();
    const uint8_t* s_src = scales_.data_ptr<uint8_t>();
    for (int64_t i = 0; i < total_rows; ++i) {
      c10::BFloat16* out_row = dst_bf16 + i * cols;
      const int64_t rel = col_ptr[i] - vocab_start_;
      if (rel >= 0 && rel < vocab_rows) {
        const uint8_t* w_row = w_src + rel * cols;
        const uint8_t* s_row = s_src + rel * scale_cols;
        for (int64_t g = 0; g < scale_cols; ++g) {
          const float sc = lut.scale[s_row[g]];
          const int64_t base = g << 5;
          for (int64_t j = 0; j < 32; ++j) {
            out_row[base + j] = c10::BFloat16(lut.fp8[w_row[base + j]] * sc);
          }
        }
      } else {
        std::memset(out_row, 0, static_cast<size_t>(cols) * sizeof(c10::BFloat16));
      }
    }
  }

  // Wave 5Y-3c: Direct int32 [Q, L, H] slice LUT dequant (zero GPU clone & zero int64 cast!)
  void dequant_cpu_i32_slice_into(const int32_t* hashes_i32,
                                  int64_t q_rows,
                                  int64_t n_layers,
                                  int64_t n_heads,
                                  int64_t layer_idx,
                                  int64_t h_start,
                                  int64_t l_heads,
                                  c10::BFloat16* dst_bf16) const {
    CHECK(weight_.is_cpu());
    static const struct LutInit {
      float fp8[256];
      float scale[256];
      LutInit() {
        for (int b = 0; b < 256; ++b) {
          const int mag = b & 127;
          const int exp = (mag >> 3) & 15;
          const float mant = static_cast<float>(mag & 7);
          float v = (exp > 0) ? ((1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7))
                              : (mant * (1.0f / 512.0f));
          if (mag == 127) v = std::numeric_limits<float>::quiet_NaN();
          if (b >= 128) v = -v;
          fp8[b] = v;
        }
        for (int s = 0; s < 256; ++s) {
          const uint32_t bits = (s == 0) ? 0x00400000u
                              : ((s == 255) ? 0x7fc00000u
                                            : (static_cast<uint32_t>(s) << 23));
          float sc;
          std::memcpy(&sc, &bits, 4);
          scale[s] = sc;
        }
      }
    } lut;
    const int64_t vocab_rows = weight_.size(0);
    const int64_t cols = weight_.size(1);
    const int64_t scale_cols = scales_.size(1);
    const uint8_t* w_src = weight_.data_ptr<uint8_t>();
    const uint8_t* s_src = scales_.data_ptr<uint8_t>();
    // W5Z-3: Issue all random DRAM prefetches in parallel across MSHRs first!
    for (int64_t q = 0; q < q_rows; ++q) {
      const int32_t* row_h = hashes_i32 + (q * n_layers + layer_idx) * n_heads + h_start;
      for (int64_t h = 0; h < l_heads; ++h) {
        const int64_t rel = static_cast<int64_t>(row_h[h]) - vocab_start_;
        if (rel >= 0 && rel < vocab_rows) {
          const uint8_t* w_row = w_src + rel * cols;
          __builtin_prefetch(w_row, 0, 0);
          if (cols > 64) __builtin_prefetch(w_row + 64, 0, 0);
          if (cols > 128) __builtin_prefetch(w_row + 128, 0, 0);
          if (cols > 192) __builtin_prefetch(w_row + 192, 0, 0);
          __builtin_prefetch(s_src + rel * scale_cols, 0, 0);
        }
      }
    }
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst_bf16);
    int64_t out_i = 0;
    for (int64_t q = 0; q < q_rows; ++q) {
      const int32_t* row_h = hashes_i32 + (q * n_layers + layer_idx) * n_heads + h_start;
      for (int64_t h = 0; h < l_heads; ++h) {
        uint16_t* out_row = dst_u16 + (out_i++) * cols;
        const int64_t rel = static_cast<int64_t>(row_h[h]) - vocab_start_;
        if (rel >= 0 && rel < vocab_rows) {
          const uint8_t* w_row = w_src + rel * cols;
          const uint8_t* s_row = s_src + rel * scale_cols;
          for (int64_t g = 0; g < scale_cols; ++g) {
            const float sc = lut.scale[s_row[g]];
            const int64_t base = g << 5;
            for (int64_t j = 0; j < 32; ++j) {
              const float vf = lut.fp8[w_row[base + j]] * sc;
              uint32_t u;
              std::memcpy(&u, &vf, 4);
              if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                out_row[base + j] = static_cast<uint16_t>((u >> 16) | 0x0040u);
              } else {
                out_row[base + j] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
              }
            }
          }
        } else {
          std::memset(out_row, 0, static_cast<size_t>(cols) * sizeof(uint16_t));
        }
      }
    }
  }

  // Wave 5A-5: local CPU-offload gather from already-transferred CPU int64
  // columns [rows, local_heads] — avoids redundant D2H syncs across L1 & L14!
  torch::Tensor local_from_cpu_columns(const torch::Tensor& columns_cpu,
                                       const torch::Device& dev) const {
    CHECK(is_cpu_offload_aot());
    CHECK_EQ(columns_cpu.dim(), 2);
    CHECK(columns_cpu.is_cpu() && columns_cpu.is_contiguous());
    const int64_t rows = columns_cpu.size(0);
    const int64_t total_rows = columns_cpu.numel();
    if (total_rows == 0) {
      return torch::empty({rows, local_heads_, weight_.size(1)},
                          torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
    }
    if (aot_directory_.empty()) {
      const int64_t cols = weight_.size(1);
      std::lock_guard<std::mutex> lock(pin_mu_);
      if (!bf16_pin_.defined() || bf16_pin_.size(0) < total_rows) {
        const int64_t cap = std::max<int64_t>(total_rows, 512);
        bf16_pin_ = torch::empty(
            {cap, cols},
            torch::TensorOptions()
                .device(torch::kCPU)
                .dtype(torch::kBFloat16)
                .pinned_memory(true));
      }
      dequant_cpu_columns_into(columns_cpu, bf16_pin_.data_ptr<c10::BFloat16>());
      torch::DeviceGuard guard(dev);
      return bf16_pin_.narrow(0, 0, total_rows)
          .to(dev, /*non_blocking=*/false)
          .view({rows, local_heads_, cols});
    }
    const int64_t vocab_rows = weight_.size(0);
    const int64_t cols = weight_.size(1);
    const int64_t scale_cols = scales_.size(1);
    const int64_t* col_ptr = columns_cpu.data_ptr<int64_t>();
    const uint8_t* w_src = weight_.data_ptr<uint8_t>();
    const uint8_t* s_src = scales_.data_ptr<uint8_t>();
    std::lock_guard<std::mutex> lock(pin_mu_);
    if (!idx_pin_.defined() || idx_pin_.size(0) < total_rows) {
      const int64_t cap = std::max<int64_t>(total_rows, 512);
      const auto pin_u8 = torch::TensorOptions().device(torch::kCPU).dtype(torch::kUInt8).pinned_memory(true);
      const auto pin_i64 = torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64).pinned_memory(true);
      w_pin_ = torch::empty({cap, cols}, pin_u8);
      s_pin_ = torch::empty({cap, scale_cols}, pin_u8);
      idx_pin_ = torch::empty({cap}, pin_i64);
    }
    uint8_t* w_dst = w_pin_.data_ptr<uint8_t>();
    uint8_t* s_dst = s_pin_.data_ptr<uint8_t>();
    int64_t* local_ptr = idx_pin_.data_ptr<int64_t>();
    int64_t n_owned = 0;
    for (int64_t i = 0; i < total_rows; ++i) {
      const int64_t rel = col_ptr[i] - vocab_start_;
      if (rel >= 0 && rel < vocab_rows) {
        std::memcpy(w_dst + n_owned * cols, w_src + rel * cols, cols);
        std::memcpy(s_dst + n_owned * scale_cols, s_src + rel * scale_cols, scale_cols);
        local_ptr[i] = n_owned++;
      } else {
        local_ptr[i] = -1;
      }
    }
    int64_t xfer_rows = n_owned;
    if (xfer_rows == 0) {
      std::memset(w_dst, 0, cols);
      std::memset(s_dst, 0, scale_cols);
      xfer_rows = 1;
    }
    // Wave 5F-1: Complete pinned H2D before releasing pin_mu_ so next step never overwrites idx_pin_!
    torch::DeviceGuard guard(dev);
    const torch::Tensor w_gpu = w_pin_.narrow(0, 0, xfer_rows).to(dev, /*non_blocking=*/false);
    const torch::Tensor s_gpu = s_pin_.narrow(0, 0, xfer_rows).to(dev, /*non_blocking=*/false);
    const torch::Tensor idx_gpu = idx_pin_.narrow(0, 0, total_rows).to(dev, /*non_blocking=*/false);
    return kernel::musa::deepseek_v41_engram_gather(
               w_gpu, s_gpu, idx_gpu, /*row_lo=*/0, aot_directory_)
        .view({rows, local_heads_, cols});
  }

  struct AsyncCpuGatherJob {
    torch::Tensor columns_cpu;
    torch::Device device = torch::kCPU;
    int64_t rows = 0;
    int64_t total_rows = 0;
    std::promise<std::pair<int64_t, int64_t>> done_promise;
    std::future<std::pair<int64_t, int64_t>> done_future;
    bool use_cpu_lut = false;
    bool prepared = false;
  };

  std::shared_ptr<AsyncCpuGatherJob> prepare_cpu_gather_job(
      const torch::Tensor& hash_ids) const {
    CHECK(is_cpu_offload_aot());
    CHECK_EQ(hash_ids.dim(), 2);
    CHECK_GE(hash_ids.size(1), head_start_ + local_heads_);
    auto job = std::make_shared<AsyncCpuGatherJob>();
    job->device = hash_ids.device();
    job->rows = hash_ids.size(0);
    job->use_cpu_lut = aot_directory_.empty();
    job->columns_cpu = hash_ids.narrow(1, head_start_, local_heads_)
                           .to(torch::kCPU, torch::kInt64)
                           .contiguous();
    job->total_rows = job->columns_cpu.numel();
    job->done_future = job->done_promise.get_future();
    {
      std::lock_guard<std::mutex> lock(pin_mu_);
      const int64_t cols = weight_.size(1);
      const int64_t scale_cols = scales_.size(1);
      if (job->use_cpu_lut) {
        if (!bf16_pin_.defined() || bf16_pin_.size(0) < job->total_rows) {
          const int64_t cap = std::max<int64_t>(job->total_rows, 512);
          bf16_pin_ = torch::empty(
              {cap, cols},
              torch::TensorOptions()
                  .device(torch::kCPU)
                  .dtype(torch::kBFloat16)
                  .pinned_memory(true));
        }
      } else if (!idx_pin_.defined() || idx_pin_.size(0) < job->total_rows) {
        const int64_t cap = std::max<int64_t>(job->total_rows, 512);
        const auto pin_u8 = torch::TensorOptions()
                                .device(torch::kCPU)
                                .dtype(torch::kUInt8)
                                .pinned_memory(true);
        const auto pin_i64 = torch::TensorOptions()
                                 .device(torch::kCPU)
                                 .dtype(torch::kInt64)
                                 .pinned_memory(true);
        w_pin_ = torch::empty({cap, cols}, pin_u8);
        s_pin_ = torch::empty({cap, scale_cols}, pin_u8);
        idx_pin_ = torch::empty({cap}, pin_i64);
      }
    }
    job->prepared = true;
    return job;
  }

  // Runs purely on CPU threads with zero PyTorch/MUSA API calls.
  void execute_cpu_gather_job(AsyncCpuGatherJob& job) const {
    const int64_t total_rows = job.total_rows;
    if (total_rows == 0) {
      job.done_promise.set_value({0, 0});
      return;
    }
    const int64_t vocab_rows = weight_.size(0);
    const int64_t cols = weight_.size(1);
    const int64_t scale_cols = scales_.size(1);
    const int64_t* col_ptr = job.columns_cpu.data_ptr<int64_t>();
    const uint8_t* w_src = weight_.data_ptr<uint8_t>();
    const uint8_t* s_src = scales_.data_ptr<uint8_t>();
    std::lock_guard<std::mutex> lock(pin_mu_);
    if (job.use_cpu_lut) {
      static const struct LutInit {
        float fp8[256];
        float scale[256];
        LutInit() {
          for (int b = 0; b < 256; ++b) {
            const int mag = b & 127;
            const int exp = (mag >> 3) & 15;
            const float mant = static_cast<float>(mag & 7);
            float v = (exp > 0) ? ((1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7))
                                : (mant * (1.0f / 512.0f));
            if (mag == 127) v = std::numeric_limits<float>::quiet_NaN();
            if (b >= 128) v = -v;
            fp8[b] = v;
          }
          for (int s = 0; s < 256; ++s) {
            const uint32_t bits = (s == 0) ? 0x00400000u
                                : ((s == 255) ? 0x7fc00000u
                                              : (static_cast<uint32_t>(s) << 23));
            float sc;
            std::memcpy(&sc, &bits, 4);
            scale[s] = sc;
          }
        }
      } lut;
      c10::BFloat16* dst_bf16 = bf16_pin_.data_ptr<c10::BFloat16>();
      constexpr int64_t kThreads = 8;
      const int64_t chunk_sz = (total_rows + kThreads - 1) / kThreads;
      int64_t counts[kThreads] = {};
      auto lut_fn = [&](int64_t c) {
        const int64_t b = c * chunk_sz;
        const int64_t e = std::min<int64_t>(total_rows, b + chunk_sz);
        int64_t owned_cnt = 0;
        for (int64_t i = b; i < e; ++i) {
          c10::BFloat16* out_row = dst_bf16 + i * cols;
          const int64_t rel = col_ptr[i] - vocab_start_;
          if (rel >= 0 && rel < vocab_rows) {
            ++owned_cnt;
            const uint8_t* w_row = w_src + rel * cols;
            const uint8_t* s_row = s_src + rel * scale_cols;
            for (int64_t g = 0; g < scale_cols; ++g) {
              const float sc = lut.scale[s_row[g]];
              const int64_t base = g << 5;
              for (int64_t j = 0; j < 32; ++j) {
                out_row[base + j] = c10::BFloat16(lut.fp8[w_row[base + j]] * sc);
              }
            }
          } else {
            std::memset(out_row, 0, static_cast<size_t>(cols) * sizeof(c10::BFloat16));
          }
        }
        counts[c] = owned_cnt;
      };
      std::vector<std::thread> workers;
      workers.reserve(kThreads - 1);
      for (int64_t c = 1; c < kThreads; ++c) workers.emplace_back(lut_fn, c);
      lut_fn(0);
      for (auto& t : workers) t.join();
      int64_t total_owned = 0;
      for (int64_t c = 0; c < kThreads; ++c) total_owned += counts[c];
      job.done_promise.set_value({total_owned, total_rows});
      return;
    }
    uint8_t* w_dst = w_pin_.data_ptr<uint8_t>();
    uint8_t* s_dst = s_pin_.data_ptr<uint8_t>();
    int64_t* local_ptr = idx_pin_.data_ptr<int64_t>();
    constexpr int64_t kThreads = 8;
    const int64_t chunk_sz = (total_rows + kThreads - 1) / kThreads;
    int64_t counts[kThreads] = {};
    int64_t offsets[kThreads] = {};
    {
      std::vector<std::thread> workers;
      workers.reserve(kThreads - 1);
      auto count_fn = [&](int64_t c) {
        const int64_t b = c * chunk_sz;
        const int64_t e = std::min<int64_t>(total_rows, b + chunk_sz);
        int64_t cnt = 0;
        for (int64_t i = b; i < e; ++i) {
          const int64_t rel = col_ptr[i] - vocab_start_;
          if (rel >= 0 && rel < vocab_rows) ++cnt;
        }
        counts[c] = cnt;
      };
      for (int64_t c = 1; c < kThreads; ++c) workers.emplace_back(count_fn, c);
      count_fn(0);
      for (auto& t : workers) t.join();
    }
    int64_t total_owned = 0;
    for (int64_t c = 0; c < kThreads; ++c) {
      offsets[c] = total_owned;
      total_owned += counts[c];
    }
    {
      std::vector<std::thread> workers;
      workers.reserve(kThreads - 1);
      auto copy_fn = [&](int64_t c) {
        const int64_t b = c * chunk_sz;
        const int64_t e = std::min<int64_t>(total_rows, b + chunk_sz);
        int64_t out_idx = offsets[c];
        for (int64_t i = b; i < e; ++i) {
          const int64_t rel = col_ptr[i] - vocab_start_;
          if (rel >= 0 && rel < vocab_rows) {
            std::memcpy(w_dst + out_idx * cols, w_src + rel * cols, cols);
            std::memcpy(s_dst + out_idx * scale_cols,
                        s_src + rel * scale_cols,
                        scale_cols);
            local_ptr[i] = out_idx++;
          } else {
            local_ptr[i] = -1;
          }
        }
      };
      for (int64_t c = 1; c < kThreads; ++c) workers.emplace_back(copy_fn, c);
      copy_fn(0);
      for (auto& t : workers) t.join();
    }
    int64_t xfer_rows = total_owned;
    if (xfer_rows == 0) {
      std::memset(w_dst, 0, cols);
      std::memset(s_dst, 0, scale_cols);
      xfer_rows = 1;
    }
    job.done_promise.set_value({total_owned, xfer_rows});
  }

  torch::Tensor finish_lookup_async(AsyncCpuGatherJob& job,
                                    int64_t pad_tail,
                                    bool row_partitioned) const {
    const auto [n_owned, xfer_rows] = job.done_future.get();
    torch::DeviceGuard guard(job.device);
    const int64_t world_size = group_ == nullptr ? 1 : group_->world_size();
    torch::Tensor loc;
    if (job.total_rows == 0) {
      loc = torch::empty({job.rows, local_heads_, weight_.size(1)},
                         torch::TensorOptions()
                             .device(job.device)
                             .dtype(torch::kBFloat16));
    } else if (job.use_cpu_lut) {
      std::lock_guard<std::mutex> lock(pin_mu_);
      loc = bf16_pin_.narrow(0, 0, job.total_rows)
                .to(job.device, /*non_blocking=*/false)
                .view({job.rows, local_heads_, weight_.size(1)});
    } else {
      std::lock_guard<std::mutex> lock(pin_mu_);
      const torch::Tensor w_gpu =
          w_pin_.narrow(0, 0, xfer_rows).to(job.device, /*non_blocking=*/false);
      const torch::Tensor s_gpu =
          s_pin_.narrow(0, 0, xfer_rows).to(job.device, /*non_blocking=*/false);
      const torch::Tensor idx_gpu =
          idx_pin_.narrow(0, 0, job.total_rows)
              .to(job.device, /*non_blocking=*/false);
      loc = kernel::musa::deepseek_v41_engram_gather(
                w_gpu, s_gpu, idx_gpu, /*row_lo=*/0, aot_directory_)
                .view({job.rows, local_heads_, weight_.size(1)});
    }
    if (group_ != nullptr && world_size > 1) {
      const int64_t padded_rows = job.rows + pad_tail;
      if (row_partitioned && padded_rows % world_size == 0) {
        torch::Tensor loc_pad = loc;
        if (pad_tail > 0) {
          loc_pad = torch::cat(
              {loc,
               torch::zeros({pad_tail, local_heads_, weight_.size(1)},
                            loc.options())},
              0);
        }
        const int64_t local_rows = padded_rows / world_size;
        torch::Tensor send_buf =
            loc_pad.contiguous()
                .view({world_size, local_rows, local_heads_, weight_.size(1)});
        torch::Tensor recv_buf = torch::empty_like(send_buf);
        group_->all_to_all_single(recv_buf, send_buf, {}, {});
        LOG_FIRST_N(INFO, 2)
            << "V41_W46_ASYNC_ENGRAM_ALLTOALL rows=" << job.rows
            << " pad=" << pad_tail << " local_rows=" << local_rows
            << " owned=" << n_owned;
        return recv_buf.permute({1, 0, 2, 3})
            .reshape({local_rows, world_size * local_heads_, weight_.size(1)})
            .contiguous();
      }
      torch::Tensor loc_contig = loc.contiguous();
      if (auto gathered = musa_allgather_custom(group_, loc_contig)) {
        return gathered
            ->view({world_size, loc_contig.size(0), local_heads_,
                    weight_.size(1)})
            .permute({1, 0, 2, 3})
            .reshape({loc_contig.size(0), world_size * local_heads_,
                      weight_.size(1)})
            .contiguous();
      }
      return parallel_state::gather(loc, group_, /*dim=*/1);
    }
    return loc;
  }

  torch::Tensor lookup(const torch::Tensor& hash_ids) const {
    const int64_t world_size = group_ == nullptr ? 1 : group_->world_size();
    CHECK_EQ(hash_ids.size(1), local_heads_ * world_size);
    CHECK_EQ(head_start_,
             local_heads_ * (group_ == nullptr ? 0 : group_->rank()));
    torch::Tensor loc = local(hash_ids);
    if (group_ != nullptr && world_size > 1) {
      torch::Tensor loc_contig = loc.contiguous();
      if (auto gathered = musa_allgather_custom(group_, loc_contig)) {
        return gathered
            ->view({world_size, loc_contig.size(0), local_heads_,
                    weight_.size(1)})
            .permute({1, 0, 2, 3})
            .reshape({loc_contig.size(0), world_size * local_heads_,
                      weight_.size(1)})
            .contiguous();
      }
    }
    return parallel_state::gather(loc, group_, /*dim=*/1);
  }

 private:
  torch::Tensor weight_;
  torch::Tensor scales_;
  int64_t vocab_start_;
  int64_t head_start_;
  int64_t local_heads_;
  ProcessGroup* group_;
  std::string aot_directory_;
  mutable std::mutex pin_mu_;
  mutable torch::Tensor w_pin_;
  mutable torch::Tensor s_pin_;
  mutable torch::Tensor idx_pin_;
  mutable torch::Tensor bf16_pin_;
};

}  // namespace xllm::layer
