/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_engram_gather.h"

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <unordered_map>
#include <vector>

#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm::kernel::musa {
namespace {

struct EngramDequantLut {
  std::array<float, 256> fp8;
  std::array<float, 256> scale;
};

const EngramDequantLut& get_engram_dequant_lut() {
  static const EngramDequantLut kLut = []() {
    EngramDequantLut lut{};
    for (int32_t byte_val = 0; byte_val < 256; ++byte_val) {
      const int32_t mag = byte_val & 127;
      const int32_t exp = (mag >> 3) & 15;
      const float mant = static_cast<float>(mag & 7);
      float value = (exp > 0)
                        ? ((1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7))
                        : (mant * (1.0f / 512.0f));
      if (mag == 127) {
        value = std::numeric_limits<float>::quiet_NaN();
      }
      if (byte_val >= 128) {
        value = -value;
      }
      lut.fp8[static_cast<size_t>(byte_val)] = value;
    }
    for (int32_t scale_val = 0; scale_val < 256; ++scale_val) {
      const uint32_t bits =
          (scale_val == 0)
              ? 0x00400000u
              : ((scale_val == 255) ? 0x7FC00000u
                                    : (static_cast<uint32_t>(scale_val) << 23));
      float factor = 0.0f;
      std::memcpy(&factor, &bits, sizeof(factor));
      lut.scale[static_cast<size_t>(scale_val)] = factor;
    }
    return lut;
  }();
  return kLut;
}

bool engram_spin_sync_enabled() {
  static const bool kEnabled = []() {
    const char* raw = std::getenv("XLLM_DSV41_W6P_ENGRAM_SPIN_SYNC");
    if (raw == nullptr) {
      return false;
    }
    return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "TRUE") == 0;
  }();
  return kEnabled;
}

void prefetch_engram_layer_rows(const int32_t* hashes_i32,
                                int64_t q_rows,
                                int64_t layer_idx,
                                int64_t local_heads,
                                const torch::Tensor& weight,
                                const torch::Tensor& scales,
                                int64_t row_start) {
  const int64_t vocab_rows = weight.size(0);
  const int64_t cols = weight.size(1);
  const int64_t scale_cols = scales.size(1);
  const uint8_t* w_src = weight.data_ptr<uint8_t>();
  const uint8_t* s_src = scales.data_ptr<uint8_t>();
  for (int64_t q = 0; q < q_rows; ++q) {
    const int32_t* row_h = hashes_i32 + (q * 2 + layer_idx) * local_heads;
    for (int64_t h = 0; h < local_heads; ++h) {
      const int64_t rel = static_cast<int64_t>(row_h[h]) - row_start;
      if (rel >= 0 && rel < vocab_rows) {
        const uint8_t* w_row = w_src + rel * cols;
        __builtin_prefetch(w_row, 0, 0);
        if (cols > 64) {
          __builtin_prefetch(w_row + 64, 0, 0);
        }
        if (cols > 128) {
          __builtin_prefetch(w_row + 128, 0, 0);
        }
        if (cols > 192) {
          __builtin_prefetch(w_row + 192, 0, 0);
        }
        __builtin_prefetch(s_src + rel * scale_cols, 0, 0);
      }
    }
  }
}

void dequant_engram_layer_i32_range(const int32_t* hashes_i32,
                                    int64_t q_begin,
                                    int64_t q_end,
                                    int64_t layer_idx,
                                    int64_t local_heads,
                                    const torch::Tensor& weight,
                                    const torch::Tensor& scales,
                                    int64_t row_start,
                                    uint16_t* dst_u16) {
  const EngramDequantLut& lut = get_engram_dequant_lut();
  const int64_t vocab_rows = weight.size(0);
  const int64_t cols = weight.size(1);
  const int64_t scale_cols = scales.size(1);
  const uint8_t* w_src = weight.data_ptr<uint8_t>();
  const uint8_t* s_src = scales.data_ptr<uint8_t>();
  const bool inline_prefetch = (q_end - q_begin) > 64;
  int64_t out_i = q_begin * local_heads;
  for (int64_t q = q_begin; q < q_end; ++q) {
    if (inline_prefetch && q + 4 < q_end) {
      const int32_t* pf_h =
          hashes_i32 + ((q + 4) * 2 + layer_idx) * local_heads;
      for (int64_t h = 0; h < local_heads; ++h) {
        const int64_t pf_rel = static_cast<int64_t>(pf_h[h]) - row_start;
        if (pf_rel >= 0 && pf_rel < vocab_rows) {
          const uint8_t* pf_w = w_src + pf_rel * cols;
          __builtin_prefetch(pf_w, 0, 0);
          if (cols > 64) {
            __builtin_prefetch(pf_w + 64, 0, 0);
          }
          if (cols > 128) {
            __builtin_prefetch(pf_w + 128, 0, 0);
          }
          if (cols > 192) {
            __builtin_prefetch(pf_w + 192, 0, 0);
          }
          __builtin_prefetch(s_src + pf_rel * scale_cols, 0, 0);
        }
      }
    }
    const int32_t* row_h = hashes_i32 + (q * 2 + layer_idx) * local_heads;
    for (int64_t h = 0; h < local_heads; ++h) {
      uint16_t* out_row = dst_u16 + (out_i++) * cols;
      const int64_t rel = static_cast<int64_t>(row_h[h]) - row_start;
      if (rel >= 0 && rel < vocab_rows) {
        const uint8_t* w_row = w_src + rel * cols;
        const uint8_t* s_row = s_src + rel * scale_cols;
        for (int64_t g = 0; g < scale_cols; ++g) {
          const float sc = lut.scale[static_cast<size_t>(s_row[g])];
          const int64_t base = g << 5;
          for (int64_t j = 0; j < 32; ++j) {
            const float vf = lut.fp8[static_cast<size_t>(w_row[base + j])] * sc;
            uint32_t bits = 0;
            std::memcpy(&bits, &vf, sizeof(bits));
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
              out_row[base + j] = static_cast<uint16_t>((bits >> 16) | 0x0040u);
            } else {
              out_row[base + j] = static_cast<uint16_t>(
                  (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            }
          }
        }
      } else {
        std::memset(out_row, 0, static_cast<size_t>(cols) * sizeof(uint16_t));
      }
    }
  }
}

void dequant_engram_2layers_i32_into(const int32_t* hashes_i32,
                                     int64_t q_rows,
                                     int64_t local_heads,
                                     const torch::Tensor& weight0,
                                     const torch::Tensor& scales0,
                                     int64_t row_start0,
                                     const torch::Tensor& weight1,
                                     const torch::Tensor& scales1,
                                     int64_t row_start1,
                                     uint16_t* dst0_u16,
                                     uint16_t* dst1_u16) {
  if (q_rows <= 64) {
    prefetch_engram_layer_rows(hashes_i32,
                               q_rows,
                               /*layer_idx=*/0,
                               local_heads,
                               weight0,
                               scales0,
                               row_start0);
    prefetch_engram_layer_rows(hashes_i32,
                               q_rows,
                               /*layer_idx=*/1,
                               local_heads,
                               weight1,
                               scales1,
                               row_start1);
  }
  static const bool kCpuParallel = []() {
    const char* raw = std::getenv("XLLM_DSV41_ENGRAM_CPU_PARALLEL");
    return raw == nullptr || std::strcmp(raw, "0") != 0;
  }();
  const int64_t num_threads = std::min<int64_t>(8, q_rows / 128);
  if (!kCpuParallel || q_rows < 256 || num_threads <= 1) {
    dequant_engram_layer_i32_range(hashes_i32,
                                   /*q_begin=*/0,
                                   q_rows,
                                   /*layer_idx=*/0,
                                   local_heads,
                                   weight0,
                                   scales0,
                                   row_start0,
                                   dst0_u16);
    dequant_engram_layer_i32_range(hashes_i32,
                                   /*q_begin=*/0,
                                   q_rows,
                                   /*layer_idx=*/1,
                                   local_heads,
                                   weight1,
                                   scales1,
                                   row_start1,
                                   dst1_u16);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(num_threads - 1));
  const int64_t chunk = (q_rows + num_threads - 1) / num_threads;
  for (int64_t t = 1; t < num_threads; ++t) {
    const int64_t q_begin = t * chunk;
    if (q_begin >= q_rows) {
      break;
    }
    const int64_t q_end = std::min(q_rows, q_begin + chunk);
    workers.emplace_back([&, q_begin, q_end]() {
      dequant_engram_layer_i32_range(hashes_i32,
                                     q_begin,
                                     q_end,
                                     /*layer_idx=*/0,
                                     local_heads,
                                     weight0,
                                     scales0,
                                     row_start0,
                                     dst0_u16);
      dequant_engram_layer_i32_range(hashes_i32,
                                     q_begin,
                                     q_end,
                                     /*layer_idx=*/1,
                                     local_heads,
                                     weight1,
                                     scales1,
                                     row_start1,
                                     dst1_u16);
    });
  }
  dequant_engram_layer_i32_range(hashes_i32,
                                 /*q_begin=*/0,
                                 std::min(q_rows, chunk),
                                 /*layer_idx=*/0,
                                 local_heads,
                                 weight0,
                                 scales0,
                                 row_start0,
                                 dst0_u16);
  dequant_engram_layer_i32_range(hashes_i32,
                                 /*q_begin=*/0,
                                 std::min(q_rows, chunk),
                                 /*layer_idx=*/1,
                                 local_heads,
                                 weight1,
                                 scales1,
                                 row_start1,
                                 dst1_u16);
  for (std::thread& worker : workers) {
    worker.join();
  }
}

struct EngramLutCache {
  torch::Tensor h_pin;
  std::array<torch::Tensor, 4> lut_pin;
  musaEvent_t d2h_event = nullptr;
  uint32_t seq = 0;
};

}  // namespace

void deepseek_v41_engram_cpu_lut_gather_2layers(const torch::Tensor& hashes,
                                                const torch::Tensor& weight0,
                                                const torch::Tensor& scales0,
                                                int64_t row_start0,
                                                const torch::Tensor& weight1,
                                                const torch::Tensor& scales1,
                                                int64_t row_start1,
                                                torch::Tensor out0,
                                                torch::Tensor out1) {
  CHECK(hashes.defined() && weight0.defined() && scales0.defined() &&
        weight1.defined() && scales1.defined() && out0.defined() &&
        out1.defined());
  CHECK_EQ(hashes.dim(), 3);
  CHECK_EQ(hashes.size(1), 2);
  CHECK_EQ(hashes.scalar_type(), torch::kInt32);
  CHECK(hashes.is_contiguous());
  CHECK(weight0.is_cpu() && scales0.is_cpu() && weight1.is_cpu() &&
        scales1.is_cpu());
  CHECK_EQ(weight0.scalar_type(), torch::kUInt8);
  CHECK_EQ(scales0.scalar_type(), torch::kUInt8);
  CHECK_EQ(weight1.scalar_type(), torch::kUInt8);
  CHECK_EQ(scales1.scalar_type(), torch::kUInt8);
  CHECK(weight0.is_contiguous() && scales0.is_contiguous() &&
        weight1.is_contiguous() && scales1.is_contiguous());
  CHECK_EQ(weight0.dim(), 2);
  CHECK_EQ(weight1.dim(), 2);
  const int64_t cols = weight0.size(1);
  CHECK_GT(cols, 0);
  CHECK_EQ(cols % 32, 0);
  CHECK_EQ(weight1.size(1), cols);
  CHECK_EQ(scales0.sizes(), torch::IntArrayRef({weight0.size(0), cols / 32}));
  CHECK_EQ(scales1.sizes(), torch::IntArrayRef({weight1.size(0), cols / 32}));

  const int64_t q_rows = hashes.size(0);
  const int64_t local_heads = hashes.size(2);
  const int64_t local_cols = local_heads * cols;
  CHECK_EQ(out0.scalar_type(), torch::kBFloat16);
  CHECK_EQ(out1.scalar_type(), torch::kBFloat16);
  CHECK(out0.is_contiguous() && out1.is_contiguous());
  CHECK_EQ(out0.sizes(), torch::IntArrayRef({q_rows, local_cols}));
  CHECK_EQ(out1.sizes(), torch::IntArrayRef({q_rows, local_cols}));
  CHECK_EQ(out0.device(), out1.device());
  if (q_rows == 0 || local_heads == 0) {
    return;
  }

  if (out0.is_cpu()) {
    CHECK(hashes.is_cpu());
    const int32_t* hptr = hashes.data_ptr<int32_t>();
    dequant_engram_2layers_i32_into(
        hptr,
        q_rows,
        local_heads,
        weight0,
        scales0,
        row_start0,
        weight1,
        scales1,
        row_start1,
        reinterpret_cast<uint16_t*>(out0.data_ptr()),
        reinterpret_cast<uint16_t*>(out1.data_ptr()));
    return;
  }

  CHECK(out0.device().type() == torch::kPrivateUse1);
  CHECK_EQ(hashes.device(), out0.device());
  torch::DeviceGuard guard(out0.device());
  const int32_t dev_idx = static_cast<int32_t>(out0.device().index());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream(dev_idx).stream();

  static thread_local std::unordered_map<int32_t, EngramLutCache> caches;
  EngramLutCache& cache = caches[dev_idx];

  const int64_t h_elems = hashes.numel();
  if (!cache.h_pin.defined() || cache.h_pin.numel() < h_elems) {
    cache.h_pin = torch::empty({std::max<int64_t>(h_elems, 24 * 2 * 24)},
                               torch::TensorOptions()
                                   .device(torch::kCPU)
                                   .dtype(torch::kInt32)
                                   .pinned_memory(true));
  }
  CHECK_EQ(musaMemcpyAsync(cache.h_pin.data_ptr<int32_t>(),
                           hashes.data_ptr<int32_t>(),
                           static_cast<size_t>(h_elems) * sizeof(int32_t),
                           musaMemcpyDeviceToHost,
                           stream),
           musaSuccess);
  if (engram_spin_sync_enabled()) {
    if (cache.d2h_event == nullptr) {
      CHECK_EQ(
          musaEventCreateWithFlags(&cache.d2h_event, musaEventDisableTiming),
          musaSuccess);
    }
    CHECK_EQ(musaEventRecord(cache.d2h_event, stream), musaSuccess);
    while (musaEventQuery(cache.d2h_event) == musaErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
  } else {
    CHECK_EQ(musaStreamSynchronize(stream), musaSuccess);
  }

  const int64_t need_rows = std::max<int64_t>(2 * q_rows, 48);
  torch::Tensor& pin = cache.lut_pin[static_cast<size_t>((cache.seq++) & 3u)];
  if (!pin.defined() || pin.size(0) < need_rows || pin.size(1) != local_cols) {
    pin = torch::empty({need_rows, local_cols},
                       torch::TensorOptions()
                           .device(torch::kCPU)
                           .dtype(torch::kBFloat16)
                           .pinned_memory(true));
  }
  const int32_t* hptr = cache.h_pin.data_ptr<int32_t>();
  uint16_t* dst = reinterpret_cast<uint16_t*>(pin.data_ptr());
  dequant_engram_2layers_i32_into(hptr,
                                  q_rows,
                                  local_heads,
                                  weight0,
                                  scales0,
                                  row_start0,
                                  weight1,
                                  scales1,
                                  row_start1,
                                  dst,
                                  dst + q_rows * local_cols);

  const size_t layer_bytes =
      static_cast<size_t>(q_rows * local_cols) * sizeof(uint16_t);
  uint16_t* out0_ptr = reinterpret_cast<uint16_t*>(out0.data_ptr());
  uint16_t* out1_ptr = reinterpret_cast<uint16_t*>(out1.data_ptr());
  if (out1_ptr == out0_ptr + q_rows * local_cols) {
    CHECK_EQ(
        musaMemcpyAsync(
            out0_ptr, dst, layer_bytes * 2, musaMemcpyHostToDevice, stream),
        musaSuccess);
  } else {
    CHECK_EQ(musaMemcpyAsync(
                 out0_ptr, dst, layer_bytes, musaMemcpyHostToDevice, stream),
             musaSuccess);
    CHECK_EQ(musaMemcpyAsync(out1_ptr,
                             dst + q_rows * local_cols,
                             layer_bytes,
                             musaMemcpyHostToDevice,
                             stream),
             musaSuccess);
  }
}

}  // namespace xllm::kernel::musa
