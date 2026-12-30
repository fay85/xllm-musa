/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/engram_gather.h"

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "core/kernels/musa/deepseek_v41/kernels.h"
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

int64_t engram_bounded_spin_us(int64_t q_rows) {
  return (q_rows <= 24) ? int64_t{4500} : int64_t{300};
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

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) void dequant_engram_row_avx2(
    const uint8_t* w_row,
    const uint8_t* s_row,
    int64_t scale_cols,
    const EngramDequantLut& lut,
    uint16_t* out_row) {
  const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i v_inf_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i v_7fff = _mm256_set1_epi32(0x00007FFF);
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256i v_qnan = _mm256_set1_epi32(0x00000040);
  for (int64_t g = 0; g < scale_cols; ++g) {
    const __m256 v_sc =
        _mm256_set1_ps(lut.scale[static_cast<size_t>(s_row[g])]);
    const int64_t base = g << 5;
    for (int64_t j = 0; j < 32; j += 16) {
      const uint8_t* w0 = w_row + base + j;
      const __m256 f0 = _mm256_mul_ps(_mm256_setr_ps(lut.fp8[w0[0]],
                                                     lut.fp8[w0[1]],
                                                     lut.fp8[w0[2]],
                                                     lut.fp8[w0[3]],
                                                     lut.fp8[w0[4]],
                                                     lut.fp8[w0[5]],
                                                     lut.fp8[w0[6]],
                                                     lut.fp8[w0[7]]),
                                      v_sc);
      const __m256i b0 = _mm256_castps_si256(f0);
      const __m256i nan0 =
          _mm256_cmpgt_epi32(_mm256_and_si256(b0, v_abs_mask), v_inf_mask);
      const __m256i hi0 = _mm256_srli_epi32(b0, 16);
      const __m256i r0 =
          _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b0, v_7fff),
                                             _mm256_and_si256(hi0, v_one)),
                            16);
      const __m256i q0 =
          _mm256_blendv_epi8(r0, _mm256_or_si256(hi0, v_qnan), nan0);

      const uint8_t* w1 = w0 + 8;
      const __m256 f1 = _mm256_mul_ps(_mm256_setr_ps(lut.fp8[w1[0]],
                                                     lut.fp8[w1[1]],
                                                     lut.fp8[w1[2]],
                                                     lut.fp8[w1[3]],
                                                     lut.fp8[w1[4]],
                                                     lut.fp8[w1[5]],
                                                     lut.fp8[w1[6]],
                                                     lut.fp8[w1[7]]),
                                      v_sc);
      const __m256i b1 = _mm256_castps_si256(f1);
      const __m256i nan1 =
          _mm256_cmpgt_epi32(_mm256_and_si256(b1, v_abs_mask), v_inf_mask);
      const __m256i hi1 = _mm256_srli_epi32(b1, 16);
      const __m256i r1 =
          _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b1, v_7fff),
                                             _mm256_and_si256(hi1, v_one)),
                            16);
      const __m256i q1 =
          _mm256_blendv_epi8(r1, _mm256_or_si256(hi1, v_qnan), nan1);

      const __m256i packed =
          _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + base + j),
                          packed);
    }
  }
}

bool cpu_supports_avx2() {
  static const bool kSupported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return kSupported;
}
#endif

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
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const bool use_avx2 = cpu_supports_avx2();
#endif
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
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_avx2) {
          dequant_engram_row_avx2(w_row, s_row, scale_cols, lut, out_row);
          continue;
        }
#endif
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

void advise_engram_hugepage_once(const torch::Tensor& tensor) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (!tensor.defined() || !tensor.is_cpu()) {
    return;
  }
  const size_t nbytes = static_cast<size_t>(tensor.nbytes());
  if (nbytes < (2u << 20)) {
    return;
  }
  const uintptr_t raw_ptr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  constexpr size_t kSlots = 16;
  static std::array<std::atomic<uintptr_t>, kSlots> kSeen{};
  for (size_t i = 0; i < kSlots; ++i) {
    const uintptr_t cur = kSeen[i].load(std::memory_order_acquire);
    if (cur == raw_ptr) {
      return;
    }
    if (cur == 0) {
      uintptr_t expected = 0;
      if (kSeen[i].compare_exchange_strong(
              expected, raw_ptr, std::memory_order_acq_rel)) {
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        const uintptr_t page =
            (page_sz > 0) ? static_cast<uintptr_t>(page_sz) : uintptr_t{4096};
        const uintptr_t aligned = raw_ptr & ~(page - 1);
        const size_t len = nbytes + static_cast<size_t>(raw_ptr - aligned);
        (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_HUGEPAGE);
        return;
      }
      if (expected == raw_ptr) {
        return;
      }
    }
  }
#else
  (void)tensor;
#endif
}

class EngramSmallPool final {
 public:
  static EngramSmallPool& instance() {
    // Intentionally immortal: MUSA driver teardown may precede atexit().
    static EngramSmallPool* const pool = new EngramSmallPool();
    return *pool;
  }

  ~EngramSmallPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_start_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  void run(int32_t num_threads, const std::function<void(int32_t)>& fn) {
    if (num_threads <= 1) {
      fn(0);
      return;
    }
    const int32_t clamped = std::min<int32_t>(num_threads, kMaxWorkers + 1);
    std::lock_guard<std::mutex> run_lock(run_mu_);
    ensure_workers(clamped - 1);
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = &fn;
      active_workers_ = clamped - 1;
      remaining_.store(clamped - 1, std::memory_order_relaxed);
      ++gen_;
    }
    cv_start_.notify_all();
    fn(0);
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [this]() {
      return remaining_.load(std::memory_order_acquire) == 0;
    });
    task_ = nullptr;
  }

 private:
  static constexpr int32_t kMaxWorkers = 7;

  void ensure_workers(int32_t need) {
    while (static_cast<int32_t>(workers_.size()) < need) {
      const int32_t worker_id = static_cast<int32_t>(workers_.size()) + 1;
      workers_.emplace_back([this, worker_id]() { worker_loop(worker_id); });
    }
  }

  void worker_loop(int32_t worker_id) {
    uint64_t seen_gen = 0;
    while (true) {
      const std::function<void(int32_t)>* task = nullptr;
      bool should_run = false;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_start_.wait(
            lock, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
        if (stop_) {
          return;
        }
        seen_gen = gen_;
        if (worker_id <= active_workers_ && task_ != nullptr) {
          task = task_;
          should_run = true;
        }
      }
      if (should_run) {
        (*task)(worker_id);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lock(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex run_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  const std::function<void(int32_t)>* task_ = nullptr;
  int32_t active_workers_ = 0;
  std::atomic<int32_t> remaining_{0};
  uint64_t gen_ = 0;
  bool stop_ = false;
};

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
  advise_engram_hugepage_once(weight0);
  advise_engram_hugepage_once(scales0);
  advise_engram_hugepage_once(weight1);
  advise_engram_hugepage_once(scales1);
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
  const int64_t num_threads = std::min<int64_t>(8, q_rows / 128);
  if (q_rows < 256 || num_threads <= 1) {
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
  const int64_t chunk = (q_rows + num_threads - 1) / num_threads;
  EngramSmallPool::instance().run(
      static_cast<int32_t>(num_threads), [&](int32_t slice_idx) {
        const int64_t q_begin = static_cast<int64_t>(slice_idx) * chunk;
        if (q_begin >= q_rows) {
          return;
        }
        const int64_t q_end = std::min(q_rows, q_begin + chunk);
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

void dequant_engram_single_layer_parallel(const int32_t* hashes_i32,
                                          int64_t q_rows,
                                          int64_t layer_idx,
                                          int64_t local_heads,
                                          const torch::Tensor& weight,
                                          const torch::Tensor& scales,
                                          int64_t row_start,
                                          uint16_t* dst_u16) {
  advise_engram_hugepage_once(weight);
  advise_engram_hugepage_once(scales);
  if (q_rows <= 64) {
    prefetch_engram_layer_rows(
        hashes_i32, q_rows, layer_idx, local_heads, weight, scales, row_start);
  }
  const int64_t num_threads = std::min<int64_t>(8, q_rows / 128);
  if (q_rows < 256 || num_threads <= 1) {
    dequant_engram_layer_i32_range(hashes_i32,
                                   /*q_begin=*/0,
                                   q_rows,
                                   layer_idx,
                                   local_heads,
                                   weight,
                                   scales,
                                   row_start,
                                   dst_u16);
    return;
  }
  const int64_t chunk = (q_rows + num_threads - 1) / num_threads;
  EngramSmallPool::instance().run(
      static_cast<int32_t>(num_threads), [&](int32_t slice_idx) {
        const int64_t q_begin = static_cast<int64_t>(slice_idx) * chunk;
        if (q_begin >= q_rows) {
          return;
        }
        const int64_t q_end = std::min(q_rows, q_begin + chunk);
        dequant_engram_layer_i32_range(hashes_i32,
                                       q_begin,
                                       q_end,
                                       layer_idx,
                                       local_heads,
                                       weight,
                                       scales,
                                       row_start,
                                       dst_u16);
      });
}

void dequant_engram_1layer_decode_into(const int32_t* hashes_i32,
                                       int64_t q_rows,
                                       int64_t layer_idx,
                                       int64_t local_heads,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& scales,
                                       int64_t row_start,
                                       uint16_t* dst_u16,
                                       bool enable_decode_parallel) {
  advise_engram_hugepage_once(weight);
  advise_engram_hugepage_once(scales);
  constexpr int64_t kDecodeParMinRows = 32;  // 2 * kDecodeParRowsPerThread
  constexpr int64_t kDecodeParMaxThreads = 8;
  constexpr int64_t kDecodeParRowsPerThread = 16;
  constexpr int64_t kFullParallelMinRows = 256;
  if (q_rows <= 64 && (!enable_decode_parallel || q_rows < kDecodeParMinRows)) {
    prefetch_engram_layer_rows(
        hashes_i32, q_rows, layer_idx, local_heads, weight, scales, row_start);
  }
  if (enable_decode_parallel && q_rows >= kDecodeParMinRows) {
    const int64_t par_threads = std::min<int64_t>(
        kDecodeParMaxThreads,
        std::max<int64_t>(1, q_rows / kDecodeParRowsPerThread));
    if (par_threads > 1) {
      const int64_t chunk = (q_rows + par_threads - 1) / par_threads;
      EngramSmallPool::instance().run(
          static_cast<int32_t>(par_threads), [&](int32_t slice_idx) {
            const int64_t q_begin = static_cast<int64_t>(slice_idx) * chunk;
            if (q_begin >= q_rows) {
              return;
            }
            const int64_t q_end = std::min(q_rows, q_begin + chunk);
            dequant_engram_layer_i32_range(hashes_i32,
                                           q_begin,
                                           q_end,
                                           layer_idx,
                                           local_heads,
                                           weight,
                                           scales,
                                           row_start,
                                           dst_u16);
          });
      return;
    }
  }
  if (q_rows >= kFullParallelMinRows) {
    dequant_engram_single_layer_parallel(hashes_i32,
                                         q_rows,
                                         layer_idx,
                                         local_heads,
                                         weight,
                                         scales,
                                         row_start,
                                         dst_u16);
    return;
  }
  dequant_engram_layer_i32_range(hashes_i32,
                                 /*q_begin=*/0,
                                 q_rows,
                                 layer_idx,
                                 local_heads,
                                 weight,
                                 scales,
                                 row_start,
                                 dst_u16);
}

constexpr size_t kAsyncRingSlots = 4;
constexpr int64_t kMinHashPinElems = 24 * 2 * 24;
constexpr int64_t kMinLutPinRows = 48;

bool is_engram_stream_capturing(musaStream_t stream) {
  musaStreamCaptureStatus status = musaStreamCaptureStatusNone;
  return musaStreamIsCapturing(stream, &status) == musaSuccess &&
         status != musaStreamCaptureStatusNone;
}

struct EngramLutCache {
  std::mutex mu;
  std::array<torch::Tensor, kAsyncRingSlots> h_pin;
  std::array<torch::Tensor, kAsyncRingSlots> lut_pin;
  std::array<musaEvent_t, kAsyncRingSlots> d2h_events{};
  std::array<musaEvent_t, kAsyncRingSlots> slot_done_events{};
  std::array<musaEvent_t, kAsyncRingSlots> seq_done_events{};
  std::array<musaEvent_t, kAsyncRingSlots> status_done_events{};
  std::array<bool, kAsyncRingSlots> status_pending{};
  musaEvent_t prev_replay_done = nullptr;
  musaStream_t h2d_stream = nullptr;
  torch::Tensor seq_pin;
  torch::Tensor status_pin;
  uint32_t seq = 0;
  int32_t async_seq = 0;
  int64_t pending_q_rows = 0;
  int64_t pending_local_heads = 0;
  int32_t pending_seq = 0;
  size_t pending_slot = 0;
  bool pending_active = false;
};

void check_completed_engram_wait_status(EngramLutCache& cache,
                                        bool sync_slot,
                                        size_t slot_to_sync) {
  if (!cache.status_pin.defined()) {
    return;
  }
  const int32_t* status_ptr = cache.status_pin.data_ptr<int32_t>();
  for (size_t s = 0; s < kAsyncRingSlots; ++s) {
    if (!cache.status_pending[s]) {
      continue;
    }
    CHECK(cache.status_done_events[s] != nullptr);
    musaError_t st = musaSuccess;
    if (sync_slot && s == slot_to_sync) {
      st = musaEventSynchronize(cache.status_done_events[s]);
      CHECK_EQ(st, musaSuccess);
    } else {
      st = musaEventQuery(cache.status_done_events[s]);
      if (st == musaErrorNotReady) {
        continue;
      }
      CHECK_EQ(st, musaSuccess);
    }
    cache.status_pending[s] = false;
    const int32_t f0 = status_ptr[s * 2];
    const int32_t f1 = status_ptr[s * 2 + 1];
    CHECK(f0 != -2 && f1 != -2)
        << "DSV4.1 async Engram wait_ready timed out on GPU (ready_flags=["
        << f0 << ", " << f1 << "])";
  }
}

EngramLutCache& get_engram_lut_cache(int32_t dev_idx) {
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const mu = new std::mutex();
  static auto* const caches = new std::unordered_map<int32_t, EngramLutCache>();
  std::lock_guard<std::mutex> lock(*mu);
  return (*caches)[dev_idx];
}

void enqueue_engram_hash_d2h_and_refresh(
    EngramLutCache& cache,
    size_t slot,
    musaStream_t stream,
    const torch::Tensor& hashes,
    const torch::Tensor& ids,
    torch::Tensor dst_tokens,
    const torch::Tensor& positions,
    torch::Tensor dst_positions,
    const torch::Tensor& src_swa_table,
    torch::Tensor dst_swa_table,
    int64_t prev_swa_cols,
    const std::optional<torch::Tensor>& src_comp0_table,
    const std::optional<torch::Tensor>& dst_comp0_table,
    int64_t prev_comp0_cols,
    const std::optional<torch::Tensor>& src_comp1_table,
    const std::optional<torch::Tensor>& dst_comp1_table,
    int64_t prev_comp1_cols) {
  const int64_t q_rows = hashes.size(0);
  const int64_t local_heads = hashes.size(2);
  const int64_t h_elems = hashes.numel();
  if (q_rows > 0 && local_heads > 0) {
    torch::Tensor& h_pin = cache.h_pin[slot];
    if (!h_pin.defined() || h_pin.numel() < h_elems) {
      h_pin = torch::empty({std::max<int64_t>(h_elems, kMinHashPinElems)},
                           torch::TensorOptions()
                               .device(torch::kCPU)
                               .dtype(torch::kInt32)
                               .pinned_memory(true));
    }
    CHECK_EQ(musaMemcpyAsync(h_pin.data_ptr<int32_t>(),
                             hashes.data_ptr<int32_t>(),
                             static_cast<size_t>(h_elems) * sizeof(int32_t),
                             musaMemcpyDeviceToHost,
                             stream),
             musaSuccess);
    if (cache.d2h_events[slot] == nullptr) {
      CHECK_EQ(musaEventCreateWithFlags(&cache.d2h_events[slot],
                                        musaEventDisableTiming),
               musaSuccess);
    }
    CHECK_EQ(musaEventRecord(cache.d2h_events[slot], stream), musaSuccess);
  }
  v13_w6r_q6_refresh_inputs(ids,
                            std::move(dst_tokens),
                            positions,
                            std::move(dst_positions),
                            src_swa_table,
                            std::move(dst_swa_table),
                            prev_swa_cols,
                            src_comp0_table,
                            dst_comp0_table,
                            prev_comp0_cols,
                            src_comp1_table,
                            dst_comp1_table,
                            prev_comp1_cols);
}

void wait_engram_d2h_event(musaEvent_t d2h_event, int64_t q_rows) {
  const int64_t spin_us = engram_bounded_spin_us(q_rows);
  musaError_t query_status = musaEventQuery(d2h_event);
  if (query_status == musaErrorNotReady && spin_us > 0) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
    uint32_t spin_iters = 0;
    while (query_status == musaErrorNotReady) {
      if ((++spin_iters & 63u) == 0u &&
          std::chrono::steady_clock::now() >= deadline) {
        break;
      }
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      query_status = musaEventQuery(d2h_event);
    }
  }
  if (query_status == musaErrorNotReady) {
    CHECK_EQ(musaEventSynchronize(d2h_event), musaSuccess);
  } else {
    CHECK_EQ(query_status, musaSuccess);
  }
}

struct AsyncEngramSlot {
  torch::Tensor h_pin;
  torch::Tensor lut_pin;
  musaEvent_t d2h_event = nullptr;
  musaEvent_t h2d_done = nullptr;
  bool in_use = false;
};

struct AsyncEngramJob {
  torch::Tensor h_buf;
  torch::Tensor lut_buf;
  torch::Tensor weight0;
  torch::Tensor scales0;
  torch::Tensor weight1;
  torch::Tensor scales1;
  int64_t row_start0 = 0;
  int64_t row_start1 = 0;
  int64_t q_rows = 0;
  int64_t local_heads = 0;
  int64_t local_cols = 0;
  int32_t dev_idx = -1;
  int32_t slot_idx = -1;
  bool is_musa = false;
  bool h2d_launched = false;
  const int32_t* hptr = nullptr;
  uint16_t* dst0 = nullptr;
  uint16_t* dst1 = nullptr;
  std::promise<void> p0;
  std::promise<void> p1;
  std::future<void> f0;
  std::future<void> f1;
  std::thread worker;
};

struct AsyncEngramState {
  std::mutex mu;
  std::unordered_map<int32_t, std::array<AsyncEngramSlot, 2>> pools;
  std::unordered_map<int64_t, std::shared_ptr<AsyncEngramJob>> jobs;
  int64_t next_handle = 1;
};

AsyncEngramState& get_async_engram_state() {
  static AsyncEngramState* const state = new AsyncEngramState();
  return *state;
}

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

  EngramLutCache& cache = get_engram_lut_cache(dev_idx);
  std::lock_guard<std::mutex> cache_lock(cache.mu);
  const size_t slot =
      static_cast<size_t>((cache.seq++) & (kAsyncRingSlots - 1));
  if (cache.slot_done_events[slot] != nullptr) {
    CHECK_EQ(musaEventSynchronize(cache.slot_done_events[slot]), musaSuccess);
  }

  const int64_t h_elems = hashes.numel();
  torch::Tensor& h_pin = cache.h_pin[slot];
  if (!h_pin.defined() || h_pin.numel() < h_elems) {
    h_pin = torch::empty({std::max<int64_t>(h_elems, 24 * 2 * 24)},
                         torch::TensorOptions()
                             .device(torch::kCPU)
                             .dtype(torch::kInt32)
                             .pinned_memory(true));
  }
  CHECK_EQ(musaMemcpyAsync(h_pin.data_ptr<int32_t>(),
                           hashes.data_ptr<int32_t>(),
                           static_cast<size_t>(h_elems) * sizeof(int32_t),
                           musaMemcpyDeviceToHost,
                           stream),
           musaSuccess);
  if (cache.d2h_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.d2h_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.d2h_events[slot], stream), musaSuccess);
  while (musaEventQuery(cache.d2h_events[slot]) == musaErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
  }

  const int64_t need_rows = std::max<int64_t>(2 * q_rows, 48);
  torch::Tensor& pin = cache.lut_pin[slot];
  if (!pin.defined() || pin.size(0) < need_rows || pin.size(1) != local_cols) {
    pin = torch::empty({need_rows, local_cols},
                       torch::TensorOptions()
                           .device(torch::kCPU)
                           .dtype(torch::kBFloat16)
                           .pinned_memory(true));
  }
  const int32_t* hptr = h_pin.data_ptr<int32_t>();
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
  if (cache.slot_done_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.slot_done_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.slot_done_events[slot], stream), musaSuccess);
}

int64_t deepseek_v41_engram_cpu_lut_gather_2layers_start(
    const torch::Tensor& hashes,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1) {
  CHECK(hashes.defined() && weight0.defined() && scales0.defined() &&
        weight1.defined() && scales1.defined());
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
  if (q_rows == 0 || local_heads == 0) {
    return 0;
  }
  const int64_t local_cols = local_heads * cols;
  auto job = std::make_shared<AsyncEngramJob>();
  job->weight0 = weight0;
  job->scales0 = scales0;
  job->weight1 = weight1;
  job->scales1 = scales1;
  job->row_start0 = row_start0;
  job->row_start1 = row_start1;
  job->q_rows = q_rows;
  job->local_heads = local_heads;
  job->local_cols = local_cols;
  job->is_musa = (hashes.device().type() == torch::kPrivateUse1);
  job->f0 = job->p0.get_future();
  job->f1 = job->p1.get_future();

  AsyncEngramState& state = get_async_engram_state();
  if (job->is_musa) {
    torch::DeviceGuard guard(hashes.device());
    const int32_t dev_idx = static_cast<int32_t>(hashes.device().index());
    const musaStream_t stream =
        c10::musa::getCurrentMUSAStream(dev_idx).stream();
    job->dev_idx = dev_idx;
    AsyncEngramSlot* slot = nullptr;
    {
      std::lock_guard<std::mutex> lock(state.mu);
      auto& pool = state.pools[dev_idx];
      for (int32_t idx = 0; idx < static_cast<int32_t>(pool.size()); ++idx) {
        if (!pool[static_cast<size_t>(idx)].in_use) {
          pool[static_cast<size_t>(idx)].in_use = true;
          slot = &pool[static_cast<size_t>(idx)];
          job->slot_idx = idx;
          break;
        }
      }
    }
    const int64_t h_elems = hashes.numel();
    const int64_t need_rows = std::max<int64_t>(2 * q_rows, 512);
    if (slot != nullptr) {
      if (slot->h2d_done != nullptr) {
        CHECK_EQ(musaEventSynchronize(slot->h2d_done), musaSuccess);
      }
      if (!slot->h_pin.defined() || slot->h_pin.numel() < h_elems) {
        slot->h_pin = torch::empty({std::max<int64_t>(h_elems, 1024 * 2 * 3)},
                                   torch::TensorOptions()
                                       .device(torch::kCPU)
                                       .dtype(torch::kInt32)
                                       .pinned_memory(true));
      }
      if (!slot->lut_pin.defined() || slot->lut_pin.size(0) < need_rows ||
          slot->lut_pin.size(1) != local_cols) {
        slot->lut_pin = torch::empty({need_rows, local_cols},
                                     torch::TensorOptions()
                                         .device(torch::kCPU)
                                         .dtype(torch::kBFloat16)
                                         .pinned_memory(true));
      }
      job->h_buf = slot->h_pin;
      job->lut_buf = slot->lut_pin;
    } else {
      job->h_buf = torch::empty({h_elems},
                                torch::TensorOptions()
                                    .device(torch::kCPU)
                                    .dtype(torch::kInt32)
                                    .pinned_memory(true));
      job->lut_buf = torch::empty({need_rows, local_cols},
                                  torch::TensorOptions()
                                      .device(torch::kCPU)
                                      .dtype(torch::kBFloat16)
                                      .pinned_memory(true));
    }
    CHECK_EQ(musaMemcpyAsync(job->h_buf.data_ptr<int32_t>(),
                             hashes.data_ptr<int32_t>(),
                             static_cast<size_t>(h_elems) * sizeof(int32_t),
                             musaMemcpyDeviceToHost,
                             stream),
             musaSuccess);
    CHECK_EQ(musaStreamSynchronize(stream), musaSuccess);
  } else {
    CHECK(hashes.is_cpu());
    job->h_buf = hashes.clone();
    job->lut_buf = torch::empty(
        {2 * q_rows, local_cols},
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16));
  }

  job->hptr = job->h_buf.data_ptr<int32_t>();
  job->dst0 = reinterpret_cast<uint16_t*>(job->lut_buf.data_ptr());
  job->dst1 = job->dst0 + q_rows * local_cols;
  // Pure CPU background execution with zero PyTorch/MUSA runtime calls.
  job->worker = std::thread([job]() {
    dequant_engram_single_layer_parallel(job->hptr,
                                         job->q_rows,
                                         /*layer_idx=*/0,
                                         job->local_heads,
                                         job->weight0,
                                         job->scales0,
                                         job->row_start0,
                                         job->dst0);
    job->p0.set_value();
    dequant_engram_single_layer_parallel(job->hptr,
                                         job->q_rows,
                                         /*layer_idx=*/1,
                                         job->local_heads,
                                         job->weight1,
                                         job->scales1,
                                         job->row_start1,
                                         job->dst1);
    job->p1.set_value();
  });

  int64_t handle = 0;
  {
    std::lock_guard<std::mutex> lock(state.mu);
    handle = state.next_handle++;
    state.jobs.emplace(handle, std::move(job));
  }
  return handle;
}

void deepseek_v41_engram_cpu_lut_gather_layer_finish(int64_t handle,
                                                     int64_t layer_idx,
                                                     torch::Tensor out) {
  CHECK(layer_idx == 0 || layer_idx == 1);
  CHECK(out.defined() && out.is_contiguous() &&
        out.scalar_type() == torch::kBFloat16);
  if (handle == 0) {
    CHECK_EQ(out.size(0), 0);
    return;
  }
  AsyncEngramState& state = get_async_engram_state();
  std::shared_ptr<AsyncEngramJob> job;
  {
    std::lock_guard<std::mutex> lock(state.mu);
    auto it = state.jobs.find(handle);
    CHECK(it != state.jobs.end()) << "Unknown async Engram handle: " << handle;
    job = it->second;
  }
  CHECK_EQ(out.sizes(), torch::IntArrayRef({job->q_rows, job->local_cols}));
  if (layer_idx == 0) {
    job->f0.get();
  } else {
    job->f1.get();
  }
  const size_t layer_bytes =
      static_cast<size_t>(job->q_rows * job->local_cols) * sizeof(uint16_t);
  const uint16_t* src_ptr = (layer_idx == 0) ? job->dst0 : job->dst1;
  if (job->is_musa) {
    CHECK(out.device().type() == torch::kPrivateUse1);
    CHECK_EQ(static_cast<int32_t>(out.device().index()), job->dev_idx);
    torch::DeviceGuard guard(out.device());
    const musaStream_t stream =
        c10::musa::getCurrentMUSAStream(job->dev_idx).stream();
    CHECK_EQ(musaMemcpyAsync(out.data_ptr(),
                             src_ptr,
                             layer_bytes,
                             musaMemcpyHostToDevice,
                             stream),
             musaSuccess);
    job->h2d_launched = true;
    if (job->slot_idx >= 0) {
      std::lock_guard<std::mutex> lock(state.mu);
      AsyncEngramSlot& slot =
          state.pools[job->dev_idx][static_cast<size_t>(job->slot_idx)];
      if (slot.h2d_done == nullptr) {
        CHECK_EQ(
            musaEventCreateWithFlags(&slot.h2d_done, musaEventDisableTiming),
            musaSuccess);
      }
      CHECK_EQ(musaEventRecord(slot.h2d_done, stream), musaSuccess);
    } else if (layer_idx == 1) {
      CHECK_EQ(musaStreamSynchronize(stream), musaSuccess);
    }
  } else {
    CHECK(out.is_cpu());
    std::memcpy(out.data_ptr(), src_ptr, layer_bytes);
  }
  if (layer_idx == 1) {
    if (job->worker.joinable()) {
      job->worker.join();
    }
    std::lock_guard<std::mutex> lock(state.mu);
    state.jobs.erase(handle);
    if (job->is_musa && job->slot_idx >= 0) {
      state.pools[job->dev_idx][static_cast<size_t>(job->slot_idx)].in_use =
          false;
    }
  }
}

void deepseek_v41_engram_cpu_lut_gather_cancel(int64_t handle) {
  if (handle == 0) {
    return;
  }
  AsyncEngramState& state = get_async_engram_state();
  std::shared_ptr<AsyncEngramJob> job;
  {
    std::lock_guard<std::mutex> lock(state.mu);
    auto it = state.jobs.find(handle);
    if (it == state.jobs.end()) {
      return;
    }
    job = std::move(it->second);
    state.jobs.erase(it);
  }
  if (job->worker.joinable()) {
    job->worker.join();
  }
  if (job->is_musa) {
    if (job->slot_idx >= 0) {
      std::lock_guard<std::mutex> lock(state.mu);
      state.pools[job->dev_idx][static_cast<size_t>(job->slot_idx)].in_use =
          false;
    } else if (job->h2d_launched) {
      torch::DeviceGuard guard(
          torch::Device(torch::kPrivateUse1, job->dev_idx));
      const musaStream_t stream =
          c10::musa::getCurrentMUSAStream(job->dev_idx).stream();
      CHECK_EQ(musaStreamSynchronize(stream), musaSuccess);
    }
  }
}

void deepseek_v41_w6r_engram_tree_q6_refresh(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor out0,
    torch::Tensor out1) {
  v13_w6r_engram_tree_q6_hash(ids,
                              positions,
                              table,
                              history,
                              token_map,
                              multipliers,
                              primes,
                              offsets,
                              lookback,
                              lookback_positions,
                              pad_id,
                              head_start,
                              page_size,
                              hashes,
                              std::move(active),
                              std::move(mapped),
                              std::move(slots));
  deepseek_v41_engram_cpu_lut_gather_2layers(hashes,
                                             weight0,
                                             scales0,
                                             row_start0,
                                             weight1,
                                             scales1,
                                             row_start1,
                                             std::move(out0),
                                             std::move(out1));
}

void deepseek_v41_w6r_q6_replay_prepare(
    const torch::Tensor& ids,
    torch::Tensor dst_tokens,
    const torch::Tensor& positions,
    torch::Tensor dst_positions,
    const torch::Tensor& src_swa_table,
    torch::Tensor dst_swa_table,
    int64_t prev_swa_cols,
    const std::optional<torch::Tensor>& src_c1_table,
    const std::optional<torch::Tensor>& dst_c1_table,
    int64_t prev_c1_cols,
    const std::optional<torch::Tensor>& src_c2_table,
    const std::optional<torch::Tensor>& dst_c2_table,
    int64_t prev_c2_cols,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor out0,
    torch::Tensor out1,
    bool fuse_branch_a_history) {
  // 1. Launch Engram hash first so D2H starts immediately without waiting on
  // static graph buffer copies.
  v13_w6r_engram_tree_q6_hash(ids,
                              positions,
                              src_swa_table,
                              history,
                              token_map,
                              multipliers,
                              primes,
                              offsets,
                              lookback,
                              lookback_positions,
                              pad_id,
                              head_start,
                              page_size,
                              hashes,
                              std::move(active),
                              std::move(mapped),
                              std::move(slots),
                              fuse_branch_a_history);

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
  CHECK(out0.device().type() == torch::kPrivateUse1);
  CHECK_EQ(out0.device(), out1.device());
  CHECK_EQ(hashes.device(), out0.device());

  torch::DeviceGuard guard(out0.device());
  const int32_t dev_idx = static_cast<int32_t>(out0.device().index());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream(dev_idx).stream();

  EngramLutCache& cache = get_engram_lut_cache(dev_idx);
  std::lock_guard<std::mutex> cache_lock(cache.mu);
  const size_t slot =
      static_cast<size_t>((cache.seq++) & (kAsyncRingSlots - 1));
  if (q_rows > 0 && local_heads > 0 &&
      cache.slot_done_events[slot] != nullptr) {
    CHECK_EQ(musaEventSynchronize(cache.slot_done_events[slot]), musaSuccess);
  }

  enqueue_engram_hash_d2h_and_refresh(cache,
                                      slot,
                                      stream,
                                      hashes,
                                      ids,
                                      std::move(dst_tokens),
                                      positions,
                                      std::move(dst_positions),
                                      src_swa_table,
                                      std::move(dst_swa_table),
                                      prev_swa_cols,
                                      src_c1_table,
                                      dst_c1_table,
                                      prev_c1_cols,
                                      src_c2_table,
                                      dst_c2_table,
                                      prev_c2_cols);

  if (q_rows == 0 || local_heads == 0) {
    return;
  }

  // Wait only for the Engram hash D2H event, not the input refresh kernel.
  wait_engram_d2h_event(cache.d2h_events[slot], q_rows);

  const int64_t need_rows = std::max<int64_t>(2 * q_rows, kMinLutPinRows);
  torch::Tensor& pin = cache.lut_pin[slot];
  if (!pin.defined() || pin.size(0) < need_rows || pin.size(1) != local_cols) {
    pin = torch::empty({need_rows, local_cols},
                       torch::TensorOptions()
                           .device(torch::kCPU)
                           .dtype(torch::kBFloat16)
                           .pinned_memory(true));
  }
  const int32_t* hptr = cache.h_pin[slot].data_ptr<int32_t>();
  uint16_t* dst = reinterpret_cast<uint16_t*>(pin.data_ptr());
  const size_t layer_bytes =
      static_cast<size_t>(q_rows * local_cols) * sizeof(uint16_t);
  uint16_t* out0_ptr = reinterpret_cast<uint16_t*>(out0.data_ptr());
  uint16_t* out1_ptr = reinterpret_cast<uint16_t*>(out1.data_ptr());
  if (q_rows <= 64) {
    prefetch_engram_layer_rows(hptr,
                               q_rows,
                               /*layer_idx=*/0,
                               local_heads,
                               weight0,
                               scales0,
                               row_start0);
    prefetch_engram_layer_rows(hptr,
                               q_rows,
                               /*layer_idx=*/1,
                               local_heads,
                               weight1,
                               scales1,
                               row_start1);
    dequant_engram_layer_i32_range(hptr,
                                   /*q_begin=*/0,
                                   q_rows,
                                   /*layer_idx=*/0,
                                   local_heads,
                                   weight0,
                                   scales0,
                                   row_start0,
                                   dst);
    CHECK_EQ(musaMemcpyAsync(
                 out0_ptr, dst, layer_bytes, musaMemcpyHostToDevice, stream),
             musaSuccess);
    dequant_engram_layer_i32_range(hptr,
                                   /*q_begin=*/0,
                                   q_rows,
                                   /*layer_idx=*/1,
                                   local_heads,
                                   weight1,
                                   scales1,
                                   row_start1,
                                   dst + q_rows * local_cols);
    CHECK_EQ(musaMemcpyAsync(out1_ptr,
                             dst + q_rows * local_cols,
                             layer_bytes,
                             musaMemcpyHostToDevice,
                             stream),
             musaSuccess);
  } else {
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
  if (cache.slot_done_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.slot_done_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.slot_done_events[slot], stream), musaSuccess);
}

void deepseek_v41_engram_decode_prepare_async_start(
    const torch::Tensor& ids,
    torch::Tensor dst_tokens,
    const torch::Tensor& positions,
    torch::Tensor dst_positions,
    const torch::Tensor& src_swa_table,
    torch::Tensor dst_swa_table,
    int64_t prev_swa_cols,
    const std::optional<torch::Tensor>& src_comp0_table,
    const std::optional<torch::Tensor>& dst_comp0_table,
    int64_t prev_comp0_cols,
    const std::optional<torch::Tensor>& src_comp1_table,
    const std::optional<torch::Tensor>& dst_comp1_table,
    int64_t prev_comp1_cols,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor expected_seq,
    bool fuse_branch_a_history) {
  CHECK(hashes.defined() && expected_seq.defined());
  CHECK_EQ(hashes.dim(), 3);
  CHECK_EQ(hashes.size(1), 2);
  CHECK_EQ(hashes.scalar_type(), torch::kInt32);
  CHECK(hashes.is_contiguous());
  CHECK(hashes.device().type() == torch::kPrivateUse1);
  CHECK_EQ(expected_seq.device(), hashes.device());
  CHECK(expected_seq.is_contiguous());
  CHECK_EQ(expected_seq.scalar_type(), torch::kInt32);
  CHECK_GE(expected_seq.numel(), 1);

  const int64_t q_rows = hashes.size(0);
  const int64_t local_heads = hashes.size(2);
  torch::DeviceGuard guard(hashes.device());
  const int32_t dev_idx = static_cast<int32_t>(hashes.device().index());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream(dev_idx).stream();
  CHECK(!is_engram_stream_capturing(stream))
      << "deepseek_v41_engram_decode_prepare_async_start cannot run during "
         "MUSA stream capture";

  EngramLutCache& cache = get_engram_lut_cache(dev_idx);
  std::lock_guard<std::mutex> cache_lock(cache.mu);
  check_completed_engram_wait_status(cache, /*sync_slot=*/false, 0);
  CHECK(!cache.pending_active && cache.pending_seq == 0)
      << "Unpaired async Engram prepare start on device=" << dev_idx
      << " (pending_seq=" << cache.pending_seq << ")";

  v13_w6r_engram_tree_q6_hash(ids,
                              positions,
                              src_swa_table,
                              history,
                              token_map,
                              multipliers,
                              primes,
                              offsets,
                              lookback,
                              lookback_positions,
                              pad_id,
                              head_start,
                              page_size,
                              hashes,
                              std::move(active),
                              std::move(mapped),
                              std::move(slots),
                              fuse_branch_a_history);

  if (!cache.seq_pin.defined() ||
      cache.seq_pin.numel() < static_cast<int64_t>(kAsyncRingSlots)) {
    cache.seq_pin = torch::empty({static_cast<int64_t>(kAsyncRingSlots)},
                                 torch::TensorOptions()
                                     .device(torch::kCPU)
                                     .dtype(torch::kInt32)
                                     .pinned_memory(true));
  }
  const size_t slot =
      static_cast<size_t>((cache.seq++) & (kAsyncRingSlots - 1));
  if (cache.slot_done_events[slot] != nullptr) {
    CHECK_EQ(musaEventSynchronize(cache.slot_done_events[slot]), musaSuccess);
  }
  if (cache.seq_done_events[slot] != nullptr) {
    CHECK_EQ(musaEventSynchronize(cache.seq_done_events[slot]), musaSuccess);
  }
  check_completed_engram_wait_status(cache, /*sync_slot=*/true, slot);

  enqueue_engram_hash_d2h_and_refresh(cache,
                                      slot,
                                      stream,
                                      hashes,
                                      ids,
                                      std::move(dst_tokens),
                                      positions,
                                      std::move(dst_positions),
                                      src_swa_table,
                                      std::move(dst_swa_table),
                                      prev_swa_cols,
                                      src_comp0_table,
                                      dst_comp0_table,
                                      prev_comp0_cols,
                                      src_comp1_table,
                                      dst_comp1_table,
                                      prev_comp1_cols);

  int32_t seq = 0;
  if (q_rows > 0 && local_heads > 0) {
    ++cache.async_seq;
    if (cache.async_seq <= 0) {
      cache.async_seq = 1;
    }
    seq = cache.async_seq;
  }
  cache.seq_pin.data_ptr<int32_t>()[slot] = seq;
  CHECK_EQ(musaMemcpyAsync(expected_seq.data_ptr<int32_t>(),
                           cache.seq_pin.data_ptr<int32_t>() + slot,
                           sizeof(int32_t),
                           musaMemcpyHostToDevice,
                           stream),
           musaSuccess);
  if (cache.seq_done_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.seq_done_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.seq_done_events[slot], stream), musaSuccess);
  cache.pending_q_rows = q_rows;
  cache.pending_local_heads = local_heads;
  cache.pending_seq = seq;
  cache.pending_slot = slot;
  cache.pending_active = true;
}

void deepseek_v41_engram_decode_prepare_async_finish(
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor out0,
    torch::Tensor out1,
    torch::Tensor ready_flags,
    bool enable_decode_parallel) {
  CHECK(weight0.defined() && scales0.defined() && weight1.defined() &&
        scales1.defined() && out0.defined() && out1.defined() &&
        ready_flags.defined());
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
  CHECK_EQ(out0.scalar_type(), torch::kBFloat16);
  CHECK_EQ(out1.scalar_type(), torch::kBFloat16);
  CHECK(out0.is_contiguous() && out1.is_contiguous());
  CHECK(out0.device().type() == torch::kPrivateUse1);
  CHECK_EQ(out0.device(), out1.device());
  CHECK_EQ(ready_flags.device(), out0.device());
  CHECK(ready_flags.is_contiguous());
  CHECK_EQ(ready_flags.scalar_type(), torch::kInt32);
  CHECK_GE(ready_flags.numel(), 2);

  torch::DeviceGuard guard(out0.device());
  const int32_t dev_idx = static_cast<int32_t>(out0.device().index());
  const musaStream_t compute_stream =
      c10::musa::getCurrentMUSAStream(dev_idx).stream();
  CHECK(!is_engram_stream_capturing(compute_stream))
      << "deepseek_v41_engram_decode_prepare_async_finish cannot run during "
         "MUSA stream capture";
  EngramLutCache& cache = get_engram_lut_cache(dev_idx);
  std::lock_guard<std::mutex> cache_lock(cache.mu);
  check_completed_engram_wait_status(cache, /*sync_slot=*/false, 0);
  CHECK(cache.pending_active)
      << "deepseek_v41_engram_decode_prepare_async_finish called without "
         "matching start on device="
      << dev_idx;
  const int64_t q_rows = cache.pending_q_rows;
  const int64_t local_heads = cache.pending_local_heads;
  const int32_t seq = cache.pending_seq;
  const size_t slot = cache.pending_slot;
  cache.pending_active = false;
  cache.pending_seq = 0;
  cache.pending_q_rows = 0;
  cache.pending_local_heads = 0;
  if (q_rows == 0 || local_heads == 0) {
    return;
  }
  CHECK_GT(seq, 0);
  const int64_t local_cols = local_heads * cols;
  CHECK_EQ(out0.sizes(), torch::IntArrayRef({q_rows, local_cols}));
  CHECK_EQ(out1.sizes(), torch::IntArrayRef({q_rows, local_cols}));
  CHECK(cache.d2h_events[slot] != nullptr);

  wait_engram_d2h_event(cache.d2h_events[slot], q_rows);

  if (cache.h2d_stream == nullptr) {
    CHECK_EQ(
        musaStreamCreateWithFlags(&cache.h2d_stream, musaStreamNonBlocking),
        musaSuccess);
  }
  if (cache.prev_replay_done != nullptr) {
    CHECK_EQ(musaStreamWaitEvent(cache.h2d_stream, cache.prev_replay_done, 0),
             musaSuccess);
  }

  const int64_t need_rows = std::max<int64_t>(2 * q_rows, kMinLutPinRows);
  torch::Tensor& pin = cache.lut_pin[slot];
  if (!pin.defined() || pin.size(0) < need_rows || pin.size(1) != local_cols) {
    pin = torch::empty({need_rows, local_cols},
                       torch::TensorOptions()
                           .device(torch::kCPU)
                           .dtype(torch::kBFloat16)
                           .pinned_memory(true));
  }
  const int32_t* hptr = cache.h_pin[slot].data_ptr<int32_t>();
  uint16_t* dst0 = reinterpret_cast<uint16_t*>(pin.data_ptr());
  uint16_t* dst1 = dst0 + q_rows * local_cols;
  const int32_t* seq_ptr = cache.seq_pin.data_ptr<int32_t>() + slot;
  int32_t* flags_ptr = ready_flags.data_ptr<int32_t>();
  const size_t layer_bytes =
      static_cast<size_t>(q_rows * local_cols) * sizeof(uint16_t);

  dequant_engram_1layer_decode_into(hptr,
                                    q_rows,
                                    /*layer_idx=*/0,
                                    local_heads,
                                    weight0,
                                    scales0,
                                    row_start0,
                                    dst0,
                                    enable_decode_parallel);
  CHECK_EQ(musaMemcpyAsync(out0.data_ptr(),
                           dst0,
                           layer_bytes,
                           musaMemcpyHostToDevice,
                           cache.h2d_stream),
           musaSuccess);
  CHECK_EQ(musaMemcpyAsync(flags_ptr,
                           seq_ptr,
                           sizeof(int32_t),
                           musaMemcpyHostToDevice,
                           cache.h2d_stream),
           musaSuccess);

  dequant_engram_1layer_decode_into(hptr,
                                    q_rows,
                                    /*layer_idx=*/1,
                                    local_heads,
                                    weight1,
                                    scales1,
                                    row_start1,
                                    dst1,
                                    enable_decode_parallel);
  CHECK_EQ(musaMemcpyAsync(out1.data_ptr(),
                           dst1,
                           layer_bytes,
                           musaMemcpyHostToDevice,
                           cache.h2d_stream),
           musaSuccess);
  CHECK_EQ(musaMemcpyAsync(flags_ptr + 1,
                           seq_ptr,
                           sizeof(int32_t),
                           musaMemcpyHostToDevice,
                           cache.h2d_stream),
           musaSuccess);

  if (cache.slot_done_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.slot_done_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.slot_done_events[slot], cache.h2d_stream),
           musaSuccess);

  // Read back ready_flags on compute_stream after graph replay and before
  // prev_replay_done lets h2d_stream overwrite ready_flags on the next step.
  if (!cache.status_pin.defined() ||
      cache.status_pin.numel() < static_cast<int64_t>(kAsyncRingSlots * 2)) {
    cache.status_pin = torch::zeros({static_cast<int64_t>(kAsyncRingSlots * 2)},
                                    torch::TensorOptions()
                                        .device(torch::kCPU)
                                        .dtype(torch::kInt32)
                                        .pinned_memory(true));
  }
  CHECK_EQ(musaMemcpyAsync(cache.status_pin.data_ptr<int32_t>() + slot * 2,
                           flags_ptr,
                           2 * sizeof(int32_t),
                           musaMemcpyDeviceToHost,
                           compute_stream),
           musaSuccess);
  if (cache.status_done_events[slot] == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.status_done_events[slot],
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.status_done_events[slot], compute_stream),
           musaSuccess);
  cache.status_pending[slot] = true;

  if (cache.prev_replay_done == nullptr) {
    CHECK_EQ(musaEventCreateWithFlags(&cache.prev_replay_done,
                                      musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaEventRecord(cache.prev_replay_done, compute_stream),
           musaSuccess);
}

void deepseek_v41_engram_decode_prepare_async_abort(
    const torch::Tensor& expected_seq) {
  CHECK(expected_seq.defined());
  CHECK(expected_seq.device().type() == torch::kPrivateUse1);
  const int32_t dev_idx = static_cast<int32_t>(expected_seq.device().index());
  EngramLutCache& cache = get_engram_lut_cache(dev_idx);
  std::lock_guard<std::mutex> cache_lock(cache.mu);
  check_completed_engram_wait_status(cache, /*sync_slot=*/false, 0);
  cache.pending_active = false;
  cache.pending_seq = 0;
  cache.pending_q_rows = 0;
  cache.pending_local_heads = 0;
}

}  // namespace xllm::kernel::musa
