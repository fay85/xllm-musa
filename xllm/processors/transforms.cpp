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

#include "processors/transforms.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XLLM_HAVE_RUNTIME_AVX2 1
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace xllm::transforms {

namespace {

// Fixed-point precision of Pillow's 8bpc resampler (Resample.c).
constexpr int kPrecBits = 32 - 8 - 2;  // 22

inline double bicubic_filter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) {
    x = -x;
  }
  if (x < 1.0) {
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  }
  if (x < 2.0) {
    return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  }
  return 0.0;
}

// Mirrors Pillow precompute_coeffs + normalize_coeffs_8bpc for BICUBIC.
struct PilCoeffs {
  int32_t ksize = 0;
  std::vector<int32_t> bounds;  // 2 * out_size
  std::vector<int32_t> k;       // out_size * ksize
};

PilCoeffs precompute_pil_coeffs(int32_t in_size, int32_t out_size) {
  PilCoeffs c;
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  const double ss = 1.0 / filterscale;
  c.ksize = static_cast<int32_t>(std::ceil(support)) * 2 + 1;
  c.bounds.assign(static_cast<size_t>(out_size) * 2, 0);
  c.k.assign(static_cast<size_t>(out_size) * c.ksize, 0);
  // Reused across output pixels; `xmax` varies, so `assign` keeps the
  // allocation instead of reallocating a fresh vector every iteration.
  std::vector<double> w;
  for (int32_t xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    int32_t xmin = static_cast<int32_t>(center - support + 0.5);
    if (xmin < 0) {
      xmin = 0;
    }
    int32_t xmax = static_cast<int32_t>(center + support + 0.5);
    if (xmax > in_size) {
      xmax = in_size;
    }
    xmax -= xmin;
    c.bounds[xx * 2] = xmin;
    c.bounds[xx * 2 + 1] = xmax;
    w.assign(static_cast<size_t>(xmax), 0.0);
    double ww = 0.0;
    for (int32_t x = 0; x < xmax; ++x) {
      w[x] = bicubic_filter((x + xmin - center + 0.5) * ss);
      ww += w[x];
    }
    for (int32_t x = 0; x < xmax; ++x) {
      const double v = ww != 0.0 ? w[x] / ww : w[x];
      c.k[xx * c.ksize + x] =
          v < 0 ? static_cast<int32_t>(-0.5 + v * (1 << kPrecBits))
                : static_cast<int32_t>(0.5 + v * (1 << kPrecBits));
    }
  }
  return c;
}

inline uint8_t clip8(int32_t acc) {
  const int32_t idx = acc >> kPrecBits;
  if (idx < 0) {
    return 0;
  }
  if (idx > 255) {
    return 255;
  }
  return static_cast<uint8_t>(idx);
}

#if defined(XLLM_HAVE_RUNTIME_AVX2)
__attribute__((target("avx2,fma"), always_inline))
static inline int32_t avx2_hsum8(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
void pil_horizontal_avx2(const uint8_t* __restrict__ src,
                         uint8_t* __restrict__ dst,
                         int64_t rows,
                         int64_t in_w,
                         int64_t out_w,
                         const PilCoeffs& cf) {
  const int32_t* __restrict__ bounds = cf.bounds.data();
  const int32_t* __restrict__ coeffs = cf.k.data();
  const int32_t ksize = cf.ksize;
  constexpr int32_t kRound = 1 << (kPrecBits - 1);
  // Process 4 rows simultaneously per output pixel so coeff loads are amortized 4x
  // and 8-tap dot products stay vectorized in AVX2 registers (100% bit-exact int32!).
  int64_t y = 0;
  for (; y + 4 <= rows; y += 4) {
    const uint8_t* __restrict__ r0 = src + y * in_w;
    const uint8_t* __restrict__ r1 = r0 + in_w;
    const uint8_t* __restrict__ r2 = r1 + in_w;
    const uint8_t* __restrict__ r3 = r2 + in_w;
    uint8_t* __restrict__ d0 = dst + y * out_w;
    uint8_t* __restrict__ d1 = d0 + out_w;
    uint8_t* __restrict__ d2 = d1 + out_w;
    uint8_t* __restrict__ d3 = d2 + out_w;
    for (int64_t xx = 0; xx < out_w; ++xx) {
      const int32_t xmin = bounds[xx * 2];
      const int32_t xmax = bounds[xx * 2 + 1];
      const int32_t* __restrict__ k = coeffs + xx * ksize;
      const uint8_t* __restrict__ p0 = r0 + xmin;
      const uint8_t* __restrict__ p1 = r1 + xmin;
      const uint8_t* __restrict__ p2 = r2 + xmin;
      const uint8_t* __restrict__ p3 = r3 + xmin;
      __m256i v0 = _mm256_setzero_si256();
      __m256i v1 = _mm256_setzero_si256();
      __m256i v2 = _mm256_setzero_si256();
      __m256i v3 = _mm256_setzero_si256();
      int32_t x = 0;
      for (; x + 8 <= xmax; x += 8) {
        const __m256i vk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + x));
        v0 = _mm256_add_epi32(v0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + x))), vk));
        v1 = _mm256_add_epi32(v1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + x))), vk));
        v2 = _mm256_add_epi32(v2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p2 + x))), vk));
        v3 = _mm256_add_epi32(v3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p3 + x))), vk));
      }
      int32_t a0 = kRound + avx2_hsum8(v0);
      int32_t a1 = kRound + avx2_hsum8(v1);
      int32_t a2 = kRound + avx2_hsum8(v2);
      int32_t a3 = kRound + avx2_hsum8(v3);
      for (; x < xmax; ++x) {
        const int32_t kv = k[x];
        a0 += static_cast<int32_t>(p0[x]) * kv;
        a1 += static_cast<int32_t>(p1[x]) * kv;
        a2 += static_cast<int32_t>(p2[x]) * kv;
        a3 += static_cast<int32_t>(p3[x]) * kv;
      }
      d0[xx] = clip8(a0);
      d1[xx] = clip8(a1);
      d2[xx] = clip8(a2);
      d3[xx] = clip8(a3);
    }
  }
  for (; y < rows; ++y) {
    const uint8_t* __restrict__ row = src + y * in_w;
    uint8_t* __restrict__ drow = dst + y * out_w;
    for (int64_t xx = 0; xx < out_w; ++xx) {
      const int32_t xmin = bounds[xx * 2];
      const int32_t xmax = bounds[xx * 2 + 1];
      const int32_t* __restrict__ k = coeffs + xx * ksize;
      const uint8_t* __restrict__ rptr = row + xmin;
      __m256i vacc = _mm256_setzero_si256();
      int32_t x = 0;
      for (; x + 8 <= xmax; x += 8) {
        const __m256i vk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + x));
        const __m256i vs = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(rptr + x)));
        vacc = _mm256_add_epi32(vacc, _mm256_mullo_epi32(vs, vk));
      }
      __m128i lo = _mm256_castsi256_si128(vacc);
      __m128i hi = _mm256_extracti128_si256(vacc, 1);
      __m128i s = _mm_add_epi32(lo, hi);
      s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
      s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
      int32_t acc = kRound + _mm_cvtsi128_si32(s);
      for (; x < xmax; ++x) {
        acc += static_cast<int32_t>(rptr[x]) * k[x];
      }
      drow[xx] = clip8(acc);
    }
  }
}

__attribute__((target("avx2,fma")))
void pil_vertical_range_avx2(const uint8_t* __restrict__ src,
                             uint8_t* __restrict__ dst,
                             int64_t y_begin,
                             int64_t y_end,
                             int64_t width,
                             int64_t in_stride,
                             const PilCoeffs& cf) {
  std::vector<int32_t> acc_buf(static_cast<size_t>(width));
  int32_t* __restrict__ acc = acc_buf.data();
  constexpr int32_t kRound = 1 << (kPrecBits - 1);
  const __m256i v_round = _mm256_set1_epi32(kRound);
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_255 = _mm256_set1_epi32(255);
  for (int64_t yy = y_begin; yy < y_end; ++yy) {
    const int32_t ymin = cf.bounds[yy * 2];
    const int32_t ymax = cf.bounds[yy * 2 + 1];
    const int32_t* __restrict__ k = &cf.k[yy * cf.ksize];
    int64_t x = 0;
    for (; x + 16 <= width; x += 16) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + x), v_round);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + x + 8), v_round);
    }
    for (; x + 8 <= width; x += 8) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + x), v_round);
    }
    for (; x < width; ++x) {
      acc[x] = kRound;
    }
    for (int32_t y = 0; y < ymax; ++y) {
      const uint8_t* __restrict__ srow =
          src + static_cast<int64_t>(ymin + y) * in_stride;
      const int32_t w = k[y];
      const __m256i vw = _mm256_set1_epi32(w);
      int64_t xx = 0;
      for (; xx + 16 <= width; xx += 16) {
        const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srow + xx));
        const __m256i lo32 = _mm256_cvtepu8_epi32(s16);
        const __m256i hi32 = _mm256_cvtepu8_epi32(_mm_srli_si128(s16, 8));
        const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + xx));
        const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + xx + 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + xx), _mm256_add_epi32(c0, _mm256_mullo_epi32(lo32, vw)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + xx + 8), _mm256_add_epi32(c1, _mm256_mullo_epi32(hi32, vw)));
      }
      for (; xx + 8 <= width; xx += 8) {
        const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(srow + xx));
        const __m256i s32 = _mm256_cvtepu8_epi32(s8);
        const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + xx));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + xx), _mm256_add_epi32(cur, _mm256_mullo_epi32(s32, vw)));
      }
      for (; xx < width; ++xx) {
        acc[xx] += static_cast<int32_t>(srow[xx]) * w;
      }
    }
    uint8_t* __restrict__ drow = dst + yy * width;
    int64_t dx = 0;
    for (; dx + 16 <= width; dx += 16) {
      __m256i a0 = _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + dx)), kPrecBits);
      __m256i a1 = _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + dx + 8)), kPrecBits);
      a0 = _mm256_max_epi32(v_zero, _mm256_min_epi32(v_255, a0));
      a1 = _mm256_max_epi32(v_zero, _mm256_min_epi32(v_255, a1));
      __m256i p16 = _mm256_packus_epi32(a0, a1);
      p16 = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
      __m128i lo16 = _mm256_castsi256_si128(p16);
      __m128i hi16 = _mm256_extracti128_si256(p16, 1);
      __m128i p8 = _mm_packus_epi16(lo16, hi16);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(drow + dx), p8);
    }
    for (; dx + 8 <= width; dx += 8) {
      __m256i a0 = _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + dx)), kPrecBits);
      a0 = _mm256_max_epi32(v_zero, _mm256_min_epi32(v_255, a0));
      __m256i p16 = _mm256_packus_epi32(a0, v_zero);
      p16 = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
      __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm_setzero_si128());
      _mm_storel_epi64(reinterpret_cast<__m128i*>(drow + dx), p8);
    }
    for (; dx < width; ++dx) {
      drow[dx] = clip8(acc[dx]);
    }
  }
}
#endif

void pil_horizontal(const uint8_t* __restrict__ src,
                    uint8_t* __restrict__ dst,
                    int64_t rows,
                    int64_t in_w,
                    int64_t out_w,
                    const PilCoeffs& cf) {
#if defined(XLLM_HAVE_RUNTIME_AVX2)
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  if (has_avx2) {
    pil_horizontal_avx2(src, dst, rows, in_w, out_w, cf);
    return;
  }
#endif
  const int32_t* __restrict__ bounds = cf.bounds.data();
  const int32_t* __restrict__ coeffs = cf.k.data();
  const int32_t ksize = cf.ksize;
  constexpr int32_t kRound = 1 << (kPrecBits - 1);
  for (int64_t y = 0; y < rows; ++y) {
    const uint8_t* __restrict__ row = src + y * in_w;
    uint8_t* __restrict__ drow = dst + y * out_w;
    for (int64_t xx = 0; xx < out_w; ++xx) {
      const int32_t xmin = bounds[xx * 2];
      const int32_t xmax = bounds[xx * 2 + 1];
      const int32_t* __restrict__ k = coeffs + xx * ksize;
      const uint8_t* __restrict__ rptr = row + xmin;
      int32_t acc = kRound;
      int32_t x = 0;
      for (; x + 4 <= xmax; x += 4) {
        acc += static_cast<int32_t>(rptr[x]) * k[x] +
               static_cast<int32_t>(rptr[x + 1]) * k[x + 1] +
               static_cast<int32_t>(rptr[x + 2]) * k[x + 2] +
               static_cast<int32_t>(rptr[x + 3]) * k[x + 3];
      }
      for (; x < xmax; ++x) {
        acc += static_cast<int32_t>(rptr[x]) * k[x];
      }
      drow[xx] = clip8(acc);
    }
  }
}

void pil_vertical_range(const uint8_t* __restrict__ src,
                        uint8_t* __restrict__ dst,
                        int64_t y_begin,
                        int64_t y_end,
                        int64_t width,
                        int64_t in_stride,
                        const PilCoeffs& cf) {
#if defined(XLLM_HAVE_RUNTIME_AVX2)
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  if (has_avx2) {
    pil_vertical_range_avx2(src, dst, y_begin, y_end, width, in_stride, cf);
    return;
  }
#endif
  std::vector<int32_t> acc_buf(static_cast<size_t>(width));
  int32_t* __restrict__ acc = acc_buf.data();
  constexpr int32_t kRound = 1 << (kPrecBits - 1);
  for (int64_t yy = y_begin; yy < y_end; ++yy) {
    const int32_t ymin = cf.bounds[yy * 2];
    const int32_t ymax = cf.bounds[yy * 2 + 1];
    const int32_t* __restrict__ k = &cf.k[yy * cf.ksize];
    for (int64_t x = 0; x < width; ++x) {
      acc[x] = kRound;
    }
    for (int32_t y = 0; y < ymax; ++y) {
      const uint8_t* __restrict__ srow =
          src + static_cast<int64_t>(ymin + y) * in_stride;
      const int32_t w = k[y];
      for (int64_t xx = 0; xx < width; ++xx) {
        acc[xx] += static_cast<int32_t>(srow[xx]) * w;
      }
    }
    uint8_t* __restrict__ drow = dst + yy * width;
    for (int64_t dx = 0; dx < width; ++dx) {
      drow[dx] = clip8(acc[dx]);
    }
  }
}

void pil_vertical(const uint8_t* __restrict__ src,
                  uint8_t* __restrict__ dst,
                  int64_t out_h,
                  int64_t width,
                  int64_t in_stride,
                  const PilCoeffs& cf) {
  pil_vertical_range(src, dst, 0, out_h, width, in_stride, cf);
}

// Persistent lightweight worker pool for resize_pil_bicubic (zero OS thread spawn overhead).
class ResizeThreadPool {
 public:
  explicit ResizeThreadPool(size_t n_threads) {
    workers_.reserve(n_threads);
    for (size_t i = 0; i < n_threads; ++i) {
      workers_.emplace_back([this]() {
        while (true) {
          std::function<void()> fn;
          {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
            if (stop_ && q_.empty()) return;
            fn = std::move(q_.front());
            q_.pop();
          }
          fn();
        }
      });
    }
  }
  ~ResizeThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }
  struct BatchState {
    std::atomic<size_t> rem;
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = false;
    explicit BatchState(size_t count) : rem(count) {}
  };

  void run_batch(const std::vector<std::function<void()>>& tasks) {
    const size_t n = tasks.size();
    if (n == 0) return;
    if (n == 1) {
      tasks[0]();
      return;
    }
    auto state = std::make_shared<BatchState>(n - 1);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t i = 1; i < n; ++i) {
        const auto* fn_ptr = &tasks[i];
        q_.emplace([fn_ptr, state]() {
          (*fn_ptr)();
          if (state->rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            {
              std::lock_guard<std::mutex> dlk(state->done_mu);
              state->done = true;
            }
            state->done_cv.notify_one();
          }
        });
      }
    }
    cv_.notify_all();
    tasks[0]();
    {
      std::unique_lock<std::mutex> dlk(state->done_mu);
      state->done_cv.wait(dlk, [&state]() { return state->done; });
    }
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::function<void()>> q_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
};

ResizeThreadPool& get_resize_pool() {
  static ResizeThreadPool pool(16);
  return pool;
}

}  // namespace

torch::Tensor resize_pil_bicubic(const torch::Tensor& image,
                                 int64_t out_h,
                                 int64_t out_w) {
  CHECK_EQ(image.dim(), 3)
      << "resize_pil_bicubic expects a (C, H, W) tensor, got " << image.dim()
      << " dims";
  CHECK_GT(out_h, 0)
      << "resize_pil_bicubic requires a positive output height, got " << out_h;
  CHECK_GT(out_w, 0)
      << "resize_pil_bicubic requires a positive output width, got " << out_w;
  auto input = image.to(torch::kCPU);
  // Pillow's BICUBIC resampler operates on 8-bit samples, so this port does
  // too: quantize any non-uint8 input to [0, 255] to stay bit-exact with the
  // reference. The vision pipeline feeds 8-bit image data, where the cast is
  // exact; sub-8-bit float images are intentionally out of scope here.
  if (input.scalar_type() != torch::kUInt8) {
    input = input.clamp(0, 255).to(torch::kUInt8);
  }
  input = input.contiguous();
  const int64_t channels = input.size(0);
  const int64_t in_h = input.size(1);
  const int64_t in_w = input.size(2);
  auto out = torch::empty({channels, out_h, out_w}, input.options());
  if (out_h == in_h && out_w == in_w) {
    out.copy_(input);
    return out;
  }
  const uint8_t* src = input.data_ptr<uint8_t>();
  uint8_t* dst = out.data_ptr<uint8_t>();
  const bool need_horizontal = out_w != in_w;
  const bool need_vertical = out_h != in_h;
  static const bool mk_par_resize = []() {
    const char* e = std::getenv("XLLM_MK_PARALLEL_RESIZE");
    if (e != nullptr && e[0] == '0' && e[1] == '\0') return false;
    const char* v = std::getenv("XLLM_VLM_PARALLEL_RESIZE");
    if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
    return true;
  }();
  const bool run_par =
      mk_par_resize && channels > 1 && channels <= 4 && (in_h * in_w) >= 131072;
  if (need_horizontal) {
    const PilCoeffs ch = precompute_pil_coeffs(static_cast<int32_t>(in_w),
                                               static_cast<int32_t>(out_w));
    if (need_vertical) {
      const PilCoeffs cv = precompute_pil_coeffs(static_cast<int32_t>(in_h),
                                                 static_cast<int32_t>(out_h));
      auto run_ch = [&](int64_t c) {
        std::vector<uint8_t> temp(static_cast<size_t>(in_h) * out_w);
        pil_horizontal(
            src + c * in_h * in_w, temp.data(), in_h, in_w, out_w, ch);
        pil_vertical(
            temp.data(), dst + c * out_h * out_w, out_h, out_w, out_w, cv);
      };
      if (run_par) {
        auto& pool = get_resize_pool();
        const int64_t stripes = (in_h >= 256) ? 4 : 1;
        const size_t need_bytes =
            static_cast<size_t>(channels) * static_cast<size_t>(in_h) * static_cast<size_t>(out_w);
        static thread_local std::unique_ptr<uint8_t[]> tl_temp_all;
        static thread_local size_t tl_temp_cap = 0;
        if (tl_temp_cap < need_bytes) {
          tl_temp_all.reset(new uint8_t[need_bytes]);
          tl_temp_cap = need_bytes;
        }
        uint8_t* temp_all_ptr = tl_temp_all.get();
        std::vector<std::function<void()>> h_tasks;
        h_tasks.reserve(static_cast<size_t>(channels * stripes));
        for (int64_t c = 0; c < channels; ++c) {
          const uint8_t* c_src = src + c * in_h * in_w;
          uint8_t* c_tmp = temp_all_ptr + c * in_h * out_w;
          for (int64_t s = 0; s < stripes; ++s) {
            const int64_t y0 = (s * in_h) / stripes;
            const int64_t y1 = ((s + 1) * in_h) / stripes;
            if (y1 > y0) {
              h_tasks.emplace_back([c_src, c_tmp, y0, y1, in_w, out_w, &ch]() {
                pil_horizontal(c_src + y0 * in_w, c_tmp + y0 * out_w, y1 - y0, in_w, out_w, ch);
              });
            }
          }
        }
        pool.run_batch(h_tasks);
        const int64_t v_stripes = (out_h >= 256) ? 4 : 1;
        std::vector<std::function<void()>> v_tasks;
        v_tasks.reserve(static_cast<size_t>(channels * v_stripes));
        for (int64_t c = 0; c < channels; ++c) {
          const uint8_t* c_tmp = temp_all_ptr + c * in_h * out_w;
          uint8_t* c_dst = dst + c * out_h * out_w;
          for (int64_t s = 0; s < v_stripes; ++s) {
            const int64_t y0 = (s * out_h) / v_stripes;
            const int64_t y1 = ((s + 1) * out_h) / v_stripes;
            if (y1 > y0) {
              v_tasks.emplace_back([c_tmp, c_dst, y0, y1, out_w, &cv]() {
                pil_vertical_range(c_tmp, c_dst, y0, y1, out_w, out_w, cv);
              });
            }
          }
        }
        pool.run_batch(v_tasks);
      } else {
        std::vector<uint8_t> temp(static_cast<size_t>(in_h) * out_w);
        for (int64_t c = 0; c < channels; ++c) {
          pil_horizontal(
              src + c * in_h * in_w, temp.data(), in_h, in_w, out_w, ch);
          pil_vertical(
              temp.data(), dst + c * out_h * out_w, out_h, out_w, out_w, cv);
        }
      }
    } else {
      auto run_ch = [&](int64_t c) {
        pil_horizontal(
            src + c * in_h * in_w, dst + c * in_h * out_w, in_h, in_w, out_w, ch);
      };
      if (run_par) {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(channels - 1));
        for (int64_t c = 1; c < channels; ++c) {
          workers.emplace_back(run_ch, c);
        }
        run_ch(0);
        for (auto& w : workers) w.join();
      } else {
        for (int64_t c = 0; c < channels; ++c) run_ch(c);
      }
    }
  } else {
    const PilCoeffs cv = precompute_pil_coeffs(static_cast<int32_t>(in_h),
                                               static_cast<int32_t>(out_h));
    auto run_ch = [&](int64_t c) {
      pil_vertical(src + c * in_h * in_w,
                   dst + c * out_h * out_w,
                   out_h,
                   in_w,
                   in_w,
                   cv);
    };
    if (run_par) {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(channels - 1));
      for (int64_t c = 1; c < channels; ++c) {
        workers.emplace_back(run_ch, c);
      }
      run_ch(0);
      for (auto& w : workers) w.join();
    } else {
      for (int64_t c = 0; c < channels; ++c) run_ch(c);
    }
  }
  return out;
}

torch::Tensor resize(const torch::Tensor& image,
                     const std::vector<int64_t>& size,
                     int32_t resample,
                     bool antialias) {
  if (image.dim() != 3 && image.dim() != 4) {
    LOG(FATAL) << "Input image must be a 3D or 4D tensor "
               << "((C x H x W) or (N x C x H x W)).";
  }
  auto options = torch::nn::functional::InterpolateFuncOptions()
                     .size(size)
                     .align_corners(false)
                     .antialias(antialias);
  switch (resample) {
    case 1:
      options.mode(torch::kNearest);
      break;
    case 2:
      options.mode(torch::kBilinear);
      break;
    case 3:
      options.mode(torch::kBicubic);
      break;
    default:
      LOG(FATAL) << "Invalid resample value. Must be one of 1, 2, or 3.";
  }
  auto input = image.dim() == 3 ? image.unsqueeze(0) : image;
  auto resized =
      torch::nn::functional::interpolate(input, options).clamp(0, 255);
  return image.dim() == 3 ? resized.squeeze(0) : resized;
}

torch::Tensor center_crop(const torch::Tensor& image,
                          const std::pair<int32_t, int32_t>& crop_size) {
  if (image.dim() != 3) {
    LOG(FATAL)
        << "Input image must be a 3-dimensional tensor in (C, H, W) format.";
  }

  int32_t crop_height = crop_size.first;
  int32_t crop_width = crop_size.second;
  int32_t orig_height = image.size(1);
  int32_t orig_width = image.size(2);

  int32_t top = (orig_height - crop_height) / 2;
  int32_t bottom = top + crop_height;
  int32_t left = (orig_width - crop_width) / 2;
  int32_t right = left + crop_width;

  if (top >= 0 && bottom <= orig_height && left >= 0 && right <= orig_width) {
    return image.index({torch::indexing::Slice(),
                        torch::indexing::Slice(top, bottom),
                        torch::indexing::Slice(left, right)});
  }

  int32_t new_height = std::max(crop_height, orig_height);
  int32_t new_width = std::max(crop_width, orig_width);
  auto padded_image =
      torch::zeros({image.size(0), new_height, new_width}, image.options());

  int32_t top_pad = (new_height - orig_height + 1) / 2;
  int32_t left_pad = (new_width - orig_width + 1) / 2;

  padded_image.index_put_(
      {torch::indexing::Slice(),
       torch::indexing::Slice(top_pad, top_pad + orig_height),
       torch::indexing::Slice(left_pad, left_pad + orig_width)},
      image);

  top = (new_height - crop_height) / 2;
  bottom = top + crop_height;
  left = (new_width - crop_width) / 2;
  right = left + crop_width;

  return padded_image.index({torch::indexing::Slice(),
                             torch::indexing::Slice(top, bottom),
                             torch::indexing::Slice(left, right)});
}

torch::Tensor rescale(const torch::Tensor& image, double scale) {
  return image * scale;
}

torch::Tensor normalize(const torch::Tensor& image,
                        const torch::Tensor& mean,
                        const torch::Tensor& std) {
  if (image.dim() != 3 && image.dim() != 4) {
    LOG(FATAL) << "Input image must be a 3D or 4D tensor "
               << "((C, H, W) or (N, C, H, W)).";
  }

  int32_t num_channels = image.dim() == 3 ? image.size(0) : image.size(1);
  if (mean.dim() != 1 || std.dim() != 1 || mean.size(0) != num_channels ||
      std.size(0) != num_channels) {
    LOG(FATAL) << "Mean and std tensors must have the same number "
               << "of elements as the number of channels in the "
               << "image.";
  }

  auto result = image;
  if (!image.is_floating_point()) {
    result = image.to(torch::kFloat32);
  }

  auto device = image.device();
  auto options = torch::dtype(torch::kFloat32).device(device);

  auto mean_shape = image.dim() == 3 ? std::vector<int64_t>{-1, 1, 1}
                                     : std::vector<int64_t>{1, -1, 1, 1};
  auto mean_tensor = mean.to(options).reshape(mean_shape);
  auto std_tensor = std.to(options).reshape(mean_shape);

  result = result.sub(mean_tensor);
  return result.div_(std_tensor);
}

torch::Tensor normalize(const torch::Tensor& image,
                        const torch::Tensor& mean,
                        const torch::Tensor& std,
                        torch::ScalarType output_dtype) {
  return normalize(image, mean, std).to(output_dtype);
}

}  // namespace xllm::transforms
