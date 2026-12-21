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
#include <bang.h>

#include <cstdint>

// Device-only row selector. Keep functions private to each translation unit.
// Standalone KPool keeps its resident rows in SelectStorage. Fused producers
// can pass their own row and reserve just one alignment unit for row_scores.
namespace {
constexpr int32_t kChunk = 8192;      // compare/filter chunk (floats)
constexpr int32_t kMaxPools = 65536;  // resident row capacity (floats)
constexpr int32_t kMaxCount = 1024;   // selected IDs per row
constexpr int32_t kCand = 4096;       // bound-filter candidate capacity
constexpr float kMaxFinite = 3.40282346638528859812e+38f;

__mlu_func__ uint32_t float_bits(float value) {
  union {
    float f;
    uint32_t u;
  } cast;
  cast.f = value;
  return cast.u;
}

__mlu_func__ float bits_float(uint32_t value) {
  union {
    float f;
    uint32_t u;
  } cast;
  cast.u = value;
  return cast.f;
}

// Monotonic map from float order to unsigned order.
__mlu_func__ uint32_t order_key(float value) {
  uint32_t bits = float_bits(value);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__mlu_func__ float key_value(uint32_t key) {
  return bits_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

// Piecewise-linear log2 (exponent + mantissa), monotonic, for interpolation.
__mlu_func__ float fast_log2(float value) {
  uint32_t bits = float_bits(value);
  return static_cast<float>(static_cast<int32_t>(bits >> 23) - 127) +
         bits_float((bits & 0x007fffffu) | 0x3f800000u) - 1.0f;
}

// Kernel-scoped NRAM (namespace-scope __nram__ would be reserved for every
// kernel linked into the module).
template <int32_t ResidentPools>
struct SelectStorage {
  static_assert(
      ResidentPools > 0 && ResidentPools % 32 == 0,
      "ResidentPools must be a positive multiple of 32 for 128B alignment");
  float row_scores[ResidentPools];
  float compare[kChunk];
  float upper[kChunk];
  float iota[kChunk];
  float picked[kChunk + kMaxCount];
  float picked_values[kChunk + kMaxCount];
  int64_t picked_ids[kMaxCount];
  // Bound-filter candidates (and the group maxima before them).
  float cand_values[kCand + 64];
  float cand_ids[kCand + 64];
};

template <int32_t ResidentPools>
__mlu_func__ uint32_t count_ge(SelectStorage<ResidentPools>* sb,
                               const float* values,
                               int32_t padded,
                               float threshold) {
  uint32_t total = 0;
  for (int32_t begin = 0; begin < padded; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    __bang_ge_scalar(sb->compare, values + begin, threshold, length);
    total += __bang_count(sb->compare, length);
  }
  return total;
}

// Appends IDs whose score satisfies (score > t) or (score == t) to
// sb->picked (and their scores to sb->picked_values when `values`). IDs are
// `ids[i]` when given, else id_base + i.
template <bool Equal, bool OrGreater = false, int32_t ResidentPools>
__mlu_func__ int32_t append_ids(SelectStorage<ResidentPools>* sb,
                                const float* row,
                                int32_t padded,
                                float threshold,
                                int32_t offset,
                                int32_t limit,
                                const float* ids,
                                float id_base,
                                bool values) {
  for (int32_t begin = 0; begin < padded && offset < limit; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    if (Equal && OrGreater) {
      __bang_ge_scalar(sb->compare, row + begin, threshold, length);
    } else if (Equal) {
      __bang_eq_scalar(sb->compare, row + begin, threshold, length);
    } else {
      __bang_gt_scalar(sb->compare, row + begin, threshold, length);
    }
    const float* source = sb->iota;
    float shift = id_base + static_cast<float>(begin);
    if (ids != nullptr) {
      source = ids + begin;
    } else if (shift != 0.0f) {
      __bang_add_scalar(sb->iota, sb->iota, shift, length);
    }
    uint32_t n =
        __bang_filter(sb->picked + offset, source, sb->compare, length);
    if (values) {
      __bang_filter(
          sb->picked_values + offset, row + begin, sb->compare, length);
    }
    if (ids == nullptr && shift != 0.0f) {
      __bang_add_scalar(sb->iota, sb->iota, -shift, length);
    }
    offset += static_cast<int32_t>(n);
  }
  return offset < limit ? offset : limit;
}

// Copies scores in [low, high) to sb->picked; returns the 64-padded length.
template <int32_t ResidentPools>
__mlu_func__ int32_t compact_bracket(SelectStorage<ResidentPools>* sb,
                                     const float* row,
                                     int32_t padded,
                                     float low,
                                     float high) {
  int32_t total = 0;
  for (int32_t begin = 0; begin < padded; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    __bang_ge_scalar(sb->compare, row + begin, low, length);
    __bang_lt_scalar(sb->upper, row + begin, high, length);
    __bang_mul(sb->compare, sb->compare, sb->upper, length);
    total += static_cast<int32_t>(
        __bang_filter(sb->picked + total, row + begin, sb->compare, length));
  }
  int32_t aligned = (total + 63) / 64 * 64;
  if (aligned == 0) {
    aligned = 64;
  }
  if (aligned > total) {
    __bang_write_value(sb->picked + total, aligned - total, -INFINITY);
  }
  return aligned;
}

// Largest and smallest finite score; -inf (and NaN) entries are ignored.
template <int32_t ResidentPools>
__mlu_func__ void finite_range(SelectStorage<ResidentPools>* sb,
                               const float* row,
                               int32_t padded,
                               float* low,
                               float* high) {
  float minimum = INFINITY, maximum = -INFINITY;
  for (int32_t begin = 0; begin < padded; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    __bang_argmax(sb->picked, row + begin, length);
    __bang_ge_scalar(sb->compare, row + begin, -kMaxFinite, length);
    // -inf * 0 is NaN, which argmin ignores.
    __bang_mul(sb->compare, sb->compare, row + begin, length);
    __bang_argmin(sb->picked + 64, sb->compare, length);
    __sync_compute();
    maximum = sb->picked[0] > maximum ? sb->picked[0] : maximum;
    minimum = sb->picked[64] < minimum ? sb->picked[64] : minimum;
  }
  *low = minimum;
  *high = maximum;
}

// Min and max of row[0, length) into range[0], range[1]; true when the min
// is finite (then every entry of row[0, length) is finite, padding aside).
template <int32_t ResidentPools>
__mlu_func__ bool finite_span(SelectStorage<ResidentPools>* sb,
                              const float* row,
                              int32_t length,
                              int32_t padded,
                              float* range) {
  __bang_argmax(sb->picked, row, padded);
  __bang_argmin(sb->picked + 64, row, length);
  __sync_compute();
  range[0] = sb->picked[64];
  range[1] = sb->picked[0];
  return range[0] >= -kMaxFinite;
}

// torch.topk ranks NaN and +inf above every finite score; their selections
// become -1. Returns how many such entries row[0, padded) holds and turns
// +inf into NaN so that neither is ever selected.
template <int32_t ResidentPools>
__mlu_func__ int32_t nonfinite_top(SelectStorage<ResidentPools>* sb,
                                   float* row,
                                   int32_t padded) {
  uint32_t ordered = 0;
  for (int32_t begin = 0; begin < padded; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    float* values = row + begin;
    __bang_ge_scalar(sb->compare, values, INFINITY, length);
    if (__bang_count(sb->compare, length) > 0) {
      // +inf * 0 is NaN; every other value is kept.
      __bang_lt_scalar(sb->upper, values, INFINITY, length);
      __bang_mul(values, values, sb->upper, length);
    }
    __bang_eq(sb->compare, values, values, length);
    ordered += __bang_count(sb->compare, length);
  }
  return padded - static_cast<int32_t>(ordered);
}

// Search hints carried from row to row (Tuned selections): `hint` is the
// previous threshold, `bound_hint` the previous group-maxima bound; either is
// probed first when inside the initial bracket. The selected set does not
// depend on them.
struct SelectTuning {
  float hint = NAN;
  float bound_hint = NAN;
};

// Selects the `wanted` largest finite entries of row[0, padded) (padding is
// -inf) into sb->picked (IDs, see append_ids); returns the count. With
// Tuned, *threshold_out receives the final threshold.

// Threshold search (scalar work per step costs about as much as a count
// pass, so steps are kept lean): row[0, padded) (padding -inf) has `finite`
// finite entries, more than `wanted`, spanning range = {min, max} (scanned
// when null). Illinois regula falsi on the count from `probe` (if inside the
// bracket), key bisection every third step after kInterpolateSteps, bracket
// compaction at <= 256 entries. Returns the largest found t with count(>= t) >=
// wanted (the wanted-th largest entry, or within `slack` above it);
// *low_count_out = count(>= t).
constexpr int32_t kInterpolateSteps = 16;

template <int32_t ResidentPools>
__mlu_func__ float find_threshold_lean(SelectStorage<ResidentPools>* sb,
                                       const float* row,
                                       int32_t padded,
                                       int32_t wanted,
                                       uint32_t finite,
                                       const float* range,
                                       float probe,
                                       uint32_t* low_count_out,
                                       int32_t slack = 0) {
  float low = 0.0f, high = 0.0f;
  if (range != nullptr) {
    low = range[0];
    high = range[1];
  } else {
    finite_range(sb, row, padded, &low, &high);
  }
  const float target = static_cast<float>(wanted) - 0.5f;
  float low_count = static_cast<float>(finite);
  float high_count = static_cast<float>(count_ge(sb, row, padded, high));
  if (high_count >= static_cast<float>(wanted)) {
    *low_count_out = static_cast<uint32_t>(high_count);
    return high;
  }
  const float* search = row;
  int32_t search_length = padded;
  float base_count = 0.0f;
  float low_weight = low_count - target, high_weight = high_count - target;
  int32_t last_side = 0;
  bool use_probe = probe > low && probe < high;
  for (int32_t step = 0; step < 96; ++step) {
    if (search == row && low_count - high_count <= 256.0f) {
      search_length = compact_bracket(sb, row, padded, low, high);
      search = sb->picked;
      base_count = high_count;
    }
    if (!use_probe) {
      // Interpolation converges fast on scores; past kInterpolateSteps every
      // third probe bisects the keys, which bounds the search.
      bool bisect = step >= kInterpolateSteps && step % 3 == 2;
      if (!bisect) {
        probe = low + (high - low) * (low_weight / (low_weight - high_weight));
      }
      if (bisect || !(probe > low && probe < high)) {
        uint32_t low_key = order_key(low), high_key = order_key(high);
        if (high_key - low_key <= 1u) {
          break;
        }
        probe = key_value(low_key + (high_key - low_key) / 2u);
      }
    }
    use_probe = false;
    float probe_count = base_count + static_cast<float>(count_ge(
                                         sb, search, search_length, probe));
    if (probe_count >= static_cast<float>(wanted)) {
      low = probe;
      low_count = probe_count;
      low_weight = probe_count - target;
      if (last_side == 1) {
        high_weight *= 0.7f;
      }
      last_side = 1;
      if (probe_count - static_cast<float>(wanted) <=
          static_cast<float>(slack)) {
        break;
      }
    } else {
      high = probe;
      high_count = probe_count;
      high_weight = probe_count - target;
      if (last_side == -1) {
        low_weight *= 0.7f;
      }
      last_side = -1;
    }
  }
  *low_count_out = static_cast<uint32_t>(low_count);
  return low;
}

// First probe without a previous threshold: mean + z * std of row[0, n)
// (n >= 64 finite entries), z the logistic approximation of the normal
// (1 - wanted / n) quantile.
template <int32_t ResidentPools>
__mlu_func__ float moment_probe(SelectStorage<ResidentPools>* sb,
                                const float* row,
                                int32_t n,
                                int32_t wanted) {
  const int32_t length = n / 64 * 64;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int32_t off = 0; off < length; off += kChunk) {
    const int32_t chunk = (length - off) < kChunk ? (length - off) : kChunk;
    sum += __bang_sum(row + off, chunk);
    __bang_mul(sb->compare, row + off, row + off, chunk);
    sum_sq += __bang_sum(sb->compare, chunk);
  }
  const float inv_len = 1.0f / static_cast<float>(length);
  const float mean = sum * inv_len;
  const float var = sum_sq * inv_len - mean * mean;
  const float p = static_cast<float>(wanted) / static_cast<float>(n);
  const float z = 0.6931472f * (fast_log2(1.0f - p) - fast_log2(p)) / 1.702f;
  return mean + z * sqrtf(var > 0.0f ? var : 0.0f);
}

// Appends the `wanted` entries of row[0, padded) above `threshold` (the
// wanted-th largest, `low_count` = count(>= threshold)): one >= pass when
// that count is exact, else > then ==.
template <int32_t ResidentPools>
__mlu_func__ int32_t append_selected(SelectStorage<ResidentPools>* sb,
                                     const float* row,
                                     int32_t padded,
                                     float threshold,
                                     uint32_t low_count,
                                     int32_t wanted,
                                     const float* ids,
                                     float id_base,
                                     bool values) {
  if (static_cast<int32_t>(low_count) == wanted) {
    return append_ids<true, true>(
        sb, row, padded, threshold, /*offset=*/0, wanted, ids, id_base, values);
  }
  int32_t filled = append_ids<false>(
      sb, row, padded, threshold, /*offset=*/0, wanted, ids, id_base, values);
  return append_ids<true>(
      sb, row, padded, threshold, filled, wanted, ids, id_base, values);
}

// Rows at least kBoundRatio times longer than `wanted` first bound the
// wanted-th largest entry from below by the wanted-th largest of nb group
// maxima (each of those groups holds an entry >= it), then select among the
// entries >= that bound.
constexpr int32_t kBoundRatio = 4;
constexpr int32_t kBoundMin = 4096;

__mlu_func__ int32_t bound_groups(int32_t wanted) {
  int32_t nb = 64;
  while (nb < 2 * wanted) {
    nb *= 2;
  }
  return nb;
}

// Group maxima of row[0, padded) into sb->cand_values (padding the row with
// -inf to whole groups); NaN-propagating, so NaN or +inf entries show in
// them. Returns whether every maximum is below +inf (no NaN/+inf entry).
template <int32_t ResidentPools>
__mlu_func__ bool group_maxima(SelectStorage<ResidentPools>* sb,
                               float* row,
                               int32_t padded,
                               int32_t nb) {
  int32_t height = (padded + nb - 1) / nb;
  int32_t grouped = height * nb;
  if (grouped > padded) {
    __bang_write_value(row + padded, grouped - padded, -INFINITY);
  }
  __bang_nan_maxpool(
      sb->cand_values, row, nb, height, 1, height, 1, 1, height, 1, 1, 1, 1);
  __bang_lt_scalar(sb->compare, sb->cand_values, INFINITY, nb);
  return __bang_count(sb->compare, nb) == static_cast<uint32_t>(nb);
}

// Bounded selection from the nb group maxima in sb->cand_values (no NaN or
// +inf in the row). Returns -1 when the candidates exceed kCand.
template <bool Tuned, int32_t ResidentPools>
__mlu_func__ int32_t select_bounded(SelectStorage<ResidentPools>* sb,
                                    float* row,
                                    int32_t padded,
                                    int32_t wanted,
                                    int32_t nb,
                                    const float* ids,
                                    float id_base,
                                    bool values,
                                    SelectTuning tuning,
                                    float* threshold_out) {
  float* maxima = sb->cand_values;
  float range[2];
  bool all_finite = finite_span(sb, maxima, nb, nb, range);
  uint32_t finite_maxima =
      all_finite ? nb : count_ge(sb, maxima, nb, -kMaxFinite);
  float bound = -kMaxFinite;
  if (static_cast<int32_t>(finite_maxima) > wanted) {
    // Any bound with >= wanted maxima above it is valid; stop within 25%.
    float probe = tuning.bound_hint;
    if (!(probe == probe) && all_finite) {
      probe = moment_probe(sb, maxima, nb, wanted);
    }
    uint32_t bound_count = 0;
    bound = find_threshold_lean(sb,
                                maxima,
                                nb,
                                wanted,
                                finite_maxima,
                                all_finite ? range : nullptr,
                                probe,
                                &bound_count,
                                wanted / 4);
  } else {
    uint32_t finite = count_ge(sb, row, padded, -kMaxFinite);
    if (static_cast<int32_t>(finite) <= wanted) {
      return append_ids<false>(sb,
                               row,
                               padded,
                               /*threshold=*/-INFINITY,
                               /*offset=*/0,
                               wanted,
                               ids,
                               id_base,
                               values);
    }
  }
  int32_t total = 0;
  for (int32_t begin = 0; begin < padded; begin += kChunk) {
    int32_t length = padded - begin < kChunk ? padded - begin : kChunk;
    __bang_ge_scalar(sb->compare, row + begin, bound, length);
    // __bang_filter may write `length` outputs: stage in picked/picked_values
    // (free until the final append) and copy the kept prefix.
    int32_t n = static_cast<int32_t>(
        __bang_filter(sb->picked, row + begin, sb->compare, length));
    if (total + n > kCand) {
      return -1;
    }
    if (n == 0) {
      continue;
    }
    __bang_filter(sb->picked_values,
                  ids != nullptr ? ids + begin : sb->iota,
                  sb->compare,
                  length);
    float shift = id_base + static_cast<float>(begin);
    if (ids == nullptr && shift != 0.0f) {
      __bang_add_scalar(
          sb->picked_values, sb->picked_values, shift, (n + 63) / 64 * 64);
    }
    __memcpy(sb->cand_values + total, sb->picked, n * sizeof(float), NRAM2NRAM);
    __memcpy(
        sb->cand_ids + total, sb->picked_values, n * sizeof(float), NRAM2NRAM);
    total += n;
  }
  int32_t cand_padded = (total + 63) / 64 * 64;
  if (cand_padded > total) {
    __bang_write_value(sb->cand_values + total, cand_padded - total, -INFINITY);
  }
  float threshold = tuning.hint;
  int32_t filled = 0;
  if (total <= wanted) {
    filled = append_ids<false>(sb,
                               sb->cand_values,
                               cand_padded,
                               -INFINITY,
                               0,
                               wanted,
                               sb->cand_ids,
                               0.0f,
                               values);
  } else {
    // Candidates are finite (>= a finite bound).
    uint32_t low_count = 0;
    finite_span(sb, sb->cand_values, total, cand_padded, range);
    threshold = find_threshold_lean(sb,
                                    sb->cand_values,
                                    cand_padded,
                                    wanted,
                                    total,
                                    range,
                                    tuning.hint,
                                    &low_count);
    filled = append_selected(sb,
                             sb->cand_values,
                             cand_padded,
                             threshold,
                             low_count,
                             wanted,
                             sb->cand_ids,
                             0.0f,
                             values);
  }
  if constexpr (Tuned) {
    threshold_out[0] = threshold;
    threshold_out[1] = bound;
  }
  return filled;
}

// Selects the `wanted` largest finite entries of row[0, padded) (padding is
// -inf) into sb->picked (IDs, see append_ids); returns the count. With
// Tuned, threshold_out[0] receives the final threshold (bounded rows also
// set threshold_out[1] to their group-maxima bound). Rows taking the
// bounded path need writable padding up to a multiple of the group count.
template <bool Tuned = false, int32_t ResidentPools>
__mlu_func__ int32_t select_loaded(SelectStorage<ResidentPools>* sb,
                                   float* row,
                                   int32_t padded,
                                   int32_t wanted,
                                   const float* ids,
                                   float id_base,
                                   bool values,
                                   SelectTuning tuning = SelectTuning(),
                                   float* threshold_out = nullptr,
                                   bool bounded = false) {
  if (wanted <= 0) {
    return 0;
  }
  uint32_t finite = count_ge(sb, row, padded, -kMaxFinite);
  if (static_cast<int32_t>(finite) <= wanted) {
    return append_ids<false>(sb,
                             row,
                             padded,
                             /*threshold=*/-INFINITY,
                             /*offset=*/0,
                             wanted,
                             ids,
                             id_base,
                             values);
  }
  if (bounded && padded >= kBoundMin && padded >= kBoundRatio * wanted) {
    // NaN entries (from nonfinite_top) are never selected: plain maxima.
    int32_t nb = bound_groups(wanted);
    int32_t height = (padded + nb - 1) / nb;
    if (height * nb > padded) {
      __bang_write_value(row + padded, height * nb - padded, -INFINITY);
    }
    __bang_maxpool(sb->cand_values, row, nb, height, 1, height, 1);
    int32_t filled = select_bounded<Tuned>(sb,
                                           row,
                                           padded,
                                           wanted,
                                           nb,
                                           ids,
                                           id_base,
                                           values,
                                           tuning,
                                           threshold_out);
    if (filled >= 0) {
      return filled;
    }
  }
  uint32_t low_count = 0;
  float threshold = find_threshold_lean(sb,
                                        row,
                                        padded,
                                        wanted,
                                        finite,
                                        /*range=*/nullptr,
                                        tuning.hint,
                                        &low_count);
  if constexpr (Tuned) {
    *threshold_out = threshold;
  }
  return append_selected(
      sb, row, padded, threshold, low_count, wanted, ids, id_base, values);
}

// Short clean rows (no NaN/+inf; `length` entries then -inf padding): the
// entries' min and max replace the finite count and range scans when the
// row holds no other -inf.
template <bool Tuned, int32_t ResidentPools>
__mlu_func__ int32_t select_short(SelectStorage<ResidentPools>* sb,
                                  float* row,
                                  int32_t length,
                                  int32_t padded,
                                  int32_t wanted,
                                  const float* ids,
                                  float id_base,
                                  bool values,
                                  SelectTuning tuning,
                                  float* threshold_out,
                                  const float* maxima = nullptr) {
  float range[2];
  bool finite = false;
  if (maxima != nullptr) {
    // The row max is the max of its 64 group maxima.
    __bang_argmax(sb->picked, maxima, 64);
    __bang_argmin(sb->picked + 64, row, length);
    __sync_compute();
    range[0] = sb->picked[64];
    range[1] = sb->picked[0];
    finite = range[0] >= -kMaxFinite;
  } else {
    finite = finite_span(sb, row, length, padded, range);
  }
  if (!finite) {
    return select_loaded<Tuned>(
        sb, row, padded, wanted, ids, id_base, values, tuning, threshold_out);
  }
  if (length <= wanted) {
    return append_ids<false>(sb,
                             row,
                             padded,
                             /*threshold=*/-INFINITY,
                             /*offset=*/0,
                             wanted,
                             ids,
                             id_base,
                             values);
  }
  float probe = tuning.hint;
  if (!(probe == probe) && length >= 64) {
    probe = moment_probe(sb, row, length, wanted);
  }
  uint32_t low_count = 0;
  float threshold = find_threshold_lean(
      sb, row, padded, wanted, length, range, probe, &low_count);
  if constexpr (Tuned) {
    *threshold_out = threshold;
  }
  return append_selected(
      sb, row, padded, threshold, low_count, wanted, ids, id_base, values);
}

// select_loaded with NaN/+inf handling: counts NaN/+inf entries (torch.topk
// ranks them first; they become NaN and are never selected) into
// *nonfinite_out and, with `subtract`, selects that many fewer. Rows of at
// least bound_min take the bounded path; they read the count off their group
// maxima and skip the full scan when clean.
template <bool Tuned = false, int32_t ResidentPools>
__mlu_func__ int32_t select_row(SelectStorage<ResidentPools>* sb,
                                float* row,
                                int32_t length,
                                int32_t padded,
                                int32_t wanted,
                                bool subtract,
                                const float* ids,
                                float id_base,
                                bool values,
                                int32_t* nonfinite_out,
                                SelectTuning tuning = SelectTuning(),
                                float* threshold_out = nullptr,
                                int32_t bound_min = kBoundMin) {
  if (wanted > 0 && padded >= bound_min && padded >= kBoundRatio * wanted) {
    int32_t nb = bound_groups(wanted);
    if (group_maxima(sb, row, padded, nb)) {
      *nonfinite_out = 0;
      int32_t filled = select_bounded<Tuned>(sb,
                                             row,
                                             padded,
                                             wanted,
                                             nb,
                                             ids,
                                             id_base,
                                             values,
                                             tuning,
                                             threshold_out);
      if (filled >= 0) {
        return filled;
      }
      return select_loaded<Tuned>(
          sb, row, padded, wanted, ids, id_base, values, tuning, threshold_out);
    }
  }
  if (wanted > 0 && length > 0) {
    // NaN-propagating maxima of 64 groups flag NaN/+inf entries.
    int32_t height = padded / 64;
    __bang_nan_maxpool(
        sb->compare + 64, row, 64, height, 1, height, 1, 1, height, 1, 1, 1, 1);
    __bang_lt_scalar(sb->compare, sb->compare + 64, INFINITY, 64);
    if (__bang_count(sb->compare, 64) == 64) {
      *nonfinite_out = 0;
      // Group maxima move out of compare, which the selection reuses.
      __bang_move(sb->cand_values, sb->compare + 64, 64 * sizeof(float));
      return select_short<Tuned>(sb,
                                 row,
                                 length,
                                 padded,
                                 wanted,
                                 ids,
                                 id_base,
                                 values,
                                 tuning,
                                 threshold_out,
                                 sb->cand_values);
    }
  }
  int32_t nonfinite = nonfinite_top(sb, row, padded);
  *nonfinite_out = nonfinite;
  return select_loaded<Tuned>(sb,
                              row,
                              padded,
                              subtract ? wanted - nonfinite : wanted,
                              ids,
                              id_base,
                              values,
                              tuning,
                              threshold_out,
                              /*bounded=*/true);
}

// sb->iota[0, n) = 0, 1, ..., n - 1 (n <= kChunk).
template <int32_t ResidentPools>
__mlu_func__ void init_iota(SelectStorage<ResidentPools>* sb, int32_t n) {
  int32_t* sequence = reinterpret_cast<int32_t*>(sb->compare);
  int32_t length = (n + 63) / 64 * 64;
  __bang_incseq(sequence, length);
  __bang_int322float(sb->iota, sequence, length, 0);
}

}  // namespace
